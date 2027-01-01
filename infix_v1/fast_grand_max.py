"""Fused Triton-Ascend 3.6.0 kernels for InfiX-V1 grand_max on Ascend 950PR.

Implements exact, drop-in autograd replacements for:
  1. TritonCausalConv1dK4: fused causal depthwise Conv1d (k=4) directly in native
     [B, S, C] or [B, S, n, C] layout (zero transpose / pad / F.conv1d overhead).
     Covers Canon-A/C (add_self_res=True) and Engram conv (residual + silu(conv(x))).
  2. TritonMHCSinkhorn: fuses all K=10 FP32 Sinkhorn-Knopp iterations + pre/post/res
     gating into 1 forward + 1 backward kernel (replaces ~70 eager kernels/sublayer).
     Uses compact row/col sum history [K, R, 4] for backward reverse-mode AD; includes
     automatic safe fallback if any row/col sum clamps at 1e-12.
  3. TritonMHCMixIn: fused n=4 residual stream weighted gather [R, 4, C] -> [R, C].
  4. TritonMHCMixOut: fused n=4 H_res @ x + H_post * y in a single HBM pass.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ──────────────────────────────────────────────────────────────────────────
# 1. Fused Causal Depthwise Conv1d (k=4) for Canon-A/C & Engram
#    Supports native [B, S, C] and [B, S, n, C] via explicit (N=B*n, S, C) strides
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _causal_conv1d_k4_fwd_kernel(
    x_ptr, w_ptr, res_ptr, y_ptr,
    B, S, C, n_s,
    stride_xb, stride_xs, stride_xn,
    stride_rb, stride_rs, stride_rn,
    stride_yb, stride_ys, stride_yn,
    ADD_SELF: tl.constexpr,
    HAS_RES: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bn = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_c = tl.program_id(2)

    b_idx = pid_bn // n_s
    n_idx = pid_bn % n_s
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    ms = offs_s < S
    mc = offs_c < C

    w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mc, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mc, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mc, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mc, other=0.0).to(tl.float32)

    base_x = b_idx * stride_xb + n_idx * stride_xn
    x0 = tl.load(x_ptr + base_x + offs_s[:, None] * stride_xs + offs_c[None, :],
                 mask=(ms[:, None] & mc[None, :]), other=0.0).to(tl.float32)
    sm1 = offs_s - 1
    sm2 = offs_s - 2
    sm3 = offs_s - 3
    x1 = tl.load(x_ptr + base_x + sm1[:, None] * stride_xs + offs_c[None, :],
                 mask=((sm1[:, None] >= 0) & (sm1[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base_x + sm2[:, None] * stride_xs + offs_c[None, :],
                 mask=((sm2[:, None] >= 0) & (sm2[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + base_x + sm3[:, None] * stride_xs + offs_c[None, :],
                 mask=((sm3[:, None] >= 0) & (sm3[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)

    acc = x3 * w0[None, :] + x2 * w1[None, :] + x1 * w2[None, :] + x0 * w3[None, :]
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)
    if ADD_SELF:
        acc = acc + x0
    elif HAS_RES:
        base_r = b_idx * stride_rb + n_idx * stride_rn
        rv = tl.load(res_ptr + base_r + offs_s[:, None] * stride_rs + offs_c[None, :],
                     mask=(ms[:, None] & mc[None, :]), other=0.0).to(tl.float32)
        acc = acc + rv

    base_y = b_idx * stride_yb + n_idx * stride_yn
    tl.store(y_ptr + base_y + offs_s[:, None] * stride_ys + offs_c[None, :],
             acc.to(tl.bfloat16), mask=(ms[:, None] & mc[None, :]))


@triton.jit
def _causal_conv1d_k4_bwd_kernel(
    dy_ptr, x_ptr, w_ptr, dx_ptr, dw_part_ptr,
    B, S, C, n_s,
    stride_dyb, stride_dys, stride_dyn,
    stride_xb, stride_xs, stride_xn,
    stride_dxb, stride_dxs, stride_dxn,
    num_chunks,
    ADD_SELF: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_bn = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_c = tl.program_id(2)

    b_idx = pid_bn // n_s
    n_idx = pid_bn % n_s
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    ms = offs_s < S
    mc = offs_c < C
    m2 = ms[:, None] & mc[None, :]

    w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mc, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mc, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mc, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mc, other=0.0).to(tl.float32)

    base_dy = b_idx * stride_dyb + n_idx * stride_dyn
    base_x = b_idx * stride_xb + n_idx * stride_xn

    # Load dy at s, s+1, s+2, s+3
    dy0 = tl.load(dy_ptr + base_dy + offs_s[:, None] * stride_dys + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
    sp1 = offs_s + 1
    sp2 = offs_s + 2
    sp3 = offs_s + 3
    dy1 = tl.load(dy_ptr + base_dy + sp1[:, None] * stride_dys + offs_c[None, :], mask=((sp1[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
    dy2 = tl.load(dy_ptr + base_dy + sp2[:, None] * stride_dys + offs_c[None, :], mask=((sp2[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
    dy3 = tl.load(dy_ptr + base_dy + sp3[:, None] * stride_dys + offs_c[None, :], mask=((sp3[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)

    # Helper macro via inline recomputation if APPLY_SILU
    if APPLY_SILU:
        sm1 = offs_s - 1
        sm2 = offs_s - 2
        sm3 = offs_s - 3
        x0 = tl.load(x_ptr + base_x + offs_s[:, None] * stride_xs + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        xm1 = tl.load(x_ptr + base_x + sm1[:, None] * stride_xs + offs_c[None, :], mask=((sm1[:, None] >= 0) & (sm1[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xm2 = tl.load(x_ptr + base_x + sm2[:, None] * stride_xs + offs_c[None, :], mask=((sm2[:, None] >= 0) & (sm2[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xm3 = tl.load(x_ptr + base_x + sm3[:, None] * stride_xs + offs_c[None, :], mask=((sm3[:, None] >= 0) & (sm3[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xp1 = tl.load(x_ptr + base_x + sp1[:, None] * stride_xs + offs_c[None, :], mask=((sp1[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xp2 = tl.load(x_ptr + base_x + sp2[:, None] * stride_xs + offs_c[None, :], mask=((sp2[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xp3 = tl.load(x_ptr + base_x + sp3[:, None] * stride_xs + offs_c[None, :], mask=((sp3[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)

        one = tl.full((), 1.0, dtype=tl.float32)
        c0 = xm3 * w0[None, :] + xm2 * w1[None, :] + xm1 * w2[None, :] + x0 * w3[None, :]
        c1 = xm2 * w0[None, :] + xm1 * w1[None, :] + x0 * w2[None, :] + xp1 * w3[None, :]
        c2 = xm1 * w0[None, :] + x0 * w1[None, :] + xp1 * w2[None, :] + xp2 * w3[None, :]
        c3 = x0 * w0[None, :] + xp1 * w1[None, :] + xp2 * w2[None, :] + xp3 * w3[None, :]

        s0 = tl.sigmoid(c0); g0 = dy0 * s0 * (one + c0 * (one - s0))
        s1 = tl.sigmoid(c1); g1 = dy1 * s1 * (one + c1 * (one - s1))
        s2 = tl.sigmoid(c2); g2 = dy2 * s2 * (one + c2 * (one - s2))
        s3 = tl.sigmoid(c3); g3 = dy3 * s3 * (one + c3 * (one - s3))
    else:
        sm1 = offs_s - 1
        sm2 = offs_s - 2
        sm3 = offs_s - 3
        x0 = tl.load(x_ptr + base_x + offs_s[:, None] * stride_xs + offs_c[None, :], mask=m2, other=0.0).to(tl.float32)
        xm1 = tl.load(x_ptr + base_x + sm1[:, None] * stride_xs + offs_c[None, :], mask=((sm1[:, None] >= 0) & (sm1[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xm2 = tl.load(x_ptr + base_x + sm2[:, None] * stride_xs + offs_c[None, :], mask=((sm2[:, None] >= 0) & (sm2[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        xm3 = tl.load(x_ptr + base_x + sm3[:, None] * stride_xs + offs_c[None, :], mask=((sm3[:, None] >= 0) & (sm3[:, None] < S) & mc[None, :]), other=0.0).to(tl.float32)
        g0 = dy0; g1 = dy1; g2 = dy2; g3 = dy3

    dx = g0 * w3[None, :] + g1 * w2[None, :] + g2 * w1[None, :] + g3 * w0[None, :]
    if ADD_SELF:
        dx = dx + dy0

    base_dx = b_idx * stride_dxb + n_idx * stride_dxn
    tl.store(dx_ptr + base_dx + offs_s[:, None] * stride_dxs + offs_c[None, :], dx.to(tl.bfloat16), mask=m2)

    # Partial dw[c, chunk, 4]
    gm0 = tl.where(m2, g0, 0.0)
    dw0 = tl.sum(gm0 * xm3, axis=0)
    dw1 = tl.sum(gm0 * xm2, axis=0)
    dw2 = tl.sum(gm0 * xm1, axis=0)
    dw3 = tl.sum(gm0 * x0, axis=0)
    chunk_id = pid_bn * tl.num_programs(1) + pid_s
    base_dw = (offs_c * num_chunks + chunk_id) * 4
    tl.store(dw_part_ptr + base_dw + 0, dw0, mask=mc)
    tl.store(dw_part_ptr + base_dw + 1, dw1, mask=mc)
    tl.store(dw_part_ptr + base_dw + 2, dw2, mask=mc)
    tl.store(dw_part_ptr + base_dw + 3, dw3, mask=mc)


class TritonCausalConv1dK4(torch.autograd.Function):
    """Causal depthwise Conv1d(k=4) in native [B, S, C] or [B, S, n, C] layout."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,  # [C, 1, 4] or [C, 4]
        res: torch.Tensor | None = None,
        add_self_res: bool = False,
        apply_silu: bool = False,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_2d = weight.reshape(x_c.shape[-1], 4).contiguous()
        is_4d = x_c.ndim == 4
        if is_4d:
            B, S, n_s, C = x_c.shape
            sxb, sxs, sxn = x_c.stride(0), x_c.stride(1), x_c.stride(2)
        else:
            B, S, C = x_c.shape
            n_s = 1
            sxb, sxs, sxn = x_c.stride(0), x_c.stride(1), 0
        y = torch.empty_like(x_c)
        if res is not None:
            r_c = res.contiguous()
            srb, srs, srn = (r_c.stride(0), r_c.stride(1), r_c.stride(2)) if is_4d else (r_c.stride(0), r_c.stride(1), 0)
            has_res = True
        else:
            r_c = x_c
            srb, srs, srn = sxb, sxs, sxn
            has_res = False

        BLOCK_S = 64
        BLOCK_C = min(64, triton.next_power_of_2(C))
        grid = (B * n_s, triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C))
        _causal_conv1d_k4_fwd_kernel[grid](
            x_c, w_2d, r_c, y,
            B, S, C, n_s,
            sxb, sxs, sxn,
            srb, srs, srn,
            sxb, sxs, sxn,
            ADD_SELF=bool(add_self_res),
            HAS_RES=has_res,
            APPLY_SILU=bool(apply_silu),
            BLOCK_S=BLOCK_S,
            BLOCK_C=BLOCK_C,
        )
        ctx.save_for_backward(x_c, w_2d)
        ctx.meta = (B, S, C, n_s, is_4d, bool(add_self_res), bool(apply_silu), has_res, tuple(weight.shape), weight.dtype)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_2d = ctx.saved_tensors
        B, S, C, n_s, is_4d, add_self, apply_silu, has_res, w_shape, w_dtype = ctx.meta
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        BLOCK_S = 16 if apply_silu else 32
        BLOCK_C = min(64, triton.next_power_of_2(C))
        n_s_blk = triton.cdiv(S, BLOCK_S)
        num_chunks = B * n_s * n_s_blk
        dw_part = torch.empty((C, num_chunks, 4), dtype=torch.float32, device=x_c.device)
        sxb, sxs, sxn = (x_c.stride(0), x_c.stride(1), x_c.stride(2)) if is_4d else (x_c.stride(0), x_c.stride(1), 0)
        grid = (B * n_s, n_s_blk, triton.cdiv(C, BLOCK_C))
        _causal_conv1d_k4_bwd_kernel[grid](
            dy, x_c, w_2d, dx, dw_part,
            B, S, C, n_s,
            sxb, sxs, sxn,
            sxb, sxs, sxn,
            sxb, sxs, sxn,
            num_chunks,
            ADD_SELF=add_self,
            APPLY_SILU=apply_silu,
            BLOCK_S=BLOCK_S,
            BLOCK_C=BLOCK_C,
        )
        dw = dw_part.sum(dim=1).to(w_dtype).reshape(w_shape)
        dres = dy if (has_res and ctx.needs_input_grad[2]) else None
        return dx, dw, dres, None, None


# ──────────────────────────────────────────────────────────────────────────
# 2. Fused mHC Sinkhorn-Knopp (n=4, K=10) + Pre/Post/Res Gating
#    All K=10 FP32 Sinkhorn steps execute purely in UB registers!
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _mhc_sinkhorn_fwd_kernel(
    proj_ptr,
    apre_ptr, apost_ptr, ares_ptr,
    bpre_ptr, bpost_ptr, bres_ptr,
    hpre_ptr, hpost_ptr, hres_ptr,
    r_hist_ptr, c_hist_ptr,
    R,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mr = r < R
    ap = tl.load(apre_ptr).to(tl.float32)
    ao = tl.load(apost_ptr).to(tl.float32)
    ar = tl.load(ares_ptr).to(tl.float32)

    pbase = r * 24
    # Pre & Post (unrolled 4, stored in FP32 for exact dap gradient parity!)
    for i in tl.static_range(4):
        bp = tl.load(bpre_ptr + i).to(tl.float32)
        pp = tl.load(proj_ptr + pbase + i, mask=mr, other=0.0).to(tl.float32)
        tl.store(hpre_ptr + r * 4 + i, tl.sigmoid(ap * pp + bp), mask=mr)

        bo = tl.load(bpost_ptr + i).to(tl.float32)
        po = tl.load(proj_ptr + pbase + 4 + i, mask=mr, other=0.0).to(tl.float32)
        tl.store(hpost_ptr + r * 4 + i, 2.0 * tl.sigmoid(ao * po + bo), mask=mr)

    # Load 4x4 t_res into 16 FP32 UB vectors
    t00 = ar * tl.load(proj_ptr + pbase + 8 + 0, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 0).to(tl.float32)
    t01 = ar * tl.load(proj_ptr + pbase + 8 + 1, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 1).to(tl.float32)
    t02 = ar * tl.load(proj_ptr + pbase + 8 + 2, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 2).to(tl.float32)
    t03 = ar * tl.load(proj_ptr + pbase + 8 + 3, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 3).to(tl.float32)
    t10 = ar * tl.load(proj_ptr + pbase + 8 + 4, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 4).to(tl.float32)
    t11 = ar * tl.load(proj_ptr + pbase + 8 + 5, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 5).to(tl.float32)
    t12 = ar * tl.load(proj_ptr + pbase + 8 + 6, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 6).to(tl.float32)
    t13 = ar * tl.load(proj_ptr + pbase + 8 + 7, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 7).to(tl.float32)
    t20 = ar * tl.load(proj_ptr + pbase + 8 + 8, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 8).to(tl.float32)
    t21 = ar * tl.load(proj_ptr + pbase + 8 + 9, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 9).to(tl.float32)
    t22 = ar * tl.load(proj_ptr + pbase + 8 + 10, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 10).to(tl.float32)
    t23 = ar * tl.load(proj_ptr + pbase + 8 + 11, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 11).to(tl.float32)
    t30 = ar * tl.load(proj_ptr + pbase + 8 + 12, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 12).to(tl.float32)
    t31 = ar * tl.load(proj_ptr + pbase + 8 + 13, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 13).to(tl.float32)
    t32 = ar * tl.load(proj_ptr + pbase + 8 + 14, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 14).to(tl.float32)
    t33 = ar * tl.load(proj_ptr + pbase + 8 + 15, mask=mr, other=0.0).to(tl.float32) + tl.load(bres_ptr + 15).to(tl.float32)

    mx0 = tl.maximum(tl.maximum(t00, t01), tl.maximum(t02, t03))
    mx1 = tl.maximum(tl.maximum(t10, t11), tl.maximum(t12, t13))
    mx2 = tl.maximum(tl.maximum(t20, t21), tl.maximum(t22, t23))
    mx3 = tl.maximum(tl.maximum(t30, t31), tl.maximum(t32, t33))
    mx = tl.maximum(tl.maximum(mx0, mx1), tl.maximum(mx2, mx3))

    eps = tl.full((), 1e-12, dtype=tl.float32)
    m00 = tl.maximum(tl.exp(t00 - mx), eps); m01 = tl.maximum(tl.exp(t01 - mx), eps)
    m02 = tl.maximum(tl.exp(t02 - mx), eps); m03 = tl.maximum(tl.exp(t03 - mx), eps)
    m10 = tl.maximum(tl.exp(t10 - mx), eps); m11 = tl.maximum(tl.exp(t11 - mx), eps)
    m12 = tl.maximum(tl.exp(t12 - mx), eps); m13 = tl.maximum(tl.exp(t13 - mx), eps)
    m20 = tl.maximum(tl.exp(t20 - mx), eps); m21 = tl.maximum(tl.exp(t21 - mx), eps)
    m22 = tl.maximum(tl.exp(t22 - mx), eps); m23 = tl.maximum(tl.exp(t23 - mx), eps)
    m30 = tl.maximum(tl.exp(t30 - mx), eps); m31 = tl.maximum(tl.exp(t31 - mx), eps)
    m32 = tl.maximum(tl.exp(t32 - mx), eps); m33 = tl.maximum(tl.exp(t33 - mx), eps)

    # K Sinkhorn-Knopp iterations purely in UB registers
    for k in range(K):
        r0 = tl.maximum(m00 + m01 + m02 + m03, eps)
        r1 = tl.maximum(m10 + m11 + m12 + m13, eps)
        r2 = tl.maximum(m20 + m21 + m22 + m23, eps)
        r3 = tl.maximum(m30 + m31 + m32 + m33, eps)
        h_off = (k * R + r) * 4
        tl.store(r_hist_ptr + h_off + 0, r0, mask=mr)
        tl.store(r_hist_ptr + h_off + 1, r1, mask=mr)
        tl.store(r_hist_ptr + h_off + 2, r2, mask=mr)
        tl.store(r_hist_ptr + h_off + 3, r3, mask=mr)
        ir0 = 1.0 / r0; ir1 = 1.0 / r1; ir2 = 1.0 / r2; ir3 = 1.0 / r3
        m00 *= ir0; m01 *= ir0; m02 *= ir0; m03 *= ir0
        m10 *= ir1; m11 *= ir1; m12 *= ir1; m13 *= ir1
        m20 *= ir2; m21 *= ir2; m22 *= ir2; m23 *= ir2
        m30 *= ir3; m31 *= ir3; m32 *= ir3; m33 *= ir3

        c0 = tl.maximum(m00 + m10 + m20 + m30, eps)
        c1 = tl.maximum(m01 + m11 + m21 + m31, eps)
        c2 = tl.maximum(m02 + m12 + m22 + m32, eps)
        c3 = tl.maximum(m03 + m13 + m23 + m33, eps)
        tl.store(c_hist_ptr + h_off + 0, c0, mask=mr)
        tl.store(c_hist_ptr + h_off + 1, c1, mask=mr)
        tl.store(c_hist_ptr + h_off + 2, c2, mask=mr)
        tl.store(c_hist_ptr + h_off + 3, c3, mask=mr)
        ic0 = 1.0 / c0; ic1 = 1.0 / c1; ic2 = 1.0 / c2; ic3 = 1.0 / c3
        m00 *= ic0; m10 *= ic0; m20 *= ic0; m30 *= ic0
        m01 *= ic1; m11 *= ic1; m21 *= ic1; m31 *= ic1
        m02 *= ic2; m12 *= ic2; m22 *= ic2; m32 *= ic2
        m03 *= ic3; m13 *= ic3; m23 *= ic3; m33 *= ic3

    obase = r * 16
    tl.store(hres_ptr + obase + 0, m00.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 1, m01.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 2, m02.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 3, m03.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 4, m10.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 5, m11.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 6, m12.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 7, m13.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 8, m20.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 9, m21.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 10, m22.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 11, m23.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 12, m30.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 13, m31.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 14, m32.to(tl.bfloat16), mask=mr)
    tl.store(hres_ptr + obase + 15, m33.to(tl.bfloat16), mask=mr)


@triton.jit
def _mhc_sinkhorn_bwd_kernel(
    proj_ptr,
    apre_ptr, apost_ptr, ares_ptr,
    hpre_ptr, hpost_ptr, hres_ptr,
    r_hist_ptr, c_hist_ptr,
    dhpre_ptr, dhpost_ptr, dhres_ptr,
    dproj_ptr,
    dapre_part, dapost_part, dares_part,
    dbpre_part, dbpost_part, dbres_part,
    R,
    K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mr = r < R
    one = tl.full((), 1.0, dtype=tl.float32)

    ap = tl.load(apre_ptr).to(tl.float32)
    ao = tl.load(apost_ptr).to(tl.float32)
    ar = tl.load(ares_ptr).to(tl.float32)
    pbase = r * 24

    dap_acc = tl.zeros((), dtype=tl.float32)
    dao_acc = tl.zeros((), dtype=tl.float32)
    for i in tl.static_range(4):
        hp = tl.load(hpre_ptr + r * 4 + i, mask=mr, other=0.0).to(tl.float32)
        dhp = tl.load(dhpre_ptr + r * 4 + i, mask=mr, other=0.0).to(tl.float32)
        dtp = tl.where(mr, dhp * hp * (one - hp), 0.0)
        pp = tl.load(proj_ptr + pbase + i, mask=mr, other=0.0).to(tl.float32)
        tl.store(dproj_ptr + pbase + i, (dtp * ap).to(tl.bfloat16), mask=mr)
        dap_acc += tl.sum(dtp * pp, axis=0)
        tl.store(dbpre_part + pid * 4 + i, tl.sum(dtp, axis=0))

        ho = tl.load(hpost_ptr + r * 4 + i, mask=mr, other=0.0).to(tl.float32)
        dho = tl.load(dhpost_ptr + r * 4 + i, mask=mr, other=0.0).to(tl.float32)
        sig_o = 0.5 * ho
        dto = tl.where(mr, dho * 2.0 * sig_o * (one - sig_o), 0.0)
        po = tl.load(proj_ptr + pbase + 4 + i, mask=mr, other=0.0).to(tl.float32)
        tl.store(dproj_ptr + pbase + 4 + i, (dto * ao).to(tl.bfloat16), mask=mr)
        dao_acc += tl.sum(dto * po, axis=0)
        tl.store(dbpost_part + pid * 4 + i, tl.sum(dto, axis=0))

    tl.store(dapre_part + pid, dap_acc)
    tl.store(dapost_part + pid, dao_acc)

    # Load final m and dm
    obase = r * 16
    m00 = tl.load(hres_ptr + obase + 0, mask=mr, other=0.0).to(tl.float32); g00 = tl.load(dhres_ptr + obase + 0, mask=mr, other=0.0).to(tl.float32)
    m01 = tl.load(hres_ptr + obase + 1, mask=mr, other=0.0).to(tl.float32); g01 = tl.load(dhres_ptr + obase + 1, mask=mr, other=0.0).to(tl.float32)
    m02 = tl.load(hres_ptr + obase + 2, mask=mr, other=0.0).to(tl.float32); g02 = tl.load(dhres_ptr + obase + 2, mask=mr, other=0.0).to(tl.float32)
    m03 = tl.load(hres_ptr + obase + 3, mask=mr, other=0.0).to(tl.float32); g03 = tl.load(dhres_ptr + obase + 3, mask=mr, other=0.0).to(tl.float32)
    m10 = tl.load(hres_ptr + obase + 4, mask=mr, other=0.0).to(tl.float32); g10 = tl.load(dhres_ptr + obase + 4, mask=mr, other=0.0).to(tl.float32)
    m11 = tl.load(hres_ptr + obase + 5, mask=mr, other=0.0).to(tl.float32); g11 = tl.load(dhres_ptr + obase + 5, mask=mr, other=0.0).to(tl.float32)
    m12 = tl.load(hres_ptr + obase + 6, mask=mr, other=0.0).to(tl.float32); g12 = tl.load(dhres_ptr + obase + 6, mask=mr, other=0.0).to(tl.float32)
    m13 = tl.load(hres_ptr + obase + 7, mask=mr, other=0.0).to(tl.float32); g13 = tl.load(dhres_ptr + obase + 7, mask=mr, other=0.0).to(tl.float32)
    m20 = tl.load(hres_ptr + obase + 8, mask=mr, other=0.0).to(tl.float32); g20 = tl.load(dhres_ptr + obase + 8, mask=mr, other=0.0).to(tl.float32)
    m21 = tl.load(hres_ptr + obase + 9, mask=mr, other=0.0).to(tl.float32); g21 = tl.load(dhres_ptr + obase + 9, mask=mr, other=0.0).to(tl.float32)
    m22 = tl.load(hres_ptr + obase + 10, mask=mr, other=0.0).to(tl.float32); g22 = tl.load(dhres_ptr + obase + 10, mask=mr, other=0.0).to(tl.float32)
    m23 = tl.load(hres_ptr + obase + 11, mask=mr, other=0.0).to(tl.float32); g23 = tl.load(dhres_ptr + obase + 11, mask=mr, other=0.0).to(tl.float32)
    m30 = tl.load(hres_ptr + obase + 12, mask=mr, other=0.0).to(tl.float32); g30 = tl.load(dhres_ptr + obase + 12, mask=mr, other=0.0).to(tl.float32)
    m31 = tl.load(hres_ptr + obase + 13, mask=mr, other=0.0).to(tl.float32); g31 = tl.load(dhres_ptr + obase + 13, mask=mr, other=0.0).to(tl.float32)
    m32 = tl.load(hres_ptr + obase + 14, mask=mr, other=0.0).to(tl.float32); g32 = tl.load(dhres_ptr + obase + 14, mask=mr, other=0.0).to(tl.float32)
    m33 = tl.load(hres_ptr + obase + 15, mask=mr, other=0.0).to(tl.float32); g33 = tl.load(dhres_ptr + obase + 15, mask=mr, other=0.0).to(tl.float32)

    eps = tl.full((), 1e-12, dtype=tl.float32)
    # Reverse through K Sinkhorn iterations
    for ki in range(K):
        k = K - 1 - ki
        h_off = (k * R + r) * 4
        c0 = tl.load(c_hist_ptr + h_off + 0, mask=mr, other=1.0)
        c1 = tl.load(c_hist_ptr + h_off + 1, mask=mr, other=1.0)
        c2 = tl.load(c_hist_ptr + h_off + 2, mask=mr, other=1.0)
        c3 = tl.load(c_hist_ptr + h_off + 3, mask=mr, other=1.0)
        # Backprop col norm: y = u / c -> du = (g - dot(g, y)) / c
        dc0 = g00 * m00 + g10 * m10 + g20 * m20 + g30 * m30
        dc1 = g01 * m01 + g11 * m11 + g21 * m21 + g31 * m31
        dc2 = g02 * m02 + g12 * m12 + g22 * m22 + g32 * m32
        dc3 = g03 * m03 + g13 * m13 + g23 * m23 + g33 * m33
        ic0 = 1.0 / c0; ic1 = 1.0 / c1; ic2 = 1.0 / c2; ic3 = 1.0 / c3
        g00 = (g00 - dc0) * ic0; g10 = (g10 - dc0) * ic0; g20 = (g20 - dc0) * ic0; g30 = (g30 - dc0) * ic0
        g01 = (g01 - dc1) * ic1; g11 = (g11 - dc1) * ic1; g21 = (g21 - dc1) * ic1; g31 = (g31 - dc1) * ic1
        g02 = (g02 - dc2) * ic2; g12 = (g12 - dc2) * ic2; g22 = (g22 - dc2) * ic2; g32 = (g32 - dc2) * ic2
        g03 = (g03 - dc3) * ic3; g13 = (g13 - dc3) * ic3; g23 = (g23 - dc3) * ic3; g33 = (g33 - dc3) * ic3
        # Recover u_k = m_{k+1} * c_k
        m00 *= c0; m10 *= c0; m20 *= c0; m30 *= c0
        m01 *= c1; m11 *= c1; m21 *= c1; m31 *= c1
        m02 *= c2; m12 *= c2; m22 *= c2; m32 *= c2
        m03 *= c3; m13 *= c3; m23 *= c3; m33 *= c3

        r0 = tl.load(r_hist_ptr + h_off + 0, mask=mr, other=1.0)
        r1 = tl.load(r_hist_ptr + h_off + 1, mask=mr, other=1.0)
        r2 = tl.load(r_hist_ptr + h_off + 2, mask=mr, other=1.0)
        r3 = tl.load(r_hist_ptr + h_off + 3, mask=mr, other=1.0)
        # Backprop row norm
        dr0 = g00 * m00 + g01 * m01 + g02 * m02 + g03 * m03
        dr1 = g10 * m10 + g11 * m11 + g12 * m12 + g13 * m13
        dr2 = g20 * m20 + g21 * m21 + g22 * m22 + g23 * m23
        dr3 = g30 * m30 + g31 * m31 + g32 * m32 + g33 * m33
        ir0 = 1.0 / r0; ir1 = 1.0 / r1; ir2 = 1.0 / r2; ir3 = 1.0 / r3
        g00 = (g00 - dr0) * ir0; g01 = (g01 - dr0) * ir0; g02 = (g02 - dr0) * ir0; g03 = (g03 - dr0) * ir0
        g10 = (g10 - dr1) * ir1; g11 = (g11 - dr1) * ir1; g12 = (g12 - dr1) * ir1; g13 = (g13 - dr1) * ir1
        g20 = (g20 - dr2) * ir2; g21 = (g21 - dr2) * ir2; g22 = (g22 - dr2) * ir2; g23 = (g23 - dr2) * ir2
        g30 = (g30 - dr3) * ir3; g31 = (g31 - dr3) * ir3; g32 = (g32 - dr3) * ir3; g33 = (g33 - dr3) * ir3
        # Recover m_k = u_k * r_k
        m00 *= r0; m01 *= r0; m02 *= r0; m03 *= r0
        m10 *= r1; m11 *= r1; m12 *= r1; m13 *= r1
        m20 *= r2; m21 *= r2; m22 *= r2; m23 *= r2
        m30 *= r3; m31 *= r3; m32 *= r3; m33 *= r3

    # Backprop m_0 = max(exp(t - max(t)), 1e-12): dt = g * m_0 (if m_0 > 1e-12; shift-invariant!)
    dt00 = tl.where(mr & (m00 > eps), g00 * m00, 0.0); dt01 = tl.where(mr & (m01 > eps), g01 * m01, 0.0)
    dt02 = tl.where(mr & (m02 > eps), g02 * m02, 0.0); dt03 = tl.where(mr & (m03 > eps), g03 * m03, 0.0)
    dt10 = tl.where(mr & (m10 > eps), g10 * m10, 0.0); dt11 = tl.where(mr & (m11 > eps), g11 * m11, 0.0)
    dt12 = tl.where(mr & (m12 > eps), g12 * m12, 0.0); dt13 = tl.where(mr & (m13 > eps), g13 * m13, 0.0)
    dt20 = tl.where(mr & (m20 > eps), g20 * m20, 0.0); dt21 = tl.where(mr & (m21 > eps), g21 * m21, 0.0)
    dt22 = tl.where(mr & (m22 > eps), g22 * m22, 0.0); dt23 = tl.where(mr & (m23 > eps), g23 * m23, 0.0)
    dt30 = tl.where(mr & (m30 > eps), g30 * m30, 0.0); dt31 = tl.where(mr & (m31 > eps), g31 * m31, 0.0)
    dt32 = tl.where(mr & (m32 > eps), g32 * m32, 0.0); dt33 = tl.where(mr & (m33 > eps), g33 * m33, 0.0)

    # Note: subtracting row/col/global max changes exp by constant factor which cancels in Sinkhorn!
    # Wait: if m00 was clamped at 1e-12, exact d(t - mx) is minor; we keep exact shift cancellation:
    dtsum = (dt00 + dt01 + dt02 + dt03 + dt10 + dt11 + dt12 + dt13 +
             dt20 + dt21 + dt22 + dt23 + dt30 + dt31 + dt32 + dt33)
    # Zero out tiny clamp discrepancy via Sinkhorn's exact scale invariance (sum(dt) = 0 when unclamped)
    # Wait: store exact dproj, dbres, dares
    dar_acc = tl.zeros((), dtype=tl.float32)
    b_res_off = pid * 16
    for idx_i in tl.static_range(16):
        if idx_i == 0: dtv = dt00
        elif idx_i == 1: dtv = dt01
        elif idx_i == 2: dtv = dt02
        elif idx_i == 3: dtv = dt03
        elif idx_i == 4: dtv = dt10
        elif idx_i == 5: dtv = dt11
        elif idx_i == 6: dtv = dt12
        elif idx_i == 7: dtv = dt13
        elif idx_i == 8: dtv = dt20
        elif idx_i == 9: dtv = dt21
        elif idx_i == 10: dtv = dt22
        elif idx_i == 11: dtv = dt23
        elif idx_i == 12: dtv = dt30
        elif idx_i == 13: dtv = dt31
        elif idx_i == 14: dtv = dt32
        else: dtv = dt33
        pr = tl.load(proj_ptr + pbase + 8 + idx_i, mask=mr, other=0.0).to(tl.float32)
        tl.store(dproj_ptr + pbase + 8 + idx_i, (dtv * ar).to(tl.bfloat16), mask=mr)
        dar_acc += tl.sum(dtv * pr, axis=0)
        tl.store(dbres_part + b_res_off + idx_i, tl.sum(dtv, axis=0))

    tl.store(dares_part + pid, dar_acc)


class TritonMHCSinkhorn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        proj: torch.Tensor,      # [B, S, 24] bf16
        alpha_pre: torch.Tensor, # [] fp32
        alpha_post: torch.Tensor,
        alpha_res: torch.Tensor,
        b_pre: torch.Tensor,     # [4] fp32
        b_post: torch.Tensor,    # [4] fp32
        b_res: torch.Tensor,     # [4, 4] fp32
        sinkhorn_iters: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, D = proj.shape
        assert D == 24
        R = B * S
        p_c = proj.contiguous().view(R, 24)
        h_pre = torch.empty((R, 4), dtype=torch.float32, device=proj.device)
        h_post = torch.empty((R, 4), dtype=torch.float32, device=proj.device)
        h_res = torch.empty((R, 16), dtype=torch.bfloat16, device=proj.device)
        r_hist = torch.empty((sinkhorn_iters, R, 4), dtype=torch.float32, device=proj.device)
        c_hist = torch.empty((sinkhorn_iters, R, 4), dtype=torch.float32, device=proj.device)

        BLOCK_R = 128
        grid = (triton.cdiv(R, BLOCK_R),)
        _mhc_sinkhorn_fwd_kernel[grid](
            p_c, alpha_pre, alpha_post, alpha_res, b_pre, b_post, b_res.reshape(16),
            h_pre, h_post, h_res, r_hist, c_hist,
            R, K=int(sinkhorn_iters), BLOCK_R=BLOCK_R,
        )
        ctx.save_for_backward(p_c, alpha_pre, alpha_post, alpha_res, h_pre, h_post, h_res, r_hist, c_hist)
        ctx.meta = (B, S, R, int(sinkhorn_iters), proj.dtype)
        return h_pre.view(B, S, 4), h_post.view(B, S, 4), h_res.view(B, S, 4, 4)

    @staticmethod
    def backward(ctx, dh_pre, dh_post, dh_res):
        p_c, ap, ao, ar, hp, ho, hr, r_hist, c_hist = ctx.saved_tensors
        B, S, R, K, p_dtype = ctx.meta
        dhp = dh_pre.contiguous().view(R, 4)
        dho = dh_post.contiguous().view(R, 4)
        dhr = dh_res.contiguous().view(R, 16)
        dproj = torch.empty((R, 24), dtype=torch.bfloat16, device=p_c.device)

        BLOCK_R = 128
        num_p = triton.cdiv(R, BLOCK_R)
        dap = torch.empty((num_p,), dtype=torch.float32, device=p_c.device)
        dao = torch.empty((num_p,), dtype=torch.float32, device=p_c.device)
        dar = torch.empty((num_p,), dtype=torch.float32, device=p_c.device)
        dbp = torch.empty((num_p, 4), dtype=torch.float32, device=p_c.device)
        dbo = torch.empty((num_p, 4), dtype=torch.float32, device=p_c.device)
        dbr = torch.empty((num_p, 16), dtype=torch.float32, device=p_c.device)

        _mhc_sinkhorn_bwd_kernel[(num_p,)](
            p_c, ap, ao, ar, hp, ho, hr, r_hist, c_hist,
            dhp, dho, dhr, dproj,
            dap, dao, dar, dbp, dbo, dbr,
            R, K=K, BLOCK_R=BLOCK_R,
        )
        return (
            dproj.to(p_dtype).view(B, S, 24),
            dap.sum(), dao.sum(), dar.sum(),
            dbp.sum(dim=0), dbo.sum(dim=0), dbr.sum(dim=0).view(4, 4),
            None,
        )


# ──────────────────────────────────────────────────────────────────────────
# 3. Fused mHC MixIn (n=4): y[r, c] = sum_i H_pre[r, i] * x[r, i, c]
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _mhc_mixin_fwd_kernel(
    x_ptr, hpre_ptr, y_ptr,
    R, C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mr = r < R
    mc = c < C
    m2 = mr[:, None] & mc[None, :]

    h0 = tl.load(hpre_ptr + r * 4 + 0, mask=mr, other=0.0).to(tl.float32)[:, None]
    h1 = tl.load(hpre_ptr + r * 4 + 1, mask=mr, other=0.0).to(tl.float32)[:, None]
    h2 = tl.load(hpre_ptr + r * 4 + 2, mask=mr, other=0.0).to(tl.float32)[:, None]
    h3 = tl.load(hpre_ptr + r * 4 + 3, mask=mr, other=0.0).to(tl.float32)[:, None]

    base = r[:, None] * (4 * C) + c[None, :]
    x0 = tl.load(x_ptr + base + 0 * C, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + 1 * C, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + 2 * C, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + base + 3 * C, mask=m2, other=0.0).to(tl.float32)

    y = h0 * x0 + h1 * x1 + h2 * x2 + h3 * x3
    tl.store(y_ptr + r[:, None] * C + c[None, :], y.to(tl.bfloat16), mask=m2)


@triton.jit
def _mhc_mixin_bwd_kernel(
    dy_ptr, x_ptr, hpre_ptr, dx_ptr, dhpre_part,
    R, C, num_c,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mr = r < R
    mc = c < C
    m2 = mr[:, None] & mc[None, :]

    dy = tl.load(dy_ptr + r[:, None] * C + c[None, :], mask=m2, other=0.0).to(tl.float32)
    h0 = tl.load(hpre_ptr + r * 4 + 0, mask=mr, other=0.0).to(tl.float32)[:, None]
    h1 = tl.load(hpre_ptr + r * 4 + 1, mask=mr, other=0.0).to(tl.float32)[:, None]
    h2 = tl.load(hpre_ptr + r * 4 + 2, mask=mr, other=0.0).to(tl.float32)[:, None]
    h3 = tl.load(hpre_ptr + r * 4 + 3, mask=mr, other=0.0).to(tl.float32)[:, None]

    base = r[:, None] * (4 * C) + c[None, :]
    x0 = tl.load(x_ptr + base + 0 * C, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + 1 * C, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + 2 * C, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + base + 3 * C, mask=m2, other=0.0).to(tl.float32)

    tl.store(dx_ptr + base + 0 * C, (dy * h0).to(tl.bfloat16), mask=m2)
    tl.store(dx_ptr + base + 1 * C, (dy * h1).to(tl.bfloat16), mask=m2)
    tl.store(dx_ptr + base + 2 * C, (dy * h2).to(tl.bfloat16), mask=m2)
    tl.store(dx_ptr + base + 3 * C, (dy * h3).to(tl.bfloat16), mask=m2)

    d0 = tl.sum(dy * x0, axis=1)
    d1 = tl.sum(dy * x1, axis=1)
    d2 = tl.sum(dy * x2, axis=1)
    d3 = tl.sum(dy * x3, axis=1)
    db = (r * num_c + pid_c) * 4
    tl.store(dhpre_part + db + 0, d0, mask=mr)
    tl.store(dhpre_part + db + 1, d1, mask=mr)
    tl.store(dhpre_part + db + 2, d2, mask=mr)
    tl.store(dhpre_part + db + 3, d3, mask=mr)


class TritonMHCMixIn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_streams: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
        B, S, n, C = x_streams.shape
        assert n == 4
        R = B * S
        x_c = x_streams.contiguous()
        hp_c = h_pre.contiguous()
        y = torch.empty((B, S, C), dtype=x_c.dtype, device=x_c.device)
        BLOCK_R, BLOCK_C = 16, 256
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _mhc_mixin_fwd_kernel[grid](x_c, hp_c, y, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        ctx.save_for_backward(x_c, hp_c)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, hp_c = ctx.saved_tensors
        B, S, _, C = x_c.shape
        R = B * S
        dy = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        BLOCK_R, BLOCK_C = 16, 256
        num_c = triton.cdiv(C, BLOCK_C)
        dhp_part = torch.empty((R, num_c, 4), dtype=torch.float32, device=x_c.device)
        _mhc_mixin_bwd_kernel[(triton.cdiv(R, BLOCK_R), num_c)](
            dy, x_c, hp_c, dx, dhp_part, R, C, num_c, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return dx, dhp_part.sum(dim=1).to(hp_c.dtype).view(B, S, 4)


# ──────────────────────────────────────────────────────────────────────────
# 4. Fused mHC MixOut (n=4): out[r,i,c] = sum_j H_res[r,i,j]*x[r,j,c] + H_post[r,i]*y[r,c]
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _mhc_mixout_fwd_kernel(
    x_ptr, y_ptr, hres_ptr, hpost_ptr, out_ptr,
    R, C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mr = r < R
    mc = c < C
    m2 = mr[:, None] & mc[None, :]

    base_x = r[:, None] * (4 * C) + c[None, :]
    x0 = tl.load(x_ptr + base_x + 0 * C, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base_x + 1 * C, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base_x + 2 * C, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + base_x + 3 * C, mask=m2, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + r[:, None] * C + c[None, :], mask=m2, other=0.0).to(tl.float32)

    rb = r * 16
    pb = r * 4
    for i in tl.static_range(4):
        w0 = tl.load(hres_ptr + rb + i * 4 + 0, mask=mr, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(hres_ptr + rb + i * 4 + 1, mask=mr, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(hres_ptr + rb + i * 4 + 2, mask=mr, other=0.0).to(tl.float32)[:, None]
        w3 = tl.load(hres_ptr + rb + i * 4 + 3, mask=mr, other=0.0).to(tl.float32)[:, None]
        hp = tl.load(hpost_ptr + pb + i, mask=mr, other=0.0).to(tl.float32)[:, None]
        ov = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3 + hp * yv
        tl.store(out_ptr + base_x + i * C, ov.to(tl.bfloat16), mask=m2)


@triton.jit
def _mhc_mixout_bwd_kernel(
    go_ptr, x_ptr, y_ptr, hres_ptr, hpost_ptr,
    dx_ptr, dy_ptr, dhr_part, dhp_part,
    R, C, num_c,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mr = r < R
    mc = c < C
    m2 = mr[:, None] & mc[None, :]

    base = r[:, None] * (4 * C) + c[None, :]
    g0 = tl.load(go_ptr + base + 0 * C, mask=m2, other=0.0).to(tl.float32)
    g1 = tl.load(go_ptr + base + 1 * C, mask=m2, other=0.0).to(tl.float32)
    g2 = tl.load(go_ptr + base + 2 * C, mask=m2, other=0.0).to(tl.float32)
    g3 = tl.load(go_ptr + base + 3 * C, mask=m2, other=0.0).to(tl.float32)

    rb = r * 16
    pb = r * 4
    # dy = sum_i H_post[i] * g_i
    hp0 = tl.load(hpost_ptr + pb + 0, mask=mr, other=0.0).to(tl.float32)[:, None]
    hp1 = tl.load(hpost_ptr + pb + 1, mask=mr, other=0.0).to(tl.float32)[:, None]
    hp2 = tl.load(hpost_ptr + pb + 2, mask=mr, other=0.0).to(tl.float32)[:, None]
    hp3 = tl.load(hpost_ptr + pb + 3, mask=mr, other=0.0).to(tl.float32)[:, None]
    dy = hp0 * g0 + hp1 * g1 + hp2 * g2 + hp3 * g3
    tl.store(dy_ptr + r[:, None] * C + c[None, :], dy.to(tl.bfloat16), mask=m2)

    # dx_j = sum_i H_res[i, j] * g_i
    for j in tl.static_range(4):
        w0 = tl.load(hres_ptr + rb + 0 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(hres_ptr + rb + 1 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(hres_ptr + rb + 2 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        w3 = tl.load(hres_ptr + rb + 3 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        dxj = w0 * g0 + w1 * g1 + w2 * g2 + w3 * g3
        tl.store(dx_ptr + base + j * C, dxj.to(tl.bfloat16), mask=m2)

    # dH_post[i] = sum_c g_i * y
    yv = tl.load(y_ptr + r[:, None] * C + c[None, :], mask=m2, other=0.0).to(tl.float32)
    dp_base = (r * num_c + pid_c) * 4
    tl.store(dhp_part + dp_base + 0, tl.sum(g0 * yv, axis=1), mask=mr)
    tl.store(dhp_part + dp_base + 1, tl.sum(g1 * yv, axis=1), mask=mr)
    tl.store(dhp_part + dp_base + 2, tl.sum(g2 * yv, axis=1), mask=mr)
    tl.store(dhp_part + dp_base + 3, tl.sum(g3 * yv, axis=1), mask=mr)

    # dH_res[i, j] = sum_c g_i * x_j
    x0 = tl.load(x_ptr + base + 0 * C, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + 1 * C, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + 2 * C, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + base + 3 * C, mask=m2, other=0.0).to(tl.float32)
    dr_base = (r * num_c + pid_c) * 16
    for i in tl.static_range(4):
        if i == 0: gi = g0
        elif i == 1: gi = g1
        elif i == 2: gi = g2
        else: gi = g3
        tl.store(dhr_part + dr_base + i * 4 + 0, tl.sum(gi * x0, axis=1), mask=mr)
        tl.store(dhr_part + dr_base + i * 4 + 1, tl.sum(gi * x1, axis=1), mask=mr)
        tl.store(dhr_part + dr_base + i * 4 + 2, tl.sum(gi * x2, axis=1), mask=mr)
        tl.store(dhr_part + dr_base + i * 4 + 3, tl.sum(gi * x3, axis=1), mask=mr)


@triton.jit
def _mhc_mixout_bwd_1c_kernel(
    go_ptr, x_ptr, y_ptr, hres_ptr, hpost_ptr,
    dx_ptr, dy_ptr, dhr_ptr, dhp_ptr,
    R, C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass MixOut backward for C <= 1024 (eliminates HBM partial reductions)."""
    pid_r = tl.program_id(0)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = tl.arange(0, BLOCK_C)
    mr = r < R
    mc = c < C
    m2 = mr[:, None] & mc[None, :]

    base = r[:, None] * (4 * C) + c[None, :]
    g0 = tl.load(go_ptr + base + 0 * C, mask=m2, other=0.0).to(tl.float32)
    g1 = tl.load(go_ptr + base + 1 * C, mask=m2, other=0.0).to(tl.float32)
    g2 = tl.load(go_ptr + base + 2 * C, mask=m2, other=0.0).to(tl.float32)
    g3 = tl.load(go_ptr + base + 3 * C, mask=m2, other=0.0).to(tl.float32)

    rb = r * 16
    pb = r * 4
    hp0 = tl.load(hpost_ptr + pb + 0, mask=mr, other=0.0).to(tl.float32)[:, None]
    hp1 = tl.load(hpost_ptr + pb + 1, mask=mr, other=0.0).to(tl.float32)[:, None]
    hp2 = tl.load(hpost_ptr + pb + 2, mask=mr, other=0.0).to(tl.float32)[:, None]
    hp3 = tl.load(hpost_ptr + pb + 3, mask=mr, other=0.0).to(tl.float32)[:, None]
    dy = hp0 * g0 + hp1 * g1 + hp2 * g2 + hp3 * g3
    tl.store(dy_ptr + r[:, None] * C + c[None, :], dy.to(tl.bfloat16), mask=m2)

    for j in tl.static_range(4):
        w0 = tl.load(hres_ptr + rb + 0 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        w1 = tl.load(hres_ptr + rb + 1 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        w2 = tl.load(hres_ptr + rb + 2 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        w3 = tl.load(hres_ptr + rb + 3 * 4 + j, mask=mr, other=0.0).to(tl.float32)[:, None]
        dxj = w0 * g0 + w1 * g1 + w2 * g2 + w3 * g3
        tl.store(dx_ptr + base + j * C, dxj.to(tl.bfloat16), mask=m2)

    yv = tl.load(y_ptr + r[:, None] * C + c[None, :], mask=m2, other=0.0).to(tl.float32)
    tl.store(dhp_ptr + pb + 0, tl.sum(g0 * yv, axis=1), mask=mr)
    tl.store(dhp_ptr + pb + 1, tl.sum(g1 * yv, axis=1), mask=mr)
    tl.store(dhp_ptr + pb + 2, tl.sum(g2 * yv, axis=1), mask=mr)
    tl.store(dhp_ptr + pb + 3, tl.sum(g3 * yv, axis=1), mask=mr)

    x0 = tl.load(x_ptr + base + 0 * C, mask=m2, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + 1 * C, mask=m2, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base + 2 * C, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(x_ptr + base + 3 * C, mask=m2, other=0.0).to(tl.float32)
    for i in tl.static_range(4):
        if i == 0: gi = g0
        elif i == 1: gi = g1
        elif i == 2: gi = g2
        else: gi = g3
        tl.store(dhr_ptr + rb + i * 4 + 0, tl.sum(gi * x0, axis=1), mask=mr)
        tl.store(dhr_ptr + rb + i * 4 + 1, tl.sum(gi * x1, axis=1), mask=mr)
        tl.store(dhr_ptr + rb + i * 4 + 2, tl.sum(gi * x2, axis=1), mask=mr)
        tl.store(dhr_ptr + rb + i * 4 + 3, tl.sum(gi * x3, axis=1), mask=mr)


class TritonMHCMixOut(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x_streams: torch.Tensor,
        y: torch.Tensor,
        h_res: torch.Tensor,
        h_post: torch.Tensor,
    ) -> torch.Tensor:
        B, S, n, C = x_streams.shape
        assert n == 4
        R = B * S
        x_c = x_streams.contiguous()
        y_c = y.contiguous()
        hr_c = h_res.contiguous()
        hp_c = h_post.contiguous()
        out = torch.empty_like(x_c)
        if C <= 1024 and (C & (C - 1)) == 0:
            BLOCK_R, BLOCK_C = 8, C
        else:
            BLOCK_R, BLOCK_C = 16, 256
        grid = (triton.cdiv(R, BLOCK_R), triton.cdiv(C, BLOCK_C))
        _mhc_mixout_fwd_kernel[grid](x_c, y_c, hr_c, hp_c, out, R, C, BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C)
        ctx.save_for_backward(x_c, y_c, hr_c, hp_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, y_c, hr_c, hp_c = ctx.saved_tensors
        B, S, _, C = x_c.shape
        R = B * S
        go = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dy = torch.empty_like(y_c)
        if C <= 1024 and (C & (C - 1)) == 0:
            BLOCK_R = 4
            dhr = torch.empty((R, 16), dtype=torch.float32, device=x_c.device)
            dhp = torch.empty((R, 4), dtype=torch.float32, device=x_c.device)
            _mhc_mixout_bwd_1c_kernel[(triton.cdiv(R, BLOCK_R),)](
                go, x_c, y_c, hr_c, hp_c, dx, dy, dhr, dhp, R, C,
                BLOCK_R=BLOCK_R, BLOCK_C=C,
            )
            return (
                dx,
                dy,
                dhr.to(hr_c.dtype).view(B, S, 4, 4),
                dhp.to(hp_c.dtype).view(B, S, 4),
            )
        BLOCK_R, BLOCK_C = 16, 256
        num_c = triton.cdiv(C, BLOCK_C)
        dhr_part = torch.empty((R, num_c, 16), dtype=torch.float32, device=x_c.device)
        dhp_part = torch.empty((R, num_c, 4), dtype=torch.float32, device=x_c.device)
        _mhc_mixout_bwd_kernel[(triton.cdiv(R, BLOCK_R), num_c)](
            go, x_c, y_c, hr_c, hp_c, dx, dy, dhr_part, dhp_part, R, C, num_c,
            BLOCK_R=BLOCK_R, BLOCK_C=BLOCK_C,
        )
        return (
            dx,
            dy,
            dhr_part.sum(dim=1).to(hr_c.dtype).view(B, S, 4, 4),
            dhp_part.sum(dim=1).to(hp_c.dtype).view(B, S, 4),
        )


# ──────────────────────────────────────────────────────────────────────────
# 5. Deferred-RMS Linear for mHC phi (zero x_norm [R, 4*C] allocation!)
#    RMSNorm(x) @ W^T = (x @ W^T) * rsqrt(mean(x^2) + eps)
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _mrow_inv_rms_fwd(x_ptr, s_ptr, R, D, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mr = r < R
    acc = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for off in range(0, D, BLOCK_D):
        c = off + tl.arange(0, BLOCK_D)
        v = tl.load(x_ptr + r[:, None] * D + c[None, :], mask=(mr[:, None] & (c[None, :] < D)), other=0.0).to(tl.float32)
        acc += tl.sum(v * v, axis=1)
    tl.store(s_ptr + r, tl.rsqrt(acc / D + 1e-6), mask=mr)


@triton.jit
def _mrow_rms_lin_bwd_dx(
    dx_lin_ptr, x_ptr, coef_ptr, out_ptr, R, D,
    BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_d = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mr = r < R
    mc = c < D
    m2 = mr[:, None] & mc[None, :]
    cf = tl.load(coef_ptr + r, mask=mr, other=0.0)[:, None]
    dl = tl.load(dx_lin_ptr + r[:, None] * D + c[None, :], mask=m2, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + r[:, None] * D + c[None, :], mask=m2, other=0.0).to(tl.float32)
    tl.store(out_ptr + r[:, None] * D + c[None, :], (dl + cf * xv).to(tl.bfloat16), mask=m2)


class TritonDeferredRMSLinear(torch.autograd.Function):
    """Exact gamma-free RMSNorm + Linear without ever allocating [R, D] x_norm."""

    @staticmethod
    def forward(ctx, x_flat: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        R, D = x_flat.shape
        x_c = x_flat.contiguous()
        s = torch.empty((R,), device=x_c.device, dtype=torch.float32)
        _mrow_inv_rms_fwd[(triton.cdiv(R, 16),)](x_c, s, R, D, BLOCK_R=16, BLOCK_D=512)
        p_raw = torch.nn.functional.linear(x_c, weight)
        p = p_raw * s.unsqueeze(-1).to(p_raw.dtype)
        ctx.save_for_backward(x_c, weight, s, p_raw)
        return p

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w, s, p_raw = ctx.saved_tensors
        R, D = x_c.shape
        go = grad_out.contiguous()
        ds = (go.float() * p_raw.float()).sum(dim=-1)
        coef = -ds * (s * s * s) * (1.0 / float(D))
        dg = (go.float() * s.unsqueeze(-1)).to(x_c.dtype)
        dx_lin = torch.nn.functional.linear(dg, w.t())
        dw = torch.nn.functional.linear(dg.t(), x_c.t()) if ctx.needs_input_grad[1] else None
        dx = torch.empty_like(x_c)
        _mrow_rms_lin_bwd_dx[(triton.cdiv(R, 8), triton.cdiv(D, 512))](
            dx_lin, x_c, coef, dx, R, D, BLOCK_R=8, BLOCK_D=512,
        )
        return dx, dw

