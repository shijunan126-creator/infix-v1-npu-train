"""Custom Triton-Ascend 3.6.0 kernels for InfiX-V1 on Ascend 950PR.

Each kernel processes multiple rows per program (sized for Ascend 950PR's 56 Vector cores)
to eliminate multi-pass FP32 Cast / Slice / Concat / Mul memory-bandwidth overhead.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ──────────────────────────────────────────────────────────────────────────
# 1. Fused Sink Attention Post-Softmax Scaling (BSND layout)
#    out_nosink: [B, S, N, D] bf16
#    softmax_max/sum: [B, N, S, 8] fp32 (last dim replicated; read index 0)
#    sink: [N] fp32
#    -> out_sink: [B, S, N, D] bf16, alpha: [B, S, N] fp32
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _sink_scale_fwd_kernel(
    out_ptr, max_ptr, sum_ptr, sink_ptr,
    y_ptr, alpha_ptr,
    S, N, D,
    stride_ob, stride_os, stride_on, stride_od,
    stride_mb, stride_mn, stride_ms,
    stride_ab, stride_as, stride_an,
    total_rows,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    n_idx = pid_n
    start_bs = pid_c * ROWS_PER_PROG
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    s_val = tl.load(sink_ptr + n_idx).to(tl.float32)
    eps = tl.full((), 1e-38, dtype=tl.float32)

    for r in range(ROWS_PER_PROG):
        bs = start_bs + r
        if bs < total_rows:
            b_idx = bs // S
            s_idx = bs % S
            m_off = b_idx * stride_mb + n_idx * stride_mn + s_idx * stride_ms
            m = tl.load(max_ptr + m_off).to(tl.float32)
            l = tl.load(sum_ptr + m_off).to(tl.float32)
            l = tl.maximum(l, eps)
            alpha = tl.sigmoid(m + tl.log(l) - s_val)
            tl.store(alpha_ptr + b_idx * stride_ab + s_idx * stride_as + n_idx * stride_an, alpha)
            base_o = b_idx * stride_ob + s_idx * stride_os + n_idx * stride_on
            x = tl.load(out_ptr + base_o + offs_d * stride_od, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(y_ptr + base_o + offs_d * stride_od, (x * alpha).to(tl.bfloat16), mask=mask_d)


@triton.jit
def _sink_scale_bwd_kernel(
    go_ptr, os_ptr, alpha_ptr,
    dy_ptr, gs_partial_ptr,
    S, N, D,
    stride_ob, stride_os, stride_on, stride_od,
    stride_ab, stride_as, stride_an,
    total_rows,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    n_idx = pid_n
    start_bs = pid_c * ROWS_PER_PROG
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    acc = tl.zeros((), dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)

    for r in range(ROWS_PER_PROG):
        bs = start_bs + r
        if bs < total_rows:
            b_idx = bs // S
            s_idx = bs % S
            alpha = tl.load(alpha_ptr + b_idx * stride_ab + s_idx * stride_as + n_idx * stride_an).to(tl.float32)
            base_o = b_idx * stride_ob + s_idx * stride_os + n_idx * stride_on
            g = tl.load(go_ptr + base_o + offs_d * stride_od, mask=mask_d, other=0.0).to(tl.float32)
            o = tl.load(os_ptr + base_o + offs_d * stride_od, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(dy_ptr + base_o + offs_d * stride_od, (g * alpha).to(tl.bfloat16), mask=mask_d)
            dot = tl.sum(g * o, axis=0)
            acc += (alpha - one) * dot

    num_c = tl.num_programs(1)
    tl.store(gs_partial_ptr + n_idx * num_c + pid_c, acc)


def triton_sink_scale_fwd(
    out_nosink: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    sink: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, N, D = out_nosink.shape
    total_rows = B * S
    ROWS_PER_PROG = 128
    num_c = triton.cdiv(total_rows, ROWS_PER_PROG)
    y = torch.empty_like(out_nosink)
    alpha = torch.empty((B, S, N), dtype=torch.float32, device=out_nosink.device)
    BLOCK_D = triton.next_power_of_2(D)
    _sink_scale_fwd_kernel[(N, num_c)](
        out_nosink, softmax_max, softmax_sum, sink, y, alpha,
        S, N, D,
        out_nosink.stride(0), out_nosink.stride(1), out_nosink.stride(2), out_nosink.stride(3),
        softmax_max.stride(0), softmax_max.stride(1), softmax_max.stride(2),
        alpha.stride(0), alpha.stride(1), alpha.stride(2),
        total_rows,
        ROWS_PER_PROG=ROWS_PER_PROG,
        BLOCK_D=BLOCK_D,
    )
    return y, alpha


def triton_sink_scale_bwd(
    grad_out: torch.Tensor,
    out_sink: torch.Tensor,
    alpha: torch.Tensor,
    sink_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, N, D = grad_out.shape
    total_rows = B * S
    ROWS_PER_PROG = 128
    num_c = triton.cdiv(total_rows, ROWS_PER_PROG)
    dy = torch.empty_like(grad_out)
    gs_part = torch.empty((N, num_c), dtype=torch.float32, device=grad_out.device)
    BLOCK_D = triton.next_power_of_2(D)
    _sink_scale_bwd_kernel[(N, num_c)](
        grad_out, out_sink, alpha, dy, gs_part,
        S, N, D,
        grad_out.stride(0), grad_out.stride(1), grad_out.stride(2), grad_out.stride(3),
        alpha.stride(0), alpha.stride(1), alpha.stride(2),
        total_rows,
        ROWS_PER_PROG=ROWS_PER_PROG,
        BLOCK_D=BLOCK_D,
    )
    grad_sink = gs_part.sum(dim=1).to(sink_dtype)
    return dy, grad_sink


# ──────────────────────────────────────────────────────────────────────────
# 2. Fused Partial RoPE (BSND layout, zero slice/cat, 2D vector tile [BLOCK_N, HALF_R])
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _partial_rope_bsnd_kernel(
    x_ptr, cos_ptr, sin_ptr, y_ptr,
    S, N, D,
    stride_xb, stride_xs, stride_xn,
    stride_cs,
    HALF_R: tl.constexpr,
    PASS_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_P: tl.constexpr,
    IS_BWD: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    pid_n = tl.program_id(1)
    n_idx = pid_n
    start_bs = pid_bs * BLOCK_S

    offs_s = tl.arange(0, BLOCK_S)
    bs_ids = start_bs + offs_s
    b_ids = bs_ids // S
    s_ids = bs_ids % S
    mask_s = bs_ids < (S * tl.num_programs(2))  # passed via grid[2]=B? handled by total_bs

    offs_h = tl.arange(0, BLOCK_H)
    mh = offs_h < HALF_R

    base_x = b_ids[:, None] * stride_xb + s_ids[:, None] * stride_xs + n_idx * stride_xn
    base_c = s_ids[:, None] * stride_cs
    m2d = mask_s[:, None] & mh[None, :]

    x1 = tl.load(x_ptr + base_x + offs_h[None, :], mask=m2d, other=0.0).to(tl.float32)
    x2 = tl.load(x_ptr + base_x + HALF_R + offs_h[None, :], mask=m2d, other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + base_c + offs_h[None, :], mask=m2d, other=0.0).to(tl.float32)
    s1 = tl.load(sin_ptr + base_c + offs_h[None, :], mask=m2d, other=0.0).to(tl.float32)

    if IS_BWD:
        y1 = x1 * c1 + x2 * s1
        y2 = x2 * c1 - x1 * s1
    else:
        y1 = x1 * c1 - x2 * s1
        y2 = x2 * c1 + x1 * s1

    tl.store(y_ptr + base_x + offs_h[None, :], y1.to(tl.bfloat16), mask=m2d)
    tl.store(y_ptr + base_x + HALF_R + offs_h[None, :], y2.to(tl.bfloat16), mask=m2d)

    if PASS_D > 0:
        offs_p = tl.arange(0, BLOCK_P)
        mp = mask_s[:, None] & (offs_p[None, :] < PASS_D)
        rot_d = HALF_R * 2
        xp = tl.load(x_ptr + base_x + rot_d + offs_p[None, :], mask=mp, other=0.0)
        tl.store(y_ptr + base_x + rot_d + offs_p[None, :], xp, mask=mp)


class TritonPartialRoPEBSND(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, S, N, D = x.shape
        rot_dim = cos.shape[-1]
        half_r = rot_dim // 2
        pass_d = D - rot_dim
        y = torch.empty_like(x)
        BLOCK_S = 32
        block_h = triton.next_power_of_2(half_r)
        block_p = triton.next_power_of_2(pass_d) if pass_d > 0 else 1
        grid = (triton.cdiv(B * S, BLOCK_S), N, B)
        _partial_rope_bsnd_kernel[grid](
            x, cos, sin, y,
            S, N, D,
            x.stride(0), x.stride(1), x.stride(2),
            cos.stride(0),
            HALF_R=half_r, PASS_D=pass_d,
            BLOCK_S=BLOCK_S, BLOCK_H=block_h, BLOCK_P=block_p,
            IS_BWD=False,
        )
        ctx.save_for_backward(cos, sin)
        ctx.half_r = half_r
        ctx.pass_d = pass_d
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        go = grad_out.contiguous()
        B, S, N, D = go.shape
        half_r = ctx.half_r
        pass_d = ctx.pass_d
        dx = torch.empty_like(go)
        BLOCK_S = 32
        block_h = triton.next_power_of_2(half_r)
        block_p = triton.next_power_of_2(pass_d) if pass_d > 0 else 1
        grid = (triton.cdiv(B * S, BLOCK_S), N, B)
        _partial_rope_bsnd_kernel[grid](
            go, cos, sin, dx,
            S, N, D,
            go.stride(0), go.stride(1), go.stride(2),
            cos.stride(0),
            HALF_R=half_r, PASS_D=pass_d,
            BLOCK_S=BLOCK_S, BLOCK_H=block_h, BLOCK_P=block_p,
            IS_BWD=True,
        )
        return dx, None, None


# ──────────────────────────────────────────────────────────────────────────
# 3. Fused Clamped SwiGLU (fwd + bwd) for trailing layers limit=16.0
#    Vectorized 2D tiles [BLOCK_R, BLOCK_D]
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
def _clamped_swiglu_fwd_kernel(
    gu_ptr, y_ptr,
    n_rows, half_d, limit,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_c * BLOCK_D + tl.arange(0, BLOCK_D)
    m = (rows[:, None] < n_rows) & (cols[None, :] < half_d)
    base_gu = rows[:, None] * (2 * half_d)
    g = tl.load(gu_ptr + base_gu + cols[None, :], mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + base_gu + half_d + cols[None, :], mask=m, other=0.0).to(tl.float32)
    lim = tl.full((), limit, dtype=tl.float32)
    g = tl.minimum(g, lim)
    u = tl.maximum(tl.minimum(u, lim), -lim)
    y = g * tl.sigmoid(g) * u
    tl.store(y_ptr + rows[:, None] * half_d + cols[None, :], y.to(tl.bfloat16), mask=m)


@triton.jit
def _clamped_swiglu_bwd_kernel(
    dy_ptr, gu_ptr, dgu_ptr,
    n_rows, half_d, limit,
    BLOCK_R: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_c * BLOCK_D + tl.arange(0, BLOCK_D)
    m = (rows[:, None] < n_rows) & (cols[None, :] < half_d)
    base_gu = rows[:, None] * (2 * half_d)
    dy = tl.load(dy_ptr + rows[:, None] * half_d + cols[None, :], mask=m, other=0.0).to(tl.float32)
    g_raw = tl.load(gu_ptr + base_gu + cols[None, :], mask=m, other=0.0).to(tl.float32)
    u_raw = tl.load(gu_ptr + base_gu + half_d + cols[None, :], mask=m, other=0.0).to(tl.float32)

    lim = tl.full((), limit, dtype=tl.float32)
    one = tl.full((), 1.0, dtype=tl.float32)
    g = tl.minimum(g_raw, lim)
    u = tl.maximum(tl.minimum(u_raw, lim), -lim)
    sig = tl.sigmoid(g)
    silu_g = g * sig
    dsilu = sig * (one + g * (one - sig))
    g_mask = (g_raw <= lim).to(tl.float32)
    u_mask = ((u_raw >= -lim) & (u_raw <= lim)).to(tl.float32)
    dg = dy * u * dsilu * g_mask
    du = dy * silu_g * u_mask

    tl.store(dgu_ptr + base_gu + cols[None, :], dg.to(tl.bfloat16), mask=m)
    tl.store(dgu_ptr + base_gu + half_d + cols[None, :], du.to(tl.bfloat16), mask=m)


class TritonClampedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gu: torch.Tensor, limit: float) -> torch.Tensor:
        gu = gu.contiguous()
        orig = gu.shape
        half_d = orig[-1] // 2
        n_rows = gu.numel() // (2 * half_d)
        y = torch.empty((*orig[:-1], half_d), dtype=gu.dtype, device=gu.device)
        BLOCK_D = min(512, triton.next_power_of_2(half_d))
        BLOCK_R = 16
        grid = (triton.cdiv(n_rows, BLOCK_R), triton.cdiv(half_d, BLOCK_D))
        _clamped_swiglu_fwd_kernel[grid](gu, y, n_rows, half_d, float(limit), BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D)
        ctx.save_for_backward(gu)
        ctx.limit = float(limit)
        ctx.half_d = half_d
        ctx.n_rows = n_rows
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (gu,) = ctx.saved_tensors
        dy = grad_out.contiguous()
        dgu = torch.empty_like(gu)
        half_d = ctx.half_d
        n_rows = ctx.n_rows
        BLOCK_D = min(512, triton.next_power_of_2(half_d))
        BLOCK_R = 16
        grid = (triton.cdiv(n_rows, BLOCK_R), triton.cdiv(half_d, BLOCK_D))
        _clamped_swiglu_bwd_kernel[grid](dy, gu, dgu, n_rows, half_d, ctx.limit, BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D)
        return dgu, None
