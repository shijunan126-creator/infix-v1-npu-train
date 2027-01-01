"""Modular Ascend 950PR (CANN 9.3) acceleration suite for InfiX-V1 training.

Leaves ``modeling_infix_v1.py`` completely intact. Provides opt-in surgical patches
and fast vectorized optimizers with exact HuggingFace weight compatibility:
  1. ``npu_rms_norm`` fused RMSNorm (fwd + bwd, cos=1.000000)
  2. ``FastNpuSinkFlashAttentionBSND`` (input_layout="BSND", zero Q/K/V/O transposes, optional Triton sink scale)
  3. Cached per-type (Full/SWA) BSND RoPE + ``npu_rotary_mul`` or Triton partial RoPE
  4. Pre-``lm_head`` slicing (eliminates 252ms/step + 20 GiB shift-copy!) + ``npu_cross_entropy_loss``
  5. Optional ``MXFP8`` on hidden Linears, ``lm_head``, and/or MoE GroupedMatmul (per-step weight quant cache)
  6. Fused ``qkv_proj`` + dense/shared ``gate_up_proj`` + ``npu_swiglu`` / Triton clamped SwiGLU
  7. Fused MoE ``gate_up`` GroupedMatmul (``[E, 2*I, H]``, ``group_list_type=1``)
  8. Fixed ``FastBF16MasterMuon``: zero-copy view reshaping of fused ``gate_up`` -> ``[2*E, I, H]`` & ``[2, I, H]``
     (restores exact unfused Muon math and cuts NS5 flops 4x!), optional BF16 momentum buffer, zero stack copies
  9. ``PinnedRAMPrefetcher`` (Host RAM preload + pinned async H2D stream)
"""
from __future__ import annotations

import math
import os
import queue
import shutil
import threading
import types
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu

    _HAS_NPU = True
except Exception:
    torch_npu = None
    _HAS_NPU = False

from .modeling_infix_v1 import (
    InfixV1Attention,
    InfixV1CausalLMOutputWithPast,
    InfixV1MLP,
    InfixV1MoEMLP,
    InfixV1RMSNorm,
    _apply_rotary_pos_emb,
    _get_npu_causal_mask,
    _npu_fusion_attention_forward,
)
from .muon import _no_weight_decay, is_muon_param, zeropower_via_newtonschulz5

try:
    from .triton_kernels import (
        TritonClampedSwiGLU,
        TritonPartialRoPEBSND,
        triton_sink_scale_bwd,
        triton_sink_scale_fwd,
    )

    _HAS_TRITON_K = True
except Exception:
    _HAS_TRITON_K = False


# ──────────────────────────────────────────────────────────────────────────
# 1. Fused RMSNorm
# ──────────────────────────────────────────────────────────────────────────
def fast_rms_norm_forward(self: InfixV1RMSNorm, x: torch.Tensor) -> torch.Tensor:
    if _HAS_NPU and x.device.type == "npu" and x.dtype in (torch.bfloat16, torch.float16):
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return torch_npu.npu_rms_norm(x, w, epsilon=self.variance_epsilon)[0]
    dtype = x.dtype
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(dtype)


# ──────────────────────────────────────────────────────────────────────────
# 2. Cached RoPE Tables (BSND and BNSD) + Fast Partial RoPE
# ──────────────────────────────────────────────────────────────────────────
_ROPE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_cached_rope(
    device: torch.device,
    dtype: torch.dtype,
    seq_len: int,
    rotary_dim: int,
    rope_theta: float,
    layout: str = "BSND",
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, dtype, seq_len, rotary_dim, float(rope_theta), layout)
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim)
    )
    pos = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    if layout == "2D":
        cos = emb.cos().to(dtype).contiguous()
        sin = emb.sin().to(dtype).contiguous()
    elif layout == "BSND":
        cos = emb.cos().to(dtype).view(1, seq_len, 1, rotary_dim).contiguous()
        sin = emb.sin().to(dtype).view(1, seq_len, 1, rotary_dim).contiguous()
    else:
        cos = emb.cos().to(dtype).view(1, 1, seq_len, rotary_dim).contiguous()
        sin = emb.sin().to(dtype).view(1, 1, seq_len, rotary_dim).contiguous()
    _ROPE_CACHE[key] = (cos, sin)
    return cos, sin


def _fast_partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    seq: int,
    rotary_dim: int,
    rope_theta: float,
    bsnd: bool,
    use_triton_rope: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if bsnd and use_triton_rope and _HAS_TRITON_K:
        cos, sin = _get_cached_rope(q.device, torch.float32, seq, rotary_dim, rope_theta, layout="2D")
        return (
            TritonPartialRoPEBSND.apply(q.contiguous(), cos, sin),
            TritonPartialRoPEBSND.apply(k.contiguous(), cos, sin),
        )
    layout = "BSND" if bsnd else "BNSD"
    cos, sin = _get_cached_rope(q.device, q.dtype, seq, rotary_dim, rope_theta, layout=layout)
    if rotary_dim == q.shape[-1]:
        return (
            torch_npu.npu_rotary_mul(q, cos, sin, rotary_mode="half"),
            torch_npu.npu_rotary_mul(k, cos, sin, rotary_mode="half"),
        )
    q_rot = torch_npu.npu_rotary_mul(q[..., :rotary_dim].contiguous(), cos, sin, rotary_mode="half")
    k_rot = torch_npu.npu_rotary_mul(k[..., :rotary_dim].contiguous(), cos, sin, rotary_mode="half")
    return (
        torch.cat((q_rot, q[..., rotary_dim:]), dim=-1),
        torch.cat((k_rot, k[..., rotary_dim:]), dim=-1),
    )


# ──────────────────────────────────────────────────────────────────────────
# 3. BSND Sink FlashAttention (zero Q/K/V/O transposes + optional Triton sink)
# ──────────────────────────────────────────────────────────────────────────
class FastNpuSinkFlashAttentionBSND(torch.autograd.Function):
    """Exact learnable-sink FlashAttention directly in BSND layout (zero transposes)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sink: torch.Tensor,
        atten_mask: torch.Tensor,
        scale: float,
        sparse_mode: int,
        pre_tockens: int,
        next_tockens: int,
        use_triton_sink: bool,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        head_num = q.shape[2]
        out_nosink, softmax_max, softmax_sum, _, _, _, _ = torch_npu.npu_fusion_attention(
            q, k, v,
            head_num=head_num,
            input_layout="BSND",
            scale=scale,
            atten_mask=atten_mask,
            sparse_mode=sparse_mode,
            pre_tockens=pre_tockens,
            next_tockens=next_tockens,
        )
        if use_triton_sink and _HAS_TRITON_K:
            out_sink, alpha = triton_sink_scale_fwd(out_nosink, softmax_max, softmax_sum, sink)
        else:
            # softmax_max/sum: [B, N, S, 8] -> [B, S, N, 1]
            # Keep lse/sigmoid/sink-grad in FP32; apply elementwise alpha scaling in BF16 (3.74x faster, cos=0.999997)
            m = softmax_max[..., :1]
            l = softmax_sum[..., :1]
            lse = m + torch.log(l.clamp_min(1e-38))
            alpha_f = torch.sigmoid(lse - sink.float().view(1, head_num, 1, 1)).transpose(1, 2)  # [B,S,N,1] fp32
            alpha_b = alpha_f.to(q.dtype)
            out_sink = out_nosink * alpha_b
            alpha = alpha_f

        ctx.save_for_backward(q, k, v, out_sink, softmax_max, softmax_sum, alpha, atten_mask)
        ctx.scale = scale
        ctx.sparse_mode = sparse_mode
        ctx.pre_tockens = pre_tockens
        ctx.next_tockens = next_tockens
        ctx.head_num = head_num
        ctx.sink_dtype = sink.dtype
        ctx.use_triton_sink = use_triton_sink and _HAS_TRITON_K
        return out_sink

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out_sink, softmax_max, softmax_sum, alpha, atten_mask = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        if ctx.use_triton_sink:
            dy_scaled, grad_sink = triton_sink_scale_bwd(grad_out, out_sink, alpha, ctx.sink_dtype)
        else:
            dot = (grad_out * out_sink).sum(dim=-1, keepdim=True)
            grad_sink = -((1.0 - alpha) * dot.float()).sum(dim=(0, 1, 3)).to(ctx.sink_dtype)
            dy_scaled = grad_out * alpha.to(q.dtype)

        dq, dk, dv = torch_npu.npu_fusion_attention_grad(
            q, k, v, dy_scaled,
            head_num=ctx.head_num,
            input_layout="BSND",
            atten_mask=atten_mask,
            softmax_max=softmax_max,
            softmax_sum=softmax_sum,
            attention_in=out_sink,
            scale_value=ctx.scale,
            sparse_mode=ctx.sparse_mode,
            pre_tockens=ctx.pre_tockens,
            next_tockens=ctx.next_tockens,
        )[:3]
        return dq, dk, dv, grad_sink, None, None, None, None, None, None


# ──────────────────────────────────────────────────────────────────────────
# 4. DeepSeek-V3 Style Dual-Axis MXFP8 Linear & MXFP8 MoE (per-step cache)
# ──────────────────────────────────────────────────────────────────────────
_MX_SCALE_ALG: int = 0


def _mx_quant_dual(t: torch.Tensor):
    if _MX_SCALE_ALG > 0:
        return torch_npu.npu_dynamic_mx_quant_with_dual_axis(
            t, dst_type=torch_npu.float8_e4m3fn, scale_alg=_MX_SCALE_ALG
        )
    return torch_npu.npu_dynamic_mx_quant_with_dual_axis(t, dst_type=torch_npu.float8_e4m3fn)


def _mx_quant_row(t: torch.Tensor):
    if _MX_SCALE_ALG > 0:
        return torch_npu.npu_dynamic_mx_quant(
            t, axis=-1, dst_type=torch_npu.float8_e4m3fn, block_size=32, scale_alg=_MX_SCALE_ALG
        )
    return torch_npu.npu_dynamic_mx_quant(t, axis=-1, dst_type=torch_npu.float8_e4m3fn, block_size=32)


class _MXFP8WeightCache:
    """Caches dual-axis MXFP8 quantized weights across ga microbatches within 1 step."""

    def __init__(self) -> None:
        self._cache: dict[int, tuple] = {}
        self.enabled: bool = True

    def clear(self) -> None:
        self._cache.clear()

    def get_linear_weight(self, w: torch.Tensor):
        key = id(w)
        if self.enabled and key in self._cache:
            return self._cache[key]
        w1, ws1, w2, ws2 = _mx_quant_dual(w)
        val = (w1, ws1, w2, ws2)
        if self.enabled:
            self._cache[key] = val
        return val

    def get_moe_weight_fwd(self, w: torch.Tensor):
        key = id(w)
        if self.enabled and key in self._cache:
            return self._cache[key]
        # 3D dual-axis MXFP8 quant: 2.86x faster than two separate quants + transpose copy!
        w1, ws1, w2, ws2 = _mx_quant_dual(w)
        val = (w1, ws1, w2, ws2)
        if self.enabled:
            self._cache[key] = val
        return val


GLOBAL_MX_CACHE = _MXFP8WeightCache()


class MXFP8LinearFunction(torch.autograd.Function):
    """Dual-axis MXFP8 Linear (Ascend 950PR float8_e4m3fn + float8_e8m0fnu, block_size=32)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        x1, xs1, x2, xs2 = _mx_quant_dual(x2d)
        w1, ws1, w2, ws2 = GLOBAL_MX_CACHE.get_linear_weight(weight)
        y = torch_npu.npu_quant_matmul(
            x1, w1.t(), ws1.transpose(0, 1),
            pertoken_scale=xs1,
            output_dtype=x.dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            group_sizes=[1, 1, 32],
        )
        ctx.save_for_backward(x2, xs2, w2, ws2)
        ctx.orig_shape = orig_shape
        ctx.out_dtype = x.dtype
        return y.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, xs2, w2, ws2 = ctx.saved_tensors
        go2d = grad_out.reshape(-1, grad_out.shape[-1])
        go1, gs1, go2, gs2 = _mx_quant_dual(go2d)
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch_npu.npu_quant_matmul(
                go1, w2, ws2,
                pertoken_scale=gs1,
                output_dtype=ctx.out_dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                group_sizes=[1, 1, 32],
            ).view(*ctx.orig_shape)
        if ctx.needs_input_grad[1]:
            dw = torch_npu.npu_quant_matmul(
                go2.t(), x2, xs2,
                pertoken_scale=gs2.transpose(0, 1),
                output_dtype=ctx.out_dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                group_sizes=[1, 1, 32],
            )
        return dx, dw


class MXFP8GroupedMatmulFwdFunction(torch.autograd.Function):
    """MXFP8 MoE GroupedMatmul for fwd & dX (cached weights), BF16 for dW."""

    @staticmethod
    def forward(ctx, x_perm: torch.Tensor, weight_e_out_in: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        x_perm = x_perm.contiguous()
        xq, xs = _mx_quant_row(x_perm)
        w1, ws1, w2, ws2 = GLOBAL_MX_CACHE.get_moe_weight_fwd(weight_e_out_in)
        out = torch_npu.npu_grouped_matmul(
            [xq], [w1.transpose(1, 2)],
            scale=[ws1.transpose(1, 2)],
            per_token_scale=[xs],
            group_list=counts, group_type=0, group_list_type=1, split_item=3,
            output_dtype=x_perm.dtype,
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
        )[0]
        ctx.save_for_backward(x_perm, w2, ws2, counts)
        ctx.out_dtype = x_perm.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_perm, w2, ws2, counts = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            gq, gs = _mx_quant_row(grad_out)
            dx = torch_npu.npu_grouped_matmul(
                [gq], [w2],
                scale=[ws2],
                per_token_scale=[gs],
                group_list=counts, group_type=0, group_list_type=1, split_item=3,
                output_dtype=ctx.out_dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            )[0]
        if ctx.needs_input_grad[1]:
            dw = torch_npu.npu_grouped_matmul(
                [grad_out.t()], [x_perm],
                group_list=counts, group_type=2, group_list_type=1, split_item=3,
            )[0]
        return dx, dw, None


class NpuGroupedMatmulCountsFunction(torch.autograd.Function):
    """BF16 GroupedMatmul taking ``counts`` directly (``group_list_type=1``, avoids cumsum)."""

    @staticmethod
    def forward(ctx, x_perm: torch.Tensor, weight_e_out_in: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        x_perm = x_perm.contiguous()
        out = torch_npu.npu_grouped_matmul(
            [x_perm], [weight_e_out_in.transpose(1, 2)],
            group_list=counts, group_type=0, group_list_type=1, split_item=3,
        )[0]
        ctx.save_for_backward(x_perm, weight_e_out_in, counts)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_perm, weight_e_out_in, counts = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch_npu.npu_grouped_matmul(
                [grad_out], [weight_e_out_in],
                group_list=counts, group_type=0, group_list_type=1, split_item=3,
            )[0]
        if ctx.needs_input_grad[1]:
            dw = torch_npu.npu_grouped_matmul(
                [grad_out.t()], [x_perm],
                group_list=counts, group_type=2, group_list_type=1, split_item=3,
            )[0]
        return dx, dw, None


def _lin(x: torch.Tensor, linear: nn.Linear, use_mxfp8: bool) -> torch.Tensor:
    if (
        use_mxfp8
        and x.dtype == torch.bfloat16
        and x.shape[-1] % 32 == 0
        and linear.weight.shape[0] % 32 == 0
        and (x.numel() // x.shape[-1]) % 32 == 0
    ):
        return MXFP8LinearFunction.apply(x, linear.weight)
    return F.linear(x, linear.weight, linear.bias)


def _swiglu_maybe_clamped(gu: torch.Tensor, limit: float, use_triton_csw: bool) -> torch.Tensor:
    if limit <= 0.0:
        return torch_npu.npu_swiglu(gu, dim=-1)
    if use_triton_csw and _HAS_TRITON_K:
        return TritonClampedSwiGLU.apply(gu, limit)
    half = gu.shape[-1] // 2
    g = gu[..., :half].clamp(max=limit)
    u = gu[..., half:].clamp(min=-limit, max=limit)
    return F.silu(g) * u


# ──────────────────────────────────────────────────────────────────────────
# 5. Surgical Model Patching
# ──────────────────────────────────────────────────────────────────────────
class FastNpuLinearCEZLoss(torch.autograd.Function):
    """Exact BF16 Linear + fused npu_cross_entropy_loss + exact FP32-precision z-loss.

    Exploits the exact algebraic decomposition for dz_CE = (p - one_hot(y)) / N and s = 2 * z_scale * lse:
      dz_total = (1 + s) * dz_CE + (s / N) * one_hot(y)
      dH_total = (1 + s) * (dz_CE @ W) + (s / N) * W[y]
      dW_total = (dz_CE^T @ h) + (dz_CE^T @ (s * h)) + scatter_add(y, (s / N) * h)
    Preserves full FP32 z-loss precision even at |lse| ~ 0.01 (never adds small s to 1.0 in BF16).
    """

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        z_scale: float,
        out_stats: Optional[list] = None,
    ) -> torch.Tensor:
        N = h.shape[0]
        z_scale = float(z_scale)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        safe_y = labels.clamp(0, weight.shape[0] - 1)
        ar = torch.arange(N, device=h.device, dtype=torch.long)

        if not need_grad:
            logits = F.linear(h, weight)
            ce_raw, logp, _, _ = torch_npu.npu_cross_entropy_loss(logits, labels, reduction="mean")
            ce_loss = ce_raw.reshape(()).float()
            if z_scale > 0.0:
                lse = logits[ar, safe_y].float() - logp[ar, safe_y].float()
                zl_loss = z_scale * (lse * lse).mean()
            else:
                zl_loss = torch.zeros((), dtype=torch.float32, device=h.device)
            if out_stats is not None:
                out_stats.append((ce_loss.detach(), zl_loss.detach()))
            return ce_loss + zl_loss

        h_det = h.detach()
        w_det = weight.detach()
        with torch.enable_grad():
            logits = F.linear(h_det, w_det)
            logits_req = logits.detach().requires_grad_(True)
            ce_raw, logp, _, _ = torch_npu.npu_cross_entropy_loss(logits_req, labels, reduction="mean")
            ce_loss = ce_raw.reshape(())

        lse = logits[ar, safe_y].float() - logp[ar, safe_y].float()
        zl_loss = (z_scale * (lse * lse).mean()) if z_scale > 0.0 else torch.zeros((), dtype=torch.float32, device=h.device)
        tot_loss = ce_loss.float() + zl_loss
        if out_stats is not None:
            out_stats.append((ce_loss.detach().float(), zl_loss.detach().float()))

        (g,) = torch.autograd.grad(ce_loss, logits_req, torch.ones_like(ce_loss))
        del logits, logits_req, logp, ce_raw

        inv_N = 1.0 / float(N)
        s = (2.0 * z_scale) * lse
        dH = None
        dW = None
        if ctx.needs_input_grad[0]:
            dH_ce = torch.mm(g, w_det)
            if z_scale > 0.0:
                w_y = w_det.index_select(0, safe_y).float()
                dH = ((1.0 + s).unsqueeze(1) * dH_ce.float() + (s * inv_N).unsqueeze(1) * w_y).to(h.dtype)
            else:
                dH = dH_ce
        if ctx.needs_input_grad[1]:
            dW_ce = torch.mm(g.t(), h_det)
            if z_scale > 0.0:
                h_s = (s.unsqueeze(1) * h_det.float()).to(g.dtype)
                dW_z1 = torch.mm(g.t(), h_s)
                dW_fp32 = dW_ce.float()
                dW_fp32.add_(dW_z1.float())
                dW_fp32.index_add_(0, safe_y, (s * inv_N).unsqueeze(1) * h_det.float())
                dW = dW_fp32
            else:
                dW = dW_ce
        ctx.save_for_backward(dH, dW)
        ctx.w_dtype = weight.dtype
        return tot_loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dH, dW = ctx.saved_tensors
        gh = dH * grad_out.to(dH.dtype) if dH is not None else None
        gw = (dW.float() * grad_out.float()).to(ctx.w_dtype) if dW is not None else None
        return gh, gw, None, None, None


class ChunkedFastNpuLinearCEZLoss(torch.autograd.Function):
    """Chunked Linear + npu_cross_entropy_loss + exact FP32 z-loss (BF16 or cached dual-axis MXFP8).

    Cuts peak [N, V] logits/logp/grad HBM by N / chunk_tokens (unlocking mbs=16/24/32 on A5)
    while reusing GLOBAL_MX_CACHE.get_linear_weight(lm_head.weight) across all chunks and microbatches.
    """

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        z_scale: float,
        chunk_tokens: int = 4096,
        use_mxfp8: bool = False,
        two_gemm_dw: bool = False,
        out_stats: Optional[list] = None,
    ) -> torch.Tensor:
        N, H = h.shape
        V = weight.shape[0]
        z_scale = float(z_scale)
        inv_N = 1.0 / float(N)
        chunk = max(32, (int(chunk_tokens) // 32) * 32)
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        can_mx = (
            use_mxfp8
            and h.dtype == torch.bfloat16
            and H % 32 == 0
            and V % 32 == 0
        )

        if can_mx:
            w1, ws1, w2, ws2 = GLOBAL_MX_CACHE.get_linear_weight(weight)
            w1t = w1.t()
            ws1t = ws1.transpose(0, 1)
        else:
            w_det = weight.detach()

        h_det = h.detach()
        tot_ce = torch.zeros((), dtype=torch.float32, device=h.device)
        tot_zl = torch.zeros((), dtype=torch.float32, device=h.device)
        dH = torch.empty_like(h_det) if (need_h or need_w) and need_h else None
        dW_acc = torch.zeros((V, H), dtype=torch.float32, device=h.device) if need_w else None

        for st in range(0, N, chunk):
            ed = min(st + chunk, N)
            M = ed - st
            hc = h_det[st:ed]
            lc = labels[st:ed]
            safe_yc = lc.clamp(0, V - 1)
            ar = torch.arange(M, device=h.device, dtype=torch.long)
            use_mx_c = can_mx and (M % 32 == 0)

            if use_mx_c:
                x1, xs1, x2, xs2 = _mx_quant_dual(hc)
                logits = torch_npu.npu_quant_matmul(
                    x1, w1t, ws1t,
                    pertoken_scale=xs1,
                    output_dtype=h.dtype,
                    scale_dtype=torch_npu.float8_e8m0fnu,
                    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                    group_sizes=[1, 1, 32],
                )
            else:
                logits = F.linear(hc, weight.detach())

            if not (need_h or need_w):
                ce_raw, logp, _, _ = torch_npu.npu_cross_entropy_loss(logits, lc, reduction="mean")
                ce_c = ce_raw.reshape(()).float() * (M * inv_N)
                tot_ce.add_(ce_c.detach())
                if z_scale > 0.0:
                    lse = logits[ar, safe_yc].float() - logp[ar, safe_yc].float()
                    tot_zl.add_((z_scale * inv_N) * (lse * lse).sum().detach())
                del logits, logp, ce_raw
                continue

            with torch.enable_grad():
                logits_req = logits.detach().requires_grad_(True)
                ce_raw, logp, _, _ = torch_npu.npu_cross_entropy_loss(logits_req, lc, reduction="mean")
                ce_c = ce_raw.reshape(()) * (M * inv_N)

            lse = logits[ar, safe_yc].float() - logp[ar, safe_yc].float() if z_scale > 0.0 else None
            tot_ce.add_(ce_c.detach().float())
            if z_scale > 0.0:
                tot_zl.add_((z_scale * inv_N) * (lse * lse).sum().detach())

            (g,) = torch.autograd.grad(ce_c, logits_req, torch.ones_like(ce_c))
            del logits, logits_req, logp, ce_raw

            s = (2.0 * z_scale) * lse if z_scale > 0.0 else None
            if use_mx_c:
                g1, gs1, g2, gs2 = _mx_quant_dual(g)
                if need_h:
                    dH_ce = torch_npu.npu_quant_matmul(
                        g1, w2, ws2,
                        pertoken_scale=gs1,
                        output_dtype=h.dtype,
                        scale_dtype=torch_npu.float8_e8m0fnu,
                        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                        group_sizes=[1, 1, 32],
                    )
                    if z_scale > 0.0:
                        w_y = weight.detach().index_select(0, safe_yc).float()
                        dH[st:ed] = ((1.0 + s).unsqueeze(1) * dH_ce.float() + (s * inv_N).unsqueeze(1) * w_y).to(h.dtype)
                    else:
                        dH[st:ed] = dH_ce
                if need_w:
                    dW_c = torch_npu.npu_quant_matmul(
                        g2.t(), x2, xs2,
                        pertoken_scale=gs2.transpose(0, 1),
                        output_dtype=torch.float32,
                        scale_dtype=torch_npu.float8_e8m0fnu,
                        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                        group_sizes=[1, 1, 32],
                    )
                    dW_acc.add_(dW_c)
                    if z_scale > 0.0:
                        if two_gemm_dw:
                            hc_s = (s.unsqueeze(1) * hc.float()).to(h.dtype)
                            _, _, x2s, xs2s = _mx_quant_dual(hc_s)
                            dW_z1 = torch_npu.npu_quant_matmul(
                                g2.t(), x2s, xs2s,
                                pertoken_scale=gs2.transpose(0, 1),
                                output_dtype=torch.float32,
                                scale_dtype=torch_npu.float8_e8m0fnu,
                                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                                group_sizes=[1, 1, 32],
                            )
                            dW_acc.add_(dW_z1)
                        dW_acc.index_add_(0, safe_yc, (s * inv_N).unsqueeze(1) * hc.float())
            else:
                if need_h:
                    dH_ce = torch.mm(g, weight.detach())
                    if z_scale > 0.0:
                        w_y = weight.detach().index_select(0, safe_yc).float()
                        dH[st:ed] = ((1.0 + s).unsqueeze(1) * dH_ce.float() + (s * inv_N).unsqueeze(1) * w_y).to(h.dtype)
                    else:
                        dH[st:ed] = dH_ce
                if need_w:
                    dW_acc.add_(torch.mm(g.t(), hc).float())
                    if z_scale > 0.0:
                        if two_gemm_dw:
                            hc_s = (s.unsqueeze(1) * hc.float()).to(g.dtype)
                            dW_acc.add_(torch.mm(g.t(), hc_s).float())
                        dW_acc.index_add_(0, safe_yc, (s * inv_N).unsqueeze(1) * hc.float())
            del g

        if out_stats is not None:
            out_stats.append((tot_ce.detach(), tot_zl.detach()))
        ctx.save_for_backward(dH, dW_acc)
        ctx.w_dtype = weight.dtype
        return tot_ce + tot_zl

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dH, dW = ctx.saved_tensors
        gh = dH * grad_out.to(dH.dtype) if dH is not None else None
        gw = (dW * grad_out.float()).to(ctx.w_dtype) if dW is not None else None
        return gh, gw, None, None, None, None, None, None


@dataclass
class FastNPUConfig:
    use_npu_rmsnorm: bool = True
    use_fast_rope: bool = True
    use_bsnd_fa: bool = True
    use_triton_sink: bool = False
    use_triton_rope: bool = False
    use_triton_cswiglu: bool = False
    use_fast_ce: bool = True
    preshift_labels: bool = False   # If True, labels are already shifted (e.g. from seq+1 window) -> exact M=B*S!
    use_fused_qkv: bool = True
    use_fused_dense_gu: bool = True
    use_fused_moe_gu: bool = True
    use_mxfp8_linear: bool = False
    use_mxfp8_lm_head: bool = False
    use_mxfp8_moe: bool = False
    z_loss_weight: float = 0.0
    scale_alg: int = 0
    lm_head_chunk_tokens: int = 0
    lm_head_two_gemm_dw: bool = True


def patch_layer_fast_npu(layer: nn.Module, cfg: FastNPUConfig) -> None:
    """Apply Ascend NPU surgical patches to a single InfixV1DecoderLayer (incl. MTP layer)."""
    if cfg.use_npu_rmsnorm:
        for mod in layer.modules():
            if isinstance(mod, InfixV1RMSNorm):
                mod.forward = types.MethodType(fast_rms_norm_forward, mod)

    attn: InfixV1Attention = layer.self_attn
    if cfg.use_fused_qkv and not hasattr(attn, "qkv_proj"):
        q_sz = attn.q_proj.out_features
        k_sz = attn.k_proj.out_features
        v_sz = attn.v_proj.out_features
        in_sz = attn.q_proj.in_features
        dev, dt = attn.q_proj.weight.device, attn.q_proj.weight.dtype
        qkv = nn.Linear(in_sz, q_sz + k_sz + v_sz, bias=False, device=dev, dtype=dt)
        with torch.no_grad():
            qkv.weight.copy_(torch.cat([attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight], dim=0))
        attn.qkv_proj = qkv
        attn._qkv_sizes = (q_sz, k_sz, v_sz)
        del attn.q_proj, attn.k_proj, attn.v_proj

    def _make_attn_fwd(
        _fqkv=cfg.use_fused_qkv,
        _frope=cfg.use_fast_rope,
        _bsnd=cfg.use_bsnd_fa,
        _tsink=cfg.use_triton_sink,
        _trope=cfg.use_triton_rope,
        _cfg=cfg,
    ):
        def _attn_fwd(
            self: InfixV1Attention,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor],
            position_ids=None,
            past_key_value=None,
            cache_position=None,
            position_embeddings=None,
            vres_cache: Optional[dict] = None,
            **kwargs,
        ):
            _mx = _cfg.use_mxfp8_linear
            bs, seq, _ = hidden_states.shape
            if _fqkv:
                qkv = _lin(hidden_states, self.qkv_proj, _mx)
                q, k, v = qkv.split(self._qkv_sizes, dim=-1)
            else:
                q = _lin(hidden_states, self.q_proj, _mx)
                k = _lin(hidden_states, self.k_proj, _mx)
                v = _lin(hidden_states, self.v_proj, _mx)

            q = self.q_norm(q.view(bs, seq, self.num_attention_heads, self.head_dim))
            k = self.k_norm(k.view(bs, seq, self.num_key_value_heads, self.head_dim))
            v = v.view(bs, seq, self.num_key_value_heads, self.v_head_dim)

            # Value Residual (ResFormer / SATFormer) with separate full/swa anchors
            if vres_cache is not None:
                v_key = "swa" if self.is_sliding else "full"
                if v_key not in vres_cache:
                    vres_cache[v_key] = v
                elif hasattr(self, "vres_logit"):
                    lam = torch.sigmoid(self.vres_logit.float()).view(1, 1, -1, 1)
                    if getattr(self, "record_telemetry", False):
                        with torch.no_grad():
                            self.last_vres_lam = lam.detach().mean()
                    lam_dt = lam.to(v.dtype)
                    v = (1.0 - lam_dt) * v + lam_dt * vres_cache[v_key]

            def _apply_attn_gate(a_out: torch.Tensor) -> torch.Tensor:
                if not hasattr(self, "g_proj"):
                    return a_out.reshape(bs, seq, -1)
                g = torch.sigmoid(_lin(hidden_states, self.g_proj, _mx))
                if getattr(self, "record_telemetry", False):
                    with torch.no_grad():
                        self.last_attn_gate_mean = g.detach().float().mean()
                if getattr(self, "_gated_attn_mode", "headwise") == "headwise":
                    return (a_out * g.unsqueeze(-1)).reshape(bs, seq, -1)
                return a_out.reshape(bs, seq, -1) * g

            if _bsnd and past_key_value is None and attention_mask is None:
                if _frope:
                    q, k = _fast_partial_rope(
                        q, k, seq, self.rotary_emb.rotary_dim, self.rotary_emb.rope_theta,
                        bsnd=True, use_triton_rope=_trope,
                    )
                else:
                    if position_ids is None:
                        position_ids = cache_position.unsqueeze(0) if cache_position is not None else None
                    cos, sin = self.rotary_emb(hidden_states, position_ids)
                    q, k = _apply_rotary_pos_emb(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
                    q, k = q.transpose(1, 2), k.transpose(1, 2)

                atten_mask = _get_npu_causal_mask(q.device, 2048)
                sparse_mode = 4 if self.sliding_window is not None else 3
                pre_t = (int(self.sliding_window) - 1) if self.sliding_window is not None else 2147483647
                if self.softmax_offset is not None:
                    attn_out = FastNpuSinkFlashAttentionBSND.apply(
                        q, k, v, self.softmax_offset, atten_mask,
                        self.scaling, sparse_mode, pre_t, 0, _tsink,
                    )
                else:
                    attn_out = torch_npu.npu_fusion_attention(
                        q.contiguous(), k.contiguous(), v.contiguous(),
                        head_num=self.num_attention_heads,
                        input_layout="BSND", scale=self.scaling,
                        atten_mask=atten_mask, sparse_mode=sparse_mode,
                        pre_tockens=pre_t, next_tockens=0,
                    )[0]
                return _lin(_apply_attn_gate(attn_out), self.o_proj, _mx), None

            # BNSD fallback
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            if _frope and past_key_value is None:
                q, k = _fast_partial_rope(
                    q, k, seq, self.rotary_emb.rotary_dim, self.rotary_emb.rope_theta,
                    bsnd=False, use_triton_rope=False,
                )
            else:
                if position_ids is None:
                    position_ids = cache_position.unsqueeze(0) if cache_position is not None else None
                cos, sin = self.rotary_emb(hidden_states, position_ids)
                q, k = _apply_rotary_pos_emb(q, k, cos, sin)
            attn_out, attn_w = _npu_fusion_attention_forward(
                self, q, k, v, attention_mask,
                dropout=0.0, scaling=self.scaling,
                sliding_window=self.sliding_window,
                position_ids=position_ids,
                s_aux=self.softmax_offset,
                **kwargs,
            )
            return _lin(_apply_attn_gate(attn_out), self.o_proj, _mx), attn_w
        return _attn_fwd

    attn.forward = types.MethodType(_make_attn_fwd(), attn)

    # Dense & shared MLPs
    mlps = [layer.share_expert] if getattr(layer, "is_moe_layer", False) else [layer.mlp]
    for mlp in mlps:
        if cfg.use_fused_dense_gu and not hasattr(mlp, "gate_up_proj"):
            h_sz, i_sz = mlp.gate_proj.in_features, mlp.gate_proj.out_features
            dev, dt = mlp.gate_proj.weight.device, mlp.gate_proj.weight.dtype
            gu = nn.Linear(h_sz, 2 * i_sz, bias=False, device=dev, dtype=dt)
            with torch.no_grad():
                gu.weight.copy_(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], dim=0))
            mlp.gate_up_proj = gu
            del mlp.gate_proj, mlp.up_proj

        def _make_mlp_fwd(_fgu=cfg.use_fused_dense_gu, _cfg=cfg, _tcsw=cfg.use_triton_cswiglu):
            def _mlp_fwd(self: InfixV1MLP, x: torch.Tensor) -> torch.Tensor:
                _mx = _cfg.use_mxfp8_linear
                if _fgu:
                    gu = _lin(x, self.gate_up_proj, _mx)
                    h = _swiglu_maybe_clamped(gu, self.limit, _tcsw)
                else:
                    g = _lin(x, self.gate_proj, _mx)
                    u = _lin(x, self.up_proj, _mx)
                    if self.limit > 0:
                        g = g.clamp(max=self.limit)
                        u = u.clamp(min=-self.limit, max=self.limit)
                    h = self.act_fn(g) * u
                return _lin(h, self.down_proj, _mx)
            return _mlp_fwd

        mlp.forward = types.MethodType(_make_mlp_fwd(), mlp)

    # Routed MoE layer
    if getattr(layer, "is_moe_layer", False):
        moe: InfixV1MoEMLP = layer.moe
        if cfg.use_fused_moe_gu and not hasattr(moe, "gate_up_weight"):
            moe.gate_up_weight = nn.Parameter(
                torch.cat([moe.gate_proj.weight.data, moe.up_proj.weight.data], dim=1).contiguous()
            )
            del moe.gate_proj, moe.up_proj

        def _make_moe_fwd(_fmoe=cfg.use_fused_moe_gu, _cfg=cfg, _tcsw=cfg.use_triton_cswiglu):
            def _moe_fwd(self: InfixV1MoEMLP, hidden_states: torch.Tensor) -> torch.Tensor:
                gmm_fn = MXFP8GroupedMatmulFwdFunction if _cfg.use_mxfp8_moe else NpuGroupedMatmulCountsFunction
                bs, seq, hd = hidden_states.shape
                x = hidden_states.view(-1, hd)
                if self.need_fp32_gate:
                    router_logits = x.float() @ self.gate.weight.t().float()
                else:
                    router_logits = self.gate(x)
                topk_weights, topk_indices = self._route(router_logits)
                topk_weights = topk_weights * self.routed_scaling_factor

                counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.int64)
                self.last_expert_counts = counts.detach()

                perm_x, row_id_map = torch_npu.npu_moe_token_permute(x, topk_indices.to(torch.int32))
                if _fmoe:
                    wgu = self.gate_up_weight if self.gate_up_weight.dtype == x.dtype else self.gate_up_weight.to(x.dtype)
                    gu = gmm_fn.apply(perm_x, wgu, counts)
                    h = _swiglu_maybe_clamped(gu, self.limit, _tcsw)
                else:
                    wg = self.gate_proj.weight if self.gate_proj.weight.dtype == x.dtype else self.gate_proj.weight.to(x.dtype)
                    wu = self.up_proj.weight if self.up_proj.weight.dtype == x.dtype else self.up_proj.weight.to(x.dtype)
                    gate = gmm_fn.apply(perm_x, wg, counts)
                    up = gmm_fn.apply(perm_x, wu, counts)
                    if self.limit > 0:
                        gate = gate.clamp(max=self.limit)
                        up = up.clamp(min=-self.limit, max=self.limit)
                    h = self.act_fn(gate) * up
                wd = self.down_proj.weight if self.down_proj.weight.dtype == x.dtype else self.down_proj.weight.to(x.dtype)
                y_perm = gmm_fn.apply(h, wd, counts)
                out = torch_npu.npu_moe_token_unpermute(
                    y_perm, row_id_map, probs=topk_weights.to(y_perm.dtype)
                )
                return out.view(bs, seq, hd)
            return _moe_fwd

        moe.forward = types.MethodType(_make_moe_fwd(), moe)


def patch_infix_fast_npu(model: nn.Module, cfg: FastNPUConfig) -> nn.Module:
    """Apply surgical Ascend 950PR optimizations to an InfixV1ForCausalLM in-place."""
    global _MX_SCALE_ALG
    _MX_SCALE_ALG = int(cfg.scale_alg)
    model._fast_npu_cfg = cfg
    if cfg.use_npu_rmsnorm:
        for mod in model.modules():
            if isinstance(mod, InfixV1RMSNorm):
                mod.forward = types.MethodType(fast_rms_norm_forward, mod)

    for layer in model.model.layers:
        patch_layer_fast_npu(layer, cfg)

    # Pre-lm_head slicing (MASSIVE win: never slice [B, S, 129280]!) + npu_cross_entropy_loss + optional MXFP8 lm_head
    if cfg.use_fast_ce or cfg.use_mxfp8_lm_head:
        _use_fce = cfg.use_fast_ce
        _cfg = cfg
        _preshift = cfg.preshift_labels

        def _fast_causal_fwd(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            labels_mtp=None,
            use_cache=None,
            cache_position=None,
            logits_to_keep=0,
            **kwargs,
        ):
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )
            hidden_states = outputs.last_hidden_state
            if labels is not None and logits_to_keep == 0:
                if _preshift:
                    h_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                    l_flat = labels.reshape(-1)
                else:
                    # Slice [B, S-1, H] BEFORE lm_head (67 MB instead of 8.4 GB!)
                    h_flat = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
                    l_flat = labels[:, 1:].reshape(-1)
                eff_z = float(_cfg.z_loss_weight) if self.training else 0.0
                if _use_fce and _cfg.lm_head_chunk_tokens > 0 and self.lm_head.bias is None:
                    stats: list = []
                    loss = ChunkedFastNpuLinearCEZLoss.apply(
                        h_flat,
                        self.lm_head.weight,
                        l_flat,
                        eff_z,
                        int(_cfg.lm_head_chunk_tokens),
                        bool(_cfg.use_mxfp8_lm_head),
                        bool(_cfg.lm_head_two_gemm_dw),
                        stats,
                    )
                    self._last_ce_loss, self._last_z_loss = stats[0]
                    mtp_mod = getattr(self, "mtp_module", None)
                    if self.training and labels_mtp is not None and mtp_mod is not None:
                        h_mtp = mtp_mod(hidden_states, labels, self.model.embed_tokens)
                        mtp_stats: list = []
                        loss_mtp = ChunkedFastNpuLinearCEZLoss.apply(
                            h_mtp.reshape(-1, h_mtp.shape[-1]),
                            self.lm_head.weight,
                            labels_mtp.reshape(-1),
                            eff_z,
                            int(_cfg.lm_head_chunk_tokens),
                            bool(_cfg.use_mxfp8_lm_head),
                            bool(_cfg.lm_head_two_gemm_dw),
                            mtp_stats,
                        )
                        self._last_mtp_ce_loss = mtp_stats[0][0]
                        loss = loss + float(mtp_mod.loss_weight) * loss_mtp
                    else:
                        self._last_mtp_ce_loss = None
                    return InfixV1CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=outputs.past_key_values)
                if _use_fce and eff_z > 0.0 and not _cfg.use_mxfp8_lm_head and self.lm_head.bias is None:
                    stats: list = []
                    loss = FastNpuLinearCEZLoss.apply(h_flat, self.lm_head.weight, l_flat, eff_z, stats)
                    self._last_ce_loss, self._last_z_loss = stats[0]
                    mtp_mod = getattr(self, "mtp_module", None)
                    if self.training and labels_mtp is not None and mtp_mod is not None:
                        h_mtp = mtp_mod(hidden_states, labels, self.model.embed_tokens)
                        mtp_stats: list = []
                        loss_mtp = FastNpuLinearCEZLoss.apply(
                            h_mtp.reshape(-1, h_mtp.shape[-1]),
                            self.lm_head.weight,
                            labels_mtp.reshape(-1),
                            eff_z,
                            mtp_stats,
                        )
                        self._last_mtp_ce_loss = mtp_stats[0][0]
                        loss = loss + float(mtp_mod.loss_weight) * loss_mtp
                    else:
                        self._last_mtp_ce_loss = None
                    return InfixV1CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=outputs.past_key_values)
                _mx_lm = _cfg.use_mxfp8_lm_head
                if _mx_lm and h_flat.shape[0] % 32 == 0 and h_flat.shape[1] % 32 == 0 and self.lm_head.weight.shape[0] % 32 == 0:
                    logits = MXFP8LinearFunction.apply(h_flat, self.lm_head.weight)
                else:
                    logits = F.linear(h_flat, self.lm_head.weight, self.lm_head.bias)
                if _use_fce:
                    loss = torch_npu.npu_cross_entropy_loss(logits, l_flat, reduction="mean")[0].reshape(())
                else:
                    loss = F.cross_entropy(logits.float(), l_flat)
                self._last_ce_loss = loss.detach().float()
                self._last_z_loss = None
                self._last_mtp_ce_loss = None
                return InfixV1CausalLMOutputWithPast(loss=loss, logits=None, past_key_values=outputs.past_key_values)

            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            loss = None
            if labels is not None:
                loss = torch_npu.npu_cross_entropy_loss(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                    reduction="mean",
                )[0].reshape(())
            return InfixV1CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=outputs.past_key_values)

        model.forward = types.MethodType(_fast_causal_fwd, model)

    return model


# ──────────────────────────────────────────────────────────────────────────
# 6. Fixed Fast Vectorized Muon + AdamW
#    - Zero-copy views of fused gate_up -> [2*E, I, H] / [2, I, H] & qkv -> (Q, K, V)
#      (exact unfused Muon math AND 4x less Newton-Schulz FLOPs!)
#    - No torch.stack / copy_ overhead on 2D matrices
#    - BF16 output from NS5 + optional BF16 momentum buffer
# ──────────────────────────────────────────────────────────────────────────
class FastBF16MasterMuon:
    def __init__(
        self,
        named_params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
        lr_mult: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        bf16_buf: bool = False,
        engram_lr_mult: float = 3.0,
        qkv_sizes_map: Optional[dict[str, tuple[int, int, int]]] = None,
    ) -> None:
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.ns_steps = int(ns_steps)
        self.nesterov = bool(nesterov)
        self.lr_mult = float(lr_mult)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.bf16_buf = bool(bf16_buf)
        self.engram_lr_mult = float(engram_lr_mult)
        self.qkv_sizes_map = qkv_sizes_map or {}
        self.step_count = 0

        self.all_params: list[nn.Parameter] = []
        # Each muon entry: (name, param, master_fp32, buf, wd, logical_kind, extra)
        # logical_kind: "plain", "moe_gu" (reshape [E,2I,H]->[2E,I,H]), "dense_gu" ([2I,H]->[2,I,H]), "qkv" (split dim0)
        self.muon_entries: list[tuple] = []
        self.adamw_entries: list[tuple] = []

        buf_dtype = torch.bfloat16 if self.bf16_buf else torch.float32
        self.muon_slabs: list[tuple[list[nn.Parameter], list[slice], torch.Tensor, torch.Tensor, torch.Tensor, float, tuple[int, int]]] = []
        self._muon_slab_keys: list[list[tuple[str, int, int]]] = []
        slab_buckets: dict[tuple[tuple[int, int], float], list[tuple[str, nn.Parameter, slice, torch.Tensor]]] = {}

        for name, p in named_params:
            if not p.requires_grad:
                continue
            self.all_params.append(p)
            master = p.detach().float().clone()
            master.requires_grad = False
            wd = 0.0 if _no_weight_decay(name, p) else self.weight_decay
            if is_muon_param(name, p):
                if name.endswith(".moe.gate_up_weight"):
                    buf = torch.zeros(master.shape, dtype=buf_dtype, device=master.device)
                    self.muon_entries.append((name, p, master, buf, wd, "moe_gu", None))
                elif p.ndim == 3:
                    buf = torch.zeros(master.shape, dtype=buf_dtype, device=master.device)
                    self.muon_entries.append((name, p, master, buf, wd, "plain", None))
                elif name.endswith(".gate_up_proj.weight"):
                    twoI, H = p.shape
                    I = twoI // 2
                    slab_buckets.setdefault(((I, H), wd), []).append((name, p, slice(0, I), master[:I]))
                    slab_buckets.setdefault(((I, H), wd), []).append((name, p, slice(I, twoI), master[I:]))
                elif name.endswith(".qkv_proj.weight") and name in self.qkv_sizes_map:
                    off = 0
                    for sz in self.qkv_sizes_map[name]:
                        slab_buckets.setdefault(((sz, p.shape[1]), wd), []).append((name, p, slice(off, off + sz), master[off : off + sz]))
                        off += sz
                else:
                    slab_buckets.setdefault((tuple(p.shape), wd), []).append((name, p, slice(0, p.shape[0]), master))
            else:
                m = torch.zeros_like(master)
                v = torch.zeros_like(master)
                p_lr_mult = self.engram_lr_mult if ("engram" in name and "table" in name) else 1.0
                self.adamw_entries.append((name, p, master, m, v, wd, p_lr_mult))

        # Build pre-stacked contiguous 3D slabs for all 2D Muon matrices (up to 7.38x faster NS5!)
        for (shape, wd), items in slab_buckets.items():
            keys = [(x[0], int(x[2].start), int(x[2].stop)) for x in items]
            ps = [x[1] for x in items]
            sls = [x[2] for x in items]
            M_slab = torch.stack([x[3] for x in items], dim=0).contiguous()
            B_slab = torch.zeros(M_slab.shape, dtype=buf_dtype, device=M_slab.device)
            G_slab = torch.empty(M_slab.shape, dtype=buf_dtype, device=M_slab.device)
            self.muon_slabs.append((ps, sls, M_slab, B_slab, G_slab, wd, shape))
            self._muon_slab_keys.append(keys)

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @torch.no_grad()
    def zero_grad(self) -> None:
        for p in self.all_params:
            p.grad = None

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        grads = [p.grad for p in self.all_params if p.grad is not None]
        if not grads:
            return torch.zeros((), dtype=torch.float32, device=self.all_params[0].device)
        norms = torch._foreach_norm(grads, 2.0)
        total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in norms]), 2.0)
        if max_norm > 0.0:
            clip_coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
            torch._foreach_mul_(grads, clip_coef.to(grads[0].dtype))
        return total_norm

    @staticmethod
    @torch.no_grad()
    def _ns5_bf16(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
        """Fast quintic Newton-Schulz via fused baddbmm/addmm (1.98x faster, cos=0.999686)."""
        a, b, c = (3.4445, -4.7750, 2.0315)
        X = G if G.dtype == torch.bfloat16 else G.to(torch.bfloat16)
        transposed = X.shape[-2] > X.shape[-1]
        if transposed:
            X = X.transpose(-2, -1).contiguous()
        # Fast BF16 norm (avoid FP32 copy for huge 3D MoE weights); clamp_min protects against underflow
        norm = X.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-5)
        X = X / norm
        if X.ndim == 3:
            for _ in range(steps):
                A = torch.bmm(X, X.transpose(-2, -1))
                B = torch.baddbmm(A, A, A, beta=b, alpha=c)
                X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)
        else:
            for _ in range(steps):
                A = torch.mm(X, X.t())
                B = torch.addmm(A, A, A, beta=b, alpha=c)
                X = torch.addmm(X, B, X, beta=a, alpha=1.0)
        if transposed:
            X = X.transpose(-2, -1)
        return X

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        lr = self.lr
        lr_muon = lr * self.lr_mult
        mu = self.momentum
        ns_steps = self.ns_steps
        nesterov = self.nesterov

        # 1a. 3D MoE Muon entries (already batched across E!)
        for _, p, master, buf, wd, kind, extra in self.muon_entries:
            if p.grad is None:
                continue
            g_raw = p.grad
            if wd != 0.0:
                master.mul_(1.0 - lr_muon * wd)
            if self.bf16_buf:
                buf.mul_(mu).add_(g_raw)
                upd_in = g_raw.add(buf, alpha=mu) if nesterov else buf
            else:
                g_f = g_raw.float()
                buf.mul_(mu).add_(g_f)
                upd_in = g_f.add(buf, alpha=mu) if nesterov else buf

            if kind == "moe_gu":
                E, twoI, H = master.shape
                I = twoI // 2
                u = self._ns5_bf16(upd_in.view(2 * E, I, H), steps=ns_steps).reshape(E, twoI, H)
                rms_scale = 0.2 * math.sqrt(max(I, H))
                master.add_(u, alpha=-lr_muon * rms_scale)
            else:
                u = self._ns5_bf16(upd_in, steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(master.shape[-2], master.shape[-1]))
                master.add_(u, alpha=-lr_muon * rms_scale)

            p.data.copy_(master.to(p.dtype))

        # 1b. Pre-stacked contiguous 3D slabs for all 2D Muon matrices (7.38x faster NS5!)
        for ps, sls, M_slab, B_slab, G_slab, wd, shape in self.muon_slabs:
            if ps[0].grad is None:
                continue
            # Gather grads into pre-allocated contiguous slab (zero alloc!)
            g_views = [G_slab[i] for i in range(len(ps))]
            g_srcs = [p.grad[sl] for p, sl in zip(ps, sls)]
            torch._foreach_copy_(g_views, g_srcs)
            if wd != 0.0:
                M_slab.mul_(1.0 - lr_muon * wd)
            if self.bf16_buf:
                B_slab.mul_(mu).add_(G_slab)
                upd_in = G_slab.add(B_slab, alpha=mu) if nesterov else B_slab
            else:
                gf = G_slab.float()
                B_slab.mul_(mu).add_(gf)
                upd_in = gf.add(B_slab, alpha=mu) if nesterov else B_slab
            if M_slab.shape[0] == 1:
                u = self._ns5_bf16(upd_in[0], steps=ns_steps).unsqueeze(0)
            else:
                u = self._ns5_bf16(upd_in, steps=ns_steps)
            rms_scale = 0.2 * math.sqrt(max(shape[0], shape[1]))
            M_slab.add_(u, alpha=-lr_muon * rms_scale)
            # Scatter updated weights back in one foreach copy
            dst_views = [p.data[sl] for p, sl in zip(ps, sls)]
            src_views = [M_slab[i].to(ps[0].dtype) for i in range(len(ps))]
            torch._foreach_copy_(dst_views, src_views)

        # 2. Vectorized _foreach_ AdamW updates (grouped by per-param lr_mult)
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        aw_groups: dict[float, list[tuple]] = {}
        for e in self.adamw_entries:
            if e[1].grad is None:
                continue
            g_mult = float(e[6]) if len(e) >= 7 else 1.0
            aw_groups.setdefault(g_mult, []).append(e)

        for g_lr_mult, aw_active in aw_groups.items():
            eff_lr = lr * g_lr_mult
            step_size = eff_lr / bc1
            gs = [e[1].grad.float() for e in aw_active]
            masters = [e[2] for e in aw_active]
            ms = [e[3] for e in aw_active]
            vs = [e[4] for e in aw_active]
            wds = [e[5] for e in aw_active]
            wd_masters = [m for m, w in zip(masters, wds) if w != 0.0]
            if wd_masters:
                torch._foreach_mul_(wd_masters, 1.0 - eff_lr * self.weight_decay)
            torch._foreach_mul_(ms, b1)
            torch._foreach_add_(ms, gs, alpha=1.0 - b1)
            torch._foreach_mul_(vs, b2)
            torch._foreach_addcmul_(vs, gs, gs, value=1.0 - b2)
            denoms = torch._foreach_sqrt(vs)
            torch._foreach_mul_(denoms, inv_sqrt_bc2)
            torch._foreach_add_(denoms, eps)
            torch._foreach_addcdiv_(masters, ms, denoms, value=-step_size)
            by_dt: dict[torch.dtype, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
            for e, m_val in zip(aw_active, masters):
                p = e[1]
                pair = by_dt.setdefault(p.dtype, ([], []))
                pair[0].append(p.data)
                pair[1].append(m_val.to(p.dtype) if p.dtype != m_val.dtype else m_val)
            for dsts, srcs in by_dt.values():
                torch._foreach_copy_(dsts, srcs)

        GLOBAL_MX_CACHE.clear()

    def param_group_summary(self) -> dict:
        muon_3d = sum(p.numel() for _, p, _, _, _, _, _ in self.muon_entries)
        muon_2d = sum(M_slab.numel() for _, _, M_slab, _, _, _, _ in self.muon_slabs)
        aw_std = sum(e[1].numel() for e in self.adamw_entries if float(e[6]) == 1.0)
        aw_eng = sum(e[1].numel() for e in self.adamw_entries if float(e[6]) != 1.0)
        return {
            "optimizer": "fast_bf16_master_muon",
            "muon_3d_params": int(muon_3d),
            "muon_2d_slab_params": int(muon_2d),
            "muon_total_params": int(muon_3d + muon_2d),
            "adamw_std_params": int(aw_std),
            "adamw_engram_table_params": int(aw_eng),
            "adamw_total_params": int(aw_std + aw_eng),
            "engram_lr_mult": self.engram_lr_mult,
            "engram_table_names": [e[0] for e in self.adamw_entries if "engram" in e[0] and "table" in e[0]],
            "bf16_buf": self.bf16_buf,
        }

    @torch.no_grad()
    def expand_param_dim0(
        self,
        name: str,
        new_param: nn.Parameter,
        src_indices: torch.Tensor,
    ) -> None:
        for idx, (ename, old_p, old_master, old_buf, wd, kind, extra) in enumerate(self.muon_entries):
            if ename == name:
                old_n = old_p.shape[0]
                add_n = src_indices.shape[0]
                new_shape = (old_n + add_n, *old_p.shape[1:])
                new_master = new_param.detach().float().clone()
                new_master[:old_n].copy_(old_master)
                new_buf = torch.zeros(new_shape, dtype=old_buf.dtype, device=old_buf.device)
                new_buf[:old_n].copy_(old_buf)
                self.muon_entries[idx] = (name, new_param, new_master, new_buf, wd, kind, extra)
                for a_i, ap in enumerate(self.all_params):
                    if ap is old_p:
                        self.all_params[a_i] = new_param
                        break
                return

        for idx, ent in enumerate(self.adamw_entries):
            ename, old_p, old_master, old_m, old_v, wd, p_lr_mult = ent
            if ename == name:
                old_n = old_p.shape[0]
                add_n = src_indices.shape[0]
                new_shape = (old_n + add_n, *old_p.shape[1:])
                new_master = new_param.detach().float().clone()
                new_master[:old_n].copy_(old_master)
                new_m = torch.zeros(new_shape, dtype=old_m.dtype, device=old_m.device)
                new_m[:old_n].copy_(old_m)
                new_v = torch.empty(new_shape, dtype=old_v.dtype, device=old_v.device)
                new_v[:old_n].copy_(old_v)
                new_v[old_n:].copy_(old_v.index_select(0, src_indices))
                self.adamw_entries[idx] = (name, new_param, new_master, new_m, new_v, wd, p_lr_mult)
                for a_i, ap in enumerate(self.all_params):
                    if ap is old_p:
                        self.all_params[a_i] = new_param
                        break
                return

        raise KeyError(f"Parameter {name!r} not found in FastBF16MasterMuon")

    @torch.no_grad()
    def export_growth_state(self) -> dict:
        out: dict = {
            "muon_entries": {},
            "muon_slabs": {},
            "adamw_entries": {},
        }
        for name, _, master, buf, _, _, _ in self.muon_entries:
            out["muon_entries"][name] = ("muon", master.detach().clone(), buf.detach().clone())
        for (_, _, M_slab, B_slab, _, _, _), keys in zip(self.muon_slabs, self._muon_slab_keys):
            for i, key in enumerate(keys):
                out["muon_slabs"][key] = ("muon_slice", M_slab[i].detach().clone(), B_slab[i].detach().clone())
        for name, _, master, m, v, _, _ in self.adamw_entries:
            out["adamw_entries"][name] = ("adamw", master.detach().clone(), m.detach().clone(), v.detach().clone())
        return out

    @torch.no_grad()
    def clone_from_growth_state(
        self,
        named_params,
        migrated_state: dict,
        step_count: int,
        qkv_sizes_map: Optional[dict[str, tuple[int, int, int]]] = None,
    ) -> "FastBF16MasterMuon":
        new_opt = FastBF16MasterMuon(
            named_params,
            lr=self.lr,
            momentum=self.momentum,
            ns_steps=self.ns_steps,
            nesterov=self.nesterov,
            lr_mult=self.lr_mult,
            betas=(self.beta1, self.beta2),
            eps=self.eps,
            weight_decay=self.weight_decay,
            bf16_buf=self.bf16_buf,
            engram_lr_mult=self.engram_lr_mult,
            qkv_sizes_map=qkv_sizes_map,
        )
        new_opt.step_count = int(step_count)

        mig_m = migrated_state["muon_entries"]
        for name, p, master, buf, _, _, _ in new_opt.muon_entries:
            if name not in mig_m:
                raise KeyError(f"Missing migrated muon_entry {name!r}")
            _, src_master, src_buf = mig_m[name]
            master.copy_(src_master.to(device=master.device, dtype=master.dtype))
            buf.copy_(src_buf.to(device=buf.device, dtype=buf.dtype))
            p.data.copy_(master.to(p.dtype))

        mig_s = migrated_state["muon_slabs"]
        for (ps, sls, M_slab, B_slab, _, _, _), keys in zip(new_opt.muon_slabs, new_opt._muon_slab_keys):
            for i, key in enumerate(keys):
                if key not in mig_s:
                    raise KeyError(f"Missing migrated muon_slab slice {key!r}")
                _, src_master, src_buf = mig_s[key]
                M_slab[i].copy_(src_master.to(device=M_slab.device, dtype=M_slab.dtype))
                B_slab[i].copy_(src_buf.to(device=B_slab.device, dtype=B_slab.dtype))
                ps[i].data[sls[i]].copy_(M_slab[i].to(ps[i].dtype))

        mig_a = migrated_state["adamw_entries"]
        for name, p, master, m, v, _, _ in new_opt.adamw_entries:
            if name not in mig_a:
                raise KeyError(f"Missing migrated adamw_entry {name!r}")
            _, src_master, src_m, src_v = mig_a[name]
            master.copy_(src_master.to(device=master.device, dtype=master.dtype))
            m.copy_(src_m.to(device=m.device, dtype=m.dtype))
            v.copy_(src_v.to(device=v.device, dtype=v.dtype))
            p.data.copy_(master.to(p.dtype))

        GLOBAL_MX_CACHE.clear()
        return new_opt

    @torch.no_grad()
    def state_dict(self) -> dict:
        return {
            "step_count": int(self.step_count),
            "muon_entries": {
                name: {
                    "master": master.detach().cpu().clone(),
                    "buf": buf.detach().cpu().clone(),
                }
                for name, _, master, buf, _, _, _ in self.muon_entries
            },
            "muon_slabs": [
                {
                    "keys": list(keys),
                    "shape": tuple(shape),
                    "wd": float(wd),
                    "M_slab": M_slab.detach().cpu().clone(),
                    "B_slab": B_slab.detach().cpu().clone(),
                }
                for (ps, sls, M_slab, B_slab, _, wd, shape), keys in zip(self.muon_slabs, self._muon_slab_keys)
            ],
            "adamw_entries": {
                name: {
                    "master": master.detach().cpu().clone(),
                    "m": m.detach().cpu().clone(),
                    "v": v.detach().cpu().clone(),
                }
                for name, _, master, m, v, _, _ in self.adamw_entries
            },
        }

    @torch.no_grad()
    def load_state_dict(self, sd: dict) -> None:
        self.step_count = int(sd["step_count"])

        # 1. 3D Muon entries
        sd_muon = sd["muon_entries"]
        cur_muon_keys = {e[0] for e in self.muon_entries}
        if cur_muon_keys != set(sd_muon.keys()):
            raise KeyError(f"muon_entries mismatch: missing={cur_muon_keys - set(sd_muon.keys())}, extra={set(sd_muon.keys()) - cur_muon_keys}")
        for name, p, master, buf, _, _, _ in self.muon_entries:
            ent = sd_muon[name]
            master.copy_(ent["master"].to(device=master.device, dtype=master.dtype))
            buf.copy_(ent["buf"].to(device=buf.device, dtype=buf.dtype))
            p.data.copy_(master.to(p.dtype))

        # 2. Pre-stacked 2D Muon slabs
        sd_slabs = sd["muon_slabs"]
        if len(sd_slabs) != len(self.muon_slabs):
            raise ValueError(f"muon_slabs count mismatch: expected {len(self.muon_slabs)}, got {len(sd_slabs)}")
        for (ps, sls, M_slab, B_slab, _, wd, shape), keys, ent in zip(self.muon_slabs, self._muon_slab_keys, sd_slabs):
            ent_keys = [tuple(k) for k in ent["keys"]]
            if ent_keys != list(keys):
                raise KeyError(f"muon_slab keys mismatch for shape {shape}: expected {keys[:3]}..., got {ent_keys[:3]}...")
            if tuple(ent["shape"]) != tuple(shape):
                raise ValueError(f"muon_slab shape mismatch: {ent['shape']} vs {shape}")
            M_slab.copy_(ent["M_slab"].to(device=M_slab.device, dtype=M_slab.dtype))
            B_slab.copy_(ent["B_slab"].to(device=B_slab.device, dtype=B_slab.dtype))
            for i, (p, sl) in enumerate(zip(ps, sls)):
                p.data[sl].copy_(M_slab[i].to(p.dtype))

        # 3. AdamW entries
        sd_aw = sd["adamw_entries"]
        cur_aw_keys = {e[0] for e in self.adamw_entries}
        if cur_aw_keys != set(sd_aw.keys()):
            raise KeyError(f"adamw_entries mismatch: missing={cur_aw_keys - set(sd_aw.keys())}, extra={set(sd_aw.keys()) - cur_aw_keys}")
        for name, p, master, m, v, _, _ in self.adamw_entries:
            ent = sd_aw[name]
            master.copy_(ent["master"].to(device=master.device, dtype=master.dtype))
            m.copy_(ent["m"].to(device=m.device, dtype=m.dtype))
            v.copy_(ent["v"].to(device=v.device, dtype=v.dtype))
            p.data.copy_(master.to(p.dtype))

        GLOBAL_MX_CACHE.clear()


# ──────────────────────────────────────────────────────────────────────────
# 6b. Exact HuggingFace Unfused Checkpoint Export
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def export_hf_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Export patched or unpatched InfixV1ForCausalLM parameters in exact unfused HF format."""
    qkv_sizes_map = extract_qkv_sizes_map(model)
    out: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        if name.endswith(".qkv_proj.weight") and name in qkv_sizes_map:
            q_sz, k_sz, v_sz = qkv_sizes_map[name]
            prefix = name[: -len("qkv_proj.weight")]
            q, k, v = t.split((q_sz, k_sz, v_sz), dim=0)
            out[f"{prefix}q_proj.weight"] = q.contiguous()
            out[f"{prefix}k_proj.weight"] = k.contiguous()
            out[f"{prefix}v_proj.weight"] = v.contiguous()
        elif name.endswith(".mlp.gate_up_proj.weight") or name.endswith(".share_expert.gate_up_proj.weight"):
            prefix = name[: -len("gate_up_proj.weight")]
            half = t.shape[0] // 2
            out[f"{prefix}gate_proj.weight"] = t[:half].contiguous()
            out[f"{prefix}up_proj.weight"] = t[half:].contiguous()
        elif name.endswith(".moe.gate_up_weight"):
            prefix = name[: -len("gate_up_weight")]
            half = t.shape[1] // 2
            out[f"{prefix}gate_proj.weight"] = t[:, :half, :].contiguous()
            out[f"{prefix}up_proj.weight"] = t[:, half:, :].contiguous()
        else:
            out[name] = t
    return out


@torch.no_grad()
def save_hf_checkpoint(
    model: nn.Module,
    preset: str,
    out_dir: str | Path,
    repo_root: str | Path,
    tokenizer_src: str | Path,
    extra_meta: Optional[dict] = None,
) -> Path:
    """Atomically write a standalone HuggingFace-loadable BF16 checkpoint (safetensors)."""
    from safetensors.torch import save_file
    from .presets import build_infix_config_dict

    out_path = Path(out_dir)
    repo_path = Path(repo_root)
    tok_path = Path(tokenizer_src)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    old_path = out_path.with_name(out_path.name + ".old")
    if tmp_path.exists():
        shutil.rmtree(tmp_path)
    if old_path.exists():
        shutil.rmtree(old_path)
    tmp_path.mkdir(parents=True, exist_ok=True)

    sd = export_hf_state_dict(model)
    save_file(sd, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    del sd

    cfg_dict = build_infix_config_dict(preset)
    (tmp_path / "config.json").write_text(json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8")

    for py_name in ("configuration_infix_v1.py", "modeling_infix_v1.py"):
        src_py = repo_path / "infix_v1" / py_name
        if src_py.exists():
            shutil.copy2(src_py, tmp_path / py_name)

    if tok_path.exists():
        for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            src = tok_path / fname
            dst = tmp_path / fname
            if src.exists():
                os.symlink(src, dst)

    if extra_meta is not None:
        (tmp_path / "training_meta.json").write_text(json.dumps(extra_meta, indent=2) + "\n", encoding="utf-8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.rename(old_path)
    tmp_path.rename(out_path)
    if old_path.exists():
        shutil.rmtree(old_path)
    return out_path


def extract_qkv_sizes_map(model: nn.Module) -> dict[str, tuple[int, int, int]]:
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "qkv_proj") and hasattr(mod, "_qkv_sizes"):
            out[f"{name}.qkv_proj.weight"] = tuple(mod._qkv_sizes)
    return out


# ──────────────────────────────────────────────────────────────────────────
# 7. Host RAM Preload + Pinned Async H2D Prefetcher (exploits 754 GiB RAM)
# ──────────────────────────────────────────────────────────────────────────
class PinnedRAMPrefetcher:
    """Preloads uint32 token bin into Host RAM and streams via a pre-pinned ring buffer (zero per-step pin alloc)."""

    def __init__(self, bin_path: str | Path, mbs: int, seq_len: int, device: torch.device, preshift: bool = False, queue_depth: int = 8) -> None:
        raw = np.fromfile(str(bin_path), dtype=np.uint32)
        self.preshift = preshift
        stride = seq_len + (1 if preshift else 0)
        chunk = mbs * stride
        n_batches = len(raw) // chunk
        # Preload contiguous int64 array in Host RAM (exploits 754 GiB RAM)
        self.data_ram = torch.from_numpy(raw[: n_batches * chunk].astype(np.int64, copy=True)).view(n_batches, mbs, stride)
        self.seq_len = seq_len
        self.n_batches = n_batches
        self.device = device
        self.h2d_stream = torch.npu.Stream(device=device)
        self.idx = 0
        self.queue_depth = queue_depth
        # Pre-allocate ring of pinned host staging buffers ONCE (avoids per-microbatch aclrtMallocHost!)
        self._ring = [torch.empty((mbs, stride), dtype=torch.int64, pin_memory=True) for _ in range(queue_depth + 2)]
        self._ring_i = 0
        self._buf: queue.Queue = queue.Queue(maxsize=queue_depth)

    def start(self) -> None:
        for _ in range(min(self.queue_depth, 4)):
            self._enqueue()

    def _enqueue(self) -> None:
        b = self.data_ram[self.idx % self.n_batches]
        self.idx += 1
        pinned = self._ring[self._ring_i % len(self._ring)]
        self._ring_i += 1
        pinned.copy_(b)
        with torch.npu.stream(self.h2d_stream):
            gpu_t = pinned.to(self.device, non_blocking=True)
            ev = torch.npu.Event()
            ev.record(self.h2d_stream)
        self._buf.put((gpu_t, ev))

    def next_batch(self):
        if self._buf.empty():
            self._enqueue()
        t, ev = self._buf.get()
        torch.npu.current_stream(self.device).wait_event(ev)
        self._enqueue()
        if self.preshift:
            return t[:, :-1].contiguous(), t[:, 1:].contiguous()
        return t, t
