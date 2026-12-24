# -*- coding: utf-8 -*-
# Copyright (c) 2026 InfiX
# This code is licensed under the MIT License, for details, see the ./LICENSE file. 
from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    create_causal_mask,
    create_sliding_window_causal_mask,
    flash_attention_mask,
)
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs, lazy_import_flash_attention
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, ModelOutput
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple, logging

from .configuration_infix_v1 import InfixV1Config

try:
    import torch_npu

    _HAS_TORCH_NPU = True
except Exception:
    torch_npu = None
    _HAS_TORCH_NPU = False

logger = logging.get_logger(__name__)

__all__ = [
    "InfixV1PreTrainedModel",
    "InfixV1Model",
    "InfixV1ForCausalLM",
    "NpuSinkFlashAttention",
    "NpuGroupedMatmulFunction",
    "cast_infix_model_dtype",
]


# ──────────────────────────────────────────────────────────────────────────
# Ascend NPU training kernels (CANN 9.3.0-beta.2 exact fwd+bwd)
# ──────────────────────────────────────────────────────────────────────────
_NPU_CAUSAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_npu_causal_mask(device: torch.device, size: int = 2048) -> torch.Tensor:
    mask = _NPU_CAUSAL_MASK_CACHE.get(device)
    if mask is None or mask.shape[0] < size:
        mask = torch.triu(
            torch.ones((size, size), dtype=torch.bool, device=device),
            diagonal=1,
        )
        _NPU_CAUSAL_MASK_CACHE[device] = mask
    return mask


class NpuSinkFlashAttention(torch.autograd.Function):
    """Exact FlashAttention with learnable sink logit on Ascend NPU.

    In CANN 9.3.0-beta.2, ``torch_npu.npu_fusion_attention(..., atten_mask=..., sink=s)``
    silently ignores ``sink`` whenever ``atten_mask`` is passed. We therefore run
    ``npu_fusion_attention`` without ``sink``, apply exact post-softmax sink scaling
    using the returned ``softmax_max``/``softmax_sum`` log-sum-exp, and propagate exact
    gradients to ``q, k, v, sink`` via ``npu_fusion_attention_grad``.
    """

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
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        head_num = q.shape[1]
        out_nosink, softmax_max, softmax_sum, _, _, _, _ = torch_npu.npu_fusion_attention(
            q,
            k,
            v,
            head_num=head_num,
            input_layout="BNSD",
            scale=scale,
            atten_mask=atten_mask,
            sparse_mode=sparse_mode,
            pre_tockens=pre_tockens,
            next_tockens=next_tockens,
        )
        # softmax_max / softmax_sum shape: [B, N, S, 8] (replicated across last dim)
        m = softmax_max[..., :1].float()
        l = softmax_sum[..., :1].float()
        lse = m + torch.log(l.clamp_min(1e-38))
        alpha = torch.sigmoid(lse - sink.float().view(1, head_num, 1, 1))
        out_sink = (out_nosink.float() * alpha).to(q.dtype).contiguous()

        ctx.save_for_backward(q, k, v, out_sink, softmax_max, softmax_sum, alpha, atten_mask)
        ctx.scale = scale
        ctx.sparse_mode = sparse_mode
        ctx.pre_tockens = pre_tockens
        ctx.next_tockens = next_tockens
        ctx.head_num = head_num
        ctx.sink_dtype = sink.dtype
        return out_sink

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out_sink, softmax_max, softmax_sum, alpha, atten_mask = ctx.saved_tensors
        grad_out = grad_out.contiguous()

        # Exact sink gradient: dL/ds_h = -sum_{b,t} (1 - alpha) * <grad_out, out_sink>
        dot = (grad_out.float() * out_sink.float()).sum(dim=-1, keepdim=True)
        grad_sink = -((1.0 - alpha) * dot).sum(dim=(0, 2, 3)).to(ctx.sink_dtype)

        # Exact Q/K/V gradients via npu_fusion_attention_grad with dy = alpha * grad_out
        # and attention_in = out_sink.
        dy_scaled = (grad_out.float() * alpha).to(q.dtype).contiguous()
        dq, dk, dv = torch_npu.npu_fusion_attention_grad(
            q,
            k,
            v,
            dy_scaled,
            head_num=ctx.head_num,
            input_layout="BNSD",
            atten_mask=atten_mask,
            softmax_max=softmax_max,
            softmax_sum=softmax_sum,
            attention_in=out_sink,
            scale_value=ctx.scale,
            sparse_mode=ctx.sparse_mode,
            pre_tockens=ctx.pre_tockens,
            next_tockens=ctx.next_tockens,
        )[:3]
        return dq, dk, dv, grad_sink, None, None, None, None, None


class NpuGroupedMatmulFunction(torch.autograd.Function):
    """Autograd wrapper around ``torch_npu.npu_grouped_matmul``.

    ``weight_e_out_in`` keeps the exact HuggingFace InfiX-V1 parameter layout
    ``[num_experts, out_features, in_features]``.
    """

    @staticmethod
    def forward(
        ctx,
        x_perm: torch.Tensor,
        weight_e_out_in: torch.Tensor,
        group_list: torch.Tensor,
    ) -> torch.Tensor:
        x_perm = x_perm.contiguous()
        wt = weight_e_out_in.transpose(1, 2)
        out = torch_npu.npu_grouped_matmul(
            [x_perm], [wt], group_list=group_list, group_type=0, split_item=3
        )[0]
        ctx.save_for_backward(x_perm, weight_e_out_in, group_list)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_perm, weight_e_out_in, group_list = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx = torch_npu.npu_grouped_matmul(
                [grad_out], [weight_e_out_in], group_list=group_list, group_type=0, split_item=3
            )[0]
        if ctx.needs_input_grad[1]:
            dw = torch_npu.npu_grouped_matmul(
                [grad_out.t()], [x_perm], group_list=group_list, group_type=2, split_item=3
            )[0]
        return dx, dw, None


def cast_infix_model_dtype(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """Cast model weights to ``dtype`` while keeping router gate, router_bias, and
    attention sink logits (``softmax_offset``) in ``torch.float32``."""
    model.to(dtype=dtype)
    for name, param in model.named_parameters():
        if name.endswith(".moe.gate.weight") or name.endswith(".moe.router_bias") or name.endswith(".self_attn.softmax_offset"):
            param.data = param.data.to(torch.float32)
    return model


# ──────────────────────────────────────────────────────────────────────────
# Norm + RoPE primitives
# ──────────────────────────────────────────────────────────────────────────
class InfixV1RMSNorm(nn.Module):
    """Standard RMSNorm: ``out = weight * (x / sqrt(mean(x^2) + eps))``.

    The Megatron-LM training run does **not** use zero-centered gamma, so the
    saved weight is applied directly without the ``+1`` offset that Gemma /
    Step-3.5 style norms use.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f * torch.rsqrt(var + self.variance_epsilon)
        return (normed * self.weight.float()).to(dtype)


class InfixV1RotaryEmbedding(nn.Module):
    """Per-layer RoPE. Takes explicit head_dim + partial_rotary_factor +
    rope_theta so different layers can carry different rotary_dim
    (fd128sd192 has full-attn head_dim=128 and SWA head_dim=192; future
    variants may also differ in partial_rotary_factor per layer)."""

    def __init__(
        self,
        head_dim: int,
        partial_rotary_factor: float = 1.0,
        rope_theta: float = 50000.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.partial_rotary_factor = float(partial_rotary_factor)
        self.rotary_dim = int(head_dim * self.partial_rotary_factor)
        assert self.rotary_dim % 2 == 0, (
            f"partial_rotary_factor={self.partial_rotary_factor} × head_dim={head_dim} "
            f"= rotary_dim={self.rotary_dim} must be even"
        )
        self.rope_theta = float(rope_theta)
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [bs, seq]; x is used only for device.
        # Return cos/sin in fp32 (not cast back to x.dtype) so _apply_rotary_pos_emb
        # can do the rotation entirely in fp32. Casting cos/sin to bf16 before
        # the multiplication was losing precision that the fp32 apply then could
        # not recover — the cos/sin values live in [-1, 1] where bf16 gives
        # ~1/256 relative precision, and that error compounds through 27
        # layers of attention. Matches Megatron's --rope-fp32 pipeline
        # end-to-end.
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        pos_expanded = position_ids[:, None, :].float().to(x.device)
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ pos_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> Tuple[torch.Tensor, torch.Tensor]:
    # fp32 rotation for numerical parity with Megatron --rope-fp32.
    # cos/sin last dim == rotary_dim; if that's smaller than q/k last dim
    # (partial RoPE), rotate only the first rotary_dim slice and pass the
    # remainder through unrotated.
    q_dtype, k_dtype = q.dtype, k.dtype
    cos_f = cos.unsqueeze(unsqueeze_dim).float()
    sin_f = sin.unsqueeze(unsqueeze_dim).float()
    rotary_dim = cos_f.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim].float(), q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim].float(), k[..., rotary_dim:]
    q_rot_out = (q_rot * cos_f) + (_rotate_half(q_rot) * sin_f)
    k_rot_out = (k_rot * cos_f) + (_rotate_half(k_rot) * sin_f)
    q_out = torch.cat([q_rot_out.to(q_dtype), q_pass], dim=-1)
    k_out = torch.cat([k_rot_out.to(k_dtype), k_pass], dim=-1)
    return q_out, k_out


def repeat_kv(hidden_states: torch.Tensor, num_repeats: int) -> torch.Tensor:
    """Expand the KV heads to match the contiguous groups of query heads."""
    if num_repeats == 1:
        return hidden_states
    batch_size, num_kv_heads, seq_length, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch_size, num_kv_heads, num_repeats, seq_length, head_dim
    )
    return hidden_states.reshape(batch_size, num_kv_heads * num_repeats, seq_length, head_dim)


# ──────────────────────────────────────────────────────────────────────────
# Attention
# ──────────────────────────────────────────────────────────────────────────
def _eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    s_aux: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[..., :key_states.shape[-2]]
        if causal_mask.dtype == torch.bool:
            attn_weights = attn_weights.masked_fill(
                ~causal_mask, torch.finfo(attn_weights.dtype).min
            )
        else:
            attn_weights = attn_weights + causal_mask.to(attn_weights.dtype)
    # Megatron --softmax-type learnable: per-(query)-head learnable sink
    # logit concatenated as an extra column before softmax (SoftmaxOne).
    # Done in fp32 to match Megatron's --attention-softmax-in-fp32.
    if s_aux is not None:
        sink = s_aux.float().view(1, -1, 1, 1)
        sink = sink.expand(query.shape[0], -1, query.shape[-2], -1)
        attn_weights = torch.cat((attn_weights, sink), dim=-1)
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
    if s_aux is not None:
        attn_weights = attn_weights[..., :-1]
    attn_weights = attn_weights.to(value_states.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def _npu_fusion_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    s_aux: Optional[torch.Tensor] = None,
    sliding_window: Optional[int] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    can_use_npu = (
        _HAS_TORCH_NPU
        and query.device.type == "npu"
        and query.dtype in (torch.bfloat16, torch.float16)
        and attention_mask is None
        and query.shape[-2] == key.shape[-2]
        and dropout == 0.0
    )
    if not can_use_npu:
        return _eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling=scaling,
            dropout=dropout,
            s_aux=s_aux,
            **kwargs,
        )

    atten_mask = _get_npu_causal_mask(query.device, 2048)
    if sliding_window is not None:
        sparse_mode = 4
        pre_tockens = int(sliding_window) - 1
    else:
        sparse_mode = 2
        pre_tockens = 2147483647

    if s_aux is not None:
        attn_output = NpuSinkFlashAttention.apply(
            query, key, value, s_aux, atten_mask, scaling, sparse_mode, pre_tockens, 0
        )
    else:
        attn_output = torch_npu.npu_fusion_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            head_num=query.shape[1],
            input_layout="BNSD",
            scale=scaling,
            atten_mask=atten_mask,
            sparse_mode=sparse_mode,
            pre_tockens=pre_tockens,
            next_tockens=0,
        )[0]
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, None


if "npu_fusion_attention" not in ALL_ATTENTION_FUNCTIONS:
    ALL_ATTENTION_FUNCTIONS["npu_fusion_attention"] = _npu_fusion_attention_forward


class InfixV1Attention(nn.Module):
    """GQA with Q/K normalization, per-layer RoPE and optional learnable sinks.

    Per-layer axes (all fall back to the full-attn value when unset in config):
      * num_attention_heads / num_key_value_heads
        (g4f8, head_g16f24)
      * head_dim (fd128sd192 has SWA head_dim = 192 vs full-attn 128)
      * v_head_dim (V/O width is independent of Q/K; SWA uses 128)
      * partial_rotary_factor (future: full/SWA may want different RoPE fractions)
    """

    def __init__(self, config: InfixV1Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True

        layer_types = getattr(config, "layer_types", None) or []
        self.is_sliding = (
            0 <= layer_idx < len(layer_types) and layer_types[layer_idx] == "sliding_attention"
        )

        def _per_layer(attr: str, swa_attr: str, default=None):
            base = getattr(config, attr, default)
            if not self.is_sliding:
                return base
            swa = getattr(config, swa_attr, None)
            return swa if swa is not None else base

        self.num_attention_heads = _per_layer("num_attention_heads", "swa_num_attention_heads")
        self.num_key_value_heads = _per_layer("num_key_value_heads", "swa_num_key_value_heads")
        self.head_dim = _per_layer("head_dim", "swa_head_dim")
        v_head_dim = _per_layer("v_head_dim", "swa_v_head_dim")
        self.v_head_dim = v_head_dim if v_head_dim is not None else self.head_dim
        partial_rotary_factor = _per_layer("partial_rotary_factor", "swa_partial_rotary_factor", default=1.0)
        rope_theta = config.rope_theta
        if self.is_sliding:
            rope_theta = getattr(config, "swa_rope_theta", None) or config.rope_theta

        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.sliding_window = config.sliding_window if self.is_sliding else None

        q_size = self.num_attention_heads * self.head_dim
        k_size = self.num_key_value_heads * self.head_dim
        v_size = self.num_key_value_heads * self.v_head_dim
        o_size = self.num_attention_heads * self.v_head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, k_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, v_size, bias=False)
        self.o_proj = nn.Linear(o_size, config.hidden_size, bias=False)

        self.q_norm = InfixV1RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = InfixV1RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # Per-layer RoPE table. Different layers may have different head_dim
        # or partial_rotary_factor, so each Attention builds its own instead
        # of sharing one at Model level. inv_freq is a cheap fp32 vector.
        self.rotary_emb = InfixV1RotaryEmbedding(
            head_dim=self.head_dim,
            partial_rotary_factor=partial_rotary_factor,
            rope_theta=rope_theta,
        )


        # Megatron --softmax-type learnable: per-query-head learnable sink logit.
        softmax_type = getattr(config, "softmax_type", "vanilla")
        if softmax_type == "learnable":
            self.softmax_offset = nn.Parameter(torch.zeros(self.num_attention_heads))
        else:
            self.softmax_offset = None

        self.scaling = self.head_dim ** -0.5

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        input_shape = hidden_states.shape[:-1]  # [bs, seq]
        qk_shape = (*input_shape, -1, self.head_dim)
        value_shape = (*input_shape, -1, self.v_head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(qk_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(qk_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(value_shape).transpose(1, 2)


        # Build cos/sin from *own* rotary_emb (per-layer head_dim /
        # partial_rotary_factor). Ignore any position_embeddings passed in
        # from Model.forward — the Model can't know per-layer values.
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0) if cache_position is not None else None
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        query_states, key_states = _apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            key_states, value_states = past_key_value.update(
                key_states,
                value_states,
                self.layer_idx,
                {"sin": sin, "cos": cos, "cache_position": cache_position},
            )

        attention_interface: Callable = _eager_attention_forward
        if self.config._attn_implementation == "npu_fusion_attention":
            attention_interface = _npu_fusion_attention_forward
        elif self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            position_ids=position_ids,
            s_aux=self.softmax_offset,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1)


        return self.o_proj(attn_output), attn_weights


# ──────────────────────────────────────────────────────────────────────────
# MLPs
# ──────────────────────────────────────────────────────────────────────────
class InfixV1MLP(nn.Module):
    """SwiGLU MLP with an optional pre-SiLU activation clamp.

    Used for dense decoder layers and the shared-expert branch of MoE layers.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, limit: float = 0.0) -> None:
        super().__init__()
        self.limit = float(limit or 0.0)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = ACT2FN["silu"]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down_proj(self.act_fn(gate) * up)


class InfixV1MoELinear(nn.Module):
    """Per-expert grouped linear: weight has shape ``[num_experts, out, in]``.

    Each token is routed to one expert at a time (looped over expert ids in
    the outer MoE forward); ``forward(x, e)`` runs that expert's matmul in
    float32 for numerical headroom on the router-weighted accumulation.
    """

    def __init__(self, num_experts: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_experts, out_features, in_features))

    def forward(self, x: torch.Tensor, expert_id: int) -> torch.Tensor:
        return F.linear(x.float(), self.weight[expert_id].float())


class InfixV1MoEMLP(nn.Module):
    """Sparse MoE: sigmoid routing + per-expert correction bias + renormalized topk."""

    def __init__(self, config: InfixV1Config, limit: float = 0.0) -> None:
        super().__init__()
        self.limit = float(limit or 0.0)
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size

        self.use_moe_router_bias = bool(config.use_moe_router_bias)
        if self.use_moe_router_bias:
            self.router_bias = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32), requires_grad=False)
        self.need_fp32_gate = bool(config.need_fp32_gate)
        self.routed_scaling_factor = float(getattr(config, "routed_scaling_factor", 1.0))
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))
        self.activation = config.scoring_func  # currently only "sigmoid"

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)

        self.gate_proj = InfixV1MoELinear(self.num_experts, self.hidden_size, self.moe_intermediate_size)
        self.up_proj = InfixV1MoELinear(self.num_experts, self.hidden_size, self.moe_intermediate_size)
        self.down_proj = InfixV1MoELinear(self.num_experts, self.moe_intermediate_size, self.hidden_size)
        self.act_fn = ACT2FN["silu"]
        self.use_npu_moe = True
        self.last_expert_counts: Optional[torch.Tensor] = None

    def _route(self, router_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sigmoid routing with correction-bias-aware topk selection."""
        if self.activation != "sigmoid":
            raise ValueError(f"unsupported scoring_func: {self.activation}")
        gate_prob = torch.sigmoid(router_logits.float())
        if self.use_moe_router_bias:
            # Bias only affects ARGMAX over topk; the per-expert weight used in the
            # weighted sum is still the un-biased sigmoid prob.
            _, indices = torch.topk(gate_prob + self.router_bias.unsqueeze(0), k=self.top_k, dim=1)
            topk_prob = torch.gather(gate_prob, 1, indices)
        else:
            topk_prob, indices = torch.topk(gate_prob, k=self.top_k, dim=1)
        if self.norm_topk_prob:
            topk_prob = topk_prob / (topk_prob.sum(dim=-1, keepdim=True) + 1e-20)
        return topk_prob, indices

    def _expert_forward(self, x: torch.Tensor, e: int) -> torch.Tensor:
        gate = self.gate_proj(x, e)
        up = self.up_proj(x, e)
        if self.limit > 0:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
        return self.down_proj(self.act_fn(gate) * up, e)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bs, seq, hd = hidden_states.shape
        x = hidden_states.view(-1, hd)  # [bs*seq, hd]

        if self.need_fp32_gate:
            router_logits = (x.to(torch.float32) @ self.gate.weight.t().to(torch.float32))
        else:
            router_logits = self.gate(x)

        topk_weights, topk_indices = self._route(router_logits)
        topk_weights = topk_weights * self.routed_scaling_factor

        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).to(torch.int64)
        # Overwrite each forward (never +=) so gradient checkpointing recompute never double-counts.
        self.last_expert_counts = counts.detach()

        use_npu = (
            self.use_npu_moe
            and _HAS_TORCH_NPU
            and x.device.type == "npu"
            and x.dtype in (torch.bfloat16, torch.float16)
        )
        if use_npu:
            perm_x, row_id_map = torch_npu.npu_moe_token_permute(x, topk_indices.to(torch.int32))
            group_list = torch.cumsum(counts, dim=0)
            wg = self.gate_proj.weight if self.gate_proj.weight.dtype == x.dtype else self.gate_proj.weight.to(x.dtype)
            wu = self.up_proj.weight if self.up_proj.weight.dtype == x.dtype else self.up_proj.weight.to(x.dtype)
            wd = self.down_proj.weight if self.down_proj.weight.dtype == x.dtype else self.down_proj.weight.to(x.dtype)
            gate = NpuGroupedMatmulFunction.apply(perm_x, wg, group_list)
            up = NpuGroupedMatmulFunction.apply(perm_x, wu, group_list)
            if self.limit > 0:
                gate = gate.clamp(max=self.limit)
                up = up.clamp(min=-self.limit, max=self.limit)
            h = self.act_fn(gate) * up
            y_perm = NpuGroupedMatmulFunction.apply(h, wd, group_list)
            out = torch_npu.npu_moe_token_unpermute(
                y_perm, row_id_map, probs=topk_weights.to(y_perm.dtype)
            )
            return out.view(bs, seq, hd)

        out = torch.zeros((x.shape[0], hd), dtype=x.dtype, device=x.device)
        # one-hot[expert, k, token] → for each expert, find which tokens routed to it and at which topk slot.
        expert_mask = F.one_hot(topk_indices, num_classes=self.num_experts).permute(2, 1, 0)
        for e in range(self.num_experts):
            slot_idx, token_idx = torch.where(expert_mask[e])
            if token_idx.numel() == 0:
                continue
            current = x[None, token_idx].reshape(-1, hd)
            expert_out = self._expert_forward(current, e) * topk_weights[token_idx, slot_idx, None]
            out.index_add_(0, token_idx, expert_out.to(x.dtype))
        return out.view(bs, seq, hd)


# ──────────────────────────────────────────────────────────────────────────
# Decoder layer + Model
# ──────────────────────────────────────────────────────────────────────────
class InfixV1DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: InfixV1Config, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = InfixV1Attention(config, layer_idx)

        first_k = getattr(config, "first_k_dense_replace", 0)
        moe_layers = set(range(first_k, config.num_hidden_layers))
        self.is_moe_layer = layer_idx in moe_layers

        def _swiglu_limit(key: str) -> float:
            limits = getattr(config, key, None) or []
            limit = limits[layer_idx] if layer_idx < len(limits) else None
            return 0.0 if limit is None else float(limit)

        if self.is_moe_layer:
            self.moe = InfixV1MoEMLP(config, limit=_swiglu_limit("swiglu_limits"))
            self.share_expert = InfixV1MLP(
                config.hidden_size,
                config.shared_expert_intermediate_size,
                limit=_swiglu_limit("swiglu_limits_shared"),
            )
        else:
            self.mlp = InfixV1MLP(
                config.hidden_size,
                config.intermediate_size,
                limit=_swiglu_limit("swiglu_limits_shared"),
            )

        self.input_layernorm = InfixV1RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = InfixV1RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.attention_type = (
            config.layer_types[layer_idx]
            if 0 <= layer_idx < len(config.layer_types)
            else "full_attention"
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.FloatTensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.is_moe_layer:
            hidden_states = self.moe(hidden_states) + self.share_expert(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@dataclass
class InfixV1CausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    past_key_values: Optional[Cache] = None
    hidden_states: Optional[tuple[torch.FloatTensor]] = None
    attentions: Optional[tuple[torch.FloatTensor]] = None


class InfixV1PreTrainedModel(PreTrainedModel):
    config_class = InfixV1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_flash_attn = True
    _supports_sdpa = False
    _no_split_modules = ["InfixV1DecoderLayer"]
    _keep_in_fp32_modules_strict = ["gate"]

    def _check_and_adjust_attn_implementation(self, attn_implementation, is_init_check=False):
        if attn_implementation is None:
            attn_implementation = "eager"
        if attn_implementation not in ("eager", "flash_attention_3", "npu_fusion_attention"):
            raise ValueError(
                "InfixV1 supports only eager, sink-capable flash_attention_3, and npu_fusion_attention."
            )

        if attn_implementation == "npu_fusion_attention":
            return "npu_fusion_attention"

        implementation = super()._check_and_adjust_attn_implementation(attn_implementation, is_init_check)
        if implementation == "flash_attention_3":
            (flash_forward, flash_varlen_forward, _, _), _ = lazy_import_flash_attention(implementation)
            required = {"s_aux", "window_size"}
            if any(not required.issubset(signature(kernel).parameters) for kernel in (flash_forward, flash_varlen_forward)):
                raise ValueError("InfixV1 FlashAttention 3 requires s_aux and window_size in both kernels. Use eager attention.")
            if implementation not in ALL_MASK_ATTENTION_FUNCTIONS:
                ALL_MASK_ATTENTION_FUNCTIONS.register(implementation, flash_attention_mask)
        return implementation

    def _init_weights(self, module: nn.Module) -> None:
        std = 0.006
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, InfixV1RMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, InfixV1MoELinear):
            module.weight.data.normal_(mean=0.0, std=std)


class InfixV1Model(InfixV1PreTrainedModel):
    def __init__(self, config: InfixV1Config) -> None:
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [InfixV1DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = InfixV1RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # No shared rotary_emb: each Attention builds its own with per-layer
        # head_dim / partial_rotary_factor.
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Exactly one of input_ids / inputs_embeds must be provided.")
        if (
            self.config._attn_implementation == "flash_attention_3"
            and attention_mask is not None
            and attention_mask.ndim != 2
        ):
            raise ValueError("InfixV1 FlashAttention 3 accepts 2D padding masks. Use eager for custom masks.")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if cache_position is None:
            past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen,
                past_seen + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # Build per-attention-type causal masks once and dispatch by layer.attention_type.
        if (
            self.config._attn_implementation == "npu_fusion_attention"
            and attention_mask is None
            and past_key_values is None
        ):
            causal_mask_mapping = {
                "full_attention": None,
                "sliding_attention": None,
            }
        else:
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            saved_impl = self.config._attn_implementation
            if saved_impl == "npu_fusion_attention":
                self.config._attn_implementation = "eager"
            try:
                causal_mask_mapping = {
                    "full_attention": create_causal_mask(**mask_kwargs),
                }
                # Only build the sliding-window mask if any layer actually uses it.
                if any(getattr(l, "attention_type", "full_attention") == "sliding_attention" for l in self.layers):
                    causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
            finally:
                if saved_impl == "npu_fusion_attention":
                    self.config._attn_implementation = saved_impl

        hidden_states = inputs_embeds
        # No shared rotary_emb; Attention builds cos/sin per-layer.
        position_embeddings = None

        for layer in self.layers:
            mask = causal_mask_mapping[layer.attention_type]
            hidden_states = layer(
                hidden_states,
                attention_mask=mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class InfixV1ForCausalLM(InfixV1PreTrainedModel, GenerationMixin):
    _tied_weights_keys = []  # tie_word_embeddings is False by default

    def __init__(self, config: InfixV1Config) -> None:
        super().__init__(config)
        self.model = InfixV1Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    @can_return_tuple
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> InfixV1CausalLMOutputWithPast:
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
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return InfixV1CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
