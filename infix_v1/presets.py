"""InfiX-V1 5-point scaling ladder preserving 100% of InfiX-V1 architectural invariants.

Every preset keeps:
  - 1:3 Full:SWA attention interleave + trailing double Full attention
  - first_k_dense_replace = 1 (Layer 0 dense MLP, Layers 1..L-1 MoE + shared expert)
  - Full head_dim=128 / v_head_dim=128 vs SWA swa_head_dim=192 / swa_v_head_dim=128
  - SWA Q-head ratio 1.25x Full, SWA KV-head ratio 2.0x Full, sliding_window=512
  - partial_rotary_factor=0.5 (Full) / 0.334 (SWA) -> rotary_dim=64 on every layer
  - rope_theta=1e7 (Full) / 5e4 (SWA), rope_fp32=True
  - qk_layernorm=True, softmax_type="learnable" (per-head sink)
  - n_routed_experts=64, num_experts_per_tok=4, sigmoid routing, norm_topk_prob=True,
    routed_scaling_factor=2.0, use_moe_router_bias=True, need_fp32_gate=True
  - shared_expert_intermediate_size == moe_intermediate_size
  - Trailing 3 layers swiglu_limits=16.0, trailing 1 layer swiglu_limits_shared=16.0
  - Untied embeddings with vocab_size=129280
"""
from __future__ import annotations

from typing import Any

from .configuration_infix_v1 import InfixV1Config


def _make_layer_types(num_layers: int) -> list[str]:
    if num_layers == 6:
        return [
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "full_attention",
        ]
    if num_layers == 10:
        return [
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
            "full_attention",
        ]
    raise ValueError(f"Unsupported num_layers for InfiX-V1 interleave: {num_layers}")


SCALING_PRESETS: dict[str, dict[str, Any]] = {
    "xs": {
        "num_hidden_layers": 6,
        "hidden_size": 512,
        "intermediate_size": 1792,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "swa_num_attention_heads": 10,
        "swa_num_key_value_heads": 2,
        "moe_intermediate_size": 192,
        "shared_expert_intermediate_size": 192,
        "default_lr": 5.2e-4,
        "default_mbs": 4,
        "default_ga": 4,
    },
    "sm": {
        "num_hidden_layers": 6,
        "hidden_size": 768,
        "intermediate_size": 2816,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "swa_num_attention_heads": 10,
        "swa_num_key_value_heads": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "default_lr": 4.2e-4,
        "default_mbs": 4,
        "default_ga": 4,
    },
    "xs10": {
        "num_hidden_layers": 10,
        "hidden_size": 512,
        "intermediate_size": 1792,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "swa_num_attention_heads": 10,
        "swa_num_key_value_heads": 2,
        "moe_intermediate_size": 192,
        "shared_expert_intermediate_size": 192,
        "default_lr": 5.2e-4,
        "default_mbs": 4,
        "default_ga": 4,
    },
    "s10": {
        "num_hidden_layers": 10,
        "hidden_size": 768,
        "intermediate_size": 2816,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "swa_num_attention_heads": 10,
        "swa_num_key_value_heads": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "default_lr": 4.2e-4,
        "default_mbs": 4,
        "default_ga": 4,
    },
    "md": {
        "num_hidden_layers": 10,
        "hidden_size": 1024,
        "intermediate_size": 3840,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "swa_num_attention_heads": 20,
        "swa_num_key_value_heads": 4,
        "moe_intermediate_size": 384,
        "shared_expert_intermediate_size": 384,
        "default_lr": 3.7e-4,
        "default_mbs": 4,
        "default_ga": 4,
    },
    "mini": {
        "num_hidden_layers": 10,
        "hidden_size": 1536,
        "intermediate_size": 5632,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "swa_num_attention_heads": 20,
        "swa_num_key_value_heads": 4,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "default_lr": 3.0e-4,
        "default_mbs": 4,
        "default_ga": 4,
    },
}

PRESET_ORDER = ["xs", "sm", "xs10", "s10", "md", "mini"]
ISO_10L_PRESETS = ["xs10", "s10", "md", "mini"]
CONTROL_6L_PRESETS = ["xs", "sm"]


def get_preset(name: str) -> dict[str, Any]:
    if name not in SCALING_PRESETS:
        raise KeyError(f"Unknown preset {name!r}; choose from {list(SCALING_PRESETS)}")
    return dict(SCALING_PRESETS[name])


def build_infix_config_dict(preset_name: str) -> dict[str, Any]:
    p = get_preset(preset_name)
    num_layers = p["num_hidden_layers"]
    swiglu_limits = [0.0] * (num_layers - 3) + [16.0, 16.0, 16.0]
    swiglu_limits_shared = [0.0] * (num_layers - 1) + [16.0]

    return {
        "architectures": ["InfixV1ForCausalLM"],
        "model_type": "infix_v1",
        "torch_dtype": "bfloat16",
        "transformers_version": "4.56.2",
        "hidden_size": p["hidden_size"],
        "intermediate_size": p["intermediate_size"],
        "num_attention_heads": p["num_attention_heads"],
        "num_key_value_heads": p["num_key_value_heads"],
        "swa_num_attention_heads": p["swa_num_attention_heads"],
        "swa_num_key_value_heads": p["swa_num_key_value_heads"],
        "head_dim": 128,
        "v_head_dim": 128,
        "swa_head_dim": 192,
        "swa_v_head_dim": 128,
        "partial_rotary_factor": 0.5,
        "swa_partial_rotary_factor": 0.334,
        "num_hidden_layers": num_layers,
        "max_position_embeddings": 262144,
        "vocab_size": 129280,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000000.0,
        "swa_rope_theta": 50000.0,
        "n_routed_experts": 64,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": p["moe_intermediate_size"],
        "shared_expert_intermediate_size": p["shared_expert_intermediate_size"],
        "first_k_dense_replace": 1,
        "norm_topk_prob": True,
        "scoring_func": "sigmoid",
        "routed_scaling_factor": 2.0,
        "use_moe_router_bias": True,
        "need_fp32_gate": True,
        "rope_fp32": True,
        "moe_router_weight_fp32": True,
        "layer_types": _make_layer_types(num_layers),
        "sliding_window": 512,
        "qk_layernorm": True,
        "softmax_type": "learnable",
        "tie_word_embeddings": False,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "swiglu_limits": swiglu_limits,
        "swiglu_limits_shared": swiglu_limits_shared,
        "auto_map": {
            "AutoConfig": "configuration_infix_v1.InfixV1Config",
            "AutoModelForCausalLM": "modeling_infix_v1.InfixV1ForCausalLM",
        },
    }


def build_infix_config(preset_name: str, attn_implementation: str = "npu_fusion_attention") -> InfixV1Config:
    cfg = InfixV1Config(**build_infix_config_dict(preset_name))
    cfg._attn_implementation = attn_implementation
    return cfg


def count_infix_params(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    embed = model.model.embed_tokens.weight.numel()
    lm_head = model.lm_head.weight.numel()
    norm = sum(p.numel() for p in model.model.norm.parameters())

    dense_mlp = 0
    moe_routed = 0
    moe_gate = 0
    moe_shared = 0
    full_attn = 0
    swa_attn = 0
    layer_norms = 0

    for layer in model.model.layers:
        layer_norms += sum(p.numel() for p in layer.input_layernorm.parameters())
        layer_norms += sum(p.numel() for p in layer.post_attention_layernorm.parameters())
        attn_p = sum(p.numel() for p in layer.self_attn.parameters())
        if layer.attention_type == "sliding_attention":
            swa_attn += attn_p
        else:
            full_attn += attn_p
        if layer.is_moe_layer:
            moe_gate += layer.moe.gate.weight.numel()
            if getattr(layer.moe, "router_bias", None) is not None:
                moe_gate += layer.moe.router_bias.numel()
            moe_routed += (
                layer.moe.gate_proj.weight.numel()
                + layer.moe.up_proj.weight.numel()
                + layer.moe.down_proj.weight.numel()
            )
            moe_shared += sum(p.numel() for p in layer.share_expert.parameters())
        else:
            dense_mlp += sum(p.numel() for p in layer.mlp.parameters())

    cfg = model.config
    num_moe_layers = sum(1 for l in model.model.layers if l.is_moe_layer)
    active_routed = moe_routed * cfg.num_experts_per_tok // cfg.n_routed_experts
    active_non_embed = full_attn + swa_attn + layer_norms + norm + dense_mlp + moe_gate + moe_shared + active_routed
    active_total = active_non_embed + embed + lm_head

    return {
        "total": total,
        "non_embed": total - embed - lm_head,
        "active_non_embed": active_non_embed,
        "active_total": active_total,
        "embed_tokens": embed,
        "lm_head": lm_head,
        "full_attn": full_attn,
        "swa_attn": swa_attn,
        "dense_mlp": dense_mlp,
        "moe_routed_total": moe_routed,
        "moe_routed_active": active_routed,
        "moe_gate_and_bias": moe_gate,
        "moe_shared": moe_shared,
        "norms": layer_norms + norm,
        "num_moe_layers": num_moe_layers,
    }
