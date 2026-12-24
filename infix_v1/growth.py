"""InfiGrow progressive model growth operators for InfiX-V1 (single-NPU).

Implements the three core InfiGrow operators from InfiX-V1 (PACE):
  1. Activated-expert expansion (top_k growth, zero new parameters)
  2. Width growth via hot-expert duplication + relative Gaussian symmetry-breaking noise
  3. Depth growth via layer stacking (6L -> 10L preserving 1:3 Full:SWA interleave & trailing FF)
"""
from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn

from .configuration_infix_v1 import InfixV1Config
from .modeling_infix_v1 import (
    InfixV1ForCausalLM,
    InfixV1MoELinear,
    cast_infix_model_dtype,
)
from .presets import _make_layer_types, build_infix_config_dict

LAYER_MAP_6_TO_10 = [0, 1, 2, 3, 4, 1, 2, 3, 4, 5]
STACKED_DEST_LAYERS_6_TO_10 = {5, 6, 7, 8}


def build_stage_config(
    preset_name: str,
    num_layers: int,
    n_routed_experts: int,
    num_experts_per_tok: int,
    attn_implementation: str = "npu_fusion_attention",
) -> InfixV1Config:
    d = build_infix_config_dict(preset_name)
    d["num_hidden_layers"] = int(num_layers)
    d["layer_types"] = _make_layer_types(int(num_layers))
    d["swiglu_limits"] = [0.0] * (int(num_layers) - 3) + [16.0, 16.0, 16.0]
    d["swiglu_limits_shared"] = [0.0] * (int(num_layers) - 1) + [16.0]
    d["n_routed_experts"] = int(n_routed_experts)
    d["num_experts_per_tok"] = int(num_experts_per_tok)
    cfg = InfixV1Config(**d)
    cfg._attn_implementation = attn_implementation
    return cfg


def verify_fp32_guard(model: nn.Module) -> None:
    bad = []
    for name, param in model.named_parameters():
        if (
            name.endswith(".moe.gate.weight")
            or name.endswith(".moe.router_bias")
            or name.endswith(".self_attn.softmax_offset")
        ):
            if param.dtype != torch.float32:
                bad.append((name, str(param.dtype)))
    if bad:
        raise RuntimeError(f"FP32 guard violated for parameters: {bad}")


@torch.no_grad()
def grow_topk(model: InfixV1ForCausalLM, new_top_k: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    old_top_k = int(model.config.num_experts_per_tok)
    assert new_top_k <= int(model.config.n_routed_experts), (
        f"new_top_k={new_top_k} > n_routed_experts={model.config.n_routed_experts}"
    )
    n_updated = 0
    for layer in model.model.layers:
        if getattr(layer, "is_moe_layer", False):
            layer.moe.top_k = int(new_top_k)
            n_updated += 1
    model.config.num_experts_per_tok = int(new_top_k)
    verify_fp32_guard(model)
    return {
        "op": "grow_topk",
        "old_top_k": old_top_k,
        "new_top_k": int(new_top_k),
        "moe_layers_updated": n_updated,
        "growth_wall_s": time.perf_counter() - t0,
    }


def _select_hot_sources(counts: torch.Tensor, add_n: int, old_n: int) -> torch.Tensor:
    if counts.numel() != old_n:
        raise ValueError(f"Expected counts len={old_n}, got {counts.numel()}")
    counts_f = counts.float()
    if add_n <= old_n:
        return torch.topk(counts_f, k=add_n, largest=True, sorted=True).indices.to(torch.long)
    ranked = torch.topk(counts_f, k=old_n, largest=True, sorted=True).indices.to(torch.long)
    reps = (add_n + old_n - 1) // old_n
    return ranked.repeat(reps)[:add_n]


@torch.no_grad()
def _expand_tensor_dim0(
    old_t: torch.Tensor,
    src_indices: torch.Tensor,
    noise_scale: float,
    gen: torch.Generator,
    add_noise: bool,
) -> torch.Tensor:
    old_n = old_t.shape[0]
    add_n = src_indices.shape[0]
    new_shape = (old_n + add_n, *old_t.shape[1:])
    new_t = torch.empty(new_shape, dtype=old_t.dtype, device=old_t.device)
    new_t[:old_n].copy_(old_t)

    dup = old_t.index_select(0, src_indices).clone()
    if add_noise and noise_scale > 0.0:
        parent_std = old_t.index_select(0, src_indices).float().std().clamp_min(1e-8)
        noise = torch.randn(
            dup.shape, dtype=torch.float32, device=old_t.device, generator=gen
        ) * (noise_scale * parent_std)
        dup = (dup.float() + noise).to(old_t.dtype)
    new_t[old_n:].copy_(dup)
    return new_t


@torch.no_grad()
def _expand_opt_triplet(
    entry: tuple[str, nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, float],
    new_param: nn.Parameter,
    src_indices: torch.Tensor,
) -> tuple[str, nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    name, old_p, old_master, old_m, old_v, wd = entry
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

    return (name, new_param, new_master, new_m, new_v, wd)


@torch.no_grad()
def grow_experts(
    model: InfixV1ForCausalLM,
    optimizer,
    new_num_experts: int,
    expert_usage_counts: list[torch.Tensor],
    noise_scale: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    old_num_experts = int(model.config.n_routed_experts)
    add_n = int(new_num_experts) - old_num_experts
    assert add_n > 0, f"new_num_experts={new_num_experts} must exceed old={old_num_experts}"

    moe_layers = [(i, l.moe) for i, l in enumerate(model.model.layers) if getattr(l, "is_moe_layer", False)]
    assert len(expert_usage_counts) == len(moe_layers), (
        f"Expected {len(moe_layers)} count tensors, got {len(expert_usage_counts)}"
    )

    device = next(model.parameters()).device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    use_expand_method = hasattr(optimizer, "expand_param_dim0")
    entry_idx_by_name = {} if use_expand_method else {e[0]: idx for idx, e in enumerate(optimizer.entries)}
    per_layer_hot_summary = []

    for count_i, (layer_idx, moe) in enumerate(moe_layers):
        counts = expert_usage_counts[count_i].to(device)
        src_indices = _select_hot_sources(counts, add_n, old_num_experts)
        per_layer_hot_summary.append({
            "layer_idx": layer_idx,
            "min_count": int(counts.min().item()),
            "max_count": int(counts.max().item()),
            "mean_count": float(counts.float().mean().item()),
            "selected_top5": src_indices[:5].tolist(),
        })

        prefix = f"model.layers.{layer_idx}.moe"

        # 1. Expand router gate [E, H] (FP32)
        old_gate_w = moe.gate.weight
        new_gate = nn.Linear(moe.hidden_size, int(new_num_experts), bias=False).to(
            device=device, dtype=old_gate_w.dtype
        )
        new_gate.weight.data.copy_(
            _expand_tensor_dim0(old_gate_w.data, src_indices, noise_scale, gen, add_noise=True)
        )
        moe.gate = new_gate
        g_name = f"{prefix}.gate.weight"
        if use_expand_method:
            optimizer.expand_param_dim0(g_name, moe.gate.weight, src_indices)
        else:
            g_idx = entry_idx_by_name[g_name]
            optimizer.entries[g_idx] = _expand_opt_triplet(optimizer.entries[g_idx], moe.gate.weight, src_indices)

        # 2. Expand router_bias [E] (FP32, requires_grad=False, exact copy without noise)
        if moe.use_moe_router_bias:
            old_bias = moe.router_bias
            new_bias_data = _expand_tensor_dim0(
                old_bias.data, src_indices, 0.0, gen, add_noise=False
            )
            moe.router_bias = nn.Parameter(new_bias_data.to(torch.float32), requires_grad=False)

        # 3. Expand gate_proj, up_proj, down_proj [E, out, in] (BF16)
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            old_proj = getattr(moe, proj_name)
            _, out_f, in_f = old_proj.weight.shape
            new_proj = InfixV1MoELinear(int(new_num_experts), in_f, out_f).to(
                device=device, dtype=old_proj.weight.dtype
            )
            new_proj.weight.data.copy_(
                _expand_tensor_dim0(old_proj.weight.data, src_indices, noise_scale, gen, add_noise=True)
            )
            setattr(moe, proj_name, new_proj)
            p_name = f"{prefix}.{proj_name}.weight"
            if use_expand_method:
                optimizer.expand_param_dim0(p_name, new_proj.weight, src_indices)
            else:
                p_idx = entry_idx_by_name[p_name]
                optimizer.entries[p_idx] = _expand_opt_triplet(
                    optimizer.entries[p_idx], new_proj.weight, src_indices
                )

        moe.num_experts = int(new_num_experts)
        moe.last_expert_counts = None

    model.config.n_routed_experts = int(new_num_experts)
    cast_infix_model_dtype(model, torch.bfloat16)
    verify_fp32_guard(model)

    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    return {
        "op": "grow_experts",
        "old_num_experts": old_num_experts,
        "new_num_experts": int(new_num_experts),
        "noise_scale": float(noise_scale),
        "noise_mode": "relative_to_parent_std",
        "seed": int(seed),
        "hot_expert_stats": per_layer_hot_summary,
        "growth_wall_s": time.perf_counter() - t0,
    }


@torch.no_grad()
def grow_depth_stack(
    old_model: InfixV1ForCausalLM,
    old_optimizer,
    target_config: InfixV1Config,
    device: torch.device,
) -> tuple[InfixV1ForCausalLM, object, dict[str, Any]]:
    t0 = time.perf_counter()
    old_layers = int(old_model.config.num_hidden_layers)
    new_layers = int(target_config.num_hidden_layers)
    assert old_layers == 6 and new_layers == 10, f"Only 6L->10L stacking supported, got {old_layers}->{new_layers}"
    layer_map = list(LAYER_MAP_6_TO_10)

    old_state = old_optimizer.export_state_by_name()
    old_step_count = int(old_optimizer.step_count)
    use_clone_method = hasattr(old_optimizer, "clone_from_migrated_state")
    opt_cls = type(old_optimizer)
    opt_lr = float(old_optimizer.lr)
    opt_betas = (float(old_optimizer.beta1), float(old_optimizer.beta2))
    opt_eps = float(old_optimizer.eps)
    opt_wd = float(old_optimizer.weight_decay)

    new_model = InfixV1ForCausalLM(target_config)
    cast_infix_model_dtype(new_model, torch.bfloat16)
    new_model.to(device)
    new_model.train()

    old_params = dict(old_model.named_parameters())
    new_params = dict(new_model.named_parameters())

    for key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        assert old_params[key].shape == new_params[key].shape, f"Shape mismatch on {key}"
        new_params[key].data.copy_(old_params[key].data)

    for dst_idx, src_idx in enumerate(layer_map):
        old_l = old_model.model.layers[src_idx]
        new_l = new_model.model.layers[dst_idx]
        assert old_l.attention_type == new_l.attention_type, (
            f"Attention type mismatch dst={dst_idx} ({new_l.attention_type}) vs src={src_idx} ({old_l.attention_type})"
        )
        assert old_l.is_moe_layer == new_l.is_moe_layer, (
            f"MoE flag mismatch dst={dst_idx} vs src={src_idx}"
        )
        old_lp = dict(old_l.named_parameters())
        new_lp = dict(new_l.named_parameters())
        assert set(old_lp.keys()) == set(new_lp.keys()), f"Param key mismatch dst={dst_idx} vs src={src_idx}"
        for sub_name, new_p in new_lp.items():
            old_p = old_lp[sub_name]
            assert old_p.shape == new_p.shape, (
                f"Shape mismatch layer {dst_idx}.{sub_name}: {new_p.shape} vs {old_p.shape}"
            )
            new_p.data.copy_(old_p.data)

    def _migrate_item(item: tuple, param: nn.Parameter, is_stacked: bool) -> tuple:
        if item[0] == "muon":
            _, old_master, old_buf = item
            if is_stacked:
                return ("muon", param.detach().float().clone(), torch.zeros_like(old_buf))
            return ("muon", old_master.clone(), old_buf.clone())
        if item[0] == "adamw":
            _, old_master, old_m, old_v = item
            if is_stacked:
                return ("adamw", param.detach().float().clone(), torch.zeros_like(old_m), old_v.clone())
            return ("adamw", old_master.clone(), old_m.clone(), old_v.clone())
        # Legacy untagged 3-tuple (master, m, v)
        old_master, old_m, old_v = item
        if is_stacked:
            return (param.detach().float().clone(), torch.zeros_like(old_m), old_v.clone())
        return (old_master.clone(), old_m.clone(), old_v.clone())

    migrated_state: dict[str, tuple] = {}
    for key in ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"):
        migrated_state[key] = _migrate_item(old_state[key], new_params[key], is_stacked=False)

    for dst_idx, src_idx in enumerate(layer_map):
        is_stacked = dst_idx in STACKED_DEST_LAYERS_6_TO_10
        old_prefix = f"model.layers.{src_idx}."
        new_prefix = f"model.layers.{dst_idx}."
        for name, param in new_params.items():
            if not name.startswith(new_prefix) or not param.requires_grad:
                continue
            sub = name[len(new_prefix):]
            old_name = old_prefix + sub
            migrated_state[name] = _migrate_item(old_state[old_name], param, is_stacked=is_stacked)

    cast_infix_model_dtype(new_model, torch.bfloat16)
    verify_fp32_guard(new_model)

    old_opt_template = old_optimizer if use_clone_method else None
    del old_state, old_params, old_model, old_optimizer
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    if use_clone_method:
        new_optimizer = old_opt_template.clone_from_migrated_state(
            new_model.named_parameters(),
            migrated_state,
            step_count=old_step_count,
        )
        del old_opt_template
    else:
        new_optimizer = opt_cls.from_migrated_state(
            new_model.named_parameters(),
            migrated_state,
            step_count=old_step_count,
            lr=opt_lr,
            betas=opt_betas,
            eps=opt_eps,
            weight_decay=opt_wd,
        )
    del migrated_state
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    return (
        new_model,
        new_optimizer,
        {
            "op": "grow_depth_stack",
            "old_num_layers": old_layers,
            "new_num_layers": new_layers,
            "layer_map": layer_map,
            "stacked_dest_layers": sorted(STACKED_DEST_LAYERS_6_TO_10),
            "growth_wall_s": time.perf_counter() - t0,
        },
    )

