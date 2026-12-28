#!/usr/bin/env python3
"""NPU verification suite for Phase 3A frontier architecture variants (Tests 1-5)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype
from infix_v1.arch_variants import (
    ArchConfig,
    CanonLayer,
    apply_arch_variants,
    collect_arch_telemetry,
    count_arch_params,
    grow_depth_stack_patched,
    grow_experts_patched,
    verify_arch_fp32_guard,
)
from infix_v1.fast_npu import (
    FastBF16MasterMuon,
    FastNPUConfig,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config, grow_topk
from scripts.train_arch_ablation_npu import _compute_n_act_for_stage

TOK_DIR = "/mnt/workspace/infix-v1-base-meta"


def _make(preset, num_layers, n_routed, top_k, arch_cfg, device, seed=42):
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    cfg = build_stage_config(preset, num_layers, n_routed, top_k, attn_implementation="npu_fusion_attention")
    m = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(m, torch.bfloat16)
    m.to(device)
    fast_cfg = FastNPUConfig(
        use_triton_cswiglu=True, preshift_labels=True,
        use_mxfp8_linear=False, use_mxfp8_lm_head=False, use_mxfp8_moe=False,
        z_loss_weight=1e-4,
    )
    patch_infix_fast_npu(m, fast_cfg)
    apply_arch_variants(m, arch_cfg, tokenizer_dir=TOK_DIR)
    opt = FastBF16MasterMuon(
        m.named_parameters(), lr=4.2e-4, momentum=0.95, ns_steps=5,
        weight_decay=0.1, bf16_buf=True, engram_lr_mult=arch_cfg.engram_lr_mult,
        qkv_sizes_map=extract_qkv_sizes_map(m),
    )
    return m, opt, fast_cfg


def test_1_attnres(device):
    print("\n=== TEST 1: Block AttnRes ===", flush=True)
    acfg = ArchConfig(use_attnres=True, attnres_block_size=2)
    m, opt, _ = _make("s10", 10, 64, 4, acfg, device)
    verify_arch_fp32_guard(m)
    ps = count_arch_params(m)
    n_calc = _compute_n_act_for_stage("s10", 10, 64, 4, acfg, 1)
    print(f"  n_act actual={ps['active_non_embed']:,} calc={n_calc:,} attnres_p={ps['attnres_params']:,}", flush=True)
    assert ps["active_non_embed"] == n_calc, f"Mismatch {ps['active_non_embed']} != {n_calc}"
    # Verify w_q in AdamW, not Muon
    assert not [n for n, *_ in opt.muon_entries if "attn_res" in n]
    assert not [k[0] for ks in opt._muon_slab_keys for k in ks if "attn_res" in k[0]]

    x = torch.randint(0, 1000, (2, 128), device=device)
    y = torch.randint(0, 1000, (2, 128), device=device)
    losses = []
    for st in range(10):
        opt.zero_grad()
        out = m(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        if st == 0:
            tel = collect_arch_telemetry(m)
            print(f"  step-0 ar_last_w={tel.get('ar_last_w', -1):.4f}", flush=True)
        opt.clip_grad_norm_(1.0)
        opt.step()
        losses.append(float(out.loss.item()))
    print(f"  10-step loss: {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    assert math.isfinite(losses[-1]) and losses[-1] < losses[0]
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_2_gated_attn(device):
    print("\n=== TEST 2: Gated Attention (headwise) ===", flush=True)
    acfg = ArchConfig(gated_attn_mode="headwise")
    m, opt, _ = _make("s10", 10, 64, 4, acfg, device)
    verify_arch_fp32_guard(m)
    ps = count_arch_params(m)
    n_calc = _compute_n_act_for_stage("s10", 10, 64, 4, acfg, 1)
    print(f"  n_act actual={ps['active_non_embed']:,} calc={n_calc:,}", flush=True)
    assert ps["active_non_embed"] == n_calc
    assert not [n for n, *_ in opt.muon_entries if ".g_proj." in n]
    assert not [k[0] for ks in opt._muon_slab_keys for k in ks if ".g_proj." in k[0]]

    x = torch.randint(0, 1000, (2, 128), device=device)
    y = torch.randint(0, 1000, (2, 128), device=device)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        out = m(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        losses.append(float(out.loss.item()))
    tel = collect_arch_telemetry(m)
    print(f"  10-step loss: {losses[0]:.4f} -> {losses[-1]:.4f}, attn_g={tel.get('attn_gate_mean', -1):.4f}", flush=True)
    assert math.isfinite(losses[-1]) and losses[-1] < losses[0]
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_3_canon_vres(device):
    print("\n=== TEST 3: Canon-A/C strict causality + Value Residual ===", flush=True)
    c = CanonLayer(768, kernel_size=4).to(device=device, dtype=torch.bfloat16)
    torch.nn.init.normal_(c.conv.weight, 0.0, 0.05)
    h1 = torch.randn(2, 64, 768, device=device, dtype=torch.bfloat16)
    h2 = h1.clone()
    h2[:, 32:] = torch.randn_like(h2[:, 32:])
    with torch.no_grad():
        o1, o2 = c(h1), c(h2)
        dp = float((o1[:, :32] - o2[:, :32]).abs().max().item())
        ds = float((o1[:, 32:] - o2[:, 32:]).abs().max().item())
    print(f"  Canon strict causality: max_diff(<32)={dp:.6f}, max_diff(>=32)={ds:.6f}", flush=True)
    assert dp == 0.0 and ds > 0.0
    del c

    acfg = ArchConfig(use_canon=True, canon_kernel=4, use_value_res=True)
    m, opt, _ = _make("s10", 10, 64, 4, acfg, device)
    verify_arch_fp32_guard(m)
    ps = count_arch_params(m)
    n_calc = _compute_n_act_for_stage("s10", 10, 64, 4, acfg, 1)
    print(f"  n_act actual={ps['active_non_embed']:,} calc={n_calc:,} canon_p={ps['canon_params']:,} vres_p={ps['vres_params']:,}", flush=True)
    assert ps["active_non_embed"] == n_calc
    assert not [n for n, *_ in opt.muon_entries if ".canon_" in n or "vres_logit" in n]

    x = torch.randint(0, 1000, (2, 128), device=device)
    y = torch.randint(0, 1000, (2, 128), device=device)
    losses = []
    for _ in range(10):
        opt.zero_grad()
        out = m(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        losses.append(float(out.loss.item()))
    tel = collect_arch_telemetry(m)
    print(f"  10-step loss: {losses[0]:.4f} -> {losses[-1]:.4f}, vres_lam={tel.get('vres_lam_mean', -1):.4f}", flush=True)
    assert math.isfinite(losses[-1]) and losses[-1] < losses[0]
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_4_mtp(device):
    print("\n=== TEST 4: Sequential MTP (depth=1, k=2) ===", flush=True)
    acfg = ArchConfig(use_mtp=True, mtp_loss_weight=0.3)
    m, opt, _ = _make("s10", 10, 64, 4, acfg, device)
    verify_arch_fp32_guard(m)
    ps = count_arch_params(m)
    n_calc = _compute_n_act_for_stage("s10", 10, 64, 4, acfg, 1)
    print(f"  n_act actual={ps['active_non_embed']:,} calc={n_calc:,} mtp_p={ps['mtp_params']:,}", flush=True)
    assert ps["active_non_embed"] == n_calc

    x = torch.randint(0, 1000, (2, 128), device=device)
    y1 = torch.randint(0, 1000, (2, 128), device=device)
    y2 = torch.randint(0, 1000, (2, 128), device=device)
    losses, mtp_ls = [], []
    for _ in range(10):
        opt.zero_grad()
        out = m(input_ids=x, labels=y1, labels_mtp=y2, use_cache=False)
        out.loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        losses.append(float(m._last_ce_loss.item()))
        mtp_ls.append(float(m._last_mtp_ce_loss.item()))
    # Eval must skip MTP
    m.eval()
    with torch.no_grad():
        ev = m(input_ids=x, labels=y1, use_cache=False)
        assert getattr(m, "_last_mtp_ce_loss", None) is None
        assert math.isfinite(float(ev.loss.item()))
    print(f"  10-step NTP: {losses[0]:.4f}->{losses[-1]:.4f}, MTP: {mtp_ls[0]:.4f}->{mtp_ls[-1]:.4f}", flush=True)
    assert losses[-1] < losses[0] and mtp_ls[-1] < mtp_ls[0]
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_5_grand_combo_infigrow(device):
    print("\n=== TEST 5: Grand Combo (Block AttnRes + GatedAttn + Canon + VRes + Engram + InfiGrow) ===", flush=True)
    acfg = ArchConfig(
        use_attnres=True, attnres_block_size=2,
        gated_attn_mode="headwise",
        use_canon=True, canon_kernel=4,
        use_value_res=True,
        use_engram=True, engram_lr_mult=3.0,
    )
    m, opt, fast_cfg = _make("s10", 6, 32, 2, acfg, device)
    assert count_arch_params(m)["active_non_embed"] == _compute_n_act_for_stage("s10", 6, 32, 2, acfg, 1)

    x = torch.randint(0, 1000, (2, 128), device=device)
    y = torch.randint(0, 1000, (2, 128), device=device)

    def _step():
        opt.zero_grad()
        out = m(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        return float(out.loss.item())

    l1 = _step()
    grow_topk(m, 4)
    l2 = _step()
    counts = [l.moe.last_expert_counts.clone() for l in m.model.layers if l.is_moe_layer]
    grow_experts_patched(m, opt, 64, counts, noise_scale=0.01, seed=42)
    l3 = _step()
    t_cfg = build_stage_config("s10", 10, 64, 4, attn_implementation="npu_fusion_attention")
    m, opt, _ = grow_depth_stack_patched(m, opt, t_cfg, fast_cfg, acfg, device)
    ps = count_arch_params(m)
    assert ps["active_non_embed"] == _compute_n_act_for_stage("s10", 10, 64, 4, acfg, 1)
    l4 = _step()
    l5 = _step()
    print(f"  Grand Combo losses: S1={l1:.4f} -> G1={l2:.4f} -> G2={l3:.4f} -> G3={l4:.4f} -> S4={l5:.4f}", flush=True)
    assert all(math.isfinite(v) for v in (l1, l2, l3, l4, l5))
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def main():
    dev = torch.device("npu:0")
    test_1_attnres(dev)
    test_2_gated_attn(dev)
    test_3_canon_vres(dev)
    test_4_mtp(dev)
    test_5_grand_combo_infigrow(dev)
    print("\nALL 5 FRONTIER ARCHITECTURE VERIFICATION TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
