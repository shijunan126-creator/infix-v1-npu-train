#!/usr/bin/env python3
"""Comprehensive NPU verification suite for InfiX-V1 architecture variants (Tests 1-5)."""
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
    EngramModule,
    apply_arch_variants,
    build_canonical_vocab_lut,
    collect_arch_telemetry,
    count_arch_params,
    grow_depth_stack_patched,
    grow_experts_patched,
    set_loop_repeats,
    verify_arch_fp32_guard,
)
from infix_v1.fast_npu import (
    FastBF16MasterMuon,
    FastNPUConfig,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config, grow_topk
from infix_v1.triton_kernels import TritonClampedSwiGLU

TOK_DIR = "/mnt/workspace/infix-v1-base-meta"


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def test_1_triton_cswiglu(device: torch.device) -> None:
    print("\n=== TEST 1: TritonClampedSwiGLU (910C UB fix) ===", flush=True)
    for name, half_d in [("s10", 256), ("md", 384), ("mini", 512)]:
        torch.manual_seed(0)
        gu = torch.randn(512, 2 * half_d, device=device, dtype=torch.bfloat16, requires_grad=True)
        gu_ref = gu.detach().float().clone().requires_grad_(True)
        lim = 16.0

        y = TritonClampedSwiGLU.apply(gu, lim)
        g_up = torch.randn_like(y)
        y.backward(g_up)

        gr = gu_ref[:, :half_d].clamp(max=lim)
        ur = gu_ref[:, half_d:].clamp(min=-lim, max=lim)
        y_ref = F.silu(gr) * ur
        y_ref.backward(g_up.float())

        c_fwd = _cos(y, y_ref)
        c_bwd = _cos(gu.grad, gu_ref.grad)
        print(f"  [{name}] half_d={half_d}: cos_fwd={c_fwd:.6f} cos_bwd={c_bwd:.6f}", flush=True)
        assert c_fwd > 0.9999 and c_bwd > 0.9999, f"TritonClampedSwiGLU parity failed on {name}"
    print("  PASS", flush=True)


def _make_model(preset, num_layers, n_routed, top_k, arch_cfg, device, seed=42):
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


def test_2_mhc(device: torch.device) -> None:
    print("\n=== TEST 2: mHC correctness, Sinkhorn error & 10-step train ===", flush=True)
    m_base, _, _ = _make_model("s10", 10, 64, 4, ArchConfig(), device, seed=123)
    m_mhc, opt_mhc, _ = _make_model("s10", 10, 64, 4, ArchConfig(use_mhc=True, mhc_n=4, mhc_sinkhorn_iters=10), device, seed=123)
    verify_arch_fp32_guard(m_mhc)

    # Check step-0 parity (same base weights)
    m_base.eval()
    m_mhc.eval()
    x = torch.randint(0, 1000, (2, 128), device=device)
    y = torch.randint(0, 1000, (2, 128), device=device)
    with torch.no_grad():
        h_base = m_base.model(input_ids=x).last_hidden_state
        h_mhc = m_mhc.model(input_ids=x).last_hidden_state
    c0 = _cos(h_base, h_mhc)
    tel = collect_arch_telemetry(m_mhc)
    print(f"  step-0 hidden cos(base, mhc)={c0:.5f}, diag_mean={tel['mhc_diag_mean']:.4f}, sk_err_max={tel['mhc_sk_err_max']:.2e}", flush=True)
    assert tel["mhc_sk_err_max"] < 1e-3, f"Sinkhorn error too high: {tel['mhc_sk_err_max']}"
    assert c0 > 0.85, f"Step-0 mHC output diverges too far from base: cos={c0}"
    del m_base

    # Check grads on all mhc params + 10-step train loss drop
    m_mhc.train()
    losses = []
    for st in range(10):
        opt_mhc.zero_grad()
        out = m_mhc(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        if st == 0:
            bad_g = []
            for n, p in m_mhc.named_parameters():
                if ".mhc_" in n:
                    if p.grad is None or not torch.isfinite(p.grad).all():
                        bad_g.append(n)
            assert not bad_g, f"Bad mHC grads: {bad_g}"
            # Verify mhc params are in AdamW, NOT Muon
            muon_mhc = [n for n, *_ in opt_mhc.muon_entries if ".mhc_" in n]
            slab_mhc = [k[0] for ks in opt_mhc._muon_slab_keys for k in ks if ".mhc_" in k[0]]
            assert not muon_mhc and not slab_mhc, "mHC params leaked into Muon!"
        opt_mhc.clip_grad_norm_(1.0)
        opt_mhc.step()
        losses.append(float(out.loss.item()))
    print(f"  10-step mHC loss: {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    assert math.isfinite(losses[-1]) and losses[-1] < losses[0], "mHC loss did not decrease"
    del m_mhc, opt_mhc
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_3_engram(device: torch.device) -> None:
    print("\n=== TEST 3: Engram causality, LUT, AdamW lr_mult & 10-step train ===", flush=True)
    lut, n_canon = build_canonical_vocab_lut(TOK_DIR, 129280)
    print(f"  canon LUT built: 129,280 -> {n_canon:,} canonical IDs", flush=True)

    # Strict causality test on standalone EngramModule
    eng = EngramModule(768, 129280, lut).to(device=device, dtype=torch.bfloat16)
    torch.nn.init.normal_(eng.conv.weight, mean=0.0, std=0.05)  # make conv non-zero to stress-test causality!
    ids1 = torch.randint(0, 129280, (2, 64), device=device)
    ids2 = ids1.clone()
    t_cut = 31
    ids2[:, t_cut + 1 :] = (ids2[:, t_cut + 1 :] + 777) % 129280
    h = torch.randn(2, 64, 768, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        o1 = eng(h, ids1)
        o2 = eng(h, ids2)
        diff_prefix = float((o1[:, : t_cut + 1] - o2[:, : t_cut + 1]).abs().max().item())
        diff_suffix = float((o1[:, t_cut + 1 :] - o2[:, t_cut + 1 :]).abs().max().item())
    print(f"  strict causality: max_diff(<= {t_cut})={diff_prefix:.6f}, max_diff(> {t_cut})={diff_suffix:.6f}", flush=True)
    assert diff_prefix == 0.0, f"CAUSALITY VIOLATION: diff_prefix={diff_prefix}"
    assert diff_suffix > 0.0, "Suffix change had zero effect on Engram output!"
    del eng

    # Model integration + optimizer routing check + 10-step train
    acfg = ArchConfig(use_engram=True, engram_lr_mult=3.0)
    m, opt, _ = _make_model("s10", 10, 64, 4, acfg, device, seed=7)
    verify_arch_fp32_guard(m)
    psum = opt.param_group_summary()
    print(f"  opt summary: engram_tbl={psum['adamw_engram_table_params']:,} lr_mult={psum['engram_lr_mult']} tables={psum['engram_table_names']}", flush=True)
    assert len(psum["engram_table_names"]) == 2
    assert psum["adamw_engram_table_params"] > 40_000_000
    for name, _, _, _, _, wd, lrm in opt.adamw_entries:
        if "engram" in name and "table" in name:
            assert wd == 0.0 and lrm == 3.0, f"Bad table hyperparams on {name}: wd={wd} lrm={lrm}"

    muon_bad = [n for n, *_ in opt.muon_entries if "engram" in n and ("table" in n or "conv" in n)]
    slab_bad = [k[0] for ks in opt._muon_slab_keys for k in ks if "engram" in k[0] and ("table" in k[0] or "conv" in k[0])]
    assert not muon_bad and not slab_bad, "Engram table/conv leaked into Muon!"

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
    print(f"  10-step Engram loss: {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
    assert math.isfinite(losses[-1]) and losses[-1] < losses[0]
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_4_loop(device: torch.device) -> None:
    print("\n=== TEST 4: Loop-Iso active params & Loop-Growth R:1->2 ===", flush=True)
    m_base, _, _ = _make_model("s10", 10, 64, 4, ArchConfig(), device, seed=1)
    p_base = count_arch_params(m_base)
    del m_base

    m_iso, _, _ = _make_model("s10", 6, 64, 4, ArchConfig(loop_mode="iso_r2", loop_repeats=2), device, seed=1)
    p_iso = count_arch_params(m_iso)
    print(f"  base active={p_base['active_non_embed']:,} vs loop_iso active={p_iso['active_non_embed']:,} (uniq={p_iso['total_params']:,})", flush=True)
    assert p_base["active_non_embed"] == p_iso["active_non_embed"], "Loop-Iso active params do not match static 10L!"
    del m_iso

    m_lg, opt_lg, _ = _make_model("s10", 6, 64, 4, ArchConfig(loop_mode="grow_r1_to_r2", loop_repeats=1), device, seed=1)
    x = torch.randint(0, 1000, (2, 128), device=device)
    y = torch.randint(0, 1000, (2, 128), device=device)
    # 3 steps at R=1
    for _ in range(3):
        opt_lg.zero_grad()
        out = m_lg(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        opt_lg.clip_grad_norm_(1.0)
        opt_lg.step()
    # Expand R: 1 -> 2
    ev = set_loop_repeats(m_lg, 2)
    p_after = count_arch_params(m_lg)
    assert p_after["loop_repeats"] == 2 and p_after["effective_layers"] == 10
    assert p_after["active_non_embed"] == p_base["active_non_embed"]
    losses = []
    for _ in range(5):
        opt_lg.zero_grad()
        out = m_lg(input_ids=x, labels=y, use_cache=False)
        out.loss.backward()
        opt_lg.clip_grad_norm_(1.0)
        opt_lg.step()
        losses.append(float(out.loss.item()))
        # simulate per-loop bias update
        with torch.no_grad():
            for l_i in range(1, 5):
                moe = m_lg.model.layers[l_i].moe
                for r in range(2):
                    c = moe._loop_expert_counts[r]
                    assert c is not None
                    moe.router_bias_per_loop[r].add_(0.002 * torch.sign(c.float().mean() - c.float()))
    print(f"  Loop-Growth R=1->2 ({ev}): 5-step loss={losses[0]:.4f}->{losses[-1]:.4f}", flush=True)
    assert all(math.isfinite(v) for v in losses)
    del m_lg, opt_lg
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def test_5_infigrow_combo(device: torch.device) -> None:
    print("\n=== TEST 5: InfiGrow patched + FastBF16MasterMuon + mHC + Engram ===", flush=True)
    acfg = ArchConfig(use_mhc=True, mhc_n=4, mhc_sinkhorn_iters=10, use_engram=True, engram_lr_mult=3.0)
    m, opt, fast_cfg = _make_model("s10", 6, 32, 2, acfg, device, seed=9)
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
    # G1: top_k 2 -> 4
    grow_topk(m, 4)
    l2 = _step()
    # G2: experts 32 -> 64
    counts = [l.moe.last_expert_counts.clone() for l in m.model.layers if l.is_moe_layer]
    grow_experts_patched(m, opt, 64, counts, noise_scale=0.01, seed=42)
    l3 = _step()
    # G3: depth 6L -> 10L
    t_cfg = build_stage_config("s10", 10, 64, 4, attn_implementation="npu_fusion_attention")
    m, opt, ev3 = grow_depth_stack_patched(m, opt, t_cfg, fast_cfg, acfg, device)
    p_final = count_arch_params(m)
    l4 = _step()
    l5 = _step()
    print(f"  Combo InfiGrow losses: S1={l1:.4f} -> G1={l2:.4f} -> G2={l3:.4f} -> G3={l4:.4f} -> S4={l5:.4f}", flush=True)
    print(f"  Final Combo params: tot={p_final['total_params']:,} act={p_final['active_non_embed']:,} sites={m.model._engram_sites}", flush=True)
    assert all(math.isfinite(v) for v in (l1, l2, l3, l4, l5))
    assert p_final["physical_layers"] == 10 and list(m.model._engram_sites) == [1, 5]
    del m, opt
    torch.npu.empty_cache()
    print("  PASS", flush=True)


def main() -> None:
    device = torch.device("npu:0")
    test_1_triton_cswiglu(device)
    test_2_mhc(device)
    test_3_engram(device)
    test_4_loop(device)
    test_5_infigrow_combo(device)
    print("\nALL 5 ARCHITECTURE VERIFICATION TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
