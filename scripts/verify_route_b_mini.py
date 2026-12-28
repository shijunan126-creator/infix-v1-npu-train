#!/usr/bin/env python3
"""Route B verification suite for InfiX-V1 mini (1.96B) grand_max across A3 & A5.

Modes:
  unit        - Verify active G7 Triton kernels at mini dims (B=4, S=2048, C=1536, D=6144).
  bench_a3    - Pure BF16 throughput & peak HBM bench on A3 (S1/S2/S3 + S4 probe).
  bench_a5    - Throughput & peak HBM bench on A5 (S1..S4, G7 mxfp8_hid vs BF16 vs eager).
  ddp_a3      - 2-die HCCL explicit-bucketed DDP test across S1->G1->S2->G2->S3 on A3.
  handoff_a5  - S3 save/reload parity, A3<->A5 manifest match, G3 (6L->10L), 20-step S4 on A5.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype  # noqa: E402
from infix_v1.arch_variants import (  # noqa: E402
    ArchConfig,
    apply_arch_variants,
    collect_arch_telemetry,
    count_arch_params,
    grow_depth_stack_patched,
    grow_experts_patched,
    set_arch_telemetry_enabled,
    verify_arch_fp32_guard,
)
from infix_v1.curriculum import DOMAINS  # noqa: E402
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config, grow_topk  # noqa: E402
from scripts.train_long_npu import (  # noqa: E402
    StreamingMultiDomainPrefetcher,
    eval_multidomain_bf16,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(
            a.detach().float().reshape(-1),
            b.detach().float().reshape(-1),
            dim=0,
        ).item()
    )


def _bench_ms(fn, device: torch.device, n_warm: int = 5, n_it: int = 15) -> float:
    for _ in range(n_warm):
        fn()
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_it):
        fn()
    torch.npu.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0 / n_it


def _load_fast_flags(path: Optional[str], use_mxfp8_hid: bool = False) -> dict[str, bool]:
    if not path:
        return {
            "fast_engram": True,
            "fast_engram_bf16_gate": True,
            "fast_engram_mxfp8": bool(use_mxfp8_hid),
            "fast_mhc_sinkhorn": True,
            "fast_mhc_mixin": True,
            "fast_mhc_mixout": True,
            "fast_mhc_deferred_rms": True,
        }
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rec = dict(data["recommended_fast_flags"])
    rec["fast_engram_mxfp8"] = bool(use_mxfp8_hid)
    return rec


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _build_mini_model(
    num_layers: int,
    n_routed: int,
    top_k: int,
    use_mxfp8_hid: bool,
    fast_flags: dict[str, bool],
    device: torch.device,
    tokenizer_dir: Optional[str] = None,
    seed: int = 42,
    canon_lut_override: Optional[torch.Tensor] = None,
    canon_unique_override: Optional[int] = None,
) -> tuple[InfixV1ForCausalLM, FastNPUConfig, ArchConfig]:
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    cfg = build_stage_config(
        "mini",
        num_layers=num_layers,
        n_routed_experts=n_routed,
        num_experts_per_tok=top_k,
        attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device)
    fast_cfg = FastNPUConfig(
        use_triton_cswiglu=True,
        preshift_labels=True,
        use_mxfp8_linear=bool(use_mxfp8_hid),
        use_mxfp8_lm_head=False,
        use_mxfp8_moe=False,
        z_loss_weight=1e-4,
    )
    patch_infix_fast_npu(model, fast_cfg)
    acfg = ArchConfig(
        use_mhc=True,
        mhc_n=4,
        mhc_sinkhorn_iters=10,
        use_engram=True,
        engram_lr_mult=3.0,
        gated_attn_mode="headwise",
        use_canon=True,
        canon_kernel=4,
        use_value_res=True,
        **fast_flags,
    )
    apply_arch_variants(
        model,
        acfg,
        tokenizer_dir=tokenizer_dir,
        canon_lut_override=canon_lut_override,
        canon_unique_override=canon_unique_override,
    )
    verify_arch_fp32_guard(model)
    return model, fast_cfg, acfg


def _manifest_of_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(sd.items())}


def _compare_manifests(m_a: dict[str, Any], m_b: dict[str, Any]) -> dict[str, Any]:
    keys_a = set(m_a.keys())
    keys_b = set(m_b.keys())
    only_a = sorted(keys_a - keys_b)
    only_b = sorted(keys_b - keys_a)
    shape_mismatch = []
    dtype_mismatch = []
    for k in sorted(keys_a & keys_b):
        if m_a[k]["shape"] != m_b[k]["shape"]:
            shape_mismatch.append({"key": k, "a": m_a[k]["shape"], "b": m_b[k]["shape"]})
        if m_a[k]["dtype"] != m_b[k]["dtype"]:
            dtype_mismatch.append({"key": k, "a": m_a[k]["dtype"], "b": m_b[k]["dtype"]})
    ok = (not only_a) and (not only_b) and (not shape_mismatch) and (not dtype_mismatch)
    return {
        "ok": ok,
        "num_keys_a": len(keys_a),
        "num_keys_b": len(keys_b),
        "only_a": only_a,
        "only_b": only_b,
        "shape_mismatch": shape_mismatch,
        "dtype_mismatch": dtype_mismatch,
    }


def _extract_engram_lut(model: nn.Module) -> tuple[Optional[torch.Tensor], Optional[int]]:
    eng_mods = getattr(model.model, "engram_modules", None)
    if not eng_mods:
        return None, None
    first_eng = next(iter(eng_mods.values()))
    lut = first_eng.canon_lut.detach().cpu().clone()
    uniq = getattr(model, "_engram_n_canon", None)
    return lut, int(uniq) if uniq is not None else None


# ──────────────────────────────────────────────────────────────────────────
# 1. Unit & microbench at mini dims (B=4, S=2048, C=1536, D=6144)
# ──────────────────────────────────────────────────────────────────────────
def run_unit_mode(args: argparse.Namespace) -> None:
    from infix_v1.fast_grand_max import (
        TritonDeferredRMSLinear,
        TritonMHCMixIn,
        TritonMHCMixOut,
        TritonMHCSinkhorn,
    )

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    B, S, C = 4, 2048, 1536
    D = 4 * C
    R = B * S
    kernels: dict[str, Any] = {}

    # A. TritonMHCSinkhorn (init & sharp)
    try:
        sk_res: dict[str, Any] = {}
        sk_ok = True
        for label, bres_scale in [("init", 4.0), ("sharp", 8.0)]:
            torch.manual_seed(1)
            proj = torch.randn((B, S, 24), device=device, dtype=torch.bfloat16) * 0.5
            ap = torch.tensor(0.05, device=device, dtype=torch.float32)
            ao = torch.tensor(0.05, device=device, dtype=torch.float32)
            ar = torch.tensor(0.05, device=device, dtype=torch.float32)
            bp = torch.tensor([1.7346, -2.9444, -2.9444, -2.9444], device=device, dtype=torch.float32)
            bo = torch.zeros(4, device=device, dtype=torch.float32)
            br = bres_scale * torch.eye(4, device=device, dtype=torch.float32) + torch.randn(4, 4, device=device) * 0.5
            ghp = torch.randn((B, S, 4), device=device, dtype=torch.bfloat16)
            gho = torch.randn((B, S, 4), device=device, dtype=torch.bfloat16)
            ghr = torch.randn((B, S, 4, 4), device=device, dtype=torch.bfloat16)

            p1 = proj.clone().requires_grad_(True)
            ap1, ao1, ar1 = ap.clone().requires_grad_(True), ao.clone().requires_grad_(True), ar.clone().requires_grad_(True)
            bp1, bo1, br1 = bp.clone().requires_grad_(True), bo.clone().requires_grad_(True), br.clone().requires_grad_(True)
            pp, po, pr = p1.float().split((4, 4, 16), dim=-1)
            hp1 = torch.sigmoid(ap1 * pp + bp1)
            ho1 = 2.0 * torch.sigmoid(ao1 * po + bo1)
            tr = (ar1 * pr).view(B, S, 4, 4) + br1
            m = torch.exp(tr - tr.amax(dim=(-2, -1), keepdim=True)).clamp_min(1e-12)
            for _ in range(10):
                m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-12)
            (hp1 * ghp.float()).sum().add((ho1 * gho.float()).sum()).add((m * ghr.float()).sum()).backward()

            p2 = proj.clone().requires_grad_(True)
            ap2, ao2, ar2 = ap.clone().requires_grad_(True), ao.clone().requires_grad_(True), ar.clone().requires_grad_(True)
            bp2, bo2, br2 = bp.clone().requires_grad_(True), bo.clone().requires_grad_(True), br.clone().requires_grad_(True)
            hp2, ho2, m2 = TritonMHCSinkhorn.apply(p2, ap2, ao2, ar2, bp2, bo2, br2, 10)
            (hp2.float() * ghp.float()).sum().add((ho2.float() * gho.float()).sum()).add((m2.float() * ghr.float()).sum()).backward()

            d = {
                "cos_hp": _cos(hp1, hp2),
                "cos_ho": _cos(ho1, ho2),
                "cos_hr": _cos(m, m2),
                "cos_dp": _cos(p1.grad, p2.grad),
                "cos_dbp": _cos(bp1.grad, bp2.grad),
                "cos_dbo": _cos(bo1.grad, bo2.grad),
                "cos_dbr": _cos(br1.grad, br2.grad),
                "dap_rel": float((ap1.grad - ap2.grad).abs() / ap1.grad.abs().clamp_min(1e-8)),
                "dao_rel": float((ao1.grad - ao2.grad).abs() / ao1.grad.abs().clamp_min(1e-8)),
                "dar_rel": float((ar1.grad - ar2.grad).abs() / ar1.grad.abs().clamp_min(1e-8)),
            }
            cos_min = min(d[k] for k in ("cos_hp", "cos_ho", "cos_hr", "cos_dp", "cos_dbp", "cos_dbo", "cos_dbr"))
            rel_max = max(d["dap_rel"], d["dao_rel"], d["dar_rel"])
            if cos_min < 0.99995 or rel_max >= 1e-4:
                sk_ok = False
            sk_res[label] = d

        # Benchmark init case
        pr_b = torch.randn((B, S, 24), device=device, dtype=torch.bfloat16)
        ap_b = torch.tensor(0.01, device=device, dtype=torch.float32)
        ao_b = torch.tensor(0.01, device=device, dtype=torch.float32)
        ar_b = torch.tensor(0.01, device=device, dtype=torch.float32)
        bp_b = torch.zeros(4, device=device, dtype=torch.float32)
        bo_b = torch.zeros(4, device=device, dtype=torch.float32)
        br_b = 4.0 * torch.eye(4, device=device, dtype=torch.float32)
        ghp_b = torch.randn((B, S, 4), device=device, dtype=torch.bfloat16)
        gho_b = torch.randn((B, S, 4), device=device, dtype=torch.bfloat16)
        ghr_b = torch.randn((B, S, 4, 4), device=device, dtype=torch.bfloat16)

        def _sk_eag():
            pt = pr_b.detach().requires_grad_(True)
            pp, po, prs = pt.float().split((4, 4, 16), dim=-1)
            h1 = torch.sigmoid(ap_b * pp + bp_b)
            h2 = 2.0 * torch.sigmoid(ao_b * po + bo_b)
            tr = (ar_b * prs).view(B, S, 4, 4) + br_b
            mm = torch.exp(tr - tr.amax(dim=(-2, -1), keepdim=True)).clamp_min(1e-12)
            for _ in range(10):
                mm = mm / mm.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                mm = mm / mm.sum(dim=-2, keepdim=True).clamp_min(1e-12)
            (h1 * ghp_b.float()).sum().add((h2 * gho_b.float()).sum()).add((mm * ghr_b.float()).sum()).backward()

        def _sk_tri():
            pt = pr_b.detach().requires_grad_(True)
            h1, h2, mm = TritonMHCSinkhorn.apply(pt, ap_b, ao_b, ar_b, bp_b, bo_b, br_b, 10)
            (h1.float() * ghp_b.float()).sum().add((h2.float() * gho_b.float()).sum()).add((mm.float() * ghr_b.float()).sum()).backward()

        e_ms = _bench_ms(_sk_eag, device)
        t_ms = _bench_ms(_sk_tri, device)
        kernels["mhc_sinkhorn"] = {
            "ok": sk_ok,
            "details": sk_res,
            "eager_ms": round(e_ms, 3),
            "triton_ms": round(t_ms, 3),
            "speedup": round(e_ms / max(t_ms, 1e-6), 3),
        }
    except Exception as e:
        kernels["mhc_sinkhorn"] = {"ok": False, "error": str(e)}

    # B. TritonMHCMixIn
    try:
        torch.manual_seed(2)
        x = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16) * 0.5
        hp = torch.rand((B, S, 4), device=device, dtype=torch.bfloat16)
        gy = torch.randn((B, S, C), device=device, dtype=torch.bfloat16)

        x1, hp1 = x.clone().requires_grad_(True), hp.clone().requires_grad_(True)
        r_mi = (hp1.unsqueeze(-1) * x1).sum(dim=2)
        r_mi.backward(gy)

        x2, hp2 = x.clone().requires_grad_(True), hp.clone().requires_grad_(True)
        t_mi = TritonMHCMixIn.apply(x2, hp2)
        t_mi.backward(gy)

        d = {"cos_y": _cos(r_mi, t_mi), "cos_dx": _cos(x1.grad, x2.grad), "cos_dhp": _cos(hp1.grad, hp2.grad)}
        ok = min(d.values()) >= 0.99995

        def _mi_eag():
            xt = x.detach().requires_grad_(True)
            hpt = hp.detach().requires_grad_(True)
            (hpt.unsqueeze(-1) * xt).sum(dim=2).backward(gy)

        def _mi_tri():
            xt = x.detach().requires_grad_(True)
            hpt = hp.detach().requires_grad_(True)
            TritonMHCMixIn.apply(xt, hpt).backward(gy)

        e_ms = _bench_ms(_mi_eag, device)
        t_ms = _bench_ms(_mi_tri, device)
        kernels["mhc_mixin"] = {
            "ok": ok,
            "details": d,
            "eager_ms": round(e_ms, 3),
            "triton_ms": round(t_ms, 3),
            "speedup": round(e_ms / max(t_ms, 1e-6), 3),
        }
    except Exception as e:
        kernels["mhc_mixin"] = {"ok": False, "error": str(e)}

    # C. TritonMHCMixOut
    try:
        torch.manual_seed(3)
        x = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16) * 0.5
        y = torch.randn((B, S, C), device=device, dtype=torch.bfloat16) * 0.5
        hr = torch.softmax(torch.randn((B, S, 4, 4), device=device), dim=-1).to(torch.bfloat16)
        ho = torch.rand((B, S, 4), device=device, dtype=torch.bfloat16)
        go = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16)

        x1, y1 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        hr1, ho1 = hr.clone().requires_grad_(True), ho.clone().requires_grad_(True)
        r_mo = torch.matmul(hr1, x1) + ho1.unsqueeze(-1) * y1.unsqueeze(2)
        r_mo.backward(go)

        x2, y2 = x.clone().requires_grad_(True), y.clone().requires_grad_(True)
        hr2, ho2 = hr.clone().requires_grad_(True), ho.clone().requires_grad_(True)
        t_mo = TritonMHCMixOut.apply(x2, y2, hr2, ho2)
        t_mo.backward(go)

        d = {
            "cos_y": _cos(r_mo, t_mo),
            "cos_dx": _cos(x1.grad, x2.grad),
            "cos_dy": _cos(y1.grad, y2.grad),
            "cos_dhr": _cos(hr1.grad, hr2.grad),
            "cos_dho": _cos(ho1.grad, ho2.grad),
        }
        ok = min(d.values()) >= 0.99995

        def _mo_eag():
            xt = x.detach().requires_grad_(True)
            yt = y.detach().requires_grad_(True)
            hrt = hr.detach().requires_grad_(True)
            hot = ho.detach().requires_grad_(True)
            (torch.matmul(hrt, xt) + hot.unsqueeze(-1) * yt.unsqueeze(2)).backward(go)

        def _mo_tri():
            xt = x.detach().requires_grad_(True)
            yt = y.detach().requires_grad_(True)
            hrt = hr.detach().requires_grad_(True)
            hot = ho.detach().requires_grad_(True)
            TritonMHCMixOut.apply(xt, yt, hrt, hot).backward(go)

        e_ms = _bench_ms(_mo_eag, device)
        t_ms = _bench_ms(_mo_tri, device)
        kernels["mhc_mixout"] = {
            "ok": ok,
            "details": d,
            "eager_ms": round(e_ms, 3),
            "triton_ms": round(t_ms, 3),
            "speedup": round(e_ms / max(t_ms, 1e-6), 3),
        }
    except Exception as e:
        kernels["mhc_mixout"] = {"ok": False, "error": str(e)}

    # D. TritonDeferredRMSLinear ([R, 6144] @ [24, 6144]^T)
    try:
        torch.manual_seed(4)
        xf = torch.randn((R, D), device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randn((24, D), device=device, dtype=torch.bfloat16) * 0.02
        go = torch.randn((R, 24), device=device, dtype=torch.bfloat16)

        xf1, w1 = xf.clone().requires_grad_(True), w.clone().requires_grad_(True)
        x_f32 = xf1.float()
        x_norm = (x_f32 * torch.rsqrt((x_f32 * x_f32).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
        p_ref = F.linear(x_norm, w1)
        p_ref.backward(go)

        xf2, w2 = xf.clone().requires_grad_(True), w.clone().requires_grad_(True)
        p_tri = TritonDeferredRMSLinear.apply(xf2, w2)
        p_tri.backward(go)

        d = {"cos_p": _cos(p_ref, p_tri), "cos_dx": _cos(xf1.grad, xf2.grad), "cos_dw": _cos(w1.grad, w2.grad)}
        ok = min(d.values()) >= 0.99995

        def _dr_eag():
            xt = xf.detach().requires_grad_(True)
            wt = w.detach().requires_grad_(True)
            x32 = xt.float()
            xn = (x32 * torch.rsqrt((x32 * x32).mean(dim=-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            F.linear(xn, wt).backward(go)

        def _dr_tri():
            xt = xf.detach().requires_grad_(True)
            wt = w.detach().requires_grad_(True)
            TritonDeferredRMSLinear.apply(xt, wt).backward(go)

        e_ms = _bench_ms(_dr_eag, device)
        t_ms = _bench_ms(_dr_tri, device)
        kernels["mhc_deferred_rms"] = {
            "ok": ok,
            "details": d,
            "eager_ms": round(e_ms, 3),
            "triton_ms": round(t_ms, 3),
            "speedup": round(e_ms / max(t_ms, 1e-6), 3),
        }
    except Exception as e:
        kernels["mhc_deferred_rms"] = {"ok": False, "error": str(e)}

    rec_flags = {
        "fast_engram": True,
        "fast_engram_bf16_gate": True,
        "fast_engram_mxfp8": False,
        "fast_mhc_sinkhorn": bool(kernels["mhc_sinkhorn"].get("ok", False)),
        "fast_mhc_mixin": bool(kernels["mhc_mixin"].get("ok", False)),
        "fast_mhc_mixout": bool(kernels["mhc_mixout"].get("ok", False)),
        "fast_mhc_deferred_rms": bool(kernels["mhc_deferred_rms"].get("ok", False)),
    }
    out = {
        "mode": "unit",
        "device_name": torch.npu.get_device_name(0),
        "dims": {"B": B, "S": S, "C": C, "D": D},
        "kernels": kernels,
        "recommended_fast_flags": rec_flags,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(args.out_json, out)
    print(json.dumps(out, indent=2), flush=True)


# ──────────────────────────────────────────────────────────────────────────
# 2. Benchmark helper & bench_a3 / bench_a5 modes
# ──────────────────────────────────────────────────────────────────────────
def _bench_one(
    label: str,
    num_layers: int,
    n_routed: int,
    top_k: int,
    mbs: int,
    ga: int,
    seq_len: int,
    use_mxfp8_hid: bool,
    fast_flags: dict[str, bool],
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict[str, Any]:
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats(device)
    model, _, acfg = _build_mini_model(
        num_layers=num_layers,
        n_routed=n_routed,
        top_k=top_k,
        use_mxfp8_hid=use_mxfp8_hid,
        fast_flags=fast_flags,
        device=device,
        tokenizer_dir=None,
        seed=42,
    )
    set_arch_telemetry_enabled(model, False)
    p_stats = count_arch_params(model)
    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=3.0e-4,
        momentum=0.95,
        ns_steps=5,
        weight_decay=0.1,
        bf16_buf=True,
        engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )
    model.train()
    vocab_size = int(model.config.vocab_size)
    x = torch.randint(0, vocab_size, (mbs, seq_len), device=device, dtype=torch.long)
    y = torch.randint(0, vocab_size, (mbs, seq_len), device=device, dtype=torch.long)

    def _one_step():
        opt.zero_grad()
        GLOBAL_MX_CACHE.clear()
        for _ in range(ga):
            out = model(input_ids=x, labels=y, use_cache=False)
            (out.loss / ga).backward()
        opt.clip_grad_norm_(1.0)
        opt.step()

    for _ in range(warmup):
        _one_step()
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        _one_step()
    torch.npu.synchronize(device)
    dt = time.perf_counter() - t0
    step_ms = (dt * 1000.0) / steps
    tok_per_step = mbs * seq_len * ga
    tps = tok_per_step / (dt / steps)
    pk_hbm = torch.npu.max_memory_allocated(device) / (1024 ** 3)
    res = {
        "label": label,
        "num_layers": num_layers,
        "n_routed": n_routed,
        "top_k": top_k,
        "mbs": mbs,
        "ga": ga,
        "tok_per_step": tok_per_step,
        "mxfp8_hid": use_mxfp8_hid,
        "fast_flags": dict(fast_flags),
        "param_stats": p_stats,
        "step_ms": round(step_ms, 2),
        "tok_per_s": round(tps, 1),
        "peak_hbm_gb": round(pk_hbm, 2),
    }
    del opt, model, x, y
    GLOBAL_MX_CACHE.clear()
    torch.npu.empty_cache()
    return res


def run_bench_mode(args: argparse.Namespace, is_a5: bool) -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    f_eager = {
        "fast_engram": False,
        "fast_engram_bf16_gate": False,
        "fast_engram_mxfp8": False,
        "fast_mhc_sinkhorn": False,
        "fast_mhc_mixin": False,
        "fast_mhc_mixout": False,
        "fast_mhc_deferred_rms": False,
    }
    f_eng = {**f_eager, "fast_engram": True}
    f_auto_bf16 = _load_fast_flags(args.fast_flags_json, use_mxfp8_hid=False)
    f_auto_mx = _load_fast_flags(args.fast_flags_json, use_mxfp8_hid=True)

    if not is_a5:
        specs = [
            ("A3_S1_G0_eager_m4g16", 6, 32, 2, 4, 16, False, f_eager),
            ("A3_S1_G2_fast_engram_m4g16", 6, 32, 2, 4, 16, False, f_eng),
            ("A3_S1_G7auto_m4g16", 6, 32, 2, 4, 16, False, f_auto_bf16),
            ("A3_S1_G7auto_m8g8", 6, 32, 2, 8, 8, False, f_auto_bf16),
            ("A3_S2_G7auto_m4g16", 6, 32, 4, 4, 16, False, f_auto_bf16),
            ("A3_S3_G0_eager_m4g16", 6, 64, 4, 4, 16, False, f_eager),
            ("A3_S3_G7auto_m4g16", 6, 64, 4, 4, 16, False, f_auto_bf16),
            ("A3_S3_G7auto_m2g32", 6, 64, 4, 2, 32, False, f_auto_bf16),
            ("A3_S4_G7auto_m2g32_probe", 10, 64, 4, 2, 32, False, f_auto_bf16),
        ]
    else:
        specs = [
            ("A5_S4_G0_eager_bf16_m4g32", 10, 64, 4, 4, 32, False, f_eager),
            ("A5_S4_G7_mxfp8_m4g32", 10, 64, 4, 4, 32, True, f_auto_mx),
            ("A5_S4_G7_mxfp8_m8g16", 10, 64, 4, 8, 16, True, f_auto_mx),
            ("A5_S4_G7_mxfp8_m16g8", 10, 64, 4, 16, 8, True, f_auto_mx),
            ("A5_S4_G7_bf16_m8g16", 10, 64, 4, 8, 16, False, f_auto_bf16),
            ("A5_S1_G7_mxfp8_m8g16", 6, 32, 2, 8, 16, True, f_auto_mx),
            ("A5_S2_G7_mxfp8_m8g16", 6, 32, 4, 8, 16, True, f_auto_mx),
            ("A5_S3_G7_mxfp8_m8g16", 6, 64, 4, 8, 16, True, f_auto_mx),
        ]

    rows = []
    for label, nl, ne, tk, mbs, ga, mx, ff in specs:
        try:
            r = _bench_one(
                label=label,
                num_layers=nl,
                n_routed=ne,
                top_k=tk,
                mbs=mbs,
                ga=ga,
                seq_len=args.seq_len,
                use_mxfp8_hid=mx,
                fast_flags=ff,
                steps=args.steps,
                warmup=args.warmup,
                device=device,
            )
            print(json.dumps(r), flush=True)
            rows.append(r)
        except Exception as e:
            err_row = {"label": label, "num_layers": nl, "n_routed": ne, "top_k": tk, "mbs": mbs, "ga": ga, "error": str(e)}
            print(json.dumps(err_row), flush=True)
            rows.append(err_row)
            GLOBAL_MX_CACHE.clear()
            torch.npu.empty_cache()

    out = {
        "mode": args.mode,
        "device_name": torch.npu.get_device_name(0),
        "preset": "mini",
        "seq_len": args.seq_len,
        "steps": args.steps,
        "warmup": args.warmup,
        "rows": rows,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_json(args.out_json, out)
    print(f"Saved {args.out_json}", flush=True)


# ──────────────────────────────────────────────────────────────────────────
# 3. 2-die HCCL explicit-bucketed DDP test on A3 (S1 -> G1 -> S2 -> G2 -> S3)
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _allreduce_grads_bucketed(model: nn.Module, world_size: int, bucket_mb: int = 64) -> None:
    """Deterministic post-accumulation bucketed gradient AllReduce across all ranks.

    Allocates zeros for any p.grad is None so every rank participates in the exact same
    collective sequence even with sparse MoE experts or Engram embeddings.
    """
    params = list(model.parameters())
    by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
    for p in params:
        if not p.requires_grad:
            continue
        by_dtype.setdefault(p.dtype, []).append(p)

    for dtype in sorted(by_dtype.keys(), key=str):
        plist = by_dtype[dtype]
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        max_elems = max(1, (bucket_mb * 1024 * 1024) // elem_bytes)
        bucket: list[torch.nn.Parameter] = []
        bucket_elems = 0

        def _flush(b: list[torch.nn.Parameter]) -> None:
            if not b:
                return
            total = sum(p.numel() for p in b)
            flat = torch.empty(total, dtype=dtype, device=b[0].device)
            off = 0
            for p in b:
                n = p.numel()
                if p.grad is not None:
                    flat[off : off + n].copy_(p.grad.reshape(-1))
                else:
                    flat[off : off + n].zero_()
                off += n
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.mul_(1.0 / float(world_size))
            off = 0
            for p in b:
                n = p.numel()
                if p.grad is None:
                    p.grad = flat[off : off + n].view_as(p).clone()
                else:
                    p.grad.copy_(flat[off : off + n].view_as(p))
                off += n

        for p in plist:
            n = p.numel()
            if bucket and bucket_elems + n > max_elems:
                _flush(bucket)
                bucket = []
                bucket_elems = 0
            bucket.append(p)
            bucket_elems += n
        _flush(bucket)


@torch.no_grad()
def _check_rank_sync(model: nn.Module, rank: int, world_size: int, device: torch.device) -> dict[str, Any]:
    """Check bit-exact parity of all parameters & router_bias between rank 0 and other ranks."""
    local_sum = 0.0
    local_abs = 0.0
    max_diff = 0.0
    for name, p in model.named_parameters():
        pf = p.detach().float()
        local_sum += float(pf.sum().item())
        local_abs += float(pf.abs().sum().item())
        ref = p.detach().clone()
        dist.broadcast(ref, src=0)
        if rank != 0:
            diff = float((p.detach().float() - ref.float()).abs().max().item())
            if diff > max_diff:
                max_diff = diff
    diff_t = torch.tensor([max_diff], dtype=torch.float32, device=device)
    dist.all_reduce(diff_t, op=dist.ReduceOp.MAX)
    sums_t = torch.tensor([local_sum, local_abs], dtype=torch.float32, device=device)
    gathered = [torch.zeros_like(sums_t) for _ in range(world_size)]
    dist.all_gather(gathered, sums_t)
    return {
        "max_param_diff": float(diff_t.item()),
        "rank_sums": [float(g[0].item()) for g in gathered],
        "rank_abs_sums": [float(g[1].item()) for g in gathered],
    }


def _make_rank_disjoint_state(data_root: Path, rank: int, world_size: int) -> Optional[dict]:
    """Create initial StreamingMultiDomainPrefetcher state disjoint across ranks."""
    if not data_root.exists():
        return None
    if not all((data_root / d / "shard_00000.bin").exists() for d in DOMAINS):
        return None
    shard_idx = {}
    offset_tok = {}
    for d in DOMAINS:
        s_r = data_root / d / f"shard_{rank:05d}.bin"
        if s_r.exists():
            shard_idx[d] = rank
            offset_tok[d] = 0
        else:
            mm = np.memmap(data_root / d / "shard_00000.bin", dtype=np.uint32, mode="r")
            shard_idx[d] = 0
            offset_tok[d] = (len(mm) // world_size) * rank
    return {
        "shard_idx": shard_idx,
        "offset_tok": offset_tok,
        "tokens_consumed": {d: 0 for d in DOMAINS},
        "deficit": {d: 0.0 for d in DOMAINS},
        "exhausted": {d: False for d in DOMAINS},
    }


def run_ddp_a3_mode(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)
    dist.init_process_group(backend="hccl", init_method="env://")

    fast_flags = _load_fast_flags(args.fast_flags_json, use_mxfp8_hid=False)
    tok_dir = args.tokenizer_dir if (args.tokenizer_dir and Path(args.tokenizer_dir).exists()) else None
    model, _, acfg = _build_mini_model(
        num_layers=6,
        n_routed=32,
        top_k=2,
        use_mxfp8_hid=False,
        fast_flags=fast_flags,
        device=device,
        tokenizer_dir=tok_dir,
        seed=args.seed,
    )
    set_arch_telemetry_enabled(model, False)

    # Broadcast initial params & buffers from rank 0
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)

    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=3.0e-4,
        momentum=0.95,
        ns_steps=5,
        weight_decay=0.1,
        bf16_buf=True,
        engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )

    init_state = _make_rank_disjoint_state(Path(args.data_root), rank, world_size) if args.data_root else None
    sampler: Optional[StreamingMultiDomainPrefetcher] = None
    data_source = "synthetic"
    if init_state is not None:
        sampler = StreamingMultiDomainPrefetcher(
            data_root=args.data_root,
            seq_len=args.seq_len,
            mbs=args.mbs,
            base_weights=(0.55, 0.23, 0.22),
            device=device,
            committed_cursors_path=None,
            queue_depth=4,
            initial_state=init_state,
        )
        sampler.start()
        data_source = "real_shards"

    vocab_size = int(model.config.vocab_size)
    global_tok_per_step = args.mbs * args.seq_len * args.ga * world_size
    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
    ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
    gamma = 0.002

    loss_trace = []
    sync_checks = {}
    stage_perf = {}
    torch.npu.reset_peak_memory_stats(device)
    model.train()

    try:
        cur_stage = "S1"
        stage_t0 = time.perf_counter()
        stage_steps = 0
        for step in range(1, 19):
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()
            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

            for mb in range(args.ga):
                if sampler is not None:
                    x, y = sampler.next_batch()
                else:
                    g = torch.Generator(device="cpu").manual_seed(args.seed + rank * 10000 + step * 100 + mb)
                    x = torch.randint(0, vocab_size, (args.mbs, args.seq_len), generator=g, dtype=torch.long).to(device)
                    y = torch.randint(0, vocab_size, (args.mbs, args.seq_len), generator=g, dtype=torch.long).to(device)
                out = model(input_ids=x, labels=y, use_cache=False)
                loss = out.loss / args.ga
                ce_mb = getattr(model, "_last_ce_loss", None)
                ce_acc.add_((ce_mb if ce_mb is not None else out.loss.detach().float()) / args.ga)
                loss.backward()
                for i, m in enumerate(moe_layers):
                    if m.last_expert_counts is not None:
                        step_counts[i].add_(m.last_expert_counts.float())

            _allreduce_grads_bucketed(model, world_size, bucket_mb=64)
            gnorm_t = opt.clip_grad_norm_(1.0)
            opt.step()

            # Synchronize MoE routing counts across ranks before EMA & router_bias update
            for i, c in enumerate(step_counts):
                dist.all_reduce(c, op=dist.ReduceOp.SUM)
                if cur_stage == "S2":
                    ema_counts[i].mul_(0.99).add_(c, alpha=0.01)
                with torch.no_grad():
                    moe_layers[i].router_bias.add_(gamma * torch.sign(c.mean() - c))

            dist.all_reduce(ce_acc, op=dist.ReduceOp.SUM)
            ce_val = float((ce_acc / world_size).item())
            gv = float(gnorm_t.item())
            if not math.isfinite(ce_val) or not math.isfinite(gv):
                raise RuntimeError(f"Non-finite at step {step}: ce={ce_val} gnorm={gv}")
            stage_steps += 1
            if rank == 0:
                loss_trace.append({"step": step, "stage": cur_stage, "loss": round(ce_val, 5), "grad_norm": round(gv, 4)})
                print(f"[DDP:{cur_stage}] step={step:02d}/18 loss={ce_val:.4f} g={gv:.3f}", flush=True)

            if step in (6, 12, 18):
                torch.npu.synchronize(device)
                dt_s = time.perf_counter() - stage_t0
                # Skip first step warmup inside S1 for cleaner steady-state readout? Keep full wall time honest.
                stage_perf[cur_stage] = {
                    "steps": stage_steps,
                    "wall_s": round(dt_s, 3),
                    "global_tok_per_s": round((stage_steps * global_tok_per_step) / max(dt_s, 1e-6), 1),
                    "per_die_tok_per_s": round((stage_steps * global_tok_per_step) / max(dt_s * world_size, 1e-6), 1),
                }
                sc = _check_rank_sync(model, rank, world_size, device)
                sync_checks[f"post_{cur_stage}"] = sc
                if rank == 0:
                    print(f"[SYNC:post_{cur_stage}] max_diff={sc['max_param_diff']:.3e}", flush=True)

                if step == 6:
                    grow_topk(model, 4)
                    ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
                    cur_stage = "S2"
                    stage_t0 = time.perf_counter()
                    stage_steps = 0
                elif step == 12:
                    grow_experts_patched(model, opt, 64, ema_counts, noise_scale=0.01, seed=args.seed + 12)
                    sc_g2 = _check_rank_sync(model, rank, world_size, device)
                    sync_checks["immediately_post_G2"] = sc_g2
                    if rank == 0:
                        print(f"[SYNC:post_G2] max_diff={sc_g2['max_param_diff']:.3e}", flush=True)
                    cur_stage = "S3"
                    stage_t0 = time.perf_counter()
                    stage_steps = 0

        pk_hbm_local = torch.npu.max_memory_allocated(device) / (1024 ** 3)
        pk_t = torch.tensor([pk_hbm_local], dtype=torch.float32, device=device)
        dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
        pk_hbm_max = float(pk_t.item())

        if rank == 0:
            tmp_ckpt = Path("/tmp/route_b_s3_a3.pt")
            t_sv = time.perf_counter()
            sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            lut_cpu, lut_uniq = _extract_engram_lut(model)
            payload = {
                "model": sd_cpu,
                "arch_cfg": acfg.__dict__,
                "stage": "S3",
                "preset": "mini",
                "engram_canon_lut": lut_cpu,
                "engram_n_canon": lut_uniq,
            }
            torch.save(payload, tmp_ckpt)
            save_s = time.perf_counter() - t_sv
            ckpt_gb = tmp_ckpt.stat().st_size / (1024 ** 3)
            manifest = _manifest_of_state_dict(sd_cpu)
            if args.manifest_out:
                _write_json(args.manifest_out, manifest)
            tmp_ckpt.unlink(missing_ok=True)

            max_sync_err = max(v["max_param_diff"] for v in sync_checks.values())
            out = {
                "mode": "ddp_a3",
                "world_size": world_size,
                "device_name": torch.npu.get_device_name(0),
                "data_source": data_source,
                "mbs": args.mbs,
                "ga": args.ga,
                "global_tok_per_step": global_tok_per_step,
                "fast_flags": fast_flags,
                "param_stats_s3": count_arch_params(model),
                "stage_perf": stage_perf,
                "sync_checks": sync_checks,
                "sync_ok": (max_sync_err == 0.0),
                "max_sync_err": max_sync_err,
                "peak_hbm_gb_max_rank": round(pk_hbm_max, 2),
                "s3_ckpt_size_gb": round(ckpt_gb, 3),
                "s3_save_s": round(save_s, 3),
                "s3_manifest_num_keys": len(manifest),
                "loss_trace": loss_trace,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            _write_json(args.out_json, out)
            print(json.dumps({k: out[k] for k in ("sync_ok", "max_sync_err", "peak_hbm_gb_max_rank", "s3_ckpt_size_gb", "s3_save_s", "stage_perf")}, indent=2), flush=True)
    finally:
        if sampler is not None:
            sampler.stop()
        dist.destroy_process_group()


# ──────────────────────────────────────────────────────────────────────────
# 4. S3 save/reload, A3<->A5 manifest match, G3 (6L->10L), 20-step S4 on A5
# ──────────────────────────────────────────────────────────────────────────
def run_handoff_a5_mode(args: argparse.Namespace) -> None:
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    fast_flags = _load_fast_flags(args.fast_flags_json, use_mxfp8_hid=True)
    tok_dir = args.tokenizer_dir if (args.tokenizer_dir and Path(args.tokenizer_dir).exists()) else None

    val_bins = {
        "web": np.fromfile(args.val_web, dtype=np.uint32),
        "knowledge": np.fromfile(args.val_knowledge, dtype=np.uint32),
        "math": np.fromfile(args.val_math, dtype=np.uint32),
    }

    # Build S3 (6L E64 k4) with G7 mxfp8_hid + z=1e-4
    model, fast_cfg, acfg = _build_mini_model(
        num_layers=6,
        n_routed=64,
        top_k=4,
        use_mxfp8_hid=True,
        fast_flags=fast_flags,
        device=device,
        tokenizer_dir=tok_dir,
        seed=args.seed,
    )
    set_arch_telemetry_enabled(model, False)
    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=3.0e-4,
        momentum=0.95,
        ns_steps=5,
        weight_decay=0.1,
        bf16_buf=True,
        engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )
    sampler = StreamingMultiDomainPrefetcher(
        data_root=args.data_root,
        seq_len=args.seq_len,
        mbs=args.mbs,
        base_weights=(0.55, 0.23, 0.22),
        device=device,
        committed_cursors_path=None,
        queue_depth=4,
    )
    sampler.start()

    try:
        model.train()
        s3_losses = []
        for step in range(1, 5):
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()
            ce_acc = 0.0
            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                (out.loss / args.ga).backward()
                ce_acc += float(getattr(model, "_last_ce_loss", out.loss.detach().float()).item()) / args.ga
            opt.clip_grad_norm_(1.0)
            opt.step()
            s3_losses.append(round(ce_acc, 5))
            print(f"[A5:S3_prep] step={step}/4 loss={ce_acc:.4f}", flush=True)

        # Capture fixed validation batch reference logits/loss BEFORE save
        model.eval()
        saved_mx = (fast_cfg.use_mxfp8_linear, fast_cfg.use_mxfp8_lm_head)
        fast_cfg.use_mxfp8_linear = False
        fast_cfg.use_mxfp8_lm_head = False
        GLOBAL_MX_CACHE.clear()
        with torch.no_grad():
            vb = val_bins["web"]
            ref_arr = vb[: 2 * (args.seq_len + 1)].astype(np.int64, copy=True)
            ref_t = torch.from_numpy(ref_arr).view(2, args.seq_len + 1).to(device)
            ref_x = ref_t[:, :-1].contiguous()
            ref_y = ref_t[:, 1:].contiguous()
            ref_loss_before = float(model(input_ids=ref_x, labels=ref_y, use_cache=False).loss.float().item())
        fast_cfg.use_mxfp8_linear, fast_cfg.use_mxfp8_lm_head = saved_mx

        # Save S3 handoff checkpoint
        tmp_ckpt = Path("/tmp/route_b_s3_a5.pt")
        t_sv = time.perf_counter()
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        lut_cpu, lut_uniq = _extract_engram_lut(model)
        torch.save(
            {
                "model": sd_cpu,
                "arch_cfg": acfg.__dict__,
                "stage": "S3",
                "preset": "mini",
                "engram_canon_lut": lut_cpu,
                "engram_n_canon": lut_uniq,
            },
            tmp_ckpt,
        )
        save_s = time.perf_counter() - t_sv
        ckpt_gb = tmp_ckpt.stat().st_size / (1024 ** 3)
        a5_manifest = _manifest_of_state_dict(sd_cpu)
        if args.manifest_out:
            _write_json(args.manifest_out, a5_manifest)

        manifest_cmp = None
        if args.compare_manifest and Path(args.compare_manifest).exists():
            a3_manifest = json.loads(Path(args.compare_manifest).read_text(encoding="utf-8"))
            manifest_cmp = _compare_manifests(a3_manifest, a5_manifest)
            print(f"[MANIFEST A3 vs A5] ok={manifest_cmp['ok']} keys=({manifest_cmp['num_keys_a']},{manifest_cmp['num_keys_b']})", flush=True)

        # Teardown & reload fresh S3 model
        del opt, model, sd_cpu
        GLOBAL_MX_CACHE.clear()
        torch.npu.empty_cache()

        ckpt = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        model, fast_cfg, acfg = _build_mini_model(
            num_layers=6,
            n_routed=64,
            top_k=4,
            use_mxfp8_hid=True,
            fast_flags=fast_flags,
            device=device,
            tokenizer_dir=None,
            seed=999,  # different seed to prove weights come purely from checkpoint
            canon_lut_override=ckpt.get("engram_canon_lut"),
            canon_unique_override=ckpt.get("engram_n_canon"),
        )
        load_res = model.load_state_dict(ckpt["model"], strict=True)
        del ckpt
        tmp_ckpt.unlink(missing_ok=True)
        verify_arch_fp32_guard(model)

        # Verify exact reload parity on fixed val batch
        model.eval()
        fast_cfg.use_mxfp8_linear = False
        fast_cfg.use_mxfp8_lm_head = False
        GLOBAL_MX_CACHE.clear()
        with torch.no_grad():
            ref_loss_after = float(model(input_ids=ref_x, labels=ref_y, use_cache=False).loss.float().item())
        reload_diff = abs(ref_loss_after - ref_loss_before)
        print(f"[RELOAD] before={ref_loss_before:.6f} after={ref_loss_after:.6f} diff={reload_diff:.3e}", flush=True)
        fast_cfg.use_mxfp8_linear, fast_cfg.use_mxfp8_lm_head = saved_mx

        # Fresh optimizer + pre-G3 eval
        opt = FastBF16MasterMuon(
            model.named_parameters(),
            lr=3.0e-4,
            momentum=0.95,
            ns_steps=5,
            weight_decay=0.1,
            bf16_buf=True,
            engram_lr_mult=3.0,
            qkv_sizes_map=extract_qkv_sizes_map(model),
        )
        pre_g3 = eval_multidomain_bf16(model, val_bins, args.seq_len, eval_mbs=2, eval_batches=4, device=device)
        print(f"[PRE-G3] comp={pre_g3['composite']:.5f} web={pre_g3['web']:.4f} know={pre_g3['knowledge']:.4f} math={pre_g3['math']:.4f}", flush=True)

        # Execute G3 depth growth (6L -> 10L)
        t_cfg = build_stage_config(
            "mini",
            num_layers=10,
            n_routed_experts=64,
            num_experts_per_tok=4,
            attn_implementation="npu_fusion_attention",
        )
        model, opt, g3_ev = grow_depth_stack_patched(model, opt, t_cfg, fast_cfg, acfg, device)
        post_g3 = eval_multidomain_bf16(model, val_bins, args.seq_len, eval_mbs=2, eval_batches=4, device=device)
        print(
            f"[POST-G3] comp={post_g3['composite']:.5f} (delta={post_g3['composite']-pre_g3['composite']:+.5f}) "
            f"wall={g3_ev['growth_wall_s']:.2f}s",
            flush=True,
        )

        # 20-step real-data 10L S4 run
        model.train()
        set_arch_telemetry_enabled(model, False)
        torch.npu.reset_peak_memory_stats(device)
        tok_per_step = args.mbs * args.seq_len * args.ga
        moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
        s4_trace = []
        t_s4 = time.perf_counter()
        t_win = t_s4
        for step in range(1, 21):
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()
            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zl_acc = torch.zeros((), dtype=torch.float32, device=device)
            step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                (out.loss / args.ga).backward()
                ce_acc.add_(getattr(model, "_last_ce_loss", out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zl_acc.add_(zl_mb / args.ga)
                for i, m in enumerate(moe_layers):
                    if m.last_expert_counts is not None:
                        step_counts[i].add_(m.last_expert_counts.float())
            gnorm_t = opt.clip_grad_norm_(1.0)
            opt.step()
            with torch.no_grad():
                for m, c in zip(moe_layers, step_counts):
                    m.router_bias.add_(0.002 * torch.sign(c.mean() - c))
            if step in (1, 5, 10, 15, 20):
                torch.npu.synchronize(device)
                lv = float(ce_acc.item())
                zv = float(zl_acc.item())
                gv = float(gnorm_t.item())
                lse_rms = math.sqrt(max(0.0, zv / 1e-4))
                mr = sum(float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts) / max(1, len(step_counts))
                dt_tot = time.perf_counter() - t_s4
                tps = (step * tok_per_step) / max(dt_tot, 1e-6)
                pk = torch.npu.max_memory_allocated(device) / (1024 ** 3)
                rec = {
                    "step": step,
                    "loss": round(lv, 5),
                    "z_loss": round(zv, 6),
                    "lse_rms": round(lse_rms, 3),
                    "grad_norm": round(gv, 4),
                    "moe_max_mean": round(mr, 3),
                    "avg_tok_per_s": round(tps, 1),
                    "peak_hbm_gb": round(pk, 2),
                }
                s4_trace.append(rec)
                print(
                    f"[A5:S4] step={step:02d}/20 loss={lv:.4f} lse={lse_rms:.2f} g={gv:.3f} "
                    f"moe={mr:.2f} tps={tps:,.0f} hbm={pk:.2f}G",
                    flush=True,
                )
        torch.npu.synchronize(device)
        dt_s4 = time.perf_counter() - t_s4
        pk_s4 = torch.npu.max_memory_allocated(device) / (1024 ** 3)
        p_stats_s4 = count_arch_params(model)

        out = {
            "mode": "handoff_a5",
            "device_name": torch.npu.get_device_name(0),
            "mbs": args.mbs,
            "ga": args.ga,
            "tok_per_step": tok_per_step,
            "fast_flags": fast_flags,
            "s3_losses": s3_losses,
            "s3_ckpt_size_gb": round(ckpt_gb, 3),
            "s3_save_s": round(save_s, 3),
            "reload_strict_missing": list(load_res.missing_keys),
            "reload_strict_unexpected": list(load_res.unexpected_keys),
            "reload_loss_before": ref_loss_before,
            "reload_loss_after": ref_loss_after,
            "reload_loss_abs_diff": reload_diff,
            "reload_ok": (reload_diff == 0.0),
            "manifest_compare_a3_vs_a5": manifest_cmp,
            "pre_g3_eval": pre_g3,
            "post_g3_eval": post_g3,
            "g3_delta_comp": round(post_g3["composite"] - pre_g3["composite"], 5),
            "g3_event": g3_ev,
            "param_stats_s4": p_stats_s4,
            "s4_20step_wall_s": round(dt_s4, 3),
            "s4_20step_avg_tps": round((20 * tok_per_step) / max(dt_s4, 1e-6), 1),
            "s4_20step_peak_hbm_gb": round(pk_s4, 2),
            "s4_trace": s4_trace,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_json(args.out_json, out)
        print(f"Saved {args.out_json}", flush=True)
    finally:
        sampler.stop()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unit", "bench_a3", "bench_a5", "ddp_a3", "handoff_a5"], required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--fast-flags-json", type=str, default="")
    ap.add_argument("--manifest-out", type=str, default="")
    ap.add_argument("--compare-manifest", type=str, default="")
    ap.add_argument("--data-root", type=str, default="")
    ap.add_argument("--val-web", type=str, default="")
    ap.add_argument("--val-knowledge", type=str, default="")
    ap.add_argument("--val-math", type=str, default="")
    ap.add_argument("--tokenizer-dir", type=str, default="")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--mbs", type=int, default=4)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "unit":
        run_unit_mode(args)
    elif args.mode == "bench_a3":
        run_bench_mode(args, is_a5=False)
    elif args.mode == "bench_a5":
        run_bench_mode(args, is_a5=True)
    elif args.mode == "ddp_a3":
        run_ddp_a3_mode(args)
    elif args.mode == "handoff_a5":
        run_handoff_a5_mode(args)


if __name__ == "__main__":
    main()
