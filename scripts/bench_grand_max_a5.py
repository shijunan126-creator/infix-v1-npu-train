#!/usr/bin/env python3
"""Benchmark & component micro-profiler for grand_max on Ascend 950PR (A5_TTyPF)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype  # noqa: E402
from infix_v1.arch_variants import (  # noqa: E402
    ArchConfig,
    apply_arch_variants,
    set_arch_telemetry_enabled,
)
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config  # noqa: E402


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().float().reshape(-1), b.detach().float().reshape(-1), dim=0).item())


def run_kernel_unit_tests(device: torch.device) -> dict:
    from infix_v1.fast_grand_max import (
        TritonCausalConv1dK4,
        TritonMHCMixIn,
        TritonMHCMixOut,
        TritonMHCSinkhorn,
    )
    res: dict = {}

    # 1. Causal Conv1d(k=4) - Canon [B, S, C] & Engram [B, S, 4, C]
    for label, shape, add_self, has_res, silu in [
        ("canon_3d", (8, 2048, 1024), True, False, False),
        ("engram_4d", (8, 2048, 4, 1024), False, True, True),
    ]:
        torch.manual_seed(0)
        x = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
        w = torch.randn((shape[-1], 1, 4), device=device, dtype=torch.bfloat16) * 0.1
        r = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5 if has_res else None
        go = torch.randn(shape, device=device, dtype=torch.bfloat16)

        x1, w1 = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        r1 = r.clone().requires_grad_(True) if has_res else None
        if len(shape) == 3:
            xt = x1.transpose(1, 2)
            cv = F.conv1d(F.pad(xt, (3, 0)), w1, groups=shape[-1]).transpose(1, 2)
            y_ref = x1 + cv
        else:
            B, S, n, C = shape
            xt = x1.permute(0, 2, 3, 1).reshape(B * n, C, S)
            cv = F.conv1d(F.pad(xt, (3, 0)), w1, groups=C).view(B, n, C, S).permute(0, 3, 1, 2)
            y_ref = r1 + F.silu(cv)
        y_ref.backward(go)

        x2, w2 = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        r2 = r.clone().requires_grad_(True) if has_res else None
        y_tri = TritonCausalConv1dK4.apply(x2, w2, r2, add_self, silu)
        y_tri.backward(go)

        d = {"cos_y": _cos(y_ref, y_tri), "cos_dx": _cos(x1.grad, x2.grad), "cos_dw": _cos(w1.grad, w2.grad)}
        if has_res:
            d["cos_dr"] = _cos(r1.grad, r2.grad)
        res[label] = d

    # 2. mHC Sinkhorn (K=10) at BOTH init AND extreme trained b_res
    for label, bres_scale in [("mhc_sk_init", 4.0), ("mhc_sk_sharp", 8.0)]:
        torch.manual_seed(1)
        B, S = 8, 2048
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

        res[label] = {
            "cos_hp": _cos(hp1, hp2), "cos_ho": _cos(ho1, ho2), "cos_hr": _cos(m, m2),
            "cos_dp": _cos(p1.grad, p2.grad),
            "cos_dbp": _cos(bp1.grad, bp2.grad), "cos_dbo": _cos(bo1.grad, bo2.grad), "cos_dbr": _cos(br1.grad, br2.grad),
            "dap_rel": float((ap1.grad - ap2.grad).abs() / ap1.grad.abs().clamp_min(1e-8)),
            "dao_rel": float((ao1.grad - ao2.grad).abs() / ao1.grad.abs().clamp_min(1e-8)),
            "dar_rel": float((ar1.grad - ar2.grad).abs() / ar1.grad.abs().clamp_min(1e-8)),
        }

    # 3. mHC MixIn & MixOut
    B, S, C = 8, 2048, 1024
    x = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16) * 0.5
    y = torch.randn((B, S, C), device=device, dtype=torch.bfloat16) * 0.5
    hp = torch.rand((B, S, 4), device=device, dtype=torch.bfloat16)
    ho = torch.rand((B, S, 4), device=device, dtype=torch.bfloat16)
    hr = torch.softmax(torch.randn((B, S, 4, 4), device=device), dim=-1).to(torch.bfloat16)
    gy = torch.randn((B, S, C), device=device, dtype=torch.bfloat16)
    go = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16)

    x1, hp1 = x.clone().requires_grad_(True), hp.clone().requires_grad_(True)
    r_mi = (hp1.unsqueeze(-1) * x1).sum(dim=2); r_mi.backward(gy)
    x2, hp2 = x.clone().requires_grad_(True), hp.clone().requires_grad_(True)
    t_mi = TritonMHCMixIn.apply(x2, hp2); t_mi.backward(gy)
    res["mhc_mixin"] = {"cos_y": _cos(r_mi, t_mi), "cos_dx": _cos(x1.grad, x2.grad), "cos_dhp": _cos(hp1.grad, hp2.grad)}

    x1, y1, hr1, ho1 = x.clone().requires_grad_(True), y.clone().requires_grad_(True), hr.clone().requires_grad_(True), ho.clone().requires_grad_(True)
    r_mo = torch.matmul(hr1, x1) + ho1.unsqueeze(-1) * y1.unsqueeze(2); r_mo.backward(go)
    x2, y2, hr2, ho2 = x.clone().requires_grad_(True), y.clone().requires_grad_(True), hr.clone().requires_grad_(True), ho.clone().requires_grad_(True)
    t_mo = TritonMHCMixOut.apply(x2, y2, hr2, ho2); t_mo.backward(go)
    res["mhc_mixout"] = {
        "cos_y": _cos(r_mo, t_mo), "cos_dx": _cos(x1.grad, x2.grad),
        "cos_dy": _cos(y1.grad, y2.grad), "cos_dhr": _cos(hr1.grad, hr2.grad), "cos_dho": _cos(ho1.grad, ho2.grad),
    }

    # Quick micro-benchmarks for eager vs triton
    def _bench(fn, n_warm=5, n_it=20):
        for _ in range(n_warm):
            fn()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_it):
            fn()
        torch.npu.synchronize(device)
        return (time.perf_counter() - t0) * 1000.0 / n_it

    # Benchmark at mbs=16, S=2048, C=1024
    B, S, C = 16, 2048, 1024
    x = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16)
    x3 = torch.randn((B, S, C), device=device, dtype=torch.bfloat16)
    w = torch.randn((C, 1, 4), device=device, dtype=torch.bfloat16)
    y = torch.randn((B, S, C), device=device, dtype=torch.bfloat16)
    pr = torch.randn((B, S, 24), device=device, dtype=torch.bfloat16)
    hp = torch.rand((B, S, 4), device=device, dtype=torch.bfloat16)
    ho = torch.rand((B, S, 4), device=device, dtype=torch.bfloat16)
    hr = torch.softmax(torch.randn((B, S, 4, 4), device=device), dim=-1).to(torch.bfloat16)
    ap = torch.tensor(0.01, device=device, dtype=torch.float32)
    ao = torch.tensor(0.01, device=device, dtype=torch.float32)
    ar = torch.tensor(0.01, device=device, dtype=torch.float32)
    bp = torch.zeros(4, device=device, dtype=torch.float32)
    bo = torch.zeros(4, device=device, dtype=torch.float32)
    br = 4.0 * torch.eye(4, device=device, dtype=torch.float32)
    go3 = torch.randn((B, S, C), device=device, dtype=torch.bfloat16)
    go4 = torch.randn((B, S, 4, C), device=device, dtype=torch.bfloat16)
    ghp = torch.randn((B, S, 4), device=device, dtype=torch.bfloat16)
    gho = torch.randn((B, S, 4), device=device, dtype=torch.bfloat16)
    ghr = torch.randn((B, S, 4, 4), device=device, dtype=torch.bfloat16)

    def _cv_eag():
        xt = x3.detach().requires_grad_(True); wt = w.detach().requires_grad_(True)
        out = xt + F.conv1d(F.pad(xt.transpose(1, 2), (3, 0)), wt, groups=C).transpose(1, 2)
        out.backward(go3)
    def _cv_tri():
        xt = x3.detach().requires_grad_(True); wt = w.detach().requires_grad_(True)
        out = TritonCausalConv1dK4.apply(xt, wt, None, True, False)
        out.backward(go3)
    def _sk_eag():
        pt = pr.detach().requires_grad_(True)
        pp, po, prs = pt.float().split((4, 4, 16), dim=-1)
        h1 = torch.sigmoid(ap * pp + bp); h2 = 2.0 * torch.sigmoid(ao * po + bo)
        tr = (ar * prs).view(B, S, 4, 4) + br
        m = torch.exp(tr - tr.amax(dim=(-2, -1), keepdim=True)).clamp_min(1e-12)
        for _ in range(10):
            m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-12)
        (h1 * ghp.float()).sum().add((h2 * gho.float()).sum()).add((m * ghr.float()).sum()).backward()
    def _sk_tri():
        pt = pr.detach().requires_grad_(True)
        h1, h2, m = TritonMHCSinkhorn.apply(pt, ap, ao, ar, bp, bo, br, 10)
        (h1.float() * ghp.float()).sum().add((h2.float() * gho.float()).sum()).add((m.float() * ghr.float()).sum()).backward()
    def _mi_eag():
        xt = x.detach().requires_grad_(True); hpt = hp.detach().requires_grad_(True)
        (hpt.unsqueeze(-1) * xt).sum(dim=2).backward(go3)
    def _mi_tri():
        xt = x.detach().requires_grad_(True); hpt = hp.detach().requires_grad_(True)
        TritonMHCMixIn.apply(xt, hpt).backward(go3)
    def _mo_eag():
        xt = x.detach().requires_grad_(True); yt = y.detach().requires_grad_(True)
        hrt = hr.detach().requires_grad_(True); hot = ho.detach().requires_grad_(True)
        (torch.matmul(hrt, xt) + hot.unsqueeze(-1) * yt.unsqueeze(2)).backward(go4)
    def _mo_tri():
        xt = x.detach().requires_grad_(True); yt = y.detach().requires_grad_(True)
        hrt = hr.detach().requires_grad_(True); hot = ho.detach().requires_grad_(True)
        TritonMHCMixOut.apply(xt, yt, hrt, hot).backward(go4)

    res["bench_ms_mbs16_fb"] = {
        "canon_k4": {"eager": round(_bench(_cv_eag), 3), "triton": round(_bench(_cv_tri), 3)},
        "mhc_sinkhorn": {"eager": round(_bench(_sk_eag), 3), "triton": round(_bench(_sk_tri), 3)},
        "mhc_mixin": {"eager": round(_bench(_mi_eag), 3), "triton": round(_bench(_mi_tri), 3)},
        "mhc_mixout": {"eager": round(_bench(_mo_eag), 3), "triton": round(_bench(_mo_tri), 3)},
    }
    return res


def bench_config(
    label: str,
    preset: str,
    num_layers: int,
    n_routed: int,
    top_k: int,
    mbs: int,
    ga: int,
    seq_len: int,
    is_grand_max: bool,
    use_mxfp8_hid: bool,
    arch_fast_flags: dict,
    steps: int,
    warmup: int,
    device: torch.device,
) -> dict:
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats(device)
    cfg = build_stage_config(
        preset, num_layers=num_layers, n_routed_experts=n_routed,
        num_experts_per_tok=top_k, attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device)
    fast_cfg = FastNPUConfig(
        use_triton_cswiglu=True,
        preshift_labels=True,
        use_mxfp8_linear=use_mxfp8_hid,
        use_mxfp8_lm_head=False,
        use_mxfp8_moe=False,
        z_loss_weight=1e-4,
    )
    patch_infix_fast_npu(model, fast_cfg)
    if is_grand_max:
        acfg = ArchConfig(
            use_mhc=True, mhc_n=4, mhc_sinkhorn_iters=10,
            use_engram=True, engram_lr_mult=3.0,
            gated_attn_mode="headwise",
            use_canon=True, canon_kernel=4,
            use_value_res=True,
            **arch_fast_flags,
        )
        apply_arch_variants(model, acfg, tokenizer_dir=None)
    set_arch_telemetry_enabled(model, False)

    opt = FastBF16MasterMuon(
        model.named_parameters(), lr=3.7e-4, momentum=0.95, ns_steps=5,
        weight_decay=0.1, bf16_buf=True, engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )
    model.train()
    x = torch.randint(0, cfg.vocab_size, (mbs, seq_len), device=device, dtype=torch.long)
    y = torch.randint(0, cfg.vocab_size, (mbs, seq_len), device=device, dtype=torch.long)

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
        "label": label, "num_layers": num_layers, "n_routed": n_routed, "top_k": top_k,
        "mbs": mbs, "ga": ga, "tok_per_step": tok_per_step,
        "mxfp8_hid": use_mxfp8_hid, "arch_flags": arch_fast_flags,
        "step_ms": round(step_ms, 2), "tok_per_s": round(tps, 1), "peak_hbm_gb": round(pk_hbm, 2),
    }
    del opt, model, x, y
    GLOBAL_MX_CACHE.clear()
    torch.npu.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unit", "baseline", "ladder", "all"], default="all")
    ap.add_argument("--out-json", type=str, default="results_grand_max_a5/bench.json")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    out: dict = {}
    if args.mode in ("unit", "all"):
        print("=== UNIT TESTS & MICROBENCH ===", flush=True)
        out["unit"] = run_kernel_unit_tests(device)
        print(json.dumps(out["unit"], indent=2), flush=True)

    if args.mode in ("baseline", "all"):
        print("=== BASELINE BENCH ===", flush=True)
        rows = []
        for spec in [
            ("M0_vanilla_md_mxfp8_m16g8", 10, 64, 4, 16, 8, False, True, {}),
            ("G0_grand_max_eager_bf16_m8g16", 10, 64, 4, 8, 16, True, False, {}),
            ("G0_grand_max_eager_bf16_m16g8", 10, 64, 4, 16, 8, True, False, {}),
            ("G1_grand_max_eager_mxfp8_m8g16", 10, 64, 4, 8, 16, True, True, {}),
            ("G1_grand_max_eager_mxfp8_m16g8", 10, 64, 4, 16, 8, True, True, {}),
        ]:
            try:
                r = bench_config(spec[0], "md", spec[1], spec[2], spec[3], spec[4], spec[5], 2048, spec[6], spec[7], spec[8], steps=args.steps, warmup=args.warmup, device=device)
                print(json.dumps(r), flush=True)
                rows.append(r)
            except Exception as e:
                print(f"FAIL {spec[0]}: {e}", flush=True)
                rows.append({"label": spec[0], "error": str(e)})
        out["baseline"] = rows

    if args.mode in ("ladder", "all"):
        print("=== ABLATION LADDER (md 1.03B grand_max) ===", flush=True)
        rows = []
        f_eng = {"fast_engram": True}
        f_eng_all = {"fast_engram": True, "fast_engram_bf16_gate": True, "fast_engram_mxfp8": True}
        f_sk = {**f_eng_all, "fast_mhc_sinkhorn": True}
        f_mi = {**f_sk, "fast_mhc_mixin": True}
        f_mo = {**f_mi, "fast_mhc_mixout": True}
        f_dr = {**f_mo, "fast_mhc_deferred_rms": True}
        for spec in [
            ("G0_eager_bf16_m8g16", 10, 64, 4, 8, 16, True, False, {}),
            ("G1_eager_mxfp8_m16g8", 10, 64, 4, 16, 8, True, True, {}),
            ("G2_fast_engram_rmsnorm_m8g16", 10, 64, 4, 8, 16, True, True, f_eng),
            ("G3_fast_engram_full_m8g16", 10, 64, 4, 8, 16, True, True, f_eng_all),
            ("G4_plus_triton_sinkhorn128_m8g16", 10, 64, 4, 8, 16, True, True, f_sk),
            ("G5_plus_triton_mixin_m8g16", 10, 64, 4, 8, 16, True, True, f_mi),
            ("G6_plus_triton_mixout_m8g16", 10, 64, 4, 8, 16, True, True, f_mo),
            ("G7_plus_deferred_rms_m8g16", 10, 64, 4, 8, 16, True, True, f_dr),
            ("G7_plus_deferred_rms_m16g8", 10, 64, 4, 16, 8, True, True, f_dr),
            ("G7_bf16_all_fused_m8g16", 10, 64, 4, 8, 16, True, False, f_dr),
            ("G7_S1_6L_E32_k2_m8g16", 6, 32, 2, 8, 16, True, True, f_dr),
            ("G7_S2_6L_E32_k4_m8g16", 6, 32, 4, 8, 16, True, True, f_dr),
            ("G7_S3_6L_E64_k4_m8g16", 6, 64, 4, 8, 16, True, True, f_dr),
        ]:
            try:
                r = bench_config(spec[0], "md", spec[1], spec[2], spec[3], spec[4], spec[5], 2048, spec[6], spec[7], spec[8], steps=args.steps, warmup=args.warmup, device=device)
                print(json.dumps(r), flush=True)
                rows.append(r)
            except Exception as e:
                print(f"FAIL {spec[0]}: {e}", flush=True)
                rows.append({"label": spec[0], "error": str(e)})
        out["ladder"] = rows

    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {p}", flush=True)


if __name__ == "__main__":
    main()
