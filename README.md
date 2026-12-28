# infix-v1-npu-train

[English](README.md) | [简体中文](README_zh.md)

End-to-end **Ascend NPU** (`950PR` & `910C`) pretraining, kernel acceleration, scaling-law verification, and frontier architecture ablation suite for **InfiX-V1**.

## At a Glance

| Track | Hardware | Key Verified Result | Artifacts |
|---|---|---|---|
| **Frontier Architecture Ablation** *(19 Iso-FLOPs runs: 14 `s10` + 5 `md`)* | Dual-die Ascend 910C (`A3`) | **`md5_grand_max`**: `comp=2.91854` (**`-0.12146` / `ppl 20.91 → 18.51`**); **`md4_grand_fast`**: `2.95711` (**`-0.08289`**, **`+42.9%` faster**, stock PyTorch) | [`results_arch_a3/`](results_arch_a3/) |
| **`grand_max` Ascend 950PR Optimization** *(Triton `mHC` + fast `Engram` + `mxfp8_hid`)* | 1× Ascend 950PR (`A5`) | **`42,064 → 56,519 tok/s` (`+34.4%` vs `G0` / `+30.3%` vs `G1`)**, HBM **`83.6 → 48.3 GiB`**, `S1–S3` **`78.6k–82.2k tok/s`**, 100-step parity **`-0.0387`** (better!) | [`results_grand_max_a5/`](results_grand_max_a5/) |
| **PACE Training Recipe** *(InfiGrow + Muon + WSD + InfiCoScale + BS-Ramp)* | 1× Ascend 950PR (`A5`) | Full PACE cuts **`69.30%` FLOPs** vs AdamW+Cosine (`ppl 83.81 → 44.68`); Complete PACE wins **all 3 domains** (`comp -0.0437`, `math -0.0914`) | [`results_infigrow/`](results_infigrow/), [`results_muon/`](results_muon/), [`results_pace_full/`](results_pace_full/) |
| **Training Speed Engine** *(BSND Sink FA, Triton SwiGLU, MXFP8, Fast Muon)* | 1× Ascend 950PR (`A5`) | **`md` (`1.03B`)**: `47,808 →` **`108,067 tok/s` (`2.26×`)**; **`mini` (`1.90B`)**: `33,886 →` **`81,650 tok/s` (`2.41×`)**; `15.4B` Chinchilla ETA `89.5h → 39.6h` | [`results_speed/`](results_speed/) |
| **Long-Horizon Pretraining & Drift Fix** *(`FastNpuLinearCEZLoss` + `mxfp8_hid`)* | 1× Ascend 950PR (`A5`) | Fixed CANN silent z-loss bug & BF16 logit drift (`-0.4120` loss / `-33.8%` PPL @ `1.01B`); paused cleanly at **`1.900B` tok (`comp=2.75773`, `ppl=15.76`)** | [`results_pretrain_15b/`](results_pretrain_15b/) |
| **FineWeb-Edu Scaling Laws** *(100.66M 10L + 16.78M 6-model baseline)* | 1× Ascend 950PR (`A5`) | Joint Chinchilla **`R² = 0.9960`** (`α=0.270, β=0.189`); LOO `mini 1.90B` error **`0.42%`** (`0.23%` 1D) | [`results_100m/`](results_100m/), [`results/`](results/) |
| **Faithful InfiX-V1 & NPU Kernels** *(6 presets: `240.6M` → `1.90B`)* | Ascend 950PR / 910C | Exact `NpuSinkFlashAttention` & `NpuGroupedMatmulFunction` (**`>0.99997`** fwd/bwd cosine parity, zero MoE routing mismatch) | [`infix_v1/`](infix_v1/) |

## Table of Contents

- [1. Frontier Architecture Validation for Limited Compute](#1-frontier-architecture-validation-for-limited-compute)
- [2. PACE Training Recipe (Growth, Muon, WSD & Curriculum)](#2-pace-training-recipe-growth-muon-wsd--curriculum)
- [3. Ascend 950PR Speed Optimization & Long-Horizon Pretraining](#3-ascend-950pr-speed-optimization--long-horizon-pretraining)
- [4. FineWeb-Edu Scaling Laws](#4-fineweb-edu-scaling-laws)
- [5. Base InfiX-V1 Invariants & Ascend NPU Kernel Fixes](#5-base-infix-v1-invariants--ascend-npu-kernel-fixes)
- [6. Repository Layout & Reproduction](#6-repository-layout--reproduction)
- [License](#license)

---

## 1. Frontier Architecture Validation for Limited Compute

To maximize intelligence per unit of compute (**"optimal intelligence under limited compute"**), we implemented composable, opt-in variants in [`infix_v1/arch_variants.py`](infix_v1/arch_variants.py) (leaving `modeling_infix_v1.py` untouched) and ran **19 strict Iso-FLOPs Pure BF16 WSD experiments** (`14` `s10` + `5` `md 1.03B`, `FLOPs/Base = 1.0000`) on **dual-die `A3_xabEA` (`2× Ascend910_9362`, `61.3 GiB HBM`/die, billed as `1× NPU`)**. All runs use the same strictly disjoint `1.30B`-token 3-domain corpus (`FineWeb-Edu 55% / Wikipedia-EN 23% / FineMath-4+ 22%`, `val.bin` from shard `0`, `train` from shard `>= 1`), `FastBF16MasterMuon`, and `FastNpuLinearCEZLoss` (`z=1e-4`).

### Tested Mechanisms

| Mechanism | Source / Idea | Key Implementation Detail |
|---|---|---|
| **`mHC`** | DeepSeek Manifold-Constrained Hyper-Connections | `n=4` residual streams, `npu_rms_norm` + BF16 Cube gating, `K=10` FP32 Sinkhorn-Knopp Birkhoff projection |
| **`Engram`** | DeepSeek Conditional N-gram Memory | NFKC+lower vocab LUT (`129,280 → 101,160`), causal hashed `2/3-gram` lookup (`50.34M` sparse params @ layers `1, 5`, AdamW `wd=0, lr_mult=3.0`), raw V proj, zero-init causal `Conv1d(k=4)` |
| **`Loop-Iso` / `Loop-Growth`** | Weight-shared recurrent depth (`R=2` / `R:1→2`) | `L0` dense Full + 4 shared MoE core layers `[S,S,S,F]` + `L5` Full MoE, `loop_inject_alpha`, per-loop `router_bias` |
| **`InfiGrow`** *(patched)* | Progressive 4-stage model growth | `grow_topk`, `grow_experts_patched`, `grow_depth_stack_patched` with fused QKV/MoE + `FastBF16MasterMuon` + `mHC`/`Engram` state migration |
| **`Block AttnRes`** | Kimi (`2026.03`, `block_size=2`) | Depth-wise softmax attention over block partial sums, RMSNorm keys, zero-init FP32 pseudo-query (`+30,720` params on `s10`, `0.05%`) |
| **`Gated Attention`** | Qwen3-Next (NeurIPS 2025, `G1 Headwise`) | Post-SDPA per-head sigmoid gate suppressing attention sinks |
| **`Canon-A/C + Value Residual`** | Meta FAIR + `ResFormer` / `SATFormer` | Zero-init causal depthwise `Conv1d(k=4)` pre-attn/pre-FFN mixers + separate `full`/`swa` anchor value residual (`sigmoid(-2.2) ≈ 0.10`) |
| **`Sequential MTP`** | DeepSeek-V3 (`depth=1, k=2`) | Shared `embed_tokens`/`lm_head`, `mtp_weight=0.3`, pure NTP eval (extra `9.44M` active params billed honestly at Iso-FLOPs) |

### Stage 1: `s10` 14-Arm Iso-FLOPs Screen (`1.760e17` FLOPs)

![InfiX-V1 s10 14-Arm Iso-FLOPs Architecture Ablation](results_arch_a3/figures/s10_14arms.png)

| Arm | Total / Act (M) | Tokens (M) | FLOPs/Base | Wall (h) | Tok/s | HBM (G) | Web | Know | Math | **Comp Loss** | **ΔLoss** | **PPL** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`arm14_grand_fast`** | 627 / 60.0 | 608.0 | 1.0000 | **4.06** | **42,323** | 33.3 | **3.4670** | **3.4177** | **2.4951** | **3.12663** | **-0.11157** | **22.80** |
| `arm13_grand_max` | 631 / 63.8 | 564.7 | 1.0000 | 5.28 | 30,130 | 37.2 | 3.4675 | 3.4192 | 2.5017 | 3.12948 | -0.10872 | 22.86 |
| `arm7_combo_infigrow_mhc_eng` | 631 / 63.7 | 565.8 | 1.0000 | 5.31 | 30,073 | 36.3 | 3.4709 | 3.4185 | 2.5088 | 3.13273 | -0.10547 | 22.94 |
| `arm8_combo_loopgrow_mhc_eng` | 466 / 63.7 | 552.9 | 0.9999 | 4.95 | 31,349 | 33.1 | 3.4910 | 3.4434 | 2.5426 | 3.15898 | -0.07922 | 23.55 |
| `arm2_mhc` | 577 / 59.7 | 490.9 | 1.0000 | 4.41 | 31,151 | 30.4 | 3.5193 | 3.4663 | 2.5728 | 3.18612 | -0.05208 | 24.19 |
| `arm5_infigrow` | 575 / 58.3 | 632.1 | 1.0000 | 3.14 | 56,801 | 26.8 | 3.5312 | 3.4863 | 2.5779 | 3.19849 | -0.03971 | 24.50 |
| `arm9_block_attnres` | 575 / 58.3 | 503.1 | 1.0000 | 3.30 | 42,608 | 29.1 | 3.5366 | 3.4937 | 2.5852 | 3.20516 | -0.03304 | 24.66 |
| `arm6_loop_grow` | 411 / 58.3 | 615.1 | 1.0000 | 2.82 | 61,194 | 23.8 | 3.5459 | 3.5029 | 2.5875 | 3.21212 | -0.02608 | 24.83 |
| `arm11_canon_vres` | 575 / 58.3 | 502.8 | 1.0000 | **2.81** | **50,036** | 25.8 | 3.5554 | 3.5083 | 2.6110 | 3.22489 | -0.01331 | 25.15 |
| `arm12_mtp_d1` | 585 / 67.7 | 433.1 | 1.0000 | 3.51 | 34,521 | 26.4 | 3.5544 | 3.5127 | 2.6122 | 3.22644 | -0.01176 | 25.19 |
| `arm3_engram` | 627 / 59.8 | 490.0 | 1.0000 | 2.89 | 47,514 | 27.0 | 3.5603 | 3.5107 | 2.6130 | 3.22803 | -0.01017 | 25.23 |
| `arm10_gated_attn` | 575 / 58.3 | 502.7 | 1.0000 | 2.87 | 49,075 | 25.7 | 3.5623 | 3.5166 | 2.6127 | 3.23051 | -0.00769 | 25.29 |
| `arm1_baseline` | 575 / 58.3 | 503.3 | 1.0000 | 2.81 | 50,166 | 25.3 | 3.5693 | 3.5215 | 2.6238 | 3.23820 | +0.00000 | 25.49 |
| `arm4_loop_iso` | 411 / 58.3 | 503.3 | 1.0000 | 2.53 | 55,553 | 23.8 | 3.5923 | 3.5503 | 2.6451 | 3.26257 | +0.02437 | 26.12 |

### Stage 2: `md (1.03B)` 5-Arm Confirmation Showdown (`6.357e17` FLOPs)

![InfiX-V1 md (1.03B) 5-Arm Iso-FLOPs Architecture Showdown](results_arch_a3/figures/md_5arms.png)

| Arm | Total / Act (M) | Tokens (M) | FLOPs/Base | Wall (h) | Tok/s | HBM (G) | Web | Know | Math | **Comp Loss** | **ΔLoss** | **PPL** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`md5_grand_max`** | 1091 / 139.1 | 946.7 | 1.0000 | 11.80 | 22,483 | 49.9 | **3.2549** | **3.2075** | **2.2932** | **2.91854** | **-0.12146** | **18.51** |
| `md3_combo_infigrow_mhc_eng` | 1091 / 138.8 | 948.5 | 1.0000 | 10.97 | 24,216 | 48.5 | 3.2808 | 3.2366 | 2.3173 | 2.94486 | -0.09513 | 19.01 |
| **`md4_grand_fast`** | 1086 / 134.0 | 990.5 | 1.0000 | **8.62** | **32,134** | **45.0** | 3.2991 | 3.2407 | 2.3315 | **2.95711** | **-0.08289** | **19.24** |
| `md2_infigrow_engram` | 1086 / 133.7 | 992.9 | 1.0000 | 7.18 | 38,736 | 38.6 | 3.3350 | 3.2791 | 2.3718 | 2.99528 | -0.04472 | 19.99 |
| `md1_baseline` | 1033 / 131.6 | 805.3 | 1.0000 | 6.40 | 35,100 | 33.8 | 3.3733 | 3.3228 | 2.4240 | 3.04000 | +0.00000 | 20.91 |

### Key Conclusions & Two-Regime Recommendation

- **All 4 frontier mechanisms beat baseline at exact `1.0000×` FLOPs**: `Block AttnRes` (`-0.03304`, `+36.8%` faster than `mHC`, halves `G3 6L→10L` shock `+0.126` vs `+0.262`), `Canon-A/C + Value Residual` (`-0.01331`, **`0.0%` wall-clock cost**), `Gated Attention` (`-0.00769`, `+2.1%` wall-clock), and `Sequential MTP` (`-0.01176` even with `-14.0%` fewer tokens, `+24.9%` wall-clock).
- **`Loop-Growth` flips weight-sharing**: static `Loop-Iso` trails baseline (`+0.02437`), whereas `Loop-Growth (R:1→2)` beats baseline by **`-0.02608`** at identical wall-clock (`2.82h` vs `2.81h`), `-28.5%` unique params, and `-1.5 GiB` HBM.
- **Scale-dependent reversal (`s10` → `md 1.03B`)**:
  - At `s10 (0.58B)`, `arm14_grand_fast` (zero `mHC`) wins on **every axis** (`3.12663` vs `3.12948`, **`+40.5%` faster**, `-3.9 GiB` HBM).
  - At **`md (1.03B)`**, **`md5_grand_max` (`InfiGrow + mHC + Engram + Canon+VRes + GatedAttn`)** surges ahead: **`-0.12146` (`ppl 20.91 → 18.51`, Math `-0.1308`)**, widening its edge over `md3` by **`8×`** vs `s10` (`-0.02632` vs `-0.00325`) at only `+7.6%` wall-clock (`11.80h` vs `10.97h`).
- **Two-regime recommendation**:
  - **Compute-bound / custom-kernel champion → `grand_max`**: `InfiGrow + mHC + Engram + Canon+VRes + GatedAttn` (`1.03B`: **`-0.12146`**, `-11.5%` PPL).
  - **Stock-PyTorch wall-clock champion → `grand_fast`**: `InfiGrow + Block AttnRes(b=2) + Engram + Canon+VRes + GatedAttn` (`1.03B`: **`-0.08289`**, **`+42.9%` faster**, `-3.18h` wall, `-4.9 GiB` HBM vs `grand_max`).

*(Earlier Phase 2 checkpoints [`summary_8arms.md`](results_arch_a3/summary_8arms.md) / [`summary_md_3arms.md`](results_arch_a3/summary_md_3arms.md) and final [`summary_14arms.md`](results_arch_a3/summary_14arms.md) / [`summary_md_5arms.md`](results_arch_a3/summary_md_5arms.md) are preserved under `results_arch_a3/`.)*

### `grand_max` Optimization on Ascend 950PR (`results_grand_max_a5/`)

Implemented opt-in fused Triton-Ascend 3.6.0 kernels in [`infix_v1/fast_grand_max.py`](infix_v1/fast_grand_max.py) (enabled via `--fast-grand-max --use-mxfp8-hid` in [`scripts/train_arch_ablation_npu.py`](scripts/train_arch_ablation_npu.py)) plus `Engram` `npu_rms_norm` / `MXFP8` projections and AdamW `_foreach_copy_` write-back. Every kernel passed `cos ≥ 0.999993` against eager (`mhc_sk dap_rel = 1.53e-6`):
- `mhc_mixin (16,256)`: `2.359 → 0.771 ms` (**`3.06×`**) · `mhc_sinkhorn (K=10, BLOCK_R=128)`: `3.238 → 1.621 ms` (**`2.00×`**) · `mhc_mixout (16,256)`: `3.223 → 2.075 ms` (**`1.55×`**) · `TritonDeferredRMSLinear` (zero `x_norm` alloc): `1.041 → 0.778 ms` (**`1.34×`**) · `Engram npu_rms_norm`: `68.59 → 22.99 ms` (**`2.98×`**).

![InfiX-V1 grand_max Optimization on Ascend 950PR](results_grand_max_a5/figures/grand_max_a5_speed.png)

| Stage | Optimization Added (`md 1.03B grand_max`, `262K tok/step`) | `step_ms` | Tok/s | vs `G0` | vs `G1` | Peak HBM |
|---|---|---:|---:|---:|---:|---:|
| `G0` | Eager BF16 (`mbs=8, ga=16`) | `6,232` | `42,064` | `1.00×` | — | `46.16 GiB` |
| `G1` | + `mxfp8_hid` (`mbs=16, ga=8`) | `6,043` | `43,377` | `1.03×` | `1.00×` | `83.55 GiB` |
| `G2` | + `fast_engram` (`npu_rms_norm`) | `5,442` | `48,169` | `1.15×` | `1.11×` | `51.78 GiB` |
| `G3` | + `bf16_gate` + `mxfp8 w_k/w_v` | `5,343` | `49,065` | `1.17×` | `1.13×` | `47.22 GiB` |
| `G4` | + `TritonMHCSinkhorn (BLOCK_R=128)` | `5,186` | `50,549` | `1.20×` | `1.17×` | `50.74 GiB` |
| `G5` | + `TritonMHCMixIn (16, 256)` | `4,948` | `52,982` | `1.26×` | `1.22×` | `52.78 GiB` |
| `G6` | + `TritonMHCMixOut (16, 256)` | `4,741` | `55,291` | `1.31×` | `1.27×` | `46.67 GiB` |
| **`G7`** | **+ `TritonDeferredRMSLinear` (`mbs=8, ga=16`)** | **`4,638`** | **`56,519`** | **`1.344×`** | **`1.303×`** | **`48.25 GiB`** |
| `G7 S1–S3` | InfiGrow `6L` stages (`S1 / S2 / S3`, `mbs=8, ga=16`) | `3,189–3,336` | **`82.2k / 79.2k / 78.6k`** | — | — | `48.6–54.2 GiB` |

- **100-step real 3-domain parity (`13.1M tok/arm`, `mbs=8, ga=8`, `z=1e-4`)**: `eager_bf16` **`5.89421`** (`40.8k/s`) vs `opt_bf16` **`5.87012`** (`-0.02409`, `52.6k/s`) vs `opt_mxfp8_hid` **`5.85547`** (`-0.03874`, `54.0k/s`, `lse=11.03`).
- **40-step full-growth (`G1/G2/G3`)**: passed cleanly (`avg_tps=60,446 tok/s`, `peak=42.93 GiB`, `G1/G2` Δ=`0.000`).
- **Projected `md` `15.4B` Chinchilla wall-clock on 1× 950PR**: `~65.1h` for `15.4B` tokens directly (`~81.0h` for `19.1B` InfiGrow tokens matching static `15.4B` FLOPs, saving `~24.5h` vs eager `grand_max`).

---

## 2. PACE Training Recipe (Growth, Muon, WSD & Curriculum)

On a single **Ascend 950PR**, we reproduced and isolated every component of InfiX-V1's **PACE** training recipe at exact Iso-FLOPs (`md` `1.03B`, `C_act ≈ 7.945e16`) using [`infix_v1/growth.py`](infix_v1/growth.py), [`infix_v1/muon.py`](infix_v1/muon.py), and [`infix_v1/curriculum.py`](infix_v1/curriculum.py):

- **`InfiGrow` (4-stage growth)**: `G1` `top_k: 2→4` · `G2` hot-expert duplication `E: 32→64` (`0.01·σ` relative noise) · `G3` depth stacking `6L→10L` (`[0..4, 1..4, 5]`, FP32 guards preserved).
- **Hybrid `Muon`**: 5-step BF16 Newton-Schulz orthogonalization on 2D hidden linears & batched 3D MoE tensors (`767.95M` params, RMS scaling `0.2·√max(m,n)`); AdamW on embeddings/router/norms/sink (`265.38M` params); saves **`2.87–2.89 GiB` HBM**.

### 2.1 `InfiGrow + Muon + WSD` 5-Way Iso-FLOPs Ablation (`FineWeb-Edu`, `results_infigrow/`, `results_muon/`)

![InfiX-V1 5-Way Iso-FLOPs Ablation](results_muon/figures/infix_v1_muon_pace_comparison.png)

| Method | Opt | Steps | Tokens | $C_{\text{act}}$ | Val Loss | Val PPL | vs Cosine | FLOPs Saved vs Cosine | Wall | Avg tok/s | Peak HBM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static AdamW + Cosine | `adamw` | `1536` | `100.66M` | `7.9457e16` | `4.42850` | `83.81` | — | — | `35.3 min` | `47,581` | `37.49 GiB` |
| Static AdamW + WSD | `adamw` | `1536` | `100.66M` | `7.9457e16` | `4.21779` | `67.88` | `-0.21071` | — | `35.0 min` | `47,964` | `37.49 GiB` |
| InfiGrow + AdamW + WSD | `adamw` | `1824` | `119.54M` | `7.9427e16` | `4.08391` | `59.38` | `-0.34459` | `36.85%` | `37.0 min` | `55,967` | `37.46 GiB` |
| Static Muon + WSD | `muon` | `1536` | `100.66M` | `7.9457e16` | `3.85950` | `47.44` | `-0.56900` | `56.17%` | `37.2 min` | `45,129` | `34.62 GiB` |
| **Full PACE (`InfiGrow + Muon + WSD`)** | `muon` | `1824` | `119.54M` | `7.9427e16` | **`3.79962`** | **`44.68`** | **`-0.62888`** | **`69.30%`** | `39.1 min` | `53,091` | **`34.60 GiB`** |

WSD (`-0.211`), Muon (`-0.358` static / `-0.284` w/ InfiGrow), and InfiGrow (`-0.134` w/ AdamW / `-0.060` w/ Muon) all **stack additively**, cutting PPL nearly in half (**`83.81 → 44.68`**). `Full PACE` also saves `52.95%` FLOPs vs Static AdamW+WSD and `38.77%` vs InfiGrow+AdamW+WSD.

<details>
<summary><b>Details: InfiGrow-only figure & G1/G2/G3 transition continuity</b></summary>

![InfiX-V1 PACE InfiGrow + WSD Comparison](results_infigrow/figures/infix_v1_infigrow_comparison.png)

| Event | Step | Operation | $N_{\text{act}}$ | AdamW ΔLoss (time) | **Muon / Full PACE ΔLoss (time)** |
|---|---:|---|---|---|---|
| **G1** | `240` | `grow_topk` (`2 → 4`) | `67.42M → 79.22M` | `+0.00474` (`0.00s`) | **`+0.00217`** (`0.00s`) |
| **G2** | `432` | `grow_experts` (`32 → 64`) | `79.22M → 79.38M` | `+0.02844` (`0.21s`) | **`+0.01195`** (`0.32s`) |
| **G3** | `672` | `grow_depth_stack` (`6L → 10L`) | `79.38M → 131.56M` | `+0.09266` (`5.16s`) | **`+0.06404`** (`5.03s`) |

</details>

### 2.2 Complete PACE: `InfiCoScale` & Dynamic BS Ramp-up (`results_pace_full/`)

Strict 1-epoch 3-domain ablation (`FineWeb-Edu 54.74%`, `Wikipedia-EN 25.00%`, `FineMath-4+ 20.26%`, identical `119.54M` tokens & `C_act = 7.9427e16` across all 3 arms):

![InfiX-V1 Complete PACE: InfiCoScale + Dynamic Batch Size Ramp-up](results_pace_full/figures/infix_v1_pace_inficoscale_bsramp.png)

| Method | Steps | Web | Knowledge | Math | **Composite** | PPL | vs Static Mix | Wall | Avg tok/s | Peak HBM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static Mix (`ga=8`) | `1824` | `3.9245` | `3.7045` | `3.0254` | `3.55145` | `34.86` | — | `38.93 min` | `53,336` | `34.60 GiB` |
| InfiCoScale (`ga=8`) | `1824` | `3.9557` | `3.7279` | `3.0015` | `3.56168` | `35.22` | `+0.01023` | `38.92 min` | `53,353` | `34.60 GiB` |
| **InfiCoScale + BS-Ramp (`ga 2→16`)** | `2688` | **`3.9091`** | **`3.6801`** | **`2.9340`** | **`3.50772`** | **`33.37`** | **`-0.04373`** | `39.47 min` | **`55,469`** | `34.60 GiB` |

`InfiCoScale` alone improves Math (`-0.0239`) at a slight Web/Knowledge tradeoff under fixed batch size; pairing it with **Dynamic BS Ramp-up (`16K → 128K tok/step`, `√(ga/8)` LR scaling)** unlocks simultaneous gains on **all 3 domains** (`math -0.0914`, `-4.3%` PPL) at `+4.0%` throughput.

---

## 3. Ascend 950PR Speed Optimization & Long-Horizon Pretraining

### 3.1 Single-NPU Training Speed Engine (`2.26× md` / `2.41× mini`, `results_speed/`)

Opt-in DeepSeek-V3 / MindSpeed-inspired stack in [`infix_v1/fast_npu.py`](infix_v1/fast_npu.py) & [`infix_v1/triton_kernels.py`](infix_v1/triton_kernels.py) (zero changes to `modeling_infix_v1.py`):

1. **Pre-`lm_head` slicing** (`67 MB` vs `8.4 GB` logits → saves `252 ms/step` + `~20 GiB` HBM).
2. **Fused Ascend C ops**: `npu_rms_norm` (`8.30×` fwd), cached BSND `npu_rotary_mul` (`3.45×`), `npu_cross_entropy_loss` (`1.89×`), fused `qkv`/`gate_up` + MoE `gate_up` GroupedMatmul (`1.37×`).
3. **BSND Sink FlashAttention** (`sparse_mode=3/4`, FP32 `lse`/`sink` grad → `4.131 → 1.105 ms`, **`3.74×`**, `cos ≥ 0.999996`).
4. **`TritonClampedSwiGLU`** (`triton 3.6.0`, `limit=16.0` → **`1.71×`**, `cos_y=0.999996`; 910C UB overflow fixed via `BLOCK_D=min(128, ...)`).
5. **`FastBF16MasterMuon`**: contiguous 3D slab NS5 (**`7.38×`**), zero-copy `[2E, I, H]` MoE view, `baddbmm` NS5 (`1.98×`), BF16 momentum buffer, `_foreach_` clip/AdamW.
6. **Dual-Axis `MXFP8`** (`float8_e4m3fn` + `float8_e8m0fnu`, `block_size=32`, **`2.00×` GEMM**, `cos=0.99914`) with per-step weight quant cache.
7. **`PinnedRAMPrefetcher`**: Host RAM preload + async H2D ring buffer (`<1%` real-data overhead).

![InfiX-V1 Ascend 950PR Training Speed Optimization](results_speed/figures/infix_v1_speed_optimization.png)

| Config | Model | `mbs / ga` | Peak tok/s | Speedup | Peak HBM | 100-Step Real `val_loss` (`Δ`) |
|---|---|---:|---:|---:|---:|---:|
| `S0_base` | `md` (`1.03B`) | `4 / 16` | `47,808` | `1.00×` | `34.62 GiB` | `6.67422` (`—`, `47.7k/s`) |
| `S2c_final_bf16` *(Pure BF16)* | `md` (`1.03B`) | `16 / 8` | **`94,860`** | **`1.98×`** | `46.80 GiB` | **`6.67627` (`+0.00205`, `87.5k/s`)** |
| `S3e_final_mxlin` *(BF16 `lm_head`)* | `md` (`1.03B`) | `16 / 4` | **`96,739`** | **`2.02×`** | `47.05 GiB` | **`6.67871` (`+0.00449`, `90.6k/s`)** |
| `S3f_final_mxlm` *(Full MXFP8)* | `md` (`1.03B`) | `16 / 4` | **`105,234`** | **`2.20×`** | `47.83 GiB` | **`6.68994` (`+0.01572`, `98.8k/s`)** |
| `S3g_mxlm_ga8` *(`262K tok/step`)* | `md` (`1.03B`) | `16 / 8` | **`108,067`** | **`2.26×`** | `47.67 GiB` | — |
| `MINI_S0_orig` | `mini` (`1.90B`) | `4 / 8` | `33,886` | `1.00×` | `46.82 GiB` | — |
| `MINI_S2c_bf16` | `mini` (`1.90B`) | `8 / 4` | **`61,483`** | **`1.81×`** | `40.55 GiB` | — |
| `MINI_S3f_mxlm_ga8` | `mini` (`1.90B`) | `16 / 8` | **`81,650`** | **`2.41×`** | `62.01 GiB` | — |

<details>
<summary><b>Details: Rejected optimizations & Time-to-Target projections</b></summary>

**Rejected / Negative Results (verified on Ascend 950PR):**
- `npu_moe_gating_top_k`: backward `cos_grad = -0.015875` (CANN `9.3.0-beta.2` autograd bug).
- `npu_fusion_attention(..., sink=s)`: silently ignored across sparse modes `0, 2, 3`.
- `HiFloat8`: `cos=0.9893`, `1.79×` (dominated by `MXFP8` `cos=0.99914`, `2.00×`).
- `FRACTAL_NZ` GroupedMatmul (`0.98×`), `torch.compile(npugraph_ex)` on MLP (`0.59×`), `NPUGraph` on NS5 (`0.95×`), dual-stream MoE overlap (`+0.3%`), MXFP8 MoE (`2.30 vs 2.11 ms`).

**`md` (`1.03B`) Time-to-Target Projections:**

| Milestone | Tokens | Baseline (`47.8k/s`) | **Optimized (`108.1k/s`)** | 8× 950PR (`7.2×`) |
|---|---:|---:|---:|---:|
| `20× N_act` | `2.6B` | `15.1 h` | **`6.7 h`** | `0.9 h` |
| Chinchilla (`20× N_tot`) | `15.4B` | `89.5 h` | **`39.6 h` (`1.6 d`)** | `5.5 h` |
| Chinchilla (`20× N_all`) | `20.7B` | `120.3 h` | **`53.2 h` (`2.2 d`)** | `7.4 h` |
| Practical Limit (`~130× N_tot`) | `100B` | `581.0 h` (`24.2 d`) | **`257.0 h` (`10.7 d`)** | `35.7 h` |

</details>

### 3.2 Long-Horizon Pretraining & Logit-Drift Fix (`results_pretrain_15b/`)

Our v1 `15.4B` run (`mxfp8_full`, `lr=5.0e-4`, no z-loss) collapsed after `step=2,880` due to **negative logit drift (`mean=-283.85`, BF16 ULP=`2.0`, `+0.184` loss floor)**, rank-1 `lm_head` saturation (`cos=0.9511`), and a **CANN `9.3.0-beta.2` silent bug** where `npu_cross_entropy_loss(..., lse_square_scale_for_zloss=...)` ignores `z-loss`.

**v2 Fix**: exact algebraic FP32-precision **`FastNpuLinearCEZLoss`** (`cos_dH=0.999996 / cos_dW=0.999999`, zero extra HBM) + DeepSeek-V3 **`mxfp8_hid`** (BF16 `lm_head`) + `lr=3.7e-4` + `15.95B`-token pure-Rust streaming corpus (`239` shards, strictly skipping shard `0`). Cleanly paused at **`step=7,247` (`1.900B` tok, `6.33h`, `83,200 tok/s`, `54.95 GiB` HBM)** with checkpoint preserved on `A5_TTyPF` EVS disk for `--resume auto`:

![InfiX-V1 md (1.03B) Single-NPU Ascend 950PR Pretraining — 1.90B Tokens](results_pretrain_15b/figures/infix_v1_pretrain_15b.png)

| Step | Tokens | Web | Know | Math | **v2 Comp (PPL)** | v1 Comp (PPL) | v2 vs v1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `960` | `0.252B` | `4.1143` | `3.8584` | `3.2119` | `3.72819 (41.60)` | `3.71794 (41.18)` | `+0.0103` |
| `1,920` | `0.503B` | `3.5891` | `3.2922` | `2.6577` | `3.17969 (24.04)` | `3.29972 (27.11)` | `-0.1200` |
| `2,880` | `0.755B` | `3.4294` | `3.1169` | `2.4735` | `3.00663 (20.22)` | `3.24150 (25.57)` | `-0.2349` |
| `3,840` | `1.007B` | `3.3401` | `3.0244` | `2.3788` | **`2.91443 (18.44)`** | `3.32642 (27.84)` | **`-0.4120` (`-33.8%` PPL)** |
| `5,760` | `1.510B` | `3.2432` | `2.9189` | `2.2522` | `2.80477 (16.52)` | — | — |
| **`7,247` (paused)** | **`1.900B`** | **`3.1924`** | **`2.8821`** | **`2.1987`** | **`2.75773 (15.76)`** | — | — |

At pause (`step=7,232`), telemetry stabilized at `lse_rms=6.25`, `lm_head_std=0.0371`, `final_norm_mean=2.00`, `grad_norm=0.488`, `moe max/mean=1.34`. See [`results_pretrain_15b/samples.md`](results_pretrain_15b/samples.md) and [`results_pretrain_15b/v1_logit_drift_summary.json`](results_pretrain_15b/v1_logit_drift_summary.json).

---

## 4. FineWeb-Edu Scaling Laws

Strict 1-epoch `HuggingFaceFW/fineweb-edu` (`sample/10BT`) sweep across 4 iso-topology 10L presets (`100.66M` tokens/model, `seq_len=2048, 65,536 tok/step`, `BF16MasterAdamW`, cosine decay, pure aux-loss-free `router_bias gamma=0.003`, `124.53 min` total wall-clock on 1× Ascend 950PR):

![InfiX-V1 100.66M-Token Single-NPU Scaling Law Validation](results_100m/figures/infix_v1_scaling_law.png)

| Preset | `H` | Q/KV (Full / SWA) | `N_act` | `N_tot` | `N_all` | `lr_max` | Val Loss | PPL | HBM | tok/s | MoE `max/mean` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs10` | 512 | `8/1` / `10/2` | `32.85M` | `192.10M` | `324.48M` | `5.2e-4` | `4.66888` | `106.58` | `22.78 GiB` | `89,288` | `1.22` |
| `s10` | 768 | `8/1` / `10/2` | `58.27M` | `376.77M` | `575.34M` | `4.2e-4` | `4.61924` | `101.42` | `27.55 GiB` | `76,017` | `1.23` |
| `md` | 1024 | `16/2` / `20/4` | `131.56M` | `768.57M` | `1,033.33M` | `3.7e-4` | `4.42850` | `83.81` | `37.49 GiB` | `47,581` | `1.21` |
| `mini` | 1536 | `16/2` / `20/4` | `232.13M` | `1,506.15M` | `1,903.30M` | `3.0e-4` | **`4.35643`** | **`77.98`** | `52.49 GiB` | `36,773` | `1.20` |

| Fit (`100.66M`, 10L) | Result | vs `16.78M` Baseline |
|---|---|---|
| Joint Chinchilla $L(N_{\text{act}}, D)$ | `α=0.2696, β=0.1886, R²=0.9960, RMSE=0.0460` | `α: 0.0315 → 0.2696`, `R² +0.0026` |
| Fixed-token $L(N_{\text{act}})$ | `α=0.0378, R²=0.9737, RMSE=0.0210` | `R² +0.0747`, `RMSE -42%` |
| Compute frontier $L(C_{\text{act}})$ | `E=3.929, γ=0.4826, R²=0.9860` | Asymptote `5.67 → 3.93` |
| LOO `xs10, s10, md → mini 1.90B` | Actual **`4.35643`** vs pred **`4.33813`** (`0.42%`; 1D `0.23%`) | Strict monotonicity restored |

<details>
<summary><b>Details: Initial 16.78M-token 6-model baseline & 6L depth controls (<code>results/</code>)</b></summary>

![InfiX-V1 16.78M-Token Single-NPU Scaling Law Validation](results/figures/infix_v1_scaling_law.png)

| Preset | Layers | `N_act` | `N_all` | Val Loss | PPL | HBM | tok/s | MoE `max/mean` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs` *(6L ctrl)* | 6 | `19.74M` | `240.59M` | `6.02266` | `412.68` | `19.85 GiB` | `114,201` | `1.24` |
| `sm` *(6L ctrl)* | 6 | `35.65M` | `411.17M` | `5.94622` | `382.30` | `23.03 GiB` | `96,415` | `1.20` |
| `xs10` | 10 | `32.85M` | `324.48M` | `6.06443` | `430.28` | `22.78 GiB` | `87,059` | `1.22` |
| `s10` | 10 | `58.27M` | `575.34M` | `6.07371` | `434.29` | `27.55 GiB` | `72,992` | `1.25` |
| `md` | 10 | `131.56M` | `1,033.33M` | `5.87196` | `354.94` | `37.49 GiB` | `45,730` | `1.23` |
| `mini` | 10 | `232.13M` | `1,903.30M` | `5.81527` | `335.38` | `52.49 GiB` | `34,017` | `1.33` |

All-6 Joint Chinchilla fit: `α=0.0166, β=0.3307, R²=0.9805, RMSE=0.0696`.

</details>

---

## 5. Base InfiX-V1 Invariants & Ascend NPU Kernel Fixes

Every preset in [`infix_v1/presets.py`](infix_v1/presets.py) preserves all core architectural invariants of `InfiX-ai/InfiX-V1-base`:

| Component | InfiX-V1 Invariant |
|---|---|
| Attention layout | `1:3` Full:SWA interleave + trailing double Full (`6L`: `[F,S,S,S,F,F]`; `10L`: `[F,S,S,S,F,S,S,S,F,F]`) |
| Full / SWA Attention | Full: `head_dim=128, v=128, rope_theta=1e7, partial=0.5`; SWA: `head_dim=192, v=128, w=512, theta=5e4, partial=0.334`, `1.25×` Q & `2×` KV |
| Norm & Sink | `qk_layernorm=True`, `rms_norm_eps=1e-5`, `rope_fp32=True`, learnable per-head `softmax_offset` |
| Sparse MoE & Routing | Layer 0 dense; layers `1..L-1` MoE (`E=64, k=4, shared==moe`), sigmoid routing, `routed_scaling=2.0`, FP32 `gate`, aux-loss-free `router_bias` |
| Clamps & Embeddings | Trailing 3L `swiglu_limits=16.0`, last 1L `shared=16.0`; untied `embed_tokens`/`lm_head` (`vocab=129,280`) |

**Key CANN `9.3.0-beta.2` fixes** ([`infix_v1/modeling_infix_v1.py`](infix_v1/modeling_infix_v1.py)):
1. **`NpuSinkFlashAttention`**: runs `npu_fusion_attention` without `sink`, applies exact post-softmax scaling `alpha = sigmoid(lse - sink)`, and computes exact gradients via `npu_fusion_attention_grad` + analytical `grad_sink`.
2. **`NpuGroupedMatmulFunction`**: custom autograd wrapper (`dx`: `group_type=0`, `dw`: `group_type=2`) preserving HF `[E, out, in]` layout with `npu_moe_token_permute/unpermute`.
3. **FP32 precision guard**: enforces FP32 on `gate.weight`, `router_bias`, and `softmax_offset` (as well as `mHC`, `attn_res.w_q`, `vres_logit`, and `loop_inject_alpha` in `arch_variants.py`).
- **Single-layer parity (`S=640 > 512`)**: `attn_out=0.999984`, `q_grad=0.999979`, `sink_grad≥0.999992`, `moe_out=0.999985`, `gate_grad≥0.999991`, `cnt_diff=0`.

---

## 6. Repository Layout & Reproduction

```text
infix-v1-npu-train/
├── infix_v1/                # Core model, presets, growth, Muon, curriculum, fast_npu, triton_kernels, arch_variants
├── scripts/                 # Data prep, scaling, PACE, speed bench, 15B pretrain, dual-die arch ablation & analysis
├── results_arch_a3/         # 14 s10 + 5 md Iso-FLOPs arch ablation JSON/MD/PNG artifacts (Phase 2 & 3)
├── results_pretrain_15b/    # 1.90B-token pretraining curves, samples & v1 logit-drift forensics
├── results_speed/           # Ascend 950PR speedup ladder & 100-step parity validation
├── results_pace_full/       # 3-domain InfiCoScale + Dynamic BS Ramp-up ablation
├── results_muon/            # 5-way Muon + InfiGrow + WSD ablation
├── results_infigrow/        # 3-way InfiGrow + WSD ablation
├── results_100m/            # 100.66M-token 10L scaling law sweep
└── results/                 # Initial 16.78M-token 6-model baseline (with 6L depth controls)
```

### Quick Start (Architecture Ablation & Speed Benchmark)

```bash
# 1. Verify frontier architecture modules (mHC / Block AttnRes / GatedAttn / Canon+VRes / MTP)
python3 scripts/verify_arch_frontier_npu.py

# 2. Run the winning md (1.03B) grand_max (or swap --use-mhc for --use-attnres for grand_fast)
python3 scripts/train_arch_ablation_npu.py \
  --arm-name md5_grand_max --preset md --run-dir ./runs/md5_grand_max \
  --use-infigrow --use-mhc --mhc-n 4 --mhc-sinkhorn-iters 10 \
  --use-engram --engram-lr-mult 3.0 --use-canon --use-value-res --gated-attn-mode headwise \
  --seq-len 2048 --mbs 8 --ga 4 --baseline-steps 12288 --lr-max 3.7e-4 --lr-min 2.0e-5 \
  --warmup-steps 500 --decay-ratio 0.10 --z-loss-weight 1e-4 --router-bias-gamma 0.002 --seed 42

# 3. Benchmark & validate Ascend 950PR speed engine (2.26x md / 2.41x mini)
export TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1 CPU_AFFINITY_CONF=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python3 scripts/bench_speed_npu.py --preset md --seq-len 2048 --mbs 16 --ga 8 \
  --zero-sync --fast-npu --fast-opt --triton-cswiglu --preshift --muon-bf16-buf \
  --mxfp8-linear --mxfp8-lm-head --ram-prefetch --label S3g_ram_ga8
python3 scripts/validate_speed_parity.py --preset md --steps 100 --eval-every 25 --opt-mbs 16
```

<details>
<summary><b>More Reproduction Commands (Scaling Law, PACE, Multi-Domain & Analysis)</b></summary>

```bash
source /workspace/env_cann93.sh
pip install "pyarrow==18.1.0"  # NumPy 1.26.4 compatible

# Data prep (FineWeb-Edu, Wikipedia-EN, FineMath-4+)
python3 scripts/prepare_dataset.py --dataset fineweb-edu --train-tokens 120000000 --val-tokens 2097152 --out-dir data/fineweb-edu-120m
python3 scripts/prepare_multidomain.py --domain wikipedia --train-tokens 40000000 --val-tokens 2097152 --out-dir data/wikipedia-en-40m
python3 scripts/prepare_multidomain.py --domain finemath --train-tokens 35000000 --val-tokens 2097152 --out-dir data/finemath-4plus-35m

# 100.66M 10L scaling law sweep & analysis
python3 scripts/run_scaling_law.py --data-dir data/fineweb-edu-120m --results-dir results_100m \
  --presets xs10 s10 md mini --seq-len 2048 --tokens-per-step 65536 --max-steps 1536 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 --router-bias-gamma 0.003 --seed 42 --skip-existing
python3 scripts/analyze_scaling_law.py --results-dir results_100m

# Full PACE (InfiGrow + Muon + WSD)
python3 scripts/train_infigrow_npu.py --mode infigrow_wsd --preset md --optimizer muon \
  --muon-momentum 0.95 --muon-ns-steps 5 --data-dir data/fineweb-edu-120m \
  --seq-len 2048 --micro-batch-size 4 --grad-accum-steps 8 \
  --stage-steps 240 192 240 1152 --warmup-steps 77 --rewarmup-steps 24 32 96 \
  --decay-ratio 0.10 --noise-scale 0.01 --seed 42 \
  --log-jsonl results_muon/runs/md_infigrow_muon_wsd/metrics.jsonl \
  --summary-json results_muon/runs/md_infigrow_muon_wsd/summary.json

# Complete PACE (InfiCoScale + Dynamic BS Ramp-up)
for SCHED in static_mix inficoscale inficoscale_bsramp; do
  python3 scripts/train_pace_full_npu.py --schedule "$SCHED" --preset md \
    --eval-every-tokens 6291456 --log-every-tokens 2097152 --noise-scale 0.01 --seed 42 \
    --log-jsonl "results_pace_full/runs/md_pace_${SCHED}/metrics.jsonl" \
    --summary-json "results_pace_full/runs/md_pace_${SCHED}/summary.json"
done
python3 scripts/analyze_pace_full.py --results-dir results_pace_full

# Analyze architecture ablation runs
python3 scripts/analyze_arch_ablation.py --runs-root ./runs/md_showdown --out-md summary_md.md --out-fig md.png
```

</details>

## License

MIT License. See [`LICENSE`](LICENSE).
