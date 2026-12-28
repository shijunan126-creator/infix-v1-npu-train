# infix-v1-npu-train

Single-NPU (**Ascend 950PR**, 128 GiB HBM, CANN `9.3.0-beta.2`) training, verification, and **FineWeb-Edu** scaling law suite for **InfiX-V1**.

## Highlights
- **100% faithful InfiX-V1 architecture** preserved across a 6-model scaling suite (`240.6M` → `1.90B` total parameters, `19.7M` → `232.1M` active non-embedding parameters).
- **Exact Ascend 950PR NPU training kernels** (`NpuSinkFlashAttention` and `NpuGroupedMatmulFunction`) verified at `>0.99997` forward/backward cosine parity against eager reference with zero MoE routing mismatch.
- **High single-card efficiency**: the `1.90B` (`232.1M` active) model trains at **`36,773 tok/s`** (`ga=8`, `+8.1%` vs `34,017 tok/s` at `ga=4`) using only **`52.49 GiB` / `128 GiB` HBM** (no gradient checkpointing, `seq_len=2048, mbs=4`, FP32 master-weight AdamW).
- **Real `HuggingFaceFW/fineweb-edu` (`sample/10BT`) `100.66M`-token 10L scaling law validation** (strict 1-epoch `100,663,296` tokens/model, `131K` held-out validation tokens/eval, `results_100m/`):
  - **Strictly monotonic 10L loss ordering**: `xs10` `4.66888` → `s10` `4.61924` → `md` `4.42850` → `mini` **`4.35643`** (`ppl=77.98`)
  - **10L Joint Chinchilla fit**: **`R² = 0.9960`**, **`RMSE = 0.0460`**, **`α = 0.270`**, **`β = 0.189`** (`α` sharpened from `0.0315` at `16.78M`)
  - **10L Fixed-token `L(N_act)`**: **`R² = 0.9737`** (`+0.0747` vs `16.78M`)
  - **10L Compute frontier (`L(C_act)`)**: **`R² = 0.9860`**
  - **Leave-Largest-Model-Out extrapolation (`xs10, s10, md → mini 1.90B`)**: actual **`4.35643`** vs Chinchilla pred **`4.33813`** (**`0.42%`** error) and 1D power-law pred **`4.34624`** (**`0.23%`** error).
- **Single-NPU PACE (`InfiGrow + WSD`) validation (`md` `1.03B`, exact Iso-FLOPs `C_act ≈ 7.945e16`, `results_infigrow/`)**:
  - **Static `md` + Cosine**: `val_loss = 4.42850` (`ppl = 83.81`)
  - **Static `md` + WSD**: **`4.21779`** (`ppl = 67.88`, `-0.2107` vs Cosine)
  - **InfiGrow 4-Stage + WSD** (`6L E=32 k=2 → G1(k=4) → G2(E=64 hot+0.01·σ) → G3(10L stack)`): **`4.08391`** (`ppl = 59.38`, **`-0.3446`** / **`36.85%` FLOPs saving** vs Cosine, **`-0.1339`** / **`9.83%` FLOPs saving** vs Static WSD, `55,967 tok/s`, `37.46 GiB` HBM).
- **Full PACE (`InfiGrow + Muon + WSD`) 5-way Iso-FLOPs ablation (`md` `1.03B`, `C_act ≈ 7.945e16`, `results_muon/`)**:
  - `Static AdamW + Cosine`: `4.42850` (`ppl = 83.81`)
  - `Static AdamW + WSD`: `4.21779` (`ppl = 67.88`, `-0.2107`)
  - `InfiGrow + AdamW + WSD`: `4.08391` (`ppl = 59.38`, `-0.3446`, `36.85%` FLOPs saving)
  - `Static Muon + WSD`: **`3.85950`** (`ppl = 47.44`, **`-0.5690`**, **`56.17%` FLOPs saving** vs Cosine, **`-2.87 GiB` HBM**)
  - **Full PACE (`InfiGrow + Muon + WSD`)**: **`3.79962`** (**`ppl = 44.68`**, **`-0.6289` / `-46.7%` PPL**, **`69.30%` FLOPs saving** vs Cosine, **`52.95%`** vs Static AdamW+WSD, **`34.60 GiB` HBM**).
- **Complete PACE (`InfiCoScale + Dynamic BS Ramp-up`) 3-domain Iso-FLOPs ablation (`md` `1.03B`, `C_act = 7.9427e16`, `119.54M` tokens across `FineWeb-Edu`, `Wikipedia-EN`, `FineMath-4+`, `results_pace_full/`)**:
  - `Static Mix (fixed ga=8)`: `comp = 3.55145` (`ppl = 34.86`, `web=3.9245 / know=3.7045 / math=3.0254`)
  - `InfiCoScale (fixed ga=8)`: `comp = 3.56168` (`ppl = 35.22`, `web=3.9557 / know=3.7279 / math=3.0015`, **`math -0.0239`**)
  - **Complete PACE (`InfiCoScale + BS-Ramp`, `ga: 2→4→4→8→16`)**: **`comp = 3.50772`** (**`ppl = 33.37`**, **`-0.0437` vs Static Mix** / **`-0.0540` vs InfiCoScale-only**), winning on **all 3 domains simultaneously** (`web=3.9091 / know=3.6801 / math=2.9340`, **`math -0.0914`**) at identical `C_act`, identical per-domain token counts, `34.60 GiB` HBM, and `39.47 min` wall-clock.
- **Ascend 950PR single-NPU training speed optimization suite (`infix_v1/fast_npu.py`, `infix_v1/triton_kernels.py`, `results_speed/`)**:
  - **`md` (`1.03B`)**: **`47,808 → 108,067 tok/s` (`2.26×` peak)** (`94,860 tok/s` / **`1.98×`** pure BF16; `96,739 tok/s` / **`2.02×`** DeepSeek-V3 MXFP8-hidden policy; `105,234 tok/s` / **`2.20×`** MXFP8-full at `131K tok/step`, `108,067 tok/s` at `262K tok/step`).
  - **`mini` (`1.90B`)**: **`33,886 → 81,650 tok/s` (`2.41×`)** (`61,483 tok/s` pure BF16; `70,620 tok/s` MXFP8 `mbs=8`; `81,650 tok/s` MXFP8 `mbs=16, ga=8`).
  - **Real 100-step (`13.1M`-token) FineWeb-Edu convergence parity**: `baseline_bf16` **`6.67422`** vs `opt_bf16` **`6.67627` (`+0.00205`, `1.83×`)** vs `opt_mxfp8_hidden` **`6.67871` (`+0.00449`, `1.90×`)** vs `opt_mxfp8_full` **`6.68994` (`+0.01572`, `2.07×`)**.
  - **Updated `md` (`1.03B`) ETA on 1× Ascend 950PR**: Chinchilla `15.4B` drops **`89.5h → 39.6h` (`1.6 days`)**; `100B` practical limit drops **`24.2d → 10.7d`** (`35.7h` on 8× 950PR).
- **Long-horizon pretraining bring-up, logit-drift diagnosis (`FastNpuLinearCEZLoss`), and paused `1.90B`-token checkpoint (`results_pretrain_15b/`)**:
  - Diagnosed and fixed severe v1 logit drift (`mxfp8_full`, `lr=5.0e-4`, no z-loss → `mean=-283.85`, BF16 ULP `2.0` adding `+0.184` loss, `L9.share` rank-1 saturation; discovered CANN `9.3.0-beta.2` `npu_cross_entropy_loss` silently ignores `lse_square_scale_for_zloss`).
  - Implemented exact algebraic FP32-precision **`FastNpuLinearCEZLoss`** (`cos_dH=0.999996 / cos_dW=0.999999`) + DeepSeek-V3 `mxfp8_hid` (BF16 `lm_head`) + `lr=3.7e-4` + pure-Rust runway-aware streaming producer (`15.95B` tokens prepared on disk, `239` shards, strictly disjoint from `shard 0` val sets).
  - Cleanly paused at **`step=7,247` (`1.900B` tokens, `6.33h`, `83,200 tok/s`, `54.95 GiB` HBM)**: **`comp=2.75773` (`ppl=15.76`, `web=3.1924 / know=2.8821 / math=2.1987`)**, beating v1 by **`-0.4120` loss (`-33.8%` PPL)** at `1.01B` tokens (`2.91443` vs `3.32642`).
- Also preserves the initial **`16.78M`-token 6-model baseline** (with `6L` depth controls `xs`, `sm`) under `results/`.

![InfiX-V1 100.66M-Token Single-NPU Scaling Law Validation](results_100m/figures/infix_v1_scaling_law.png)

---

## 1. Preserved InfiX-V1 Architecture

Every preset in [`infix_v1/presets.py`](infix_v1/presets.py) preserves all core traits of `InfiX-ai/InfiX-V1-base`:

| Component | InfiX-V1 Invariant |
|---|---|
| Attention layout | `1:3` Full:SWA interleave + trailing double Full (`6L`: `[F,S,S,S,F,F]`; `10L`: `[F,S,S,S,F,S,S,S,F,F]`) |
| Full Attention | `head_dim=128`, `v_head_dim=128`, `rope_theta=1e7`, `partial_rotary_factor=0.5` (`rotary_dim=64`) |
| Sliding Window Attention | `swa_head_dim=192`, `swa_v_head_dim=128`, `window=512`, `swa_rope_theta=5e4`, `swa_partial_rotary_factor=0.334` (`rotary_dim=64`), `1.25×` Full Q heads & `2×` Full KV heads |
| Norm & Sink | `qk_layernorm=True`, `rms_norm_eps=1e-5`, `rope_fp32=True`, `softmax_type="learnable"` (per-head `softmax_offset`) |
| Sparse MoE | Layer 0 dense MLP; Layers `1..L-1` MoE (`n_routed_experts=64`, `top_k=4`, `shared_expert_inter == moe_inter`) |
| Routing | `scoring_func="sigmoid"`, `norm_topk_prob=True`, `routed_scaling_factor=2.0`, FP32 `gate`, aux-loss-free `router_bias` |
| SwiGLU clamps | Trailing 3 layers `swiglu_limits=16.0`; trailing 1 layer `swiglu_limits_shared=16.0` |
| Embeddings | Untied `embed_tokens` / `lm_head`, `vocab_size=129,280` |

---

## 2. Ascend 950PR (CANN 9.3.0-beta.2) Training Operator Fixes

Two critical CANN `9.3.0-beta.2` behaviors were discovered during bring-up and handled cleanly inside [`infix_v1/modeling_infix_v1.py`](infix_v1/modeling_infix_v1.py):

1. **`NpuSinkFlashAttention` (exact causal/SWA sink attention)**:
   - Passing `sink=` alongside `atten_mask=` to `torch_npu.npu_fusion_attention` silently ignores `sink`.
   - **Fix**: run `npu_fusion_attention` without `sink`, apply exact post-softmax sink scaling `alpha = sigmoid(lse - sink)` using the returned `softmax_max` / `softmax_sum`, and compute exact gradients `dq, dk, dv` via `npu_fusion_attention_grad(..., dy = alpha * grad_out, attention_in = out_sink)` plus analytical `grad_sink = -sum((1 - alpha) * <grad_out, out_sink>)`.
   - Full causal uses `sparse_mode=2`; SWA uses `sparse_mode=4, pre_tockens=sliding_window-1, next_tockens=0`.
2. **`NpuGroupedMatmulFunction` (autograd-capable fused MoE)**:
   - `torch_npu.npu_grouped_matmul` has no registered autograd kernel.
   - **Fix**: custom `torch.autograd.Function` computing `dx` (`group_type=0`) and `dw` (`group_type=2`) while keeping HuggingFace's exact `[num_experts, out, in]` weight layout, paired with `npu_moe_token_permute` / `npu_moe_token_unpermute`.
3. **FP32 precision guard**:
   - `AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16)` preserves `gate.weight` and `router_bias` in FP32 but casts `softmax_offset` to BF16; `cast_infix_model_dtype()` enforces FP32 on all three.

Single-layer isolated parity at `S=640 > sliding_window=512` (fused NPU vs eager reference):
- **L4** (Full, limit `0/0`): `attn_out=0.999984`, `q_grad=0.999979`, `sink_grad=0.999997`, `moe_out=0.999985`, `gate_grad=0.999992`, `gp_grad=0.999989`, `cnt_diff=0`
- **L7** (SWA, limit `16/0`): `attn_out=0.999984`, `q_grad=0.999979`, `sink_grad=0.999993`, `moe_out=0.999985`, `gate_grad=0.999992`, `gp_grad=0.999989`, `cnt_diff=0`
- **L9** (Full, limit `16/16`): `attn_out=0.999984`, `q_grad=0.999979`, `sink_grad=0.999992`, `moe_out=0.999985`, `gate_grad=0.999991`, `gp_grad=0.999989`, `cnt_diff=0`

---

## 3. Scaling Law Experiment Setup

- **Dataset**: `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`), tokenized with the real InfiX-V1 tokenizer (`vocab=129,280`, `eos_token_id=1`) into **`uint32`** numpy memmaps:
  - `100.66M` sweep (`results_100m/`): `120,000,000` train tokens / `118,826` docs; `2,097,152` strictly disjoint val tokens / `2,200` docs.
  - `16.78M` baseline (`results/`): `35,000,000` train tokens / `34,312` docs; `1,048,576` strictly disjoint val tokens / `1,045` docs.
- **Training budget**:
  - `100.66M` sweep (`results_100m/`): Strict 1-epoch `1536` steps × `65,536` tokens/step = **`100,663,296` tokens** per model (`seq_len=2048, mbs=4, ga=8, gc=False`), evaluated every `96` steps (`16` post-warmup evals + step `0`).
  - `16.78M` baseline (`results/`): Strict 1-epoch `512` steps × `32,768` tokens/step = **`16,777,216` tokens** per model (`seq_len=2048, mbs=4, ga=4, gc=False`), evaluated every `64` steps.
- **Optimizer**: `BF16MasterAdamW` (FP32 master weights & moments, `betas=(0.9, 0.95)`, `weight_decay=0.1`, no WD on 1D/norm/sink/bias), cosine decay to `0.1× lr_max`, linear warmup `5%` (`77` steps for `100.66M`; `26` steps for `16.78M`), `max_grad_norm=1.0`.
- **MoE balancing**: Pure aux-loss-free `router_bias` update with `gamma=0.003` (zero auxiliary loss term).
- **Evaluation**: `64` fixed held-out batches (`131,072` tokens/eval).

---

## 4. Results

### 4.1 `100.66M`-Token 10L Iso-Topology Scaling Law (`results_100m/`)

Total wall-clock sweep time: **`124.53 min`** on a single Ascend 950PR (`xs10 → s10 → md → mini`, strictly monotonic `val_loss`).

| Preset | Layers | `H` | Q/KV (Full / SWA) | `N_act` (non-embed) | `N_tot` (non-embed) | `N_all` | `lr_max` | Val Loss | Val PPL | Peak HBM | Steady tok/s | MoE `max/mean` | `\|sink\|` mean | Wall |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs10` | 10 | 512 | `8/1` / `10/2` | `32.85M` | `192.10M` | `324.48M` | `5.2e-4` | `4.66888` | `106.58` | `22.78 GiB` | `89,288` | `1.22` | `0.10563` | `19.3 min` |
| `s10` | 10 | 768 | `8/1` / `10/2` | `58.27M` | `376.77M` | `575.34M` | `4.2e-4` | `4.61924` | `101.42` | `27.55 GiB` | `76,017` | `1.23` | `0.07464` | `22.7 min` |
| `md` | 10 | 1024 | `16/2` / `20/4` | `131.56M` | `768.57M` | `1,033.33M` | `3.7e-4` | `4.42850` | `83.81` | `37.49 GiB` | `47,581` | `1.21` | `0.06803` | `36.0 min` |
| `mini` | 10 | 1536 | `16/2` / `20/4` | `232.13M` | `1,506.15M` | `1,903.30M` | `3.0e-4` | **`4.35643`** | **`77.98`** | `52.49 GiB` | `36,773` | `1.20` | `0.05329` | `46.5 min` |

#### Quantitative Fits & Comparison vs `16.78M` Baseline

| Fit | `16.78M` Baseline (`results/`) | **`100.66M` Sweep (`results_100m/`)** | Key Shift |
|---|---|---|---|
| Joint Chinchilla $L(N_{\text{act}}, D) = E + A N_{\text{act}}^{-\alpha} + B D^{-\beta}$ (10L) | `E=0.000`, `A=7.40`, `α=0.0315`, `B=301.83`, `β=0.3092`, `R²=0.9934`, `RMSE=0.0415` | **`E=0.000`, `A=82.70`, `α=0.2696`, `B=124.98`, `β=0.1886`, `R²=0.9960`, `RMSE=0.0460`** | **`α` jumps `0.0315 → 0.2696`**, `R² +0.0026` |
| Fixed-token $L(N_{\text{act}})$ (10L final) | `E=0.000`, `A=9.29`, `α=0.0243`, `R²=0.8990`, `RMSE=0.0364` | **`E=0.000`, `A=9.01`, `α=0.0378`, `R²=0.9737`, `RMSE=0.0210`** | **`R² +0.0747`**, `RMSE -42%` |
| Fixed-token $L(N_{\text{tot}})$ (10L final) | `E=0.000`, `A=9.49`, `α=0.0232`, `R²=0.8637`, `RMSE=0.0423` | **`E=0.000`, `A=9.37`, `α=0.0363`, `R²=0.9517`, `RMSE=0.0285`** | **`R² +0.0879`**, `RMSE -33%` |
| Compute frontier $L(C_{\text{act}})$ (10L envelope) | `E=5.669`, `A=1.76e10`, `γ=0.6805`, `R²=0.9827`, `RMSE=0.0779` | **`E=3.929`, `A=6.65e7`, `γ=0.4826`, `R²=0.9860`, `RMSE=0.1067`** | Asymptote drops `5.67 → 3.93`, `R² +0.0033` |
| Data scaling $L(D)$ (`mini` `1.90B`) | `E=3.855`, `A=230.52`, `β=0.2874`, `R²=0.9990`, `RMSE=0.0155` | **`E=0.000`, `A=101.46`, `β=0.1713`, `R²=0.9959`, `RMSE=0.0453`** | 6× longer token horizon |
| LOO `xs10, s10, md → mini` (Chinchilla) | actual `5.81527` vs pred `5.80555` (`0.17%`, curve `RMSE=0.02128`) | actual **`4.35643`** vs pred **`4.33813`** (**`0.42%`**, curve `RMSE=0.05489`) | `<0.5%` error across 6× budget |
| LOO `xs10, s10, md → mini` (1D `L(N_act)`) | actual `5.81527` vs pred `5.81622` (`0.02%`) | actual **`4.35643`** vs pred **`4.34624`** (**`0.23%`**) | Clean extrapolation |

#### Key Empirical Insights (`100.66M`)

1. **`xs10/s10` inversion eliminated**: Increasing tokens 6× from `16.78M` to `100.66M` turns 10L ordering from non-monotonic (`s10` `+0.009` worse than `xs10`) into strictly monotonic (`xs10 4.66888 > s10 4.61924 > md 4.42850 > mini 4.35643`).
2. **Balanced `N`/`D` scaling exponents**: At `100.66M` tokens, the fitted joint Chinchilla exponent `α` jumps from the severely data-limited `0.0315` to **`0.2696`** alongside `β = 0.1886` (`R² = 0.9960`).
3. **Throughput gain from larger gradient accumulation**: Doubling `ga` from `4 → 8` (`65,536` tok/step) boosts `mini` (`1.90B`) steady throughput from `34,017` to **`36,773 tok/s`** (`+8.1%`) with identical `52.49 GiB` peak HBM.
4. **Consistent aux-loss-free MoE balancing**: Every 10L run spikes to `moe_max/mean = 16.0` during warmup and smoothly self-recovers to **`1.20–1.23`** with zero auxiliary load-balance loss.
5. **Learnable attention sink magnitude scales inversely with width**: At `100.66M` tokens, final mean `|softmax_offset|` grows smoothly and orders strictly inversely with width (`0.10563` → `0.07464` → `0.06803` → `0.05329`).

---

### 4.2 `16.78M`-Token 6-Model Baseline & 6L Depth Controls (`results/`)

![InfiX-V1 16.78M-Token Single-NPU Scaling Law Validation](results/figures/infix_v1_scaling_law.png)

| Preset | Family | Layers | `H` | Q/KV (Full / SWA) | `N_act` (non-embed) | `N_tot` (non-embed) | `N_all` | `lr_max` | Val Loss | Val PPL | Peak HBM | Steady tok/s | MoE `max/mean` | `\|sink\|` mean |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs` | 6L ctrl | 6 | 512 | `8/1` / `10/2` | `19.74M` | `108.21M` | `240.59M` | `5.2e-4` | `6.02266` | `412.68` | `19.85 GiB` | `114,201` | `1.24` | `0.02263` |
| `sm` | 6L ctrl | 6 | 768 | `8/1` / `10/2` | `35.65M` | `212.59M` | `411.17M` | `4.2e-4` | `5.94622` | `382.30` | `23.03 GiB` | `96,415` | `1.20` | `0.02194` |
| `xs10` | 10L iso | 10 | 512 | `8/1` / `10/2` | `32.85M` | `192.10M` | `324.48M` | `5.2e-4` | `6.06443` | `430.28` | `22.78 GiB` | `87,059` | `1.22` | `0.01825` |
| `s10` | 10L iso | 10 | 768 | `8/1` / `10/2` | `58.27M` | `376.77M` | `575.34M` | `4.2e-4` | `6.07371` | `434.29` | `27.55 GiB` | `72,992` | `1.25` | `0.01687` |
| `md` | 10L iso | 10 | 1024 | `16/2` / `20/4` | `131.56M` | `768.57M` | `1,033.33M` | `3.7e-4` | `5.87196` | `354.94` | `37.49 GiB` | `45,730` | `1.23` | `0.01525` |
| `mini` | 10L iso | 10 | 1536 | `16/2` / `20/4` | `232.13M` | `1,506.15M` | `1,903.30M` | `3.0e-4` | **`5.81527`** | **`335.38`** | `52.49 GiB` | `34,017` | `1.33` | `0.01136` |

- **All-6 Joint Chinchilla fit (`6L + 10L`)**: `E=0.000`, `A=5.86`, `α=0.0166`, `B=386.55`, `β=0.3307`, `R²=0.9805`, `RMSE=0.0696`.
- **6L vs 10L depth/topology shift at `16.78M` tokens**: `xs` (6L) `6.02266` → `xs10` (10L) `6.06443` (`+0.04176`); `sm` (6L) `5.94622` → `s10` (10L) `6.07371` (`+0.12750`). At short token budgets, 10L (`9` MoE layers / `576` experts) dilutes per-expert tokens by `1.8×` relative to 6L (`5` MoE layers / `320` experts).

---

### 4.3 PACE (`InfiGrow + WSD`) Progressive Growth Validation (`results_infigrow/`)

Implements the three core InfiGrow operators from InfiX-V1 (**PACE**) in [`infix_v1/growth.py`](infix_v1/growth.py) and benchmarks them on a single Ascend 950PR at **exact Iso-FLOPs (`C_act ≈ 7.945e16`)** targeting `md` (`10L`, `H=1024`, `E=64`, `k=4`, `N_act=131.56M`, `N_all=1.03B`) on `data/fineweb-edu-120m`:

1. **Activated-expert expansion (`G1`)**: `top_k: 2 → 4` (zero new parameters, output scale preserved via `norm_topk_prob=True`).
2. **Hot-expert duplication (`G2`)**: `n_routed_experts: 32 → 64` cloning the highest-usage experts accumulated across Stage 2 with **relative Gaussian noise** (`0.01 * parent_std`, preserving `_init_weights` magnitude `std=0.006`) on `gate`, `gate_proj`, `up_proj`, `down_proj`, and exact copy on `router_bias`.
3. **Depth stacking (`G3`)**: `6L → 10L` via `[0, 1, 2, 3, 4, 1, 2, 3, 4, 5]` (preserving `1:3` Full:SWA interleave, trailing double Full, trailing `swiglu_limits=16.0` clamps, and FP32 guards on `gate`, `router_bias`, `softmax_offset`).

![InfiX-V1 PACE InfiGrow + WSD Comparison](results_infigrow/figures/infix_v1_infigrow_comparison.png)

#### 3-Way Iso-FLOPs Comparison (`md` `1.03B`, `C_act ≈ 7.945e16`)

| Method | Steps | Tokens | $C_{\text{act}}$ | Val Loss | Val PPL | vs Cosine | vs Static WSD | FLOPs Saving to Match | Train Wall | Peak HBM | Avg tok/s | MoE `max/mean` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static `md` + Cosine | `1536` | `100.66M` | `7.9457e16` | `4.42850` | `83.81` | — | `+0.2107` | — | `35.3 min` | `37.49 GiB` | `47,581` | `1.21` |
| Static `md` + WSD | `1536` | `100.66M` | `7.9457e16` | `4.21779` | `67.88` | **`-0.21071`** | — | — | `35.0 min` | `37.49 GiB` | `47,964` | `1.25` |
| **InfiGrow 4-Stage + WSD** | `1824` | `119.54M` | `7.9427e16` | **`4.08391`** | **`59.38`** | **`-0.34459`** | **`-0.13388`** | **`36.85%`** *(vs Cosine)* / **`9.83%`** *(vs WSD)* | `37.0 min` | `37.46 GiB` | **`55,967`** | `1.38` |

> At the iso-token checkpoint (`step=1536`, `100.66M` tokens, pre-decay, **`81.2%` FLOPs** `6.453e16`), `InfiGrow + WSD` already reaches **`val_loss = 4.27903`** (`ppl = 72.17`), beating decayed Static Cosine (`4.42850`).

#### Growth Transition Continuity (FP32 Guard Verified at Every Step)

| Event | Step | Operation | $N_{\text{act}}$ | Pre Loss | Post Loss | $\Delta$ Loss | Transition Wall |
|---|---:|---|---|---:|---:|---:|---:|
| **G1** | `240` | `grow_topk` (`2 → 4`) | `67.42M → 79.22M` | `6.02517` | `6.02991` | **`+0.00474`** | `0.00s` |
| **G2** | `432` | `grow_experts` (`32 → 64`, hot + `0.01·σ` noise) | `79.22M → 79.38M` | `5.48978` | `5.51822` | **`+0.02844`** | `0.21s` |
| **G3** | `672` | `grow_depth_stack` (`6L → 10L`, `[0..4, 1..4, 5]`) | `79.38M → 131.56M` | `5.04757` | `5.14023` | **`+0.09266`** | `5.16s` |

#### Key Empirical Insights (`InfiGrow + WSD`)

1. **WSD alone yields `-0.2107` loss (`-15.9 PPL`)** over full-run Cosine decay at identical `100.66M` tokens and FLOPs.
2. **InfiGrow adds another `-0.1339` loss (`-8.5 PPL`) at equal FLOPs**: early compact stages fly at `67k–73k tok/s` to absorb **`+18.8%` more tokens** within virtually the same active compute budget (`99.96%` of static `C_act`).
3. **Smooth optimizer migration & MoE stability**: preserving `v` (second moment) while resetting `m = 0` on cloned experts/stacked layers keeps transition spikes minimal (`+0.005` / `+0.028` / `+0.093`), and aux-loss-free routing stays tightly balanced (`1.25–1.55` across G2/G3).

---

### 4.4 Muon Optimizer & Full PACE (`InfiGrow + Muon + WSD`) Validation (`results_muon/`)

Implements **hybrid Muon (quintic Newton-Schulz 5-step)** + AdamW in [`infix_v1/muon.py`](infix_v1/muon.py):
- **Parameter routing (`md` `1.03B`)**:
  - **Muon** (`97` tensors, `767.95M` params): all 2D hidden linears (attention `q/k/v/o`, dense MLP, shared expert) and batched 3D routed MoE expert tensors `[E, out, in]` (Nesterov momentum `0.95`, 5-step BF16 Newton-Schulz orthogonalization, Moonlight RMS-matched scaling `0.2 * sqrt(max(m, n))`).
  - **AdamW** (`62` tensors, `265.38M` params): `embed_tokens`, `lm_head`, FP32 router `gate.weight`, 1D norms, and FP32 `softmax_offset`.
- **Ascend 950PR kernel latency**: 2D `[1024, 3840]` **`0.54 ms`** (`sv ∈ [0.679, 1.146]`), batched 3D `[64, 384, 1024]` **`2.31 ms`** (`sv ∈ [0.681, 1.142]`); total optimizer overhead only **`~5%`** per step while cutting peak HBM by **`2.87–2.89 GiB`** (`buf` replaces AdamW's `(m, v)`).

![InfiX-V1 5-Way Iso-FLOPs Ablation](results_muon/figures/infix_v1_muon_pace_comparison.png)

#### 5-Way Iso-FLOPs Comparison (`md` `1.03B`, `C_act ≈ 7.945e16`)

| Method | Optimizer | Steps | Tokens | $C_{\text{act}}$ | Val Loss | Val PPL | vs Cosine | FLOPs Saving vs Cosine | Train Wall | Avg tok/s | Peak HBM | MoE `max/mean` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static AdamW + Cosine | `adamw` | `1536` | `100.66M` | `7.9457e16` | `4.42850` | `83.81` | — | — | `35.3 min` | `47,581` | `37.49 GiB` | `1.21` |
| Static AdamW + WSD | `adamw` | `1536` | `100.66M` | `7.9457e16` | `4.21779` | `67.88` | `-0.21071` | — | `35.0 min` | `47,964` | `37.49 GiB` | `1.25` |
| InfiGrow + AdamW + WSD | `adamw` | `1824` | `119.54M` | `7.9427e16` | `4.08391` | `59.38` | `-0.34459` | `36.85%` | `37.0 min` | `55,967` | `37.46 GiB` | `1.38` |
| Static Muon + WSD | `muon` | `1536` | `100.66M` | `7.9457e16` | **`3.85950`** | **`47.44`** | **`-0.56900`** | **`56.17%`** | `37.2 min` | `45,129` | **`34.62 GiB`** | `1.52` |
| **Full PACE (InfiGrow + Muon + WSD)** | `muon` | `1824` | `119.54M` | `7.9427e16` | **`3.79962`** | **`44.68`** | **`-0.62888`** | **`69.30%`** | `39.1 min` | `53,091` | **`34.60 GiB`** | `1.63` |

#### Pairwise Compute Savings & Growth Continuity (`Full PACE`)

- **FLOPs saved by `Full PACE`**: **`69.30%`** vs Static AdamW+Cosine · **`52.95%`** vs Static AdamW+WSD · **`38.77%`** vs InfiGrow+AdamW+WSD · **`5.38%`** vs Static Muon+WSD.
- **FLOPs saved by `Static Muon + WSD`**: **`56.17%`** vs Static AdamW+Cosine · **`41.21%`** vs Static AdamW+WSD.
- **Full PACE transition continuity (even smoother than AdamW, all FP32 guards verified)**:
  - **G1 (`top_k: 2 → 4`, step `240`)**: `5.58484 → 5.58701` (**`Δ = +0.00217`**, `0.00s`)
  - **G2 (`E: 32 → 64`, hot + `0.01·σ` noise, step `432`)**: `4.91993 → 4.93189` (**`Δ = +0.01195`**, `0.32s`)
  - **G3 (`6L → 10L` stacking, step `672`)**: `4.51280 → 4.57684` (**`Δ = +0.06404`**, `5.03s`, vs AdamW `+0.09266`)
- **Key insight**: WSD (`-0.211`), Muon (`-0.358` static / `-0.284` w/ InfiGrow), and InfiGrow (`-0.134` w/ AdamW / `-0.060` w/ Muon) all **stack additively**, nearly halving validation perplexity (**`83.81 → 44.68`**) at identical active FLOPs and lower HBM.

---

### 4.5 Complete PACE: `InfiCoScale` & Dynamic Batch Size Ramp-up (`results_pace_full/`)

Extends Full PACE (`InfiGrow + Muon + WSD`) on a single Ascend 950PR with the two remaining training-schedule components from InfiX-V1 — implemented in [`infix_v1/curriculum.py`](infix_v1/curriculum.py) and [`scripts/train_pace_full_npu.py`](scripts/train_pace_full_npu.py) — using three strictly disjoint **real** corpora tokenized with the InfiX-V1 tokenizer (`uint32`, `vocab=129,280`):
- **Web**: `HuggingFaceFW/fineweb-edu` (`data/fineweb-edu-120m`, `120M` train / `2.10M` val)
- **Knowledge**: `wikimedia/wikipedia` `20231101.en` (`data/wikipedia-en-40m`, `40M` train / `2.10M` val)
- **Math**: `HuggingFaceTB/finemath` `finemath-4plus` (`data/finemath-4plus-35m`, `35M` train / `2.10M` val)

All three runs consume the **exact same total tokens (`119,537,664`), exact same per-domain token budget (`web 65,431,552 / 54.74%`, `knowledge 29,884,416 / 25.00%`, `math 24,221,696 / 20.26%`), and exact same active compute (`C_act = 7.9427e16`)** via `MultiDomainDeficitSampler` (strict 1-epoch per domain):
1. **`Static Mix (fixed ga=8)`**: constant `(0.5474, 0.2500, 0.2026)` mixture across all 5 segments (`1824` steps, `65,536 tok/step`).
2. **`InfiCoScale (fixed ga=8)`**: 5-phase progressive curriculum (`phase1_web (0.85/0.10/0.05)` → `phase2_width_k (0.65/0.25/0.10)` → `phase3_width_e (0.45/0.40/0.15)` → `phase4a_depth (0.50/0.25/0.25)` → `phase4b_anneal (0.45/0.25/0.30)`), fixed `ga=8` (`1824` steps).
3. **`InfiCoScale + BS-Ramp (ga 2→16)`**: same 5-phase `InfiCoScale` curriculum paired with **dynamic batch size ramp-up** (`ga: 2 → 4 → 4 → 8 → 16`, i.e., `16K → 32K → 64K → 128K tok/step`, `2688` steps) with $\sqrt{\text{ga}/8}$ LR scaling and `router_bias` $\gamma: 0.0015 \to 0.004$.

![InfiX-V1 Complete PACE: InfiCoScale + Dynamic Batch Size Ramp-up](results_pace_full/figures/infix_v1_pace_inficoscale_bsramp.png)

#### 3-Way Iso-FLOPs / Iso-Domain-Tokens Comparison (`md` `1.03B`, `C_act = 7.9427e16`)

| Method | Steps | Tokens | $C_{\text{act}}$ | Web Loss | Knowledge Loss | Math Loss | **Composite Loss** | Composite PPL | vs Static Mix | Train Wall | Avg tok/s | Peak HBM | MoE `max/mean` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static Mix (fixed `ga=8`) | `1824` | `119.54M` | `7.9427e16` | `3.9245` | `3.7045` | `3.0254` | `3.55145` | `34.86` | — | `38.93 min` | `53,336` | `34.60 GiB` | `1.51` |
| InfiCoScale (fixed `ga=8`) | `1824` | `119.54M` | `7.9427e16` | `3.9557` | `3.7279` | `3.0015` | `3.56168` | `35.22` | `+0.01023` | `38.92 min` | `53,353` | `34.60 GiB` | `1.83` |
| **InfiCoScale + BS-Ramp (`ga 2→16`)** | `2688` | `119.54M` | `7.9427e16` | **`3.9091`** | **`3.6801`** | **`2.9340`** | **`3.50772`** | **`33.37`** | **`-0.04373`** | `39.47 min` | **`55,469`** | `34.60 GiB` | `1.60` |

#### Growth Transition Continuity & Key Insights (`results_pace_full/`)

- **FP32 guards verified at all 9 growth transitions** across all 3 runs (`G1`: `+0.00209 / +0.00211 / +0.00831`; `G2`: `+0.01497 / +0.01091 / +0.01917`; `G3`: `+0.06791 / +0.06326 / +0.05731`).
- **`InfiCoScale` alone trades off domains at fixed batch size**: front-loading web and annealing math lowers **Math loss by `-0.0239`** (`3.0254 → 3.0015`), but slightly degrades Web (`+0.0312`) and Knowledge (`+0.0234`) under fixed `ga=8`, resulting in `comp +0.0102`.
- **Pairing `InfiCoScale` with `Dynamic BS Ramp-up` unlocks gains on all 3 domains simultaneously**: beats `Static Mix` on **Web (`-0.0154`)**, **Knowledge (`-0.0244`)**, **Math (`-0.0914`)**, and **Composite (`-0.04373`, `-4.3%` PPL)**, and beats `InfiCoScale`-only by **`-0.05396` (`-5.3%` PPL)**.
- **Faster early optimization & higher throughput**: small initial batches (`16K tok/step`) accelerate early MoE load balancing (Panel D) and reduce `G1` loss by `-0.3105` vs `Static Mix` (`5.3348` vs `5.6453` at `15.73M` tokens), while ramping to `ga=16` (`128K tok/step`) drives steady throughput up to **`55,469 tok/s` average** (`+4.0%` vs fixed `ga=8`, wall time only `+0.54 min` for `+47%` more optimizer steps) at identical `34.60 GiB` HBM.

---

### 4.6 Ascend 950PR Single-NPU Training Speed Optimization (`results_speed/`)

DeepSeek-V3 / MindSpeed-inspired training optimizations tailored for **Ascend 950PR (`126 GiB HBM`, `28` Cube / `56` Vector cores, `128 MB` L2, `754 GiB` Host RAM, CANN `9.3.0-beta.2`, `triton 3.6.0`)** — implemented cleanly as opt-in modules in [`infix_v1/fast_npu.py`](infix_v1/fast_npu.py) and [`infix_v1/triton_kernels.py`](infix_v1/triton_kernels.py) without modifying `modeling_infix_v1.py`:

1. **Pre-`lm_head` slicing / pre-shifted labels**: slices `hidden_states[:, :-1, :]` (`67 MB`) instead of `logits[:, :-1, :]` (`8.4 GB`) — eliminates **`252 ms/step` + `~20 GiB` HBM**.
2. **Fused Ascend C kernels**: `npu_rms_norm` (`8.30×` fwd / `6.37×` f+b, `cos=1.0`), cached BSND `npu_rotary_mul` (`3.45×` fwd, `cos=0.999999`), `npu_cross_entropy_loss` (`1.89×` faster, `2.02×` less HBM, `dh=dw=1.0`), fused `qkv_proj` / dense & shared `gate_up_proj` + `npu_swiglu`, fused MoE `gate_up` GroupedMatmul (`group_list_type=1`, `1.37×`).
3. **`BSND` Sink FlashAttention (`sparse_mode=3` Full / `4` SWA)**: eliminates all Q/K/V/O transposes (`1.73×` fwd SWA) and keeps `lse`/`sigmoid`/`sink`-grad in FP32 while applying elementwise `alpha` scaling in BF16 (`4.131 → 1.105 ms`, **`3.74×`**, `y/dy/gs cos ≥ 0.999996`).
4. **Custom Triton-Ascend 3.6.0 kernel**: `TritonClampedSwiGLU` (`limit=16.0`, `cos_y=0.999996, cos_dx=1.0`, `0.491 → 0.286 ms`, **`1.71×`**).
5. **Fast vectorized Hybrid Muon (`FastBF16MasterMuon`)**: pre-stacked contiguous 3D slabs for same-shape 2D layers (up to **`7.38×`** faster NS5 on `[18, 384, 1024]`), zero-copy `[2E, I, H]` view restoring exact unfused MoE Muon math (`4×` fewer NS5 FLOPs), `baddbmm/addmm` 5-step NS (**`1.98×`**, `cos=0.999686`), BF16 momentum buffer, and `_foreach_` clip/AdamW.
6. **DeepSeek-V3 Dual-Axis `MXFP8` (`float8_e4m3fn` + `float8_e8m0fnu`, `block_size=32`)**: hardware `npu_dynamic_mx_quant_with_dual_axis` + `npu_quant_matmul` (`2.00×` GEMM-only, `1.62×` w/ quant, `cos=0.99914`) with per-step weight quant cache across gradient accumulation microbatches.
7. **Pre-pinned Host RAM Ring Prefetcher (`PinnedRAMPrefetcher`)**: preloads `train.bin` into Host RAM (`754 GiB`) and streams via a pre-pinned ring buffer on an async H2D stream (`<1%` real-data overhead).

![InfiX-V1 Ascend 950PR Training Speed Optimization](results_speed/figures/infix_v1_speed_optimization.png)

#### Ablation Ladder & Real 100-Step FineWeb-Edu Convergence Parity

| Config | Model | `mbs / ga` | Throughput (Peak) | vs Baseline | Peak HBM | 100-Step Real `val_loss` (`Δ`) |
|---|---|---:|---:|---:|---:|---:|
| `S0_base` | `md` (`1.03B`) | `4 / 16` | `47,808 tok/s` | `1.00×` | `34.62 GiB` | `6.67422` (`—`, `47.7k/s`) |
| `S1_env_zsync` | `md` (`1.03B`) | `4 / 16` | `47,963 tok/s` | `1.00×` | `34.57 GiB` | — |
| `S2_fused_mbs8` | `md` (`1.03B`) | `8 / 8` | `68,637 tok/s` | `1.44×` | `39.45 GiB` | — |
| `S2b_bf16_m16_bb` | `md` (`1.03B`) | `16 / 4` | `84,192 tok/s` | `1.76×` | `46.80 GiB` | — |
| `S2c_final_bf16` | `md` (`1.03B`) | `16 / 8` | **`94,860 tok/s`** | **`1.98×`** | `46.80 GiB` | **`6.67627` (`+0.00205`, `87.5k/s`)** |
| `S3e_final_mxlin` *(BF16 `lm_head`)* | `md` (`1.03B`) | `16 / 4` | **`96,739 tok/s`** | **`2.02×`** | `47.05 GiB` | **`6.67871` (`+0.00449`, `90.6k/s`)** |
| `S3f_final_mxlm` *(Full MXFP8)* | `md` (`1.03B`) | `16 / 4` | **`105,234 tok/s`** | **`2.20×`** | `47.83 GiB` | **`6.68994` (`+0.01572`, `98.8k/s`)** |
| `S3g_mxlm_ga8` *(`262K tok/step`)* | `md` (`1.03B`) | `16 / 8` | **`108,067 tok/s`** | **`2.26×`** | `47.67 GiB` | — |
| `S3j_ram_ga8` *(Pinned RAM)* | `md` (`1.03B`) | `16 / 8` | **`107,550 tok/s`** | **`2.25×`** | `47.83 GiB` | — |
| `MINI_S0_orig` | `mini` (`1.90B`) | `4 / 8` | `33,886 tok/s` | `1.00×` | `46.82 GiB` | — |
| `MINI_S2c_bf16` | `mini` (`1.90B`) | `8 / 4` | **`61,483 tok/s`** | **`1.81×`** | `40.55 GiB` | — |
| `MINI_S3f_mxlm_ga8` | `mini` (`1.90B`) | `16 / 8` | **`81,650 tok/s`** | **`2.41×`** | `62.01 GiB` | — |

#### Rejected / Negative Results (Verified Empirically on Ascend 950PR)

- `npu_moe_gating_top_k`: forward matches (`1.0`), **backward `cos_grad = -0.015875`** (bug in CANN `9.3.0-beta.2` autograd).
- `npu_fusion_attention(..., sink=s)`: silently ignored across all sparse modes (`0, 2, 3`).
- `HiFloat8` (`torch_npu.hifloat8`): `cos=0.9893`, `1.79×` — strictly dominated by `MXFP8` (`cos=0.99914`, `2.00×`).
- `FRACTAL_NZ` GroupedMatmul: `0.98×` vs ND on Ascend 950PR.
- `torch.compile(backend="npugraph_ex")` on MLP: `0.59×`; `NPUGraph` on Muon NS5: `0.95×` (`TASK_QUEUE_ENABLE=1/2` already hides host dispatch).
- `triton_sink_scale` / `triton_partial_rope`: slower than PyTorch/torch_npu due to scalar row loops / non-contiguous gathers on Ascend UB.
- Dual-stream Shared+Routed MoE overlap: `+0.3%` only (`104.9k → 105.2k tok/s`).
- `MXFP8 MoE` / `npu_swiglu_mx_quant` + MXFP8 `down_proj` f+b: `2.30 vs 2.11 ms` (re-quant & `dW` overhead).

#### Updated Time-to-Target Projections (`md` `1.03B`, `108.1k tok/s`)

| Milestone | Tokens | Baseline (`47.8k/s`) | **Optimized (`108.1k/s`)** | 8× Ascend 950PR (`7.2×`) |
|---|---:|---:|---:|---:|
| `20× N_act` | `2.6B` | `15.1 h` | **`6.7 h` (`0.3 d`)** | `0.9 h` |
| Chinchilla (`20× N_tot`) | `15.4B` | `89.5 h` | **`39.6 h` (`1.6 d`)** | `5.5 h` |
| Chinchilla (`20× N_all`) | `20.7B` | `120.3 h` | **`53.2 h` (`2.2 d`)** | `7.4 h` |
| Practical Limit (`~130× N_tot`) | `100B` | `581.0 h` (`24.2 d`) | **`257.0 h` (`10.7 d`)** | `35.7 h` |

---

### 4.7 Long-Horizon Pretraining Bring-Up, Logit-Drift Diagnosis & Paused `1.90B`-Token Checkpoint (`results_pretrain_15b/`)

Production 3-domain pretraining pipeline (`FineWeb-Edu 55%` / `Wikipedia-EN 23%` / `FineMath-4+ 22%`, `262,144 tok/step`, `mbs=16, ga=8`, `FastBF16MasterMuon` + `WSD` + `router_bias gamma=0.001`) implemented in [`scripts/stream_prepare_15b.py`](scripts/stream_prepare_15b.py), [`scripts/train_long_npu.py`](scripts/train_long_npu.py), and [`scripts/analyze_pretrain_15b.py`](scripts/analyze_pretrain_15b.py). All `15.95B` tokens (`web 130 / knowledge 55 / math 54` `uint32` shards, strictly skipping shard `0`) are tokenized and cached locally on `A5_TTyPF` EVS disk via pure-Rust Rayon `tokenizers` (`3.7–4.2M tok/s`, `<1.2 GiB` RSS, runway-aware deficit scheduling).

#### Forensic Diagnosis of v1 Logit Drift (`results_pretrain_15b/v1_logit_drift_summary.json`)

The initial v1 run (`mxfp8_full`, `lr_max=5.0e-4`, no `z-loss`, `101.2k tok/s`, `47.83 GiB` HBM) reversed after `step=2,880` (`3.24150 → 3.32642` at `step=3,840`, `grad_norm 0.60 → 1.04`, stopped at `step=4,480`). CPU FP32/SVD forensics on `step_003840_1.01B` uncovered:
- **Severe negative logit drift**: `logits mean=-283.85` (`min=-302.19`, `max_logit mean=-266.21`), pushing values into **BF16 ULP = `2.0`** (`FP32 loss = 3.460` vs `BF16 loss = 3.644`, a **`+0.184`** quantization floor).
- **Rank-1 output collapse**: untied `lm_head` row norms inflated to `~3.62` (pairwise cosine **`0.9511`**, top singular value `78.5` vs `3.81`); `model.norm.weight` climbed to `2.65`; `L9.share` (`SwiGLU limit=16`) saturated to `tok_norm=4,877` (`L9.out=3,845`).
- **CANN `9.3.0-beta.2` silent-ignore bug**: `torch_npu.npu_cross_entropy_loss(..., lse_square_scale_for_zloss=0.1)` silently ignores `z-loss` (`sum_grad ≈ 0.000` vs FP32 reference `-7.94`).

#### v2 Fix & Paused `1.90B`-Token Validation (`results_pretrain_15b/`)

1. **`FastNpuLinearCEZLoss`** ([`infix_v1/fast_npu.py`](infix_v1/fast_npu.py)): exact algebraic decomposition reusing fused `npu_cross_entropy_loss` + exact FP32-precision `z-loss` gradients (`z=1e-4`: `cos_dH=0.999996`, `cos_dW=0.999999`; `+36 ms/mb`, zero extra peak HBM).
2. **DeepSeek-V3 `mxfp8_hid` policy**: `MXFP8` on hidden linears only, **Pure BF16 `lm_head`**, `lr_max=3.7e-4 → 2.0e-5`, live telemetry (`lse_rms`, `lm_head_std`, `final_norm_mean`).
3. **Graceful pause**: paused cleanly via `SIGTERM` at **`step=7,247` (`1.900B` tokens, `6.33h` wall, `83,200 tok/s`, `54.95 GiB` HBM)** to pivot compute toward `A3` architecture ablations; `ckpt_latest.pt` (`7.26 GiB`), `hf_ckpts/step_007247_1.90B_paused`, and all `239` shards remain preserved on `A5_TTyPF` EVS disk for `--resume auto`.

![InfiX-V1 md (1.03B) Single-NPU Ascend 950PR Pretraining — 1.90B Tokens](results_pretrain_15b/figures/infix_v1_pretrain_15b.png)

| Step | Tokens | Web Loss | Knowledge Loss | Math Loss | **v2 Comp (PPL)** | v1 Comp (PPL) | v2 vs v1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0.000B` | `11.7676` | `11.7910` | `11.7705` | `11.77637 (130140)` | `11.77637 (130140)` | `0.0000` |
| `960` | `0.252B` | `4.1143` | `3.8584` | `3.2119` | `3.72819 (41.60)` | `3.71794 (41.18)` | `+0.0103` |
| `1,920` | `0.503B` | `3.5891` | `3.2922` | `2.6577` | **`3.17969 (24.04)`** | `3.29972 (27.11)` | **`-0.1200`** |
| `2,880` | `0.755B` | `3.4294` | `3.1169` | `2.4735` | **`3.00663 (20.22)`** | `3.24150 (25.57)` | **`-0.2349`** |
| `3,840` | `1.007B` | `3.3401` | `3.0244` | `2.3788` | **`2.91443 (18.44)`** | `3.32642 (27.84)` | **`-0.4120` (`-33.8%` PPL)** |
| `4,800` | `1.258B` | `3.2866` | `2.9663` | `2.3146` | `2.85583 (17.39)` | — | — |
| `5,760` | `1.510B` | `3.2432` | `2.9189` | `2.2522` | `2.80477 (16.52)` | — | — |
| `6,720` | `1.762B` | `3.2114` | `2.9038` | `2.2131` | `2.77612 (16.06)` | — | — |
| **`7,247` (paused)** | **`1.900B`** | **`3.1924`** | **`2.8821`** | **`2.1987`** | **`2.75773 (15.76)`** | — | — |

- **Stabilized telemetry at pause (`step=7,232`)**: `lse_rms = 6.25` (down monotonically from `12.75` peak), `lm_head_std = 0.0371` (capped vs v1 `0.113+`), `final_norm_mean = 2.00` (plateaued vs v1 `2.65+`), `grad_norm = 0.488`, `moe max/mean = 1.34`, `|sink| = 0.5879`.
- **Qualitative probes (`results_pretrain_15b/samples.md`)**: between `1.01B` and `1.90B`, `wiki` jumps from `"Earth's highest mountain ... located in the northern hemisphere of the Earth's orbit"` to `"located in the Himalayan Mountains. It is the highest peak in the world"`; `math` transitions to `"Let x be the distance traveled... d = 60x"`.

---

### 4.8 Dual-Die Ascend 910C Iso-FLOPs & Iso-Wall-Clock Architecture Validation (`results_arch_a3/`)

To identify the optimal architecture under **limited compute ("有限算力下的最优智能")**, we implemented composable, opt-in variants in [`infix_v1/arch_variants.py`](infix_v1/arch_variants.py) (leaving `modeling_infix_v1.py` intact) and ran **19 full Pure BF16 WSD experiments** (`14` `s10` + `5` `md 1.03B`) using **dual-die pipelining on `A3_xabEA` (`2× Ascend910_9362`, `61.3 GiB HBM` per die, billed as `1× NPU`)** on a strictly disjoint `1.30B`-token 3-domain corpus (`FineWeb-Edu 55% / Wikipedia-EN 23% / FineMath-4+ 22%`, `val.bin` from shard `0`, `train` from shard `>= 1`, `FastBF16MasterMuon` + `FastNpuLinearCEZLoss` with `z-loss=1e-4`):

**Phase 2 Core Mechanisms (8 `s10` + 3 `md` arms):**
1. **`mHC` (DeepSeek Manifold-Constrained Hyper-Connections)**: `n=4` residual streams with dynamic+static gating (`npu_rms_norm` + BF16 Cube projection) and `K=10` FP32 Sinkhorn-Knopp Birkhoff polytope iterations.
2. **`Engram` (DeepSeek Conditional N-gram Memory)**: deterministic NFKC+lower canonical vocab LUT (`129,280 → 101,160` IDs), strictly causal multi-head hashed `2-gram + 3-gram` embedding lookup (`50.34M` sparse params at layers `1, 5`, AdamW `wd=0, lr_mult=3.0`), RMSNormed Q/K gating, raw linear V projection (zero step-0 residual shock), and zero-initialized causal depthwise `Conv1d(k=4)`.
3. **`Loop Transformer` (`Iso-R2` & `Loop-Growth R:1→2`)**: weight-shared recurrent core (`L0` dense Full + 4 unique MoE layers `[S,S,S,F]` looped `R=2` times + `L5` Full MoE) matching static 10L active FLOPs to the exact single parameter (`58,265,244 == 58,265,244` on `s10`), with learnable prelude injection (`loop_inject_alpha`) and per-loop `router_bias`.
4. **Patched `InfiGrow` + `FastBF16MasterMuon`**: native growth state migration (`grow_topk`, `grow_experts_patched`, `grow_depth_stack_patched`) compatible with fused `qkv`/`gate_up`/`mHC`/`Engram` and `TritonClampedSwiGLU` (fixed 910C BiShengIR UB overflow via `BLOCK_D=min(128, ...)`).

**Phase 3 Frontier Open-Source Mechanisms (`+6` `s10` + `+2` `md` arms):**
5. **`Block AttnRes` (Kimi, 2026.03, `block_size=2`)**: depth-wise softmax attention over block partial sums with RMSNorm keys and zero-init FP32 pseudo-query (`+30,720` params on `s10`, `0.05%` of active params).
6. **`Gated Attention` (Qwen3-Next, NeurIPS 2025, `G1 Headwise`)**: post-SDPA per-head sigmoid gate suppressing attention sinks.
7. **`Canon-A/C` (Meta FAIR) + `Value Residual` (`ResFormer`/`SATFormer`)**: zero-initialized causal depthwise `Conv1d(k=4)` pre-attention/pre-FFN mixers plus separate `full`/`swa` anchor value residual mixing (`sigmoid(-2.2) ≈ 0.10`).
8. **`Sequential MTP` (DeepSeek-V3, `depth=1, k=2`)**: shared `embed_tokens`/`lm_head`, `mtp_weight=0.3`, pure NTP eval (extra `9.44M` active params billed honestly at Iso-FLOPs).

#### Stage 1: `s10` 14-Arm Controlled Iso-FLOPs Screen (`1.760e17` FLOPs, `FLOPs/Base = 1.0000`)

![InfiX-V1 s10 14-Arm Iso-FLOPs Architecture Ablation](results_arch_a3/figures/s10_14arms.png)

| Arm | Total / Act (M) | Tokens (M) | FLOPs/Base | Wall (h) | Tok/s | HBM (G) | Web | Know | Math | Comp Loss | ΔLoss | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm14_grand_fast` | 627 / 60.0 | 608.0 | 1.0000 | 4.06 | 42,323 | 33.3 | 3.4670 | 3.4177 | 2.4951 | **3.12663** | **-0.11157** | **22.80** |
| `arm13_grand_max` | 631 / 63.8 | 564.7 | 1.0000 | 5.28 | 30,130 | 37.2 | 3.4675 | 3.4192 | 2.5017 | **3.12948** | **-0.10872** | **22.86** |
| `arm7_combo_infigrow_mhc_eng` | 631 / 63.7 | 565.8 | 1.0000 | 5.31 | 30,073 | 36.3 | 3.4709 | 3.4185 | 2.5088 | **3.13273** | **-0.10547** | 22.94 |
| `arm8_combo_loopgrow_mhc_eng` | 466 / 63.7 | 552.9 | 0.9999 | 4.95 | 31,349 | 33.1 | 3.4910 | 3.4434 | 2.5426 | **3.15898** | **-0.07922** | 23.55 |
| `arm2_mhc` | 577 / 59.7 | 490.9 | 1.0000 | 4.41 | 31,151 | 30.4 | 3.5193 | 3.4663 | 2.5728 | **3.18612** | **-0.05208** | 24.19 |
| `arm5_infigrow` | 575 / 58.3 | 632.1 | 1.0000 | 3.14 | 56,801 | 26.8 | 3.5312 | 3.4863 | 2.5779 | **3.19849** | **-0.03971** | 24.50 |
| `arm9_block_attnres` | 575 / 58.3 | 503.1 | 1.0000 | 3.30 | 42,608 | 29.1 | 3.5366 | 3.4937 | 2.5852 | **3.20516** | **-0.03304** | 24.66 |
| `arm6_loop_grow` | 411 / 58.3 | 615.1 | 1.0000 | 2.82 | 61,194 | 23.8 | 3.5459 | 3.5029 | 2.5875 | **3.21212** | **-0.02608** | 24.83 |
| `arm11_canon_vres` | 575 / 58.3 | 502.8 | 1.0000 | 2.81 | 50,036 | 25.8 | 3.5554 | 3.5083 | 2.6110 | **3.22489** | **-0.01331** | 25.15 |
| `arm12_mtp_d1` | 585 / 67.7 | 433.1 | 1.0000 | 3.51 | 34,521 | 26.4 | 3.5544 | 3.5127 | 2.6122 | **3.22644** | **-0.01176** | 25.19 |
| `arm3_engram` | 627 / 59.8 | 490.0 | 1.0000 | 2.89 | 47,514 | 27.0 | 3.5603 | 3.5107 | 2.6130 | **3.22803** | **-0.01017** | 25.23 |
| `arm10_gated_attn` | 575 / 58.3 | 502.7 | 1.0000 | 2.87 | 49,075 | 25.7 | 3.5623 | 3.5166 | 2.6127 | **3.23051** | **-0.00769** | 25.29 |
| `arm1_baseline` | 575 / 58.3 | 503.3 | 1.0000 | 2.81 | 50,166 | 25.3 | 3.5693 | 3.5215 | 2.6238 | **3.23820** | +0.00000 | 25.49 |
| `arm4_loop_iso` | 411 / 58.3 | 503.3 | 1.0000 | 2.53 | 55,553 | 23.8 | 3.5923 | 3.5503 | 2.6451 | **3.26257** | +0.02437 | 26.12 |

- **All 4 Phase 3A frontier mechanisms beat baseline at exact `1.0000×` FLOPs**:
  - **`Block AttnRes`** (`+0.05%` active params) captures `63.4%` of `mHC`'s standalone gain (`-0.03304` vs `-0.05208`) at **`+36.8%` faster throughput** (`42.6k` vs `31.2k tok/s`) and **`-25%` wall-clock**.
  - **`Canon-A/C + Value Residual`** achieves **`-0.01331`** at **literally zero wall-clock overhead** (`2.81h` vs `2.81h`, `50,036` vs `50,166 tok/s`, `+0.5 GiB` HBM), beating both `Engram` (`-0.01017`) and `Gated Attention` (`-0.00769`, `+2.1%` wall-clock).
  - **`Sequential MTP (d=1, w=0.3)`** beats baseline (`-0.01176`) even with **`-14.0%` fewer training tokens** (`433.1M` vs `503.3M`), at `+24.9%` wall-clock (`3.51h`).
- **At `s10` scale, `arm14_grand_fast` (zero `mHC`) wins on EVERY axis**: beats `arm13_grand_max` on all 3 domains (`3.12663` vs `3.12948`, `-0.00285`), runs **`+40.5%` faster** (`4.06h` vs `5.28h`), saves **`3.9 GiB` HBM**, and halves the `G3 (6L→10L)` depth-stacking shock (`+0.126` vs `+0.262`).
- **`Loop-Growth` flips weight-sharing**: static `Loop-Iso` trails baseline by `+0.02437`, whereas **`Loop-Growth (R:1→2)` beats baseline by `-0.02608` at identical wall-clock (`2.82h` vs `2.81h`), `-28.5%` unique params, and `-1.5 GiB` HBM**.

#### Stage 2: `md (1.03B)` 5-Arm Confirmation Showdown (`6.357e17` FLOPs, `FLOPs/Base = 1.0000`)

![InfiX-V1 md (1.03B) 5-Arm Iso-FLOPs Architecture Showdown](results_arch_a3/figures/md_5arms.png)

| Arm | Total / Act (M) | Tokens (M) | FLOPs/Base | Wall (h) | Tok/s | HBM (G) | Web | Know | Math | Comp Loss | ΔLoss | PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `md5_grand_max` | 1091 / 139.1 | 946.7 | 1.0000 | 11.80 | 22,483 | 49.9 | 3.2549 | 3.2075 | 2.2932 | **2.91854** | **-0.12146** | **18.51** |
| `md3_combo_infigrow_mhc_eng` | 1091 / 138.8 | 948.5 | 1.0000 | 10.97 | 24,216 | 48.5 | 3.2808 | 3.2366 | 2.3173 | **2.94486** | **-0.09513** | 19.01 |
| `md4_grand_fast` | 1086 / 134.0 | 990.5 | 1.0000 | 8.62 | 32,134 | 45.0 | 3.2991 | 3.2407 | 2.3315 | **2.95711** | **-0.08289** | **19.24** |
| `md2_infigrow_engram` | 1086 / 133.7 | 992.9 | 1.0000 | 7.18 | 38,736 | 38.6 | 3.3350 | 3.2791 | 2.3718 | **2.99528** | **-0.04472** | 19.99 |
| `md1_baseline` | 1033 / 131.6 | 805.3 | 1.0000 | 6.40 | 35,100 | 33.8 | 3.3733 | 3.3228 | 2.4240 | **3.04000** | +0.00000 | 20.91 |

- **Key scale-dependent discovery at `md (1.03B)`**:
  - **Max-intelligence / compute-bound champion (`md5_grand_max`: `InfiGrow + mHC + Engram + Canon+VRes + GatedAttn`)**: slashes loss by **`-0.12146` (`ppl 20.91 → 18.51`, `-11.5%` PPL; Math `-0.1308 → 2.2932`)** and widens its gain over `md3` by **`8×`** vs `s10` (`-0.02632` vs `-0.00325`) at only `+7.6%` wall-clock (`11.80h` vs `10.97h`)! Adding `Canon+VRes + GatedAttn` feeds dramatically cleaner local & headwise representations into the 4-stream Birkhoff manifold as width scales up.
  - **Stock-PyTorch wall-clock-bound champion (`md4_grand_fast`: `InfiGrow + Block AttnRes + Engram + Canon+VRes + GatedAttn`)**: slashes loss by **`-0.08289` (`ppl 19.24`, beating `md2` by `-0.03817`)** at **`+42.9%` faster throughput** (`32,134` vs `22,483 tok/s`), **`-3.18h` shorter wall-clock**, and **`-4.9 GiB` HBM** vs `md5_grand_max` — 100% pure stock PyTorch with zero custom kernels.

---

## 5. Reproduction

```bash
source /workspace/env_cann93.sh
pip install "pyarrow==18.1.0"  # NumPy 1.26.4 compatible

# 1. Prepare FineWeb-Edu uint32 memmap dataset (120M train / 2.10M val for 100.66M sweep)
python3 scripts/prepare_dataset.py \
  --dataset fineweb-edu \
  --train-tokens 120000000 \
  --val-tokens 2097152 \
  --out-dir /workspace/infix-v1-train/data/fineweb-edu-120m

# 2. (Optional) Export a standalone HuggingFace checkpoint for any preset
python3 scripts/build_model.py --preset mini --output-dir /workspace/infix-v1-train/ckpt-mini-1.9b
python3 scripts/verify_model.py --model-dir /workspace/infix-v1-train/ckpt-mini-1.9b

# 3a. Run 100.66M-token 10L iso-topology sweep on a single Ascend 950PR
python3 scripts/run_scaling_law.py \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu-120m \
  --results-dir /workspace/infix-v1-train/results_100m \
  --presets xs10 s10 md mini \
  --seq-len 2048 --tokens-per-step 65536 --max-steps 1536 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --warmup-ratio 0.05 --weight-decay 0.1 \
  --log-every 32 --mini-mbs 4 --md-mbs 4 --seed 42 --skip-existing

python3 scripts/analyze_scaling_law.py --results-dir /workspace/infix-v1-train/results_100m

# 3b. Run 16.78M-token 6-model baseline sweep (with 6L depth controls)
python3 scripts/run_scaling_law.py \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu \
  --results-dir /workspace/infix-v1-train/results \
  --seq-len 2048 --tokens-per-step 32768 --max-steps 512 \
  --eval-interval 64 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --warmup-ratio 0.05

python3 scripts/analyze_scaling_law.py --results-dir /workspace/infix-v1-train/results

# 4. Run PACE (InfiGrow + WSD) vs Static WSD Iso-FLOPs benchmark on md (1.03B)
python3 scripts/train_infigrow_npu.py \
  --mode static_wsd --preset md \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu-120m \
  --seq-len 2048 --micro-batch-size 4 --grad-accum-steps 8 \
  --max-steps 1536 --warmup-steps 77 --decay-ratio 0.10 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --log-every 32 \
  --log-jsonl /workspace/infix-v1-train/results_infigrow/runs/md_static_wsd/metrics.jsonl \
  --summary-json /workspace/infix-v1-train/results_infigrow/runs/md_static_wsd/summary.json \
  --seed 42

python3 scripts/train_infigrow_npu.py \
  --mode infigrow_wsd --preset md \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu-120m \
  --seq-len 2048 --micro-batch-size 4 --grad-accum-steps 8 \
  --stage-steps 240 192 240 1152 \
  --warmup-steps 77 --rewarmup-steps 24 32 96 \
  --decay-ratio 0.10 --noise-scale 0.01 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --log-every 32 \
  --log-jsonl /workspace/infix-v1-train/results_infigrow/runs/md_infigrow_wsd/metrics.jsonl \
  --summary-json /workspace/infix-v1-train/results_infigrow/runs/md_infigrow_wsd/summary.json \
  --seed 42

python3 scripts/analyze_infigrow.py \
  --baseline-cosine-dir /workspace/infix-v1-train/results_100m/runs/md \
  --results-dir /workspace/infix-v1-train/results_infigrow

# 5. Run Muon + WSD and Full PACE (InfiGrow + Muon + WSD) Iso-FLOPs benchmark on md (1.03B)
python3 scripts/train_infigrow_npu.py \
  --mode static_wsd --preset md --optimizer muon \
  --muon-momentum 0.95 --muon-ns-steps 5 --muon-lr-mult 1.0 \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu-120m \
  --seq-len 2048 --micro-batch-size 4 --grad-accum-steps 8 \
  --max-steps 1536 --warmup-steps 77 --decay-ratio 0.10 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --log-every 32 \
  --log-jsonl /workspace/infix-v1-train/results_muon/runs/md_static_muon_wsd/metrics.jsonl \
  --summary-json /workspace/infix-v1-train/results_muon/runs/md_static_muon_wsd/summary.json \
  --seed 42

python3 scripts/train_infigrow_npu.py \
  --mode infigrow_wsd --preset md --optimizer muon \
  --muon-momentum 0.95 --muon-ns-steps 5 --muon-lr-mult 1.0 \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu-120m \
  --seq-len 2048 --micro-batch-size 4 --grad-accum-steps 8 \
  --stage-steps 240 192 240 1152 \
  --warmup-steps 77 --rewarmup-steps 24 32 96 \
  --decay-ratio 0.10 --noise-scale 0.01 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --log-every 32 \
  --log-jsonl /workspace/infix-v1-train/results_muon/runs/md_infigrow_muon_wsd/metrics.jsonl \
  --summary-json /workspace/infix-v1-train/results_muon/runs/md_infigrow_muon_wsd/summary.json \
  --seed 42

python3 scripts/analyze_muon.py \
  --cosine-dir /workspace/infix-v1-train/results_100m/runs/md \
  --infigrow-dir /workspace/infix-v1-train/results_infigrow \
  --results-dir /workspace/infix-v1-train/results_muon

# 6. Prepare multi-domain datasets & run Complete PACE (InfiCoScale + Dynamic BS Ramp-up) 3-way ablation
python3 scripts/prepare_multidomain.py \
  --domain wikipedia --train-tokens 40000000 --val-tokens 2097152 \
  --out-dir /workspace/infix-v1-train/data/wikipedia-en-40m

python3 scripts/prepare_multidomain.py \
  --domain finemath --train-tokens 35000000 --val-tokens 2097152 \
  --out-dir /workspace/infix-v1-train/data/finemath-4plus-35m

for SCHED in static_mix inficoscale inficoscale_bsramp; do
  python3 scripts/train_pace_full_npu.py \
    --schedule "$SCHED" --preset md \
    --eval-every-tokens 6291456 --eval-batches 64 --eval-mbs 2 \
    --log-every-tokens 2097152 --noise-scale 0.01 --seed 42 \
    --log-jsonl "/workspace/infix-v1-train/results_pace_full/runs/md_pace_${SCHED}/metrics.jsonl" \
    --summary-json "/workspace/infix-v1-train/results_pace_full/runs/md_pace_${SCHED}/summary.json"
done

python3 scripts/analyze_pace_full.py --results-dir /workspace/infix-v1-train/results_pace_full

# 7. Profile, benchmark, and validate Ascend 950PR speed optimizations (2.26x md / 2.41x mini)
export TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1 CPU_AFFINITY_CONF=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python3 scripts/profile_npu.py --preset md --seq-len 2048 --mbs 4 --ga 16 --out-json results_speed/baseline_profile.json
python3 scripts/bench_speed_npu.py --preset md --seq-len 2048 --mbs 16 --ga 8 \
  --zero-sync --fast-npu --fast-opt --triton-cswiglu --preshift --muon-bf16-buf \
  --mxfp8-linear --mxfp8-lm-head --ram-prefetch --label S3g_ram_ga8
python3 scripts/validate_speed_parity.py --preset md --steps 100 --eval-every 25 --opt-mbs 16
python3 scripts/analyze_speed.py --results-dir /workspace/infix-v1-train/results_speed
```

## License
MIT License. See [`LICENSE`](LICENSE).
