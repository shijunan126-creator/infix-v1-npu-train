# infix-v1-npu-train

Single-NPU (**Ascend 950PR**, 128 GiB HBM, CANN `9.3.0-beta.2`) training, verification, and **FineWeb-Edu** scaling law suite for **InfiX-V1**.

## Highlights
- **100% faithful InfiX-V1 architecture** preserved across a 6-model scaling suite (`240.6M` → `1.90B` total parameters, `19.7M` → `232.1M` active non-embedding parameters).
- **Exact Ascend 950PR NPU training kernels** (`NpuSinkFlashAttention` and `NpuGroupedMatmulFunction`) verified at `>0.99997` forward/backward cosine parity against eager reference with zero MoE routing mismatch.
- **High single-card efficiency**: the `1.90B` (`232.1M` active) model trains at **`34,017 tok/s`** using only **`52.49 GiB` / `128 GiB` HBM** (no gradient checkpointing, `seq_len=2048, mbs=4, ga=4`, FP32 master-weight AdamW).
- **Real `HuggingFaceFW/fineweb-edu` (`sample/10BT`) scaling law validation** (strict 1-epoch `16.78M` tokens/model, `131K` held-out validation tokens/eval):
  - **10L Joint Chinchilla fit**: **`R² = 0.9934`**, **`RMSE = 0.0415`**
  - **10L Data scaling (`mini` 1.90B)**: **`R² = 0.9990`**, `β = 0.287`
  - **10L Compute frontier (`L(C_act)`)**: **`R² = 0.9827`**
  - **Leave-Largest-Model-Out extrapolation (`xs10, s10, md → mini 1.90B`)**: actual **`5.81527`** vs Chinchilla pred **`5.80555`** (**`0.17%`** error) and 1D power-law pred **`5.81622`** (**`0.02%`** error).

![InfiX-V1 Single-NPU Scaling Law Validation](results/figures/infix_v1_scaling_law.png)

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

- **Dataset**: `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`), tokenized with the real InfiX-V1 tokenizer (`vocab=129,280`, `eos_token_id=1`) into **`uint32`** numpy memmaps (`35,000,000` train tokens / `34,312` docs; `1,048,576` strictly disjoint val tokens / `1,045` docs).
- **Training budget**: Strict 1-epoch `512` steps × `32,768` tokens/step = **`16,777,216` tokens** per model (`seq_len=2048, mbs=4, ga=4, gc=False`).
- **Optimizer**: `BF16MasterAdamW` (FP32 master weights & moments, `betas=(0.9, 0.95)`, `weight_decay=0.1`, no WD on 1D/norm/sink/bias), cosine decay to `0.1× lr_max`, linear warmup `5%` (`26` steps), `max_grad_norm=1.0`.
- **MoE balancing**: Pure aux-loss-free `router_bias` update with `gamma=0.003` (zero auxiliary loss term).
- **Evaluation**: Every `64` steps on `64` fixed held-out batches (`131,072` tokens/eval).

---

## 4. Results

| Preset | Family | Layers | `H` | Q/KV (Full / SWA) | `N_act` (non-embed) | `N_tot` (non-embed) | `N_all` | `lr_max` | Val Loss | Val PPL | Peak HBM | Steady tok/s | MoE `max/mean` | `|sink|` mean |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs` | 6L ctrl | 6 | 512 | `8/1` / `10/2` | `19.74M` | `108.21M` | `240.59M` | `5.2e-4` | `6.02266` | `412.68` | `19.85 GiB` | `114,201` | `1.24` | `0.02263` |
| `sm` | 6L ctrl | 6 | 768 | `8/1` / `10/2` | `35.65M` | `212.59M` | `411.17M` | `4.2e-4` | `5.94622` | `382.30` | `23.03 GiB` | `96,415` | `1.20` | `0.02194` |
| `xs10` | 10L iso | 10 | 512 | `8/1` / `10/2` | `32.85M` | `192.10M` | `324.48M` | `5.2e-4` | `6.06443` | `430.28` | `22.78 GiB` | `87,059` | `1.22` | `0.01825` |
| `s10` | 10L iso | 10 | 768 | `8/1` / `10/2` | `58.27M` | `376.77M` | `575.34M` | `4.2e-4` | `6.07371` | `434.29` | `27.55 GiB` | `72,992` | `1.25` | `0.01687` |
| `md` | 10L iso | 10 | 1024 | `16/2` / `20/4` | `131.56M` | `768.57M` | `1,033.33M` | `3.7e-4` | `5.87196` | `354.94` | `37.49 GiB` | `45,730` | `1.23` | `0.01525` |
| `mini` | 10L iso | 10 | 1536 | `16/2` / `20/4` | `232.13M` | `1,506.15M` | `1,903.30M` | `3.0e-4` | **`5.81527`** | **`335.38`** | `52.49 GiB` | `34,017` | `1.33` | `0.01136` |

### Quantitative Scaling Law Fits

| Fit | Model Scope | Fitted Parameters | `R²` | RMSE |
|---|---|---|---:|---:|
| Joint Chinchilla $L(N_{\text{act}}, D) = E + A N_{\text{act}}^{-\alpha} + B D^{-\beta}$ | 10L iso (`xs10, s10, md, mini`) | `E=0.000`, `A=7.40`, `α=0.0315`, `B=301.83`, `β=0.3092` | **`0.9934`** | `0.0415` |
| Joint Chinchilla $L(N_{\text{act}}, D)$ | All 6 runs (`6L + 10L`) | `E=0.000`, `A=5.86`, `α=0.0166`, `B=386.55`, `β=0.3307` | `0.9805` | `0.0696` |
| Compute frontier $L(C_{\text{act}}) = E + A C_{\text{act}}^{-\gamma}$ | 10L iso lower envelope | `E=5.669`, `A=1.76e10`, `γ=0.6805` | **`0.9827`** | `0.0779` |
| Data scaling $L(D) = E + A D^{-\beta}$ | `mini` (`1.90B`) | `E=3.855`, `A=230.52`, `β=0.2874` | **`0.9990`** | `0.0155` |
| Fixed-token $L(N_{\text{act}}) = E + A N_{\text{act}}^{-\alpha}$ | 10L iso final (`16.78M` tok) | `E=0.000`, `A=9.29`, `α=0.0243` | `0.8990` | `0.0364` |
| Fixed-token $L(N_{\text{tot}}) = E + A N_{\text{tot}}^{-\alpha}$ | 10L iso final (`16.78M` tok) | `E=0.000`, `A=9.49`, `α=0.0232` | `0.8637` | `0.0423` |

### Leave-Largest-Model-Out Extrapolation (`xs10, s10, md` → predict `mini` `1.90B`)

| Method | Actual `mini` Val Loss | Predicted `mini` Val Loss | Abs Error | Rel Error | Curve RMSE |
|---|---:|---:|---:|---:|---:|
| Joint Chinchilla $L(N_{\text{act}}, D)$ | `5.81527` | **`5.80555`** | `0.00972` | **`0.17%`** | `0.02128` |
| 1D Fixed-token $L(N_{\text{act}})$ | `5.81527` | **`5.81622`** | `0.00095` | **`0.02%`** | — |

### Key Empirical Insights

1. **Pure aux-loss-free MoE self-recovery**: With `router_bias_gamma=0.003` and `5%` warmup (vs `gamma >= 0.01` which ping-pongs when `gate_prob` std is only `~0.034`), **every single model** spiked briefly to `moe_max/mean ≈ 16.0` during warmup and then smoothly self-recovered to **`1.20–1.33`** by step 512 without any auxiliary load-balance loss.
2. **6L vs 10L depth/topology shift at short token budgets**: At `16.78M` tokens, increasing depth from 6L (`50%` Full, `5` MoE layers / `320` experts) to 10L (`40%` Full, `9` MoE layers / `576` experts) dilutes per-expert tokens by `1.8×`, resulting in a consistent shift:
   - `xs` (6L) `6.02266` → `xs10` (10L) `6.06443` (`+0.04176`)
   - `sm` (6L) `5.94622` → `s10` (10L) `6.07371` (`+0.12750`)
   Within 10L, `xs10` and `s10` (both `Q=8/10`) are nearly tied (`Δ = 0.009`), before scaling width & attention heads (`Q=16/20` at `md`/`mini`) breaks strongly below 6L (`5.872` / `5.815`).
3. **Under-trained `N` vs `D` regime**: At `16.78M` tokens/model, `β ≈ 0.309` dominates `α ≈ 0.0315` (all models sit in the data-limited regime where `E` and small `α` trade off along the narrow `5.81–6.07` loss band). Increasing tokens to `100M–500M` per model is the natural next step for sharper `α` estimation.
4. **Learnable attention sink magnitude scales inversely with width**: Final mean `|softmax_offset|` decreases monotonically from `0.0226` (`xs`) / `0.0182` (`xs10`) down to `0.0114` (`mini`).

---

## 5. Reproduction

```bash
source /workspace/env_cann93.sh
pip install "pyarrow==18.1.0"  # NumPy 1.26.4 compatible

# 1. Prepare real FineWeb-Edu uint32 memmap dataset
python3 scripts/prepare_dataset.py \
  --dataset fineweb-edu \
  --train-tokens 35000000 \
  --val-tokens 1048576 \
  --out-dir /workspace/infix-v1-train/data/fineweb-edu

# 2. (Optional) Export a standalone HuggingFace checkpoint for any preset
python3 scripts/build_model.py --preset mini --output-dir /workspace/infix-v1-train/ckpt-mini-1.9b
python3 scripts/verify_model.py --model-dir /workspace/infix-v1-train/ckpt-mini-1.9b

# 3. Run full 6-model scaling law sweep on a single Ascend 950PR
python3 scripts/run_scaling_law.py \
  --data-dir /workspace/infix-v1-train/data/fineweb-edu \
  --results-dir /workspace/infix-v1-train/results \
  --seq-len 2048 --tokens-per-step 32768 --max-steps 512 \
  --eval-interval 64 --eval-batches 64 --eval-mbs 2 \
  --router-bias-gamma 0.003 --warmup-ratio 0.05

# 4. Fit scaling laws & generate figure
python3 scripts/analyze_scaling_law.py --results-dir /workspace/infix-v1-train/results
```

## License
MIT License. See [`LICENSE`](LICENSE).
