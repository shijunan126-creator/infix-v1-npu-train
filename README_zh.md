# infix-v1-npu-train

[English](README.md) | [简体中文](README_zh.md)

面向 **InfiX-V1** 的昇腾 NPU（`Ascend 950PR` & `910C`）端到端预训练、算子加速、Scaling Law 验证与**有限算力前沿架构消融**实验套件。

## 核心结果总览

| 实验主线 | 硬件环境 | 核心实测结果 | 产物目录 |
|---|---|---|---|
| **前沿架构消融** *(19 组严格 Iso-FLOPs：14 组 `s10` + 5 组 `md`)* | 双芯 Ascend 910C (`A3`) | **`md5_grand_max`**：`comp=2.91854`（**`-0.12146` / `ppl 20.91 → 18.51`**）；**`md4_grand_fast`**：`2.95711`（**`-0.08289`**，**快 `42.9%`**，纯原生 PyTorch） | [`results_arch_a3/`](results_arch_a3/) |
| **`grand_max` Ascend 950PR 性能优化** *(Triton `mHC` + 快速 `Engram` + `mxfp8_hid`)* | 单卡 Ascend 950PR (`A5`) | **`42,064 → 56,519 tok/s`（`+34.4%` vs `G0` / `+30.3%` vs `G1`）**，显存 **`83.6 → 48.3 GiB`**，`S1–S3` **`78.6k–82.2k tok/s`**，100 步收敛 **`-0.0387`**（优于 eager） | [`results_grand_max_a5/`](results_grand_max_a5/) |
| **PACE 训练配方** *(InfiGrow + Muon + WSD + InfiCoScale + BS-Ramp)* | 单卡 Ascend 950PR (`A5`) | Full PACE 较 AdamW+Cosine **节省 `69.30%` FLOPs**（`ppl 83.81 → 44.68`）；Complete PACE **三域全胜**（`comp -0.0437`，`math -0.0914`） | [`results_infigrow/`](results_infigrow/), [`results_muon/`](results_muon/), [`results_pace_full/`](results_pace_full/) |
| **单卡训练速度引擎** *(BSND Sink FA、Triton SwiGLU、MXFP8、Fast Muon)* | 单卡 Ascend 950PR (`A5`) | **`md` (`1.03B`)**：`47,808 →` **`108,067 tok/s`（`2.26×`）**；**`mini` (`1.90B`)**：`33,886 →` **`81,650 tok/s`（`2.41×`）**；`15.4B` Chinchilla 预计 `89.5h → 39.6h` | [`results_speed/`](results_speed/) |
| **长程预训练与漂移修复** *(`FastNpuLinearCEZLoss` + `mxfp8_hid`)* | 单卡 Ascend 950PR (`A5`) | 修复 CANN 静默忽略 z-loss 与 BF16 logit 漂移（`1.01B` 处 **`-0.4120` loss / `-33.8%` PPL**）；已在 **`1.900B` tok（`comp=2.75773`, `ppl=15.76`）** 无损暂停存档 | [`results_pretrain_15b/`](results_pretrain_15b/) |
| **FineWeb-Edu Scaling Laws** *(100.66M 10L + 16.78M 6 模型基线)* | 单卡 Ascend 950PR (`A5`) | 联合 Chinchilla 拟合 **`R² = 0.9960`**（`α=0.270, β=0.189`）；LOO 外推 `mini 1.90B` 误差 **`0.42%`**（1D 误差 `0.23%`） | [`results_100m/`](results_100m/), [`results/`](results/) |
| **忠实复现与 NPU 算子修复** *(6 个预设：`240.6M` → `1.90B`)* | Ascend 950PR / 910C | 实现精确 `NpuSinkFlashAttention` 与 `NpuGroupedMatmulFunction`（前反向余弦一致性 **`>0.99997`**，MoE 路由零偏差） | [`infix_v1/`](infix_v1/) |

## 目录

- [1. 有限算力下的前沿架构验证](#1-有限算力下的前沿架构验证)
- [2. PACE 训练配方（动态生长、Muon、WSD 与课程学习）](#2-pace-训练配方动态生长muonwsd-与课程学习)
- [3. Ascend 950PR 训练加速与长程预训练](#3-ascend-950pr-训练加速与长程预训练)
- [4. FineWeb-Edu Scaling Law 验证](#4-fineweb-edu-scaling-law-验证)
- [5. InfiX-V1 基础架构不变量与 NPU 算子修复](#5-infix-v1-基础架构不变量与-npu-算子修复)
- [6. 仓库结构与复现命令](#6-仓库结构与复现命令)
- [许可证](#许可证)

---

## 1. 有限算力下的前沿架构验证

围绕**“有限算力下的最优智能”**目标，我们在 [`infix_v1/arch_variants.py`](infix_v1/arch_variants.py) 中实现了可自由组合、零侵入（不改动 `modeling_infix_v1.py`）的架构变体，并在 **双芯 `A3_xabEA`（`2× Ascend910_9362`，每芯 `61.3 GiB HBM`，按 `1× NPU` 计费）** 上完成了 **19 组严格 Iso-FLOPs（`FLOPs/Base = 1.0000`）纯 BF16 WSD 实验**（`14` 组 `s10` + `5` 组 `md 1.03B`）。全部实验共享严格隔离的 `1.30B` 三域数据集（`FineWeb-Edu 55% / Wikipedia-EN 23% / FineMath-4+ 22%`，`shard 0` 仅作验证，`shard >= 1` 训练）、`FastBF16MasterMuon` 与 `FastNpuLinearCEZLoss`（`z=1e-4`）。

### 已验证机制清单

| 机制 | 来源 / 思路 | 核心实现细节 |
|---|---|---|
| **`mHC`** | DeepSeek 流形约束超连接 | `n=4` 条残差流，`npu_rms_norm` + BF16 Cube 门控，`K=10` 步 FP32 Sinkhorn-Knopp 双随机投影 |
| **`Engram`** | DeepSeek 条件 N-gram 记忆 | NFKC+小写规范化词表 LUT（`129,280 → 101,160`），严格因果多头哈希 `2/3-gram` 查表（`50.34M` 稀疏参数，部署于第 `1, 5` 层，AdamW `wd=0, lr_mult=3.0`），原始线性 V 投影（消除 step-0 冲击），零初始化因果 `Conv1d(k=4)` |
| **`Loop-Iso` / `Loop-Growth`** | 权重共享循环深度（`R=2` / `R:1→2`） | `L0` 稠密 Full + 4 层共享 MoE 核心 `[S,S,S,F]` + `L5` Full MoE，含可学习 `loop_inject_alpha` 与每轮独立 `router_bias` |
| **`InfiGrow`** *(适配补丁版)* | 4 阶段渐进式模型生长 | 支持融合 QKV/MoE + `FastBF16MasterMuon` + `mHC`/`Engram` 状态迁移的 `grow_topk`、`grow_experts_patched`、`grow_depth_stack_patched` |
| **`Block AttnRes`** | Kimi（`2026.03`，`block_size=2`） | 基于分块部分和的深度 Softmax 注意力残差，RMSNorm Key 与零初始化 FP32 伪 Query（`s10` 仅增 `30,720` 参数，占激活参数 `0.05%`） |
| **`Gated Attention`** | Qwen3-Next（NeurIPS 2025，`G1 Headwise`） | SDPA 输出后逐头 Sigmoid 门控，抑制 attention sink |
| **`Canon-A/C + Value Residual`** | Meta FAIR + `ResFormer` / `SATFormer` | 注意力/FFN 前零初始化因果深度可分离 `Conv1d(k=4)`，叠加 `full`/`swa` 分离锚点的 Value 残差混合（初值 `sigmoid(-2.2) ≈ 0.10`） |
| **`Sequential MTP`** | DeepSeek-V3（`depth=1, k=2`） | 共享 `embed_tokens`/`lm_head`，`mtp_weight=0.3`，纯 NTP 验证（额外 `9.44M` 激活参数严格计入 Iso-FLOPs 预算） |

### 阶段一：`s10` 14 组 Iso-FLOPs 横向筛选（`1.760e17` FLOPs）

![InfiX-V1 s10 14-Arm Iso-FLOPs Architecture Ablation](results_arch_a3/figures/s10_14arms.png)

| 实验臂 | Total / Act (M) | Tokens (M) | FLOPs/Base | 墙钟 (h) | 吞吐 (`tok/s`) | 显存 (G) | Web | Know | Math | **Comp Loss** | **ΔLoss** | **PPL** |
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

### 阶段二：`md (1.03B)` 5 组终极对决（`6.357e17` FLOPs）

![InfiX-V1 md (1.03B) 5-Arm Iso-FLOPs Architecture Showdown](results_arch_a3/figures/md_5arms.png)

| 实验臂 | Total / Act (M) | Tokens (M) | FLOPs/Base | 墙钟 (h) | 吞吐 (`tok/s`) | 显存 (G) | Web | Know | Math | **Comp Loss** | **ΔLoss** | **PPL** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`md5_grand_max`** | 1091 / 139.1 | 946.7 | 1.0000 | 11.80 | 22,483 | 49.9 | **3.2549** | **3.2075** | **2.2932** | **2.91854** | **-0.12146** | **18.51** |
| `md3_combo_infigrow_mhc_eng` | 1091 / 138.8 | 948.5 | 1.0000 | 10.97 | 24,216 | 48.5 | 3.2808 | 3.2366 | 2.3173 | 2.94486 | -0.09513 | 19.01 |
| **`md4_grand_fast`** | 1086 / 134.0 | 990.5 | 1.0000 | **8.62** | **32,134** | **45.0** | 3.2991 | 3.2407 | 2.3315 | **2.95711** | **-0.08289** | **19.24** |
| `md2_infigrow_engram` | 1086 / 133.7 | 992.9 | 1.0000 | 7.18 | 38,736 | 38.6 | 3.3350 | 3.2791 | 2.3718 | 2.99528 | -0.04472 | 19.99 |
| `md1_baseline` | 1033 / 131.6 | 805.3 | 1.0000 | 6.40 | 35,100 | 33.8 | 3.3733 | 3.3228 | 2.4240 | 3.04000 | +0.00000 | 20.91 |

### 核心结论与双场景选型建议

- **4 项前沿开源特性 4/4 全胜基线**（严格 `1.0000×` FLOPs）：`Block AttnRes`（`-0.03304`，比 `mHC` 快 **`36.8%`**，并将 `G3 6L→10L` 生长跳变砍半 `+0.126` vs `+0.262`）、`Canon-A/C + Value Residual`（`-0.01331`，**零墙钟开销**）、`Gated Attention`（`-0.00769`，仅 `+2.1%` 墙钟）、`Sequential MTP`（少看 `14.0%` token 仍获 `-0.01176`，墙钟 `+24.9%`）。
- **`Loop-Growth` 扭转权重共享劣势**：静态 `Loop-Iso` 落后基线 `+0.02437`，而 `Loop-Growth (R:1→2)` 在同等墙钟（`2.82h` vs `2.81h`）下反超基线 **`-0.02608`**，并节省 **`28.5%`** 独立参数和 `1.5 GiB` 显存。
- **显著的跨尺度反转现象（`s10` → `md 1.03B`）**：
  - 在 `s10 (0.58B)` 上，`arm14_grand_fast`（零 `mHC`）在精度、速度、显存三轴全面胜出（`3.12663` vs `3.12948`，**快 `40.5%`**，省 `3.9 GiB`）。
  - 在 **`md (1.03B)`** 上，**`md5_grand_max`（`InfiGrow + mHC + Engram + Canon+VRes + GatedAttn`）** 爆发超线性收益：**`-0.12146`（`ppl 20.91 → 18.51`，数学域 `-0.1308`）**，相对 `md3` 的优势扩大为 `s10` 的 **`8×`**（`-0.02632` vs `-0.00325`），墙钟仅增 `+7.6%`。
- **最终选型建议**：
  - **算力受限 / 追求极限智能（推荐融合算子）→ `grand_max`**：`InfiGrow + mHC + Engram + Canon+VRes + GatedAttn`（`1.03B` 实测 **`-0.12146`**，`-11.5%` PPL）。
  - **纯原生 PyTorch / 追求墙钟性价比 → `grand_fast`**：`InfiGrow + Block AttnRes(b=2) + Engram + Canon+VRes + GatedAttn`（`1.03B` 实测 **`-0.08289`**，比 `grand_max` **快 `42.9%`**、省 **`3.18h`** 与 **`4.9 GiB`** 显存）。

*（早期 Phase 2 报告 [`summary_8arms.md`](results_arch_a3/summary_8arms.md) / [`summary_md_3arms.md`](results_arch_a3/summary_md_3arms.md) 与最终汇总 [`summary_14arms.md`](results_arch_a3/summary_14arms.md) / [`summary_md_5arms.md`](results_arch_a3/summary_md_5arms.md) 均保留在 `results_arch_a3/` 下。）*

### `grand_max` 在 Ascend 950PR 上的性能优化（`results_grand_max_a5/`）

在 [`infix_v1/fast_grand_max.py`](infix_v1/fast_grand_max.py) 中实现了可开关的 Triton-Ascend 3.6.0 融合算子（通过 [`scripts/train_arch_ablation_npu.py`](scripts/train_arch_ablation_npu.py) 的 `--fast-grand-max --use-mxfp8-hid` 开启），并补齐了 `Engram` `npu_rms_norm` / `MXFP8` 投影与 AdamW `_foreach_copy_` 批量回写。全部单测余弦一致性 **`cos ≥ 0.999993`**（`mhc_sk dap_rel = 1.53e-6`）：
- `mhc_mixin (16,256)`：`2.359 → 0.771 ms`（**`3.06×`**）· `mhc_sinkhorn (K=10, BLOCK_R=128)`：`3.238 → 1.621 ms`（**`2.00×`**）· `mhc_mixout (16,256)`：`3.223 → 2.075 ms`（**`1.55×`**）· `TritonDeferredRMSLinear`（零 `x_norm` 分配）：`1.041 → 0.778 ms`（**`1.34×`**）· `Engram npu_rms_norm`：`68.59 → 22.99 ms`（**`2.98×`**）。

![InfiX-V1 grand_max Optimization on Ascend 950PR](results_grand_max_a5/figures/grand_max_a5_speed.png)

| 阶段 | 新增优化（`md 1.03B grand_max`, `262K tok/step`） | `step_ms` | 吞吐 (`tok/s`) | vs `G0` | vs `G1` | 峰值显存 |
|---|---|---:|---:|---:|---:|---:|
| `G0` | Eager BF16 (`mbs=8, ga=16`) | `6,232` | `42,064` | `1.00×` | — | `46.16 GiB` |
| `G1` | + `mxfp8_hid` (`mbs=16, ga=8`) | `6,043` | `43,377` | `1.03×` | `1.00×` | `83.55 GiB` |
| `G2` | + `fast_engram` (`npu_rms_norm`) | `5,442` | `48,169` | `1.15×` | `1.11×` | `51.78 GiB` |
| `G3` | + `bf16_gate` + `mxfp8 w_k/w_v` | `5,343` | `49,065` | `1.17×` | `1.13×` | `47.22 GiB` |
| `G4` | + `TritonMHCSinkhorn (BLOCK_R=128)` | `5,186` | `50,549` | `1.20×` | `1.17×` | `50.74 GiB` |
| `G5` | + `TritonMHCMixIn (16, 256)` | `4,948` | `52,982` | `1.26×` | `1.22×` | `52.78 GiB` |
| `G6` | + `TritonMHCMixOut (16, 256)` | `4,741` | `55,291` | `1.31×` | `1.27×` | `46.67 GiB` |
| **`G7`** | **+ `TritonDeferredRMSLinear` (`mbs=8, ga=16`)** | **`4,638`** | **`56,519`** | **`1.344×`** | **`1.303×`** | **`48.25 GiB`** |
| `G7 S1–S3` | InfiGrow `6L` 阶段（`S1 / S2 / S3`, `mbs=8, ga=16`） | `3,189–3,336` | **`82.2k / 79.2k / 78.6k`** | — | — | `48.6–54.2 GiB` |

- **100 步真实三域收敛一致性（`13.1M tok/组`, `mbs=8, ga=8`, `z=1e-4`）**：`eager_bf16` **`5.89421`**（`40.8k/s`）vs `opt_bf16` **`5.87012`**（`-0.02409`, `52.6k/s`）vs `opt_mxfp8_hid` **`5.85547`**（`-0.03874`, `54.0k/s`, `lse=11.03`）。
- **40 步全生长校验（`G1/G2/G3`）**：顺利通过（`avg_tps=60,446 tok/s`, 峰值 `42.93 GiB`, `G1/G2` 跳变 `0.000`）。
- **单卡 950PR 训练周期预估**：`15.4B` token 约 **`65.1h`**（对齐静态 `15.4B` FLOPs 的 `19.1B` InfiGrow token 约 **`81.0h`**，较 eager `grand_max` 节省约 **`24.5h`**）。

---

## 2. PACE 训练配方（动态生长、Muon、WSD 与课程学习）

在单卡 **Ascend 950PR** 上，我们基于 [`infix_v1/growth.py`](infix_v1/growth.py)、[`infix_v1/muon.py`](infix_v1/muon.py) 与 [`infix_v1/curriculum.py`](infix_v1/curriculum.py)，在严格 Iso-FLOPs（`md` `1.03B`，`C_act ≈ 7.945e16`）下逐项验证了 InfiX-V1 **PACE** 配方：

- **`InfiGrow`（4 阶段生长）**：`G1` `top_k: 2→4` · `G2` 热点专家克隆 `E: 32→64`（`0.01·σ` 相对噪声）· `G3` 深度堆叠 `6L→10L`（`[0..4, 1..4, 5]`，全程保留 FP32 守卫）。
- **混合 `Muon`**：对 2D 隐藏层线性与 3D 批量 MoE 张量（`767.95M` 参数）执行 5 步 BF16 Newton-Schulz 正交化（RMS 缩放 `0.2·√max(m,n)`），Embedding / 路由 / Norm / Sink（`265.38M` 参数）走 AdamW，峰值显存立省 **`2.87–2.89 GiB`**。

### 2.1 `InfiGrow + Muon + WSD` 5 路 Iso-FLOPs 消融（`FineWeb-Edu`，`results_infigrow/`, `results_muon/`）

![InfiX-V1 5-Way Iso-FLOPs Ablation](results_muon/figures/infix_v1_muon_pace_comparison.png)

| 方法 | 优化器 | 步数 | Tokens | $C_{\text{act}}$ | Val Loss | Val PPL | vs Cosine | 较 Cosine 省 FLOPs | 耗时 | 平均 tok/s | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static AdamW + Cosine | `adamw` | `1536` | `100.66M` | `7.9457e16` | `4.42850` | `83.81` | — | — | `35.3 min` | `47,581` | `37.49 GiB` |
| Static AdamW + WSD | `adamw` | `1536` | `100.66M` | `7.9457e16` | `4.21779` | `67.88` | `-0.21071` | — | `35.0 min` | `47,964` | `37.49 GiB` |
| InfiGrow + AdamW + WSD | `adamw` | `1824` | `119.54M` | `7.9427e16` | `4.08391` | `59.38` | `-0.34459` | `36.85%` | `37.0 min` | `55,967` | `37.46 GiB` |
| Static Muon + WSD | `muon` | `1536` | `100.66M` | `7.9457e16` | `3.85950` | `47.44` | `-0.56900` | `56.17%` | `37.2 min` | `45,129` | `34.62 GiB` |
| **Full PACE（`InfiGrow + Muon + WSD`）** | `muon` | `1824` | `119.54M` | `7.9427e16` | **`3.79962`** | **`44.68`** | **`-0.62888`** | **`69.30%`** | `39.1 min` | `53,091` | **`34.60 GiB`** |

WSD（`-0.211`）、Muon（静态 `-0.358` / 叠加生长 `-0.284`）与 InfiGrow（AdamW `-0.134` / Muon `-0.060`）**可叠加生效**，PPL 接近腰斩（**`83.81 → 44.68`**），较 Static AdamW+WSD 省 **`52.95%`** FLOPs，较 InfiGrow+AdamW+WSD 省 **`38.77%`** FLOPs。

<details>
<summary><b>展开查看：InfiGrow 单独对比图与 G1/G2/G3 生长跳变连续性</b></summary>

![InfiX-V1 PACE InfiGrow + WSD Comparison](results_infigrow/figures/infix_v1_infigrow_comparison.png)

| 事件 | 步数 | 操作 | $N_{\text{act}}$ | AdamW ΔLoss（耗时） | **Muon / Full PACE ΔLoss（耗时）** |
|---|---:|---|---|---|---|
| **G1** | `240` | `grow_topk` (`2 → 4`) | `67.42M → 79.22M` | `+0.00474` (`0.00s`) | **`+0.00217`** (`0.00s`) |
| **G2** | `432` | `grow_experts` (`32 → 64`) | `79.22M → 79.38M` | `+0.02844` (`0.21s`) | **`+0.01195`** (`0.32s`) |
| **G3** | `672` | `grow_depth_stack` (`6L → 10L`) | `79.38M → 131.56M` | `+0.09266` (`5.16s`) | **`+0.06404`** (`5.03s`) |

</details>

### 2.2 Complete PACE：`InfiCoScale` 与动态 Batch Size Ramp-up（`results_pace_full/`）

三域严格 1-epoch 消融（`FineWeb-Edu 54.74%`、`Wikipedia-EN 25.00%`、`FineMath-4+ 20.26%`，总 token `119.54M` 与 `C_act = 7.9427e16` 完全一致）：

![InfiX-V1 Complete PACE: InfiCoScale + Dynamic Batch Size Ramp-up](results_pace_full/figures/infix_v1_pace_inficoscale_bsramp.png)

| 方法 | 步数 | Web | Knowledge | Math | **Composite** | PPL | vs Static Mix | 耗时 | 平均 tok/s | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Static Mix (`ga=8`) | `1824` | `3.9245` | `3.7045` | `3.0254` | `3.55145` | `34.86` | — | `38.93 min` | `53,336` | `34.60 GiB` |
| InfiCoScale (`ga=8`) | `1824` | `3.9557` | `3.7279` | `3.0015` | `3.56168` | `35.22` | `+0.01023` | `38.92 min` | `53,353` | `34.60 GiB` |
| **InfiCoScale + BS-Ramp (`ga 2→16`)** | `2688` | **`3.9091`** | **`3.6801`** | **`2.9340`** | **`3.50772`** | **`33.37`** | **`-0.04373`** | `39.47 min` | **`55,469`** | `34.60 GiB` |

固定 batch 下单独使用 `InfiCoScale` 可改善数学（`-0.0239`），但轻微牺牲网页与百科；配合 **动态 BS Ramp-up（`16K → 128K tok/step`，`√(ga/8)` 学习率缩放）** 后实现**三域全胜**（`math -0.0914`，`-4.3%` PPL），平均吞吐反而提升 **`+4.0%`**。

---

## 3. Ascend 950PR 训练加速与长程预训练

### 3.1 单卡训练速度引擎（`2.26× md` / `2.41× mini`，`results_speed/`）

参考 DeepSeek-V3 / MindSpeed 实现于 [`infix_v1/fast_npu.py`](infix_v1/fast_npu.py) 与 [`infix_v1/triton_kernels.py`](infix_v1/triton_kernels.py)（零侵入）：

1. **`lm_head` 前置切片**（`67 MB` 替代 `8.4 GB` logits，省 `252 ms/step` 与 `~20 GiB` 显存）。
2. **融合 Ascend C 算子**：`npu_rms_norm`（`8.30×` fwd）、缓存 BSND `npu_rotary_mul`（`3.45×`）、`npu_cross_entropy_loss`（`1.89×`）、融合 `qkv`/`gate_up` 与 MoE GroupedMatmul（`1.37×`）。
3. **BSND Sink FlashAttention**（`sparse_mode=3/4`，FP32 `lse`/`sink` 梯度，`4.131 → 1.105 ms`，**`3.74×`**，`cos ≥ 0.999996`）。
4. **`TritonClampedSwiGLU`**（`triton 3.6.0`，`limit=16.0`，**`1.71×`**，`cos_y=0.999996`；已修复 910C UB 溢出 `BLOCK_D=min(128, ...)`）。
5. **`FastBF16MasterMuon`**：连续 3D slab NS5（**`7.38×`**）、零拷贝 `[2E, I, H]` MoE 视图、`baddbmm` NS5（`1.98×`）、BF16 动量缓存、`_foreach_` 裁剪与 AdamW。
6. **双轴 `MXFP8`**（`float8_e4m3fn` + `float8_e8m0fnu`，`block_size=32`，**`2.00×` GEMM**，`cos=0.99914`）及单步权重缓存。
7. **`PinnedRAMPrefetcher`**：Host RAM 预载与异步 H2D 环形预取（真实数据开销 `<1%`）。

![InfiX-V1 Ascend 950PR Training Speed Optimization](results_speed/figures/infix_v1_speed_optimization.png)

| 配置 | 模型 | `mbs / ga` | 峰值 tok/s | 加速比 | 峰值显存 | 100 步真实 `val_loss`（`Δ`） |
|---|---|---:|---:|---:|---:|---:|
| `S0_base` | `md` (`1.03B`) | `4 / 16` | `47,808` | `1.00×` | `34.62 GiB` | `6.67422` (`—`, `47.7k/s`) |
| `S2c_final_bf16` *(纯 BF16)* | `md` (`1.03B`) | `16 / 8` | **`94,860`** | **`1.98×`** | `46.80 GiB` | **`6.67627` (`+0.00205`, `87.5k/s`)** |
| `S3e_final_mxlin` *(BF16 `lm_head`)* | `md` (`1.03B`) | `16 / 4` | **`96,739`** | **`2.02×`** | `47.05 GiB` | **`6.67871` (`+0.00449`, `90.6k/s`)** |
| `S3f_final_mxlm` *(全 MXFP8)* | `md` (`1.03B`) | `16 / 4` | **`105,234`** | **`2.20×`** | `47.83 GiB` | **`6.68994` (`+0.01572`, `98.8k/s`)** |
| `S3g_mxlm_ga8` *(`262K tok/step`)* | `md` (`1.03B`) | `16 / 8` | **`108,067`** | **`2.26×`** | `47.67 GiB` | — |
| `MINI_S0_orig` | `mini` (`1.90B`) | `4 / 8` | `33,886` | `1.00×` | `46.82 GiB` | — |
| `MINI_S2c_bf16` | `mini` (`1.90B`) | `8 / 4` | **`61,483`** | **`1.81×`** | `40.55 GiB` | — |
| `MINI_S3f_mxlm_ga8` | `mini` (`1.90B`) | `16 / 8` | **`81,650`** | **`2.41×`** | `62.01 GiB` | — |

<details>
<summary><b>展开查看：负结果记录与训练周期预估</b></summary>

**已实测淘汰方案（Ascend 950PR）：**
- `npu_moe_gating_top_k`：反向 `cos_grad = -0.015875`（CANN `9.3.0-beta.2` autograd bug）。
- `npu_fusion_attention(..., sink=s)`：在 sparse mode `0, 2, 3` 下均被静默忽略。
- `HiFloat8`：`cos=0.9893`, `1.79×`（全面劣于 `MXFP8` 的 `cos=0.99914`, `2.00×`）。
- `FRACTAL_NZ` GroupedMatmul（`0.98×`）、MLP `torch.compile(npugraph_ex)`（`0.59×`）、NS5 `NPUGraph`（`0.95×`）、双流 MoE 重叠（`+0.3%`）、MXFP8 MoE（`2.30 vs 2.11 ms`）。

**`md` (`1.03B`) 里程碑耗时预估：**

| 里程碑 | Tokens | 基线（`47.8k/s`） | **优化后（`108.1k/s`）** | 8× 950PR（`7.2×`） |
|---|---:|---:|---:|---:|
| `20× N_act` | `2.6B` | `15.1 h` | **`6.7 h`** | `0.9 h` |
| Chinchilla（`20× N_tot`） | `15.4B` | `89.5 h` | **`39.6 h`（`1.6 d`）** | `5.5 h` |
| Chinchilla（`20× N_all`） | `20.7B` | `120.3 h` | **`53.2 h`（`2.2 d`）** | `7.4 h` |
| 实用上限（`~130× N_tot`） | `100B` | `581.0 h`（`24.2 d`） | **`257.0 h`（`10.7 d`）** | `35.7 h` |

</details>

### 3.2 长程预训练与 Logit 漂移修复（`results_pretrain_15b/`）

v1 `15.4B` 长程训练（`mxfp8_full`，`lr=5.0e-4`，无 z-loss）在 `step=2,880` 后出现退化：定位到**负向 logit 漂移（`mean=-283.85`，BF16 ULP=`2.0`，额外损失 `+0.184`）**、`lm_head` 秩一坍缩（`cos=0.9511`），并发现 **CANN `9.3.0-beta.2` 缺陷**（`npu_cross_entropy_loss` 会静默忽略 `lse_square_scale_for_zloss`）。

**v2 修复方案**：精确代数 FP32 精度 **`FastNpuLinearCEZLoss`**（`cos_dH=0.999996 / cos_dW=0.999999`，零额外显存）+ DeepSeek-V3 **`mxfp8_hid`**（BF16 `lm_head`）+ `lr=3.7e-4` + `15.95B` token 纯 Rust 流式语料（`239` 分片，跳过 `shard 0`）。目前已于 **`step=7,247`（`1.900B` tok、`6.33h`、`83,200 tok/s`、`54.95 GiB` HBM）** 安全暂停，权重保留在 `A5_TTyPF` EVS 盘支持 `--resume auto`：

![InfiX-V1 md (1.03B) Single-NPU Ascend 950PR Pretraining — 1.90B Tokens](results_pretrain_15b/figures/infix_v1_pretrain_15b.png)

| 步数 | Tokens | Web | Know | Math | **v2 Comp (PPL)** | v1 Comp (PPL) | v2 vs v1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `960` | `0.252B` | `4.1143` | `3.8584` | `3.2119` | `3.72819 (41.60)` | `3.71794 (41.18)` | `+0.0103` |
| `1,920` | `0.503B` | `3.5891` | `3.2922` | `2.6577` | `3.17969 (24.04)` | `3.29972 (27.11)` | `-0.1200` |
| `2,880` | `0.755B` | `3.4294` | `3.1169` | `2.4735` | `3.00663 (20.22)` | `3.24150 (25.57)` | `-0.2349` |
| `3,840` | `1.007B` | `3.3401` | `3.0244` | `2.3788` | **`2.91443 (18.44)`** | `3.32642 (27.84)` | **`-0.4120`（`-33.8%` PPL）** |
| `5,760` | `1.510B` | `3.2432` | `2.9189` | `2.2522` | `2.80477 (16.52)` | — | — |
| **`7,247` (暂停)** | **`1.900B`** | **`3.1924`** | **`2.8821`** | **`2.1987`** | **`2.75773 (15.76)`** | — | — |

暂停时指标完全收敛稳定：`lse_rms=6.25`、`lm_head_std=0.0371`、`final_norm_mean=2.00`、`grad_norm=0.488`、`moe max/mean=1.34`。详见 [`results_pretrain_15b/samples.md`](results_pretrain_15b/samples.md) 与 [`results_pretrain_15b/v1_logit_drift_summary.json`](results_pretrain_15b/v1_logit_drift_summary.json)。

---

## 4. FineWeb-Edu Scaling Law 验证

在 `HuggingFaceFW/fineweb-edu`（`sample/10BT`）上对 4 个同拓扑 10L 模型开展严格 1-epoch 验证（每模型 `100.66M` tokens、`seq_len=2048`、`65,536 tok/step`、`BF16MasterAdamW`、余弦衰减、无辅助损失 `router_bias gamma=0.003`，总耗时 `124.53 min`）：

![InfiX-V1 100.66M-Token Single-NPU Scaling Law Validation](results_100m/figures/infix_v1_scaling_law.png)

| 预设 | `H` | Q/KV (Full / SWA) | `N_act` | `N_tot` | `N_all` | `lr_max` | Val Loss | PPL | 显存 | tok/s | MoE `max/mean` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs10` | 512 | `8/1` / `10/2` | `32.85M` | `192.10M` | `324.48M` | `5.2e-4` | `4.66888` | `106.58` | `22.78 GiB` | `89,288` | `1.22` |
| `s10` | 768 | `8/1` / `10/2` | `58.27M` | `376.77M` | `575.34M` | `4.2e-4` | `4.61924` | `101.42` | `27.55 GiB` | `76,017` | `1.23` |
| `md` | 1024 | `16/2` / `20/4` | `131.56M` | `768.57M` | `1,033.33M` | `3.7e-4` | `4.42850` | `83.81` | `37.49 GiB` | `47,581` | `1.21` |
| `mini` | 1536 | `16/2` / `20/4` | `232.13M` | `1,506.15M` | `1,903.30M` | `3.0e-4` | **`4.35643`** | **`77.98`** | `52.49 GiB` | `36,773` | `1.20` |

| 拟合项（`100.66M`, 10L） | 结果 | 对比 `16.78M` 基线 |
|---|---|---|
| 联合 Chinchilla $L(N_{\text{act}}, D)$ | `α=0.2696, β=0.1886, R²=0.9960, RMSE=0.0460` | `α: 0.0315 → 0.2696`，`R² +0.0026` |
| 固定 Token $L(N_{\text{act}})$ | `α=0.0378, R²=0.9737, RMSE=0.0210` | `R² +0.0747`，`RMSE -42%` |
| 算力前沿 $L(C_{\text{act}})$ | `E=3.929, γ=0.4826, R²=0.9860` | 渐近值 `5.67 → 3.93` |
| LOO 外推 `xs10, s10, md → mini 1.90B` | 实测 **`4.35643`** vs 预测 **`4.33813`**（`0.42%`；1D `0.23%`） | 恢复严格单调性 |

<details>
<summary><b>展开查看：早期 16.78M-token 6 模型基线与 6L 深度对照（<code>results/</code>）</b></summary>

![InfiX-V1 16.78M-Token Single-NPU Scaling Law Validation](results/figures/infix_v1_scaling_law.png)

| 预设 | 层数 | `N_act` | `N_all` | Val Loss | PPL | 显存 | tok/s | MoE `max/mean` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `xs` *(6L 对照)* | 6 | `19.74M` | `240.59M` | `6.02266` | `412.68` | `19.85 GiB` | `114,201` | `1.24` |
| `sm` *(6L 对照)* | 6 | `35.65M` | `411.17M` | `5.94622` | `382.30` | `23.03 GiB` | `96,415` | `1.20` |
| `xs10` | 10 | `32.85M` | `324.48M` | `6.06443` | `430.28` | `22.78 GiB` | `87,059` | `1.22` |
| `s10` | 10 | `58.27M` | `575.34M` | `6.07371` | `434.29` | `27.55 GiB` | `72,992` | `1.25` |
| `md` | 10 | `131.56M` | `1,033.33M` | `5.87196` | `354.94` | `37.49 GiB` | `45,730` | `1.23` |
| `mini` | 10 | `232.13M` | `1,903.30M` | `5.81527` | `335.38` | `52.49 GiB` | `34,017` | `1.33` |

6 模型联合 Chinchilla 拟合：`α=0.0166, β=0.3307, R²=0.9805, RMSE=0.0696`。

</details>

---

## 5. InfiX-V1 基础架构不变量与 NPU 算子修复

[`infix_v1/presets.py`](infix_v1/presets.py) 中全部预设均严格保留 `InfiX-ai/InfiX-V1-base` 的核心特征：

| 组件 | InfiX-V1 不变量 |
|---|---|
| 注意力排布 | `1:3` Full:SWA 交错 + 末尾双 Full（`6L`: `[F,S,S,S,F,F]`；`10L`: `[F,S,S,S,F,S,S,S,F,F]`） |
| Full / SWA 注意力 | Full：`head_dim=128, v=128, rope_theta=1e7, partial=0.5`；SWA：`head_dim=192, v=128, w=512, theta=5e4, partial=0.334`，`1.25×` Q 与 `2×` KV |
| Norm 与 Sink | `qk_layernorm=True`、`rms_norm_eps=1e-5`、`rope_fp32=True`、逐头可学习 `softmax_offset` |
| 稀疏 MoE 与路由 | 第 0 层稠密，其余 MoE（`E=64, k=4, shared==moe`），sigmoid 路由、`routed_scaling=2.0`、FP32 `gate`、无辅助损失 `router_bias` |
| 截断与词表 | 末 3 层 `swiglu_limits=16.0`、末 1 层 `shared=16.0`；非绑定 `embed_tokens`/`lm_head`（`vocab=129,280`） |

**CANN `9.3.0-beta.2` 关键算子修复**（[`infix_v1/modeling_infix_v1.py`](infix_v1/modeling_infix_v1.py)）：
1. **`NpuSinkFlashAttention`**：无 `sink` 调用 `npu_fusion_attention`，显式施加 `alpha = sigmoid(lse - sink)` 缩放，并用 `npu_fusion_attention_grad` + 解析 `grad_sink` 精确反传。
2. **`NpuGroupedMatmulFunction`**：手写 autograd 包装（`dx`: `group_type=0`，`dw`: `group_type=2`），保持 HF `[E, out, in]` 布局并配合 `npu_moe_token_permute/unpermute`。
3. **FP32 精度守卫**：强制 `gate.weight`、`router_bias`、`softmax_offset`（及 `arch_variants.py` 中的 `mHC`、`attn_res.w_q`、`vres_logit`、`loop_inject_alpha`）保持 FP32。
- **单层数值一致性（`S=640 > 512`）**：`attn_out=0.999984`、`q_grad=0.999979`、`sink_grad≥0.999992`、`moe_out=0.999985`、`gate_grad≥0.999991`、`cnt_diff=0`。

---

## 6. 仓库结构与复现命令

```text
infix-v1-npu-train/
├── infix_v1/                # 核心模型、预设、生长、Muon、课程、fast_npu、triton_kernels、arch_variants
├── scripts/                 # 数据准备、Scaling、PACE、速度测试、15B 预训练、双芯架构消融与分析脚本
├── results_arch_a3/         # 14 组 s10 + 5 组 md Iso-FLOPs 架构消融 JSON/MD/PNG 产物（Phase 2 & 3）
├── results_pretrain_15b/    # 1.90B-token 预训练曲线、采样与 v1 logit 漂移取证报告
├── results_speed/           # Ascend 950PR 加速阶梯与 100 步收敛一致性验证
├── results_pace_full/       # 三域 InfiCoScale + 动态 BS Ramp-up 消融
├── results_muon/            # 5 路 Muon + InfiGrow + WSD 消融
├── results_infigrow/        # 3 路 InfiGrow + WSD 消融
├── results_100m/            # 100.66M-token 10L Scaling Law 验证
└── results/                 # 初始 16.78M-token 6 模型基线（含 6L 深度对照）
```

### 快速开始（前沿架构消融与速度基准）

```bash
# 1. 校验前沿架构模块（mHC / Block AttnRes / GatedAttn / Canon+VRes / MTP）
python3 scripts/verify_arch_frontier_npu.py

# 2. 运行 md (1.03B) 最强智能配方 grand_max（将 --use-mhc 替换为 --use-attnres 即为 grand_fast）
python3 scripts/train_arch_ablation_npu.py \
  --arm-name md5_grand_max --preset md --run-dir ./runs/md5_grand_max \
  --use-infigrow --use-mhc --mhc-n 4 --mhc-sinkhorn-iters 10 \
  --use-engram --engram-lr-mult 3.0 --use-canon --use-value-res --gated-attn-mode headwise \
  --seq-len 2048 --mbs 8 --ga 4 --baseline-steps 12288 --lr-max 3.7e-4 --lr-min 2.0e-5 \
  --warmup-steps 500 --decay-ratio 0.10 --z-loss-weight 1e-4 --router-bias-gamma 0.002 --seed 42

# 3. 压测并验证 Ascend 950PR 速度引擎（2.26× md / 2.41× mini）
export TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1 CPU_AFFINITY_CONF=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
python3 scripts/bench_speed_npu.py --preset md --seq-len 2048 --mbs 16 --ga 8 \
  --zero-sync --fast-npu --fast-opt --triton-cswiglu --preshift --muon-bf16-buf \
  --mxfp8-linear --mxfp8-lm-head --ram-prefetch --label S3g_ram_ga8
python3 scripts/validate_speed_parity.py --preset md --steps 100 --eval-every 25 --opt-mbs 16
```

<details>
<summary><b>更多复现命令（Scaling Law、PACE、多域数据与结果分析）</b></summary>

```bash
source /workspace/env_cann93.sh
pip install "pyarrow==18.1.0"  # 兼容 NumPy 1.26.4

# 数据准备（FineWeb-Edu、Wikipedia-EN、FineMath-4+）
python3 scripts/prepare_dataset.py --dataset fineweb-edu --train-tokens 120000000 --val-tokens 2097152 --out-dir data/fineweb-edu-120m
python3 scripts/prepare_multidomain.py --domain wikipedia --train-tokens 40000000 --val-tokens 2097152 --out-dir data/wikipedia-en-40m
python3 scripts/prepare_multidomain.py --domain finemath --train-tokens 35000000 --val-tokens 2097152 --out-dir data/finemath-4plus-35m

# 100.66M 10L Scaling Law 扫描与分析
python3 scripts/run_scaling_law.py --data-dir data/fineweb-edu-120m --results-dir results_100m \
  --presets xs10 s10 md mini --seq-len 2048 --tokens-per-step 65536 --max-steps 1536 \
  --eval-interval 96 --eval-batches 64 --eval-mbs 2 --router-bias-gamma 0.003 --seed 42 --skip-existing
python3 scripts/analyze_scaling_law.py --results-dir results_100m

# Full PACE（InfiGrow + Muon + WSD）
python3 scripts/train_infigrow_npu.py --mode infigrow_wsd --preset md --optimizer muon \
  --muon-momentum 0.95 --muon-ns-steps 5 --data-dir data/fineweb-edu-120m \
  --seq-len 2048 --micro-batch-size 4 --grad-accum-steps 8 \
  --stage-steps 240 192 240 1152 --warmup-steps 77 --rewarmup-steps 24 32 96 \
  --decay-ratio 0.10 --noise-scale 0.01 --seed 42 \
  --log-jsonl results_muon/runs/md_infigrow_muon_wsd/metrics.jsonl \
  --summary-json results_muon/runs/md_infigrow_muon_wsd/summary.json

# Complete PACE（InfiCoScale + 动态 BS Ramp-up）
for SCHED in static_mix inficoscale inficoscale_bsramp; do
  python3 scripts/train_pace_full_npu.py --schedule "$SCHED" --preset md \
    --eval-every-tokens 6291456 --log-every-tokens 2097152 --noise-scale 0.01 --seed 42 \
    --log-jsonl "results_pace_full/runs/md_pace_${SCHED}/metrics.jsonl" \
    --summary-json "results_pace_full/runs/md_pace_${SCHED}/summary.json"
done
python3 scripts/analyze_pace_full.py --results-dir results_pace_full

# 架构消融结果汇总与绘图
python3 scripts/analyze_arch_ablation.py --runs-root ./runs/md_showdown --out-md summary_md.md --out-fig md.png
```

</details>

## 许可证

MIT License，详见 [`LICENSE`](LICENSE)。
