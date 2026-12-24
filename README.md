# infix-v1-npu-train

Single-NPU (Ascend 950PR, CANN 9.3.0-beta.2) training, verification, and scaling-law suite for **InfiX-V1**.

Preserves 100% of InfiX-V1's architectural characteristics:
- 1:3 Full/Sliding-Window Attention interleave + trailing double Full Attention
- Asymmetric SWA/Full Q/KV head counts and QK/V head dimensions (`192/128` SWA vs `128/128` Full)
- Partial FP32 RoPE (`rotary_dim=64`) with separate `rope_theta` (`1e7` Full / `5e4` SWA)
- QK LayerNorm + learnable per-head attention sink (`softmax_offset`)
- Layer 0 dense MLP + Layers 1..L-1 sparse MoE (`64` routed experts, `top-k=4`, shared expert)
- FP32 sigmoid router gate + aux-loss-free `router_bias` online balancing
- Trailing SwiGLU activation clamps (`16.0`) and untied `129,280`-vocab embeddings

## Status
Scaling law experiments on `HuggingFaceFW/fineweb-edu` (`sample/10BT`) are in progress.
