from __future__ import annotations

from typing import Optional

from transformers.configuration_utils import PretrainedConfig


class InfixV1Config(PretrainedConfig):
    """Configuration for :class:`InfixV1ForCausalLM`."""

    model_type = "infix_v1"
    architectures = ["InfixV1ForCausalLM"]

    def __init__(
        self,
        # ── core dimensions ──
        hidden_size: int = 2048,
        intermediate_size: int = 11264,
        num_hidden_layers: int = 27,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        # Per-layer KV-head count for SWA layers. None ⇒ same as
        # num_key_value_heads (baseline behaviour). Set to a different value
        # to model "g4f8"-style variants where SWA layers use more KV heads
        # than full-attention layers.
        swa_num_attention_heads: Optional[int] = None,
        swa_num_key_value_heads: Optional[int] = None,
        head_dim: int = 128,
        # Q/K and V/O widths are independent. SWA layers may use a larger
        # Q/K head_dim (192) while V/O stay at 128.
        swa_head_dim: Optional[int] = None,
        swa_v_head_dim: Optional[int] = None,
        v_head_dim: Optional[int] = None,
        max_position_embeddings: int = 8192,
        max_seq_len: Optional[int] = None,
        vocab_size: int = 129280,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 50000.0,
        swa_rope_theta: Optional[float] = None,
        partial_rotary_factor: float = 1.0,
        swa_partial_rotary_factor: Optional[float] = None,
        # ── MoE ──
        n_routed_experts: int = 64,
        num_experts_per_tok: int = 6,
        moe_intermediate_size: int = 1408,
        shared_expert_intermediate_size: int = 2816,
        first_k_dense_replace: int = 1,
        routed_scaling_factor: float = 2.446,
        use_moe_router_bias: bool = True,
        need_fp32_gate: bool = True,
        scoring_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        # Pre-SiLU gate clamp per layer. Routed experts use swiglu_limits;
        # shared experts and dense MLPs use swiglu_limits_shared.
        swiglu_limits: Optional[list[Optional[float]]] = None,
        swiglu_limits_shared: Optional[list[Optional[float]]] = None,
        # ── attention layout ──
        sliding_window: int = 512,
        layer_types: Optional[list[str]] = None,
        qk_layernorm: bool = True,
        # Megatron --softmax-type: "vanilla" or "learnable" (per-head sink logit).
        # None = vanilla (back-compat with pre-sink ckpts).
        softmax_type: Optional[str] = None,
        # ── misc ──
        tie_word_embeddings: bool = False,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        **kwargs,
    ) -> None:
        # Default MoE layers: 1..num_hidden_layers (layer 0 is dense, rest are MoE).
        # Default layer types: all full-attention. Real checkpoints override this
        # with the trained interleave pattern.
        if layer_types is None:
            layer_types = ["full_attention"] * num_hidden_layers

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.swa_num_attention_heads = (
            swa_num_attention_heads
            if swa_num_attention_heads is not None
            else num_attention_heads
        )
        self.swa_num_key_value_heads = (
            swa_num_key_value_heads
            if swa_num_key_value_heads is not None
            else num_key_value_heads
        )
        self.head_dim = head_dim
        self.swa_head_dim = swa_head_dim if swa_head_dim is not None else head_dim
        self.v_head_dim = v_head_dim if v_head_dim is not None else head_dim
        self.swa_v_head_dim = (
            swa_v_head_dim if swa_v_head_dim is not None else self.v_head_dim
        )
        self.max_position_embeddings = max_position_embeddings
        self.max_seq_len = (
            max_position_embeddings if max_seq_len is None else max_seq_len
        )
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = float(rope_theta)
        self.swa_rope_theta = (
            float(swa_rope_theta) if swa_rope_theta is not None else self.rope_theta
        )
        self.partial_rotary_factor = partial_rotary_factor
        self.swa_partial_rotary_factor = (
            swa_partial_rotary_factor if swa_partial_rotary_factor is not None else partial_rotary_factor
        )

        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.first_k_dense_replace = first_k_dense_replace
        self.routed_scaling_factor = routed_scaling_factor
        self.use_moe_router_bias = use_moe_router_bias
        self.need_fp32_gate = need_fp32_gate
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.swiglu_limits = list(swiglu_limits) if swiglu_limits is not None else []
        self.swiglu_limits_shared = (
            list(swiglu_limits_shared) if swiglu_limits_shared is not None else []
        )

        self.sliding_window = sliding_window
        self.layer_types = layer_types
        self.qk_layernorm = qk_layernorm
        if softmax_type is None:
            softmax_type = "vanilla"
        if softmax_type not in ("vanilla", "learnable"):
            raise ValueError(f"unsupported softmax_type: {softmax_type!r}")
        self.softmax_type = softmax_type

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
