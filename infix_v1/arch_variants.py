"""Composable architecture variants for InfiX-V1 Ascend NPU ablation suite.

Leaves ``modeling_infix_v1.py`` completely untouched. Supports free composition of:
  1. ``mHC``: DeepSeek Manifold-Constrained Hyper-Connections (n residual streams,
     dynamic+static pre/post/res projections, FP32 Sinkhorn-Knopp Birkhoff projection).
  2. ``Engram``: DeepSeek Conditional N-gram Memory (canonical NFKC vocab LUT,
     deterministic multi-head hashed 2-gram + 3-gram lookup, context-aware gating,
     zero-initialized causal depthwise Conv1d).
  3. ``Loop Transformer``: Iso-FLOPs weight-shared recurrent depth (6 unique layers:
     L0 dense Full + 4 unique MoE core layers [S,S,S,F] looped R times + L5 Full MoE),
     plus mid-training Loop-Growth (R: 1 -> 2) with per-loop router biases.
  4. Patched ``InfiGrow`` operators compatible with ``patch_infix_fast_npu`` +
     ``FastBF16MasterMuon`` + ``mHC`` + ``Engram``.
"""
from __future__ import annotations

import math
import time
import types
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_npu
except Exception:
    torch_npu = None

from .configuration_infix_v1 import InfixV1Config
from .fast_npu import (
    FastNPUConfig,
    extract_qkv_sizes_map,
    fast_rms_norm_forward,
    patch_infix_fast_npu,
    patch_layer_fast_npu,
)
from .growth import (
    LAYER_MAP_6_TO_10,
    STACKED_DEST_LAYERS_6_TO_10,
    _expand_tensor_dim0,
    _select_hot_sources,
)
from .modeling_infix_v1 import (
    BaseModelOutputWithPast,
    InfixV1Attention,
    InfixV1DecoderLayer,
    InfixV1ForCausalLM,
    InfixV1MoELinear,
    InfixV1RMSNorm,
    cast_infix_model_dtype,
)

# Fixed distinct odd primes (< 2^30) for overflow-free 2-universal int64 hashing
_HASH_P2 = [
    (1000003, 1000033, 123457),
    (1000037, 1000039, 234569),
    (1000081, 1000099, 345679),
    (1000117, 1000121, 456791),
    (1000133, 1000151, 567893),
    (1000159, 1000171, 678911),
]
_HASH_P3 = [
    (2000003, 2000029, 2000039, 987659),
    (2000081, 2000083, 2000107, 876541),
    (2000147, 2000177, 2000191, 765433),
    (2000219, 2000237, 2000257, 654329),
    (2000281, 2000293, 2000311, 543217),
    (2000333, 2000357, 2000383, 432109),
]


@dataclass
class ArchConfig:
    # mHC (DeepSeek Manifold-Constrained Hyper-Connections)
    use_mhc: bool = False
    mhc_n: int = 4
    mhc_sinkhorn_iters: int = 10
    mhc_alpha_init: float = 0.01

    # Engram (DeepSeek Conditional N-gram Memory)
    use_engram: bool = False
    engram_layers: tuple[int, ...] = (1, 5)
    engram_heads_2g: int = 4
    engram_heads_3g: int = 4
    engram_head_dim: int = 64
    engram_prime_2g: tuple[int, ...] = (32771, 32779, 32783, 32789)
    engram_prime_3g: tuple[int, ...] = (65537, 65539, 65543, 65551)
    engram_conv_kernel: int = 4
    engram_lr_mult: float = 3.0
    engram_use_canon: bool = True

    # Loop Transformer (Iso-FLOPs recurrent depth / Loop-Growth)
    loop_mode: str = "none"  # "none" | "iso_r2" | "grow_r1_to_r2"
    loop_repeats: int = 1
    loop_max_repeats: int = 2
    loop_core_start: int = 1
    loop_core_end: int = 5  # exclusive

    # Phase 3A frontier open-source mechanisms
    use_attnres: bool = False  # Kimi Block AttnRes (mutually exclusive with use_mhc)
    attnres_block_size: int = 2
    gated_attn_mode: str = "none"  # "none" | "headwise" | "elementwise"
    use_canon: bool = False  # Meta FAIR Canon-A / Canon-C
    canon_kernel: int = 4
    use_value_res: bool = False  # ResFormer / SATFormer value residual
    vres_logit_init: float = -2.2  # sigmoid(-2.2) ~= 0.10
    use_mtp: bool = False  # DeepSeek-V3 sequential MTP (depth 1, k=2)
    mtp_loss_weight: float = 0.3

    # Phase 4 Ascend 950PR fast grand_max toggles (default False for exact backward compat)
    fast_engram: bool = False
    fast_engram_bf16_gate: bool = False
    fast_engram_mxfp8: bool = False
    fast_mhc_sinkhorn: bool = False
    fast_mhc_mixin: bool = False
    fast_mhc_mixout: bool = False
    fast_mhc_deferred_rms: bool = False

    # Phase 5 Ascend 950 TileLang + deepseek-ai/TileKernels toggles (default False)
    fast_mhc_tilelang: bool = False
    fast_canon_tilelang: bool = False
    fast_engram_tilelang: bool = False


def build_canonical_vocab_lut(
    tokenizer_dir: Optional[str | Path],
    vocab_size: int,
) -> tuple[torch.Tensor, int]:
    """Build deterministic NFKC + strip + lower canonical token-ID LUT."""
    if tokenizer_dir is None:
        return torch.arange(vocab_size, dtype=torch.long), vocab_size
    tok_json = Path(tokenizer_dir) / "tokenizer.json"
    if not tok_json.exists():
        return torch.arange(vocab_size, dtype=torch.long), vocab_size

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json))
    added = tok.get_added_tokens_decoder()
    canon_map: dict[str, int] = {}
    lut = torch.empty(vocab_size, dtype=torch.long)
    next_id = 0
    for tid in range(vocab_size):
        if tid in added:
            key = f"__SPECIAL_{tid}__"
        else:
            try:
                s = tok.decode([tid], skip_special_tokens=False)
                norm = unicodedata.normalize("NFKC", s).strip().lower()
                key = norm if norm else f"__EMPTY_{tid}__"
            except Exception:
                key = f"__ERR_{tid}__"
        cid = canon_map.get(key)
        if cid is None:
            cid = next_id
            canon_map[key] = cid
            next_id += 1
        lut[tid] = cid
    return lut, next_id


# ──────────────────────────────────────────────────────────────────────────
# 1. DeepSeek mHC (Manifold-Constrained Hyper-Connections)
# ──────────────────────────────────────────────────────────────────────────
class MHCSublayer(nn.Module):
    """Doubly-stochastic residual stream mixing around a single sub-layer (Attn or FFN)."""

    def __init__(
        self,
        hidden_size: int,
        n_streams: int = 4,
        sinkhorn_iters: int = 10,
        alpha_init: float = 0.01,
        sublayer_idx: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n = int(n_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.phi = nn.Linear(self.n * self.hidden_size, 2 * self.n + self.n * self.n, bias=False)
        nn.init.normal_(self.phi.weight, mean=0.0, std=0.02)

        self.alpha_pre = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))
        self.alpha_post = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))
        self.alpha_res = nn.Parameter(torch.tensor(float(alpha_init), dtype=torch.float32))

        # sigmoid(1.7346) = 0.85, sigmoid(-2.9444) = 0.05 -> sum = 1.0000 with broken symmetry
        b_pre = torch.full((self.n,), -2.9444, dtype=torch.float32)
        b_pre[sublayer_idx % self.n] = 1.7346
        self.b_pre = nn.Parameter(b_pre)

        # 2 * sigmoid(0) = 1.0 -> exact identity-scale writeback across all n streams
        self.b_post = nn.Parameter(torch.zeros(self.n, dtype=torch.float32))

        # Near-identity doubly stochastic initial transition matrix
        self.b_res = nn.Parameter(4.0 * torch.eye(self.n, dtype=torch.float32))
        self.register_buffer(
            "_rms_ones",
            torch.ones(self.n * self.hidden_size, dtype=torch.bfloat16),
            persistent=False,
        )
        self.record_telemetry: bool = True

        # Detached zero-sync telemetry tensors
        self.last_diag_mean: Optional[torch.Tensor] = None
        self.last_sinkhorn_err: Optional[torch.Tensor] = None
        self.use_fast_sinkhorn: bool = False
        self.use_fast_mixin: bool = False
        self.use_fast_mixout: bool = False
        self.use_fast_deferred_rms: bool = False
        self.use_fast_tilelang: bool = False

    def compute_H(
        self, x_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, n, C = x_streams.shape
        x_flat = x_streams.reshape(B, S, n * C)
        w = self.phi.weight if self.phi.weight.dtype == x_flat.dtype else self.phi.weight.to(x_flat.dtype)
        if self.use_fast_tilelang and n == 4 and x_flat.device.type == "npu" and x_flat.dtype == torch.bfloat16:
            from .tilelang_ascend_ops import HAS_TILELANG_ASCEND, TileLangDeferredRMSLinear
            if HAS_TILELANG_ASCEND:
                proj = TileLangDeferredRMSLinear.apply(x_flat.reshape(B * S, n * C), w).view(B, S, -1)
            else:
                ones = self._rms_ones if self._rms_ones.dtype == x_flat.dtype else self._rms_ones.to(x_flat.dtype)
                proj = F.linear(torch_npu.npu_rms_norm(x_flat, ones, epsilon=1e-6)[0], w)
        elif self.use_fast_deferred_rms and x_flat.device.type == "npu" and x_flat.dtype == torch.bfloat16:
            from .fast_grand_max import TritonDeferredRMSLinear
            proj = TritonDeferredRMSLinear.apply(x_flat.reshape(B * S, n * C), w).view(B, S, -1)
        else:
            if torch_npu is not None and x_flat.device.type == "npu" and x_flat.dtype in (torch.bfloat16, torch.float16):
                ones = self._rms_ones if self._rms_ones.dtype == x_flat.dtype else self._rms_ones.to(x_flat.dtype)
                x_norm = torch_npu.npu_rms_norm(x_flat, ones, epsilon=1e-6)[0]
            else:
                inv_rms = torch.rsqrt(x_flat.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                x_norm = (x_flat.float() * inv_rms).to(x_flat.dtype)
            proj = F.linear(x_norm, w)

        if self.use_fast_tilelang and n == 4 and x_flat.device.type == "npu" and proj.dtype == torch.bfloat16:
            from .tilelang_ascend_ops import HAS_TILE_KERNELS, TileLangMHCSinkhorn
            if HAS_TILE_KERNELS:
                H_pre, H_post, m = TileLangMHCSinkhorn.apply(
                    proj, self.alpha_pre, self.alpha_post, self.alpha_res,
                    self.b_pre, self.b_post, self.b_res, self.sinkhorn_iters,
                )
                if self.record_telemetry:
                    with torch.no_grad():
                        md = m.detach().float()
                        self.last_diag_mean = md.diagonal(dim1=-2, dim2=-1).mean()
                        row_err = (md.sum(dim=-1) - 1.0).abs().amax()
                        col_err = (md.sum(dim=-2) - 1.0).abs().amax()
                        self.last_sinkhorn_err = torch.maximum(row_err, col_err)
                return H_pre, H_post, m

        if self.use_fast_sinkhorn and n == 4 and x_flat.device.type == "npu" and proj.dtype == torch.bfloat16:
            from .fast_grand_max import TritonMHCSinkhorn
            H_pre, H_post, m = TritonMHCSinkhorn.apply(
                proj, self.alpha_pre, self.alpha_post, self.alpha_res,
                self.b_pre, self.b_post, self.b_res, self.sinkhorn_iters,
            )
            if self.record_telemetry:
                with torch.no_grad():
                    md = m.detach().float()
                    self.last_diag_mean = md.diagonal(dim1=-2, dim2=-1).mean()
                    row_err = (md.sum(dim=-1) - 1.0).abs().amax()
                    col_err = (md.sum(dim=-2) - 1.0).abs().amax()
                    self.last_sinkhorn_err = torch.maximum(row_err, col_err)
            return H_pre, H_post, m

        proj = proj.float()
        p_pre, p_post, p_res = proj.split((n, n, n * n), dim=-1)
        t_pre = self.alpha_pre.float() * p_pre + self.b_pre.float()
        t_post = self.alpha_post.float() * p_post + self.b_post.float()
        t_res = (self.alpha_res.float() * p_res).view(B, S, n, n) + self.b_res.float()

        H_pre = torch.sigmoid(t_pre)
        H_post = 2.0 * torch.sigmoid(t_post)

        # FP32 Sinkhorn-Knopp projection onto the Birkhoff polytope
        m = torch.exp(t_res - t_res.amax(dim=(-2, -1), keepdim=True)).clamp_min(1e-12)
        for _ in range(self.sinkhorn_iters):
            m = m / m.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            m = m / m.sum(dim=-2, keepdim=True).clamp_min(1e-12)

        if self.record_telemetry:
            with torch.no_grad():
                md = m.detach()
                self.last_diag_mean = md.diagonal(dim1=-2, dim2=-1).mean()
                row_err = (md.sum(dim=-1) - 1.0).abs().amax()
                col_err = (md.sum(dim=-2) - 1.0).abs().amax()
                self.last_sinkhorn_err = torch.maximum(row_err, col_err)

        return H_pre, H_post, m

    def pre_mix(
        self, x_streams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_fast_tilelang and self.n == 4 and x_streams.device.type == "npu" and x_streams.dtype == torch.bfloat16:
            from .tilelang_ascend_ops import HAS_TILE_KERNELS, TileLangMHCPre
            if HAS_TILE_KERNELS:
                w = self.phi.weight if self.phi.weight.dtype == x_streams.dtype else self.phi.weight.to(x_streams.dtype)
                x_in, H_post, m = TileLangMHCPre.apply(
                    x_streams, w,
                    self.alpha_pre, self.alpha_post, self.alpha_res,
                    self.b_pre, self.b_post, self.b_res, self.sinkhorn_iters,
                )
                if self.record_telemetry:
                    with torch.no_grad():
                        md = m.detach().float()
                        self.last_diag_mean = md.diagonal(dim1=-2, dim2=-1).mean()
                        row_err = (md.sum(dim=-1) - 1.0).abs().amax()
                        col_err = (md.sum(dim=-2) - 1.0).abs().amax()
                        self.last_sinkhorn_err = torch.maximum(row_err, col_err)
                return x_in, H_post, m
        H_pre, H_post, H_res = self.compute_H(x_streams)
        return self.mix_in(x_streams, H_pre), H_post, H_res

    def mix_in(self, x_streams: torch.Tensor, H_pre: torch.Tensor) -> torch.Tensor:
        if self.use_fast_mixin and self.n == 4 and x_streams.device.type == "npu" and x_streams.dtype == torch.bfloat16:
            from .fast_grand_max import TritonMHCMixIn
            return TritonMHCMixIn.apply(x_streams, H_pre)
        if self.use_fast_tilelang and self.n == 4 and x_streams.device.type == "npu" and x_streams.dtype == torch.bfloat16:
            from .tilelang_ascend_ops import HAS_TILE_KERNELS, TileLangMHCMixIn
            if HAS_TILE_KERNELS:
                return TileLangMHCMixIn.apply(x_streams, H_pre)
        return (H_pre.to(x_streams.dtype).unsqueeze(-1) * x_streams).sum(dim=2)

    def mix_out(
        self,
        x_streams: torch.Tensor,
        y: torch.Tensor,
        H_res: torch.Tensor,
        H_post: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_fast_tilelang and self.n == 4 and x_streams.device.type == "npu" and x_streams.dtype == torch.bfloat16:
            from .tilelang_ascend_ops import HAS_TILE_KERNELS, TileLangMHCPost
            if HAS_TILE_KERNELS:
                return TileLangMHCPost.apply(x_streams, y, H_res, H_post)
        if self.use_fast_mixout and self.n == 4 and x_streams.device.type == "npu" and x_streams.dtype == torch.bfloat16:
            from .fast_grand_max import TritonMHCMixOut
            return TritonMHCMixOut.apply(x_streams, y, H_res, H_post)
        dt = x_streams.dtype
        return torch.matmul(H_res.to(dt), x_streams) + H_post.to(dt).unsqueeze(-1) * y.unsqueeze(2)


# ──────────────────────────────────────────────────────────────────────────
# 2. DeepSeek Engram (Conditional N-gram Memory)
# ──────────────────────────────────────────────────────────────────────────
class EngramModule(nn.Module):
    """Strictly causal hashed 2-gram + 3-gram conditional memory with RMSNorm gating & Conv1d."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        canon_lut: torch.Tensor,
        mhc_n: int = 1,
        heads_2g: int = 4,
        heads_3g: int = 4,
        head_dim: int = 64,
        prime_2g: tuple[int, ...] = (32771, 32779, 32783, 32789),
        prime_3g: tuple[int, ...] = (65537, 65539, 65543, 65551),
        conv_kernel: int = 4,
        rms_norm_eps: float = 1e-5,
        site_seed_offset: int = 0,
    ) -> None:
        super().__init__()
        assert heads_2g <= len(prime_2g) and heads_3g <= len(prime_3g)
        self.hidden_size = int(hidden_size)
        self.mhc_n = int(mhc_n)
        self.heads_2g = int(heads_2g)
        self.heads_3g = int(heads_3g)
        self.n_heads = self.heads_2g + self.heads_3g
        self.head_dim = int(head_dim)
        self.d_e = self.n_heads * self.head_dim
        self.conv_k = int(conv_kernel)
        self.gate_scale = float(hidden_size) ** -0.5

        primes = list(prime_2g[: self.heads_2g]) + list(prime_3g[: self.heads_3g])
        offsets: list[int] = []
        total_rows = 0
        for p in primes:
            offsets.append(total_rows)
            total_rows += int(p)
        self.primes = tuple(int(p) for p in primes)
        self.offsets = tuple(offsets)
        self.total_rows = total_rows
        self.site_seed_offset = int(site_seed_offset)

        self.register_buffer("canon_lut", canon_lut.to(torch.long).clone(), persistent=True)

        # Single fused embedding table (routed to AdamW with wd=0 and engram_lr_mult!)
        self.table = nn.Embedding(total_rows, self.head_dim)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.006)

        # Projections (routed to Muon as 2D hidden matrices)
        self.w_k = nn.Linear(self.d_e, self.mhc_n * self.hidden_size, bias=False)
        self.w_v = nn.Linear(self.d_e, self.hidden_size, bias=False)
        nn.init.normal_(self.w_k.weight, mean=0.0, std=0.006)
        nn.init.normal_(self.w_v.weight, mean=0.0, std=0.006)

        self.norm_h = InfixV1RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_k = InfixV1RMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.norm_v = InfixV1RMSNorm(self.hidden_size, eps=rms_norm_eps)

        # Zero-initialized causal depthwise Conv1d (routed to AdamW, not Muon)
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.conv_k,
            groups=self.hidden_size,
            bias=False,
        )
        nn.init.zeros_(self.conv.weight)

        # Detached zero-sync telemetry tensors
        self.record_telemetry: bool = True
        self.use_bf16_gate: bool = False
        self.use_mxfp8_proj: bool = False
        self.use_fast_tilelang: bool = False
        self.last_gate_mean: Optional[torch.Tensor] = None
        self.last_gate_std: Optional[torch.Tensor] = None

    def _hash_ngrams(self, input_ids: torch.Tensor) -> torch.Tensor:
        c = self.canon_lut.index_select(0, input_ids.reshape(-1)).view_as(input_ids)
        t0 = c
        t1 = F.pad(c[:, :-1], (1, 0), value=0)
        t2 = F.pad(c[:, :-2], (2, 0), value=0)

        idx_list: list[torch.Tensor] = []
        s_off = self.site_seed_offset
        for h in range(self.heads_2g):
            p0, p1, bias = _HASH_P2[(h + s_off) % len(_HASH_P2)]
            P = self.primes[h]
            off = self.offsets[h]
            idx = (t0 * p0 + t1 * p1 + bias).remainder(P) + off
            idx_list.append(idx)
        for h in range(self.heads_3g):
            q0, q1, q2, bias = _HASH_P3[(h + s_off) % len(_HASH_P3)]
            P = self.primes[self.heads_2g + h]
            off = self.offsets[self.heads_2g + h]
            idx = (t0 * q0 + t1 * q1 + t2 * q2 + bias).remainder(P) + off
            idx_list.append(idx)
        return torch.stack(idx_list, dim=-1)  # [B, S, n_heads]

    def forward(self, x: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        B, S = input_ids.shape
        C = self.hidden_size
        all_idx = self._hash_ngrams(input_ids)
        e = F.embedding(all_idx, self.table.weight).reshape(B, S, self.d_e)
        if e.dtype != x.dtype:
            e = e.to(x.dtype)

        # Raw linear value projection (matches DeepSeek Engram paper: no RMSNorm on V -> zero step-0 shock!)
        if self.use_mxfp8_proj and e.dtype == torch.bfloat16:
            from .fast_npu import _lin
            v = _lin(e, self.w_v, True)
            k_raw = _lin(e, self.w_k, True)
        else:
            w_v = self.w_v.weight if self.w_v.weight.dtype == e.dtype else self.w_v.weight.to(e.dtype)
            w_k = self.w_k.weight if self.w_k.weight.dtype == e.dtype else self.w_k.weight.to(e.dtype)
            v = F.linear(e, w_v)  # [B, S, C]
            k_raw = F.linear(e, w_k)

        if x.ndim == 3:
            k = self.norm_k(k_raw)  # [B, S, C]
            hn = self.norm_h(x)
            if self.use_bf16_gate:
                alpha = torch.sigmoid((hn * k).sum(dim=-1, keepdim=True) * self.gate_scale)
                gated = alpha * v
            else:
                alpha = torch.sigmoid((hn.float() * k.float()).sum(dim=-1, keepdim=True) * self.gate_scale)
                gated = alpha.to(x.dtype) * v
            g_norm = self.norm_v(gated)
            g_t = g_norm.transpose(1, 2)  # [B, C, S]
            g_pad = F.pad(g_t, (self.conv_k - 1, 0))
            wc = self.conv.weight if self.conv.weight.dtype == g_pad.dtype else self.conv.weight.to(g_pad.dtype)
            cv = F.conv1d(g_pad, wc, bias=None, groups=C).transpose(1, 2)
            out = gated + F.silu(cv)
        else:
            n = self.mhc_n
            k = self.norm_k(k_raw.view(B, S, n, C))  # [B, S, n, C]
            hn = self.norm_h(x)
            if self.use_bf16_gate:
                alpha = torch.sigmoid((hn * k).sum(dim=-1, keepdim=True) * self.gate_scale)
                gated = alpha * v.unsqueeze(2)
            else:
                alpha = torch.sigmoid((hn.float() * k.float()).sum(dim=-1, keepdim=True) * self.gate_scale)
                gated = alpha.to(x.dtype) * v.unsqueeze(2)
            g_norm = self.norm_v(gated)
            wc = self.conv.weight if self.conv.weight.dtype == g_norm.dtype else self.conv.weight.to(g_norm.dtype)
            if (
                self.use_fast_tilelang
                and self.conv_k == 4
                and n == 4
                and g_norm.device.type == "npu"
                and g_norm.dtype == torch.bfloat16
                and C % 128 == 0
                and S % 4 == 0
            ):
                from .tilelang_ascend_ops import HAS_TILELANG_ASCEND, TileLangEngramConv1dK4
                if HAS_TILELANG_ASCEND:
                    out = TileLangEngramConv1dK4.apply(g_norm, wc, gated)
                else:
                    g_t = g_norm.permute(0, 2, 3, 1).reshape(B * n, C, S)
                    g_pad = F.pad(g_t, (self.conv_k - 1, 0))
                    cv = F.conv1d(g_pad, wc, bias=None, groups=C).view(B, n, C, S).permute(0, 3, 1, 2)
                    out = gated + F.silu(cv)
            else:
                g_t = g_norm.permute(0, 2, 3, 1).reshape(B * n, C, S)
                g_pad = F.pad(g_t, (self.conv_k - 1, 0))
                cv = F.conv1d(g_pad, wc, bias=None, groups=C)
                cv = cv.view(B, n, C, S).permute(0, 3, 1, 2)
                out = gated + F.silu(cv)

        if self.record_telemetry:
            with torch.no_grad():
                af = alpha.detach()
                self.last_gate_mean = af.mean()
                self.last_gate_std = af.std()
        return out


# ──────────────────────────────────────────────────────────────────────────
# 2b. Phase 3A Frontier Modules: Block AttnRes, Canon Layers, MTP
# ──────────────────────────────────────────────────────────────────────────
class BlockAttnResOp(nn.Module):
    """Kimi Block AttnRes: depth-wise softmax attention over block partial sums."""

    def __init__(self, hidden_size: int, rms_norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = InfixV1RMSNorm(int(hidden_size), eps=rms_norm_eps)
        self.w_q = nn.Parameter(torch.zeros(int(hidden_size), dtype=torch.float32))
        self.record_telemetry: bool = True
        self.last_src_last_w: Optional[torch.Tensor] = None

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        if len(sources) == 1:
            return sources[0]
        V = torch.stack(sources, dim=0)  # [M, B, S, C]
        K = self.norm(V)
        wq = self.w_q.to(K.dtype).unsqueeze(0)
        logits = F.linear(K, wq).squeeze(-1).float()  # [M, B, S]
        alpha = F.softmax(logits, dim=0)
        if self.record_telemetry:
            with torch.no_grad():
                self.last_src_last_w = alpha[-1].detach().mean()
        return (alpha.to(V.dtype).unsqueeze(-1) * V).sum(dim=0)


class CanonLayer(nn.Module):
    """Meta FAIR Canon layer: zero-initialized causal 1D depthwise residual mixer."""

    def __init__(self, hidden_size: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.conv = nn.Conv1d(
            self.hidden_size,
            self.hidden_size,
            kernel_size=self.kernel_size,
            groups=self.hidden_size,
            bias=False,
        )
        nn.init.zeros_(self.conv.weight)
        self.use_fast_tilelang: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wc = self.conv.weight if self.conv.weight.dtype == x.dtype else self.conv.weight.to(x.dtype)
        if (
            self.use_fast_tilelang
            and self.kernel_size == 4
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and self.hidden_size % 128 == 0
            and x.shape[1] % 16 == 0
        ):
            from .tilelang_ascend_ops import HAS_TILELANG_ASCEND, TileLangCanonConv1dK4
            if HAS_TILELANG_ASCEND:
                return TileLangCanonConv1dK4.apply(x, wc, True)
        xt = x.transpose(1, 2)
        xp = F.pad(xt, (self.kernel_size - 1, 0))
        y = F.conv1d(xp, wc, bias=None, groups=self.hidden_size).transpose(1, 2)
        return x + y


class MTPModule(nn.Module):
    """DeepSeek-V3 sequential Multi-Token Prediction block (depth=1, shares embed/lm_head)."""

    def __init__(self, base_cfg: InfixV1Config, loss_weight: float = 0.3) -> None:
        super().__init__()
        import copy
        mtp_cfg = copy.deepcopy(base_cfg)
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.first_k_dense_replace = 1
        mtp_cfg.layer_types = ["full_attention"]
        mtp_cfg.swiglu_limits = [0.0]
        mtp_cfg.swiglu_limits_shared = [0.0]
        mtp_cfg._attn_implementation = base_cfg._attn_implementation

        C = int(base_cfg.hidden_size)
        eps = float(base_cfg.rms_norm_eps)
        self.loss_weight = float(loss_weight)
        self.norm_h = InfixV1RMSNorm(C, eps=eps)
        self.norm_e = InfixV1RMSNorm(C, eps=eps)
        self.proj = nn.Linear(2 * C, C, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.006)
        self.layer = InfixV1DecoderLayer(mtp_cfg, layer_idx=0)
        self.norm_out = InfixV1RMSNorm(C, eps=eps)

    def forward(
        self,
        h_main: torch.Tensor,
        next_token_ids: torch.Tensor,
        embed_tokens: nn.Embedding,
    ) -> torch.Tensor:
        e_next = embed_tokens(next_token_ids)
        cat = torch.cat([self.norm_h(h_main), self.norm_e(e_next)], dim=-1)
        wp = self.proj.weight if self.proj.weight.dtype == cat.dtype else self.proj.weight.to(cat.dtype)
        x = F.linear(cat, wp)
        x = self.layer(x, attention_mask=None, past_key_value=None)
        return self.norm_out(x)


# ──────────────────────────────────────────────────────────────────────────
# 3. Guard, Dtype Cast, Attachment & Patched Model Forward
# ──────────────────────────────────────────────────────────────────────────
def cast_arch_variants_dtype(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    cast_infix_model_dtype(model, dtype)
    for name, p in model.named_parameters():
        if (
            (".mhc_" in name and ("alpha_" in name or "b_pre" in name or "b_post" in name or "b_res" in name))
            or name.endswith(".loop_inject_alpha")
            or name.endswith(".router_bias_per_loop")
            or ("attn_res" in name and name.endswith(".w_q"))
            or name.endswith(".vres_logit")
        ):
            p.data = p.data.to(torch.float32)
    return model


def verify_arch_fp32_guard(model: nn.Module) -> None:
    bad = []
    for name, p in model.named_parameters():
        must_fp32 = (
            name.endswith(".moe.gate.weight")
            or name.endswith(".moe.router_bias")
            or name.endswith(".moe.router_bias_per_loop")
            or name.endswith(".self_attn.softmax_offset")
            or name.endswith(".loop_inject_alpha")
            or (".mhc_" in name and ("alpha_" in name or "b_pre" in name or "b_post" in name or "b_res" in name))
            or ("attn_res" in name and name.endswith(".w_q"))
            or name.endswith(".vres_logit")
        )
        if must_fp32 and p.dtype != torch.float32:
            bad.append((name, str(p.dtype)))
    if bad:
        raise RuntimeError(f"Arch FP32 guard violated: {bad}")


def _effective_engram_layers(num_layers: int, cfg_layers: tuple[int, ...], loop_mode: str) -> tuple[int, ...]:
    if loop_mode != "none":
        return tuple(cfg_layers)
    if num_layers == 6:
        # Stage 1-3 of InfiGrow: map (1, 5) -> (1, 4) so layer 5 remaps cleanly on 6L->10L
        return tuple(min(int(i), num_layers - 2) if int(i) >= num_layers - 1 else int(i) for i in cfg_layers)
    return tuple(int(i) for i in cfg_layers if int(i) < num_layers)


def _apply_layer_attn(layer, x_in: torch.Tensor, position_ids, cache_position, **kwargs) -> torch.Tensor:
    attn_in = layer.input_layernorm(x_in)
    if hasattr(layer, "canon_a"):
        attn_in = layer.canon_a(attn_in)
    attn_out, _ = layer.self_attn(
        hidden_states=attn_in,
        attention_mask=None,
        position_ids=position_ids,
        position_embeddings=None,
        past_key_value=None,
        cache_position=cache_position,
        **kwargs,
    )
    return attn_out


def _apply_layer_ffn(layer, x_in: torch.Tensor) -> torch.Tensor:
    ffn_in = layer.post_attention_layernorm(x_in)
    if hasattr(layer, "canon_c"):
        ffn_in = layer.canon_c(ffn_in)
    if layer.is_moe_layer:
        return layer.moe(ffn_in) + layer.share_expert(ffn_in)
    return layer.mlp(ffn_in)


def _run_layer_with_optional_mhc(
    layer,
    h: torch.Tensor,
    use_mhc: bool,
    position_ids: Optional[torch.Tensor] = None,
    cache_position: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    if not use_mhc:
        h = h + _apply_layer_attn(layer, h, position_ids, cache_position, **kwargs)
        h = h + _apply_layer_ffn(layer, h)
        return h

    x_in, H_post, H_res = layer.mhc_attn.pre_mix(h)
    attn_out = _apply_layer_attn(layer, x_in, position_ids, cache_position, **kwargs)
    h = layer.mhc_attn.mix_out(h, attn_out, H_res, H_post)

    x_in, H_post, H_res = layer.mhc_ffn.pre_mix(h)
    ffn_out = _apply_layer_ffn(layer, x_in)
    h = layer.mhc_ffn.mix_out(h, ffn_out, H_res, H_post)
    return h


def apply_arch_variants(
    model: InfixV1ForCausalLM,
    arch_cfg: ArchConfig,
    tokenizer_dir: Optional[str | Path] = None,
    canon_lut_override: Optional[torch.Tensor] = None,
    canon_unique_override: Optional[int] = None,
) -> InfixV1ForCausalLM:
    """Attach mHC, Engram, and/or Loop Transformer wrappers onto an InfixV1ForCausalLM."""
    inner = model.model
    cfg = model.config
    num_layers = len(inner.layers)
    hidden_size = int(cfg.hidden_size)
    device = next(model.parameters()).device

    model._arch_cfg = arch_cfg
    inner._arch_cfg = arch_cfg

    # 1. mHC sublayers
    if arch_cfg.use_mhc and arch_cfg.use_attnres:
        raise ValueError("use_mhc and use_attnres are mutually exclusive")

    if arch_cfg.use_mhc:
        n_s = int(arch_cfg.mhc_n)
        sk_iters = int(arch_cfg.mhc_sinkhorn_iters)
        for i, layer in enumerate(inner.layers):
            if not hasattr(layer, "mhc_attn"):
                layer.mhc_attn = MHCSublayer(
                    hidden_size, n_s, sk_iters, arch_cfg.mhc_alpha_init, sublayer_idx=2 * i
                ).to(device=device, dtype=torch.bfloat16)
            if not hasattr(layer, "mhc_ffn"):
                layer.mhc_ffn = MHCSublayer(
                    hidden_size, n_s, sk_iters, arch_cfg.mhc_alpha_init, sublayer_idx=2 * i + 1
                ).to(device=device, dtype=torch.bfloat16)
            for sub in (layer.mhc_attn, layer.mhc_ffn):
                sub.use_fast_sinkhorn = bool(arch_cfg.fast_mhc_sinkhorn)
                sub.use_fast_mixin = bool(arch_cfg.fast_mhc_mixin)
                sub.use_fast_mixout = bool(arch_cfg.fast_mhc_mixout)
                sub.use_fast_deferred_rms = bool(arch_cfg.fast_mhc_deferred_rms)
                sub.use_fast_tilelang = bool(arch_cfg.fast_mhc_tilelang)

    # 1b. Kimi Block AttnRes
    if arch_cfg.use_attnres:
        rms_eps = float(cfg.rms_norm_eps)
        for i, layer in enumerate(inner.layers):
            if i >= 1 and not hasattr(layer, "attn_res_attn"):
                layer.attn_res_attn = BlockAttnResOp(hidden_size, rms_eps).to(device=device, dtype=torch.bfloat16)
                layer.attn_res_attn.norm.forward = types.MethodType(fast_rms_norm_forward, layer.attn_res_attn.norm)
            if not hasattr(layer, "attn_res_ffn"):
                layer.attn_res_ffn = BlockAttnResOp(hidden_size, rms_eps).to(device=device, dtype=torch.bfloat16)
                layer.attn_res_ffn.norm.forward = types.MethodType(fast_rms_norm_forward, layer.attn_res_ffn.norm)
        if not hasattr(inner, "attn_res_final"):
            inner.attn_res_final = BlockAttnResOp(hidden_size, rms_eps).to(device=device, dtype=torch.bfloat16)
            inner.attn_res_final.norm.forward = types.MethodType(fast_rms_norm_forward, inner.attn_res_final.norm)

    # 1c. Qwen3-Next Gated Attention (G1 post-SDPA sigmoid gate)
    if arch_cfg.gated_attn_mode != "none":
        for layer in inner.layers:
            attn = layer.self_attn
            if not hasattr(attn, "g_proj"):
                if arch_cfg.gated_attn_mode == "headwise":
                    g_out = int(attn.num_attention_heads)
                elif arch_cfg.gated_attn_mode == "elementwise":
                    g_out = int(attn.num_attention_heads * attn.v_head_dim)
                else:
                    raise ValueError(f"Unsupported gated_attn_mode={arch_cfg.gated_attn_mode!r}")
                gp = nn.Linear(hidden_size, g_out, bias=False).to(device=device, dtype=torch.bfloat16)
                nn.init.normal_(gp.weight, mean=0.0, std=0.006)
                attn.g_proj = gp
                attn._gated_attn_mode = str(arch_cfg.gated_attn_mode)
                attn.record_telemetry = True
                attn.last_attn_gate_mean = None

    # 1d. Meta FAIR Canon-A / Canon-C layers
    if arch_cfg.use_canon:
        for layer in inner.layers:
            if not hasattr(layer, "canon_a"):
                layer.canon_a = CanonLayer(hidden_size, arch_cfg.canon_kernel).to(device=device, dtype=torch.bfloat16)
            if not hasattr(layer, "canon_c"):
                layer.canon_c = CanonLayer(hidden_size, arch_cfg.canon_kernel).to(device=device, dtype=torch.bfloat16)
            layer.canon_a.use_fast_tilelang = bool(arch_cfg.fast_canon_tilelang)
            layer.canon_c.use_fast_tilelang = bool(arch_cfg.fast_canon_tilelang)

    # 1e. Value Residual (separate first-Full & first-SWA anchors)
    if arch_cfg.use_value_res:
        seen_kinds: set[str] = set()
        for layer in inner.layers:
            attn = layer.self_attn
            vk = "swa" if attn.is_sliding else "full"
            if vk not in seen_kinds:
                seen_kinds.add(vk)
                continue
            if not hasattr(attn, "vres_logit"):
                attn.vres_logit = nn.Parameter(
                    torch.full((attn.num_key_value_heads,), float(arch_cfg.vres_logit_init), device=device, dtype=torch.float32)
                )
                attn.record_telemetry = True
                attn.last_vres_lam = None

    # 1f. DeepSeek-V3 Sequential MTP (depth=1)
    if arch_cfg.use_mtp and not hasattr(model, "mtp_module"):
        mtp = MTPModule(cfg, loss_weight=arch_cfg.mtp_loss_weight).to(device=device, dtype=torch.bfloat16)
        fast_cfg = getattr(model, "_fast_npu_cfg", None)
        if fast_cfg is not None:
            for nm in (mtp.norm_h, mtp.norm_e, mtp.norm_out):
                nm.forward = types.MethodType(fast_rms_norm_forward, nm)
            patch_layer_fast_npu(mtp.layer, fast_cfg)
        model.mtp_module = mtp

    # 2. Engram conditional N-gram memory
    if arch_cfg.use_engram:
        if canon_lut_override is not None:
            canon_lut = canon_lut_override
            n_canon = int(canon_unique_override or int(canon_lut.max().item()) + 1)
        elif arch_cfg.engram_use_canon:
            canon_lut, n_canon = build_canonical_vocab_lut(tokenizer_dir, int(cfg.vocab_size))
        else:
            canon_lut, n_canon = torch.arange(int(cfg.vocab_size), dtype=torch.long), int(cfg.vocab_size)

        model._engram_n_canon = int(n_canon)
        sites = _effective_engram_layers(num_layers, arch_cfg.engram_layers, arch_cfg.loop_mode)
        engram_dict = nn.ModuleDict()
        mhc_n_for_eng = int(arch_cfg.mhc_n) if arch_cfg.use_mhc else 1
        for s_i, layer_idx in enumerate(sites):
            eng_mod = EngramModule(
                hidden_size=hidden_size,
                vocab_size=int(cfg.vocab_size),
                canon_lut=canon_lut,
                mhc_n=mhc_n_for_eng,
                heads_2g=arch_cfg.engram_heads_2g,
                heads_3g=arch_cfg.engram_heads_3g,
                head_dim=arch_cfg.engram_head_dim,
                prime_2g=arch_cfg.engram_prime_2g,
                prime_3g=arch_cfg.engram_prime_3g,
                conv_kernel=arch_cfg.engram_conv_kernel,
                rms_norm_eps=float(cfg.rms_norm_eps),
                site_seed_offset=s_i * 2,
            ).to(device=device, dtype=torch.bfloat16)
            if arch_cfg.fast_engram:
                for nm in (eng_mod.norm_h, eng_mod.norm_k, eng_mod.norm_v):
                    nm.forward = types.MethodType(fast_rms_norm_forward, nm)
                eng_mod.use_bf16_gate = bool(arch_cfg.fast_engram_bf16_gate)
                eng_mod.use_mxfp8_proj = bool(arch_cfg.fast_engram_mxfp8)
            eng_mod.use_fast_tilelang = bool(arch_cfg.fast_engram_tilelang)
            engram_dict[str(layer_idx)] = eng_mod
        inner.engram_modules = engram_dict
        inner._engram_sites = sites
    else:
        inner.engram_modules = None
        inner._engram_sites = ()

    # 3. Loop Transformer state
    if arch_cfg.loop_mode != "none":
        assert num_layers == 6, f"Loop mode {arch_cfg.loop_mode!r} expects 6 physical layers, got {num_layers}"
        max_r = int(arch_cfg.loop_max_repeats)
        inner.loop_step_embeds = nn.Parameter(
            torch.zeros(max_r, hidden_size, device=device, dtype=torch.bfloat16)
        )
        inner.loop_inject_alpha = nn.Parameter(torch.zeros((), device=device, dtype=torch.float32))
        inner._loop_repeats = int(arch_cfg.loop_repeats)
        for phys_idx in range(arch_cfg.loop_core_start, arch_cfg.loop_core_end):
            layer = inner.layers[phys_idx]
            if layer.is_moe_layer:
                layer.moe.router_bias_per_loop = nn.Parameter(
                    torch.zeros(max_r, layer.moe.num_experts, device=device, dtype=torch.float32),
                    requires_grad=False,
                )
                layer.moe._loop_expert_counts = [None for _ in range(max_r)]
    else:
        inner._loop_repeats = 1

    # Cast FP32-guarded params cleanly
    cast_arch_variants_dtype(model, torch.bfloat16)
    verify_arch_fp32_guard(model)

    # Patch inner model forward (only if any variant is active)
    need_inner_patch = (
        arch_cfg.use_mhc
        or arch_cfg.use_engram
        or arch_cfg.loop_mode != "none"
        or arch_cfg.use_attnres
        or arch_cfg.use_canon
        or arch_cfg.use_value_res
    )
    if need_inner_patch:
        def _arch_model_forward(
            self,
            input_ids: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values=None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            cache_position: Optional[torch.LongTensor] = None,
            **kwargs,
        ) -> BaseModelOutputWithPast:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            acfg: ArchConfig = self._arch_cfg
            h = inputs_embeds
            if acfg.use_mhc:
                h = h.unsqueeze(2).expand(-1, -1, acfg.mhc_n, -1).contiguous()

            vres_cache: Optional[dict] = {} if acfg.use_value_res else None

            # Build execution plan: list of (phys_idx, loop_r, eff_idx)
            if acfg.loop_mode == "none":
                exec_plan = [(i, 0, i) for i in range(len(self.layers))]
            else:
                R = int(self._loop_repeats)
                c0, c1 = int(acfg.loop_core_start), int(acfg.loop_core_end)
                exec_plan = [(i, 0, i) for i in range(c0)]
                eff = c0
                for r in range(R):
                    for l_i in range(c0, c1):
                        exec_plan.append((l_i, r, eff))
                        eff += 1
                for l_i in range(c1, len(self.layers)):
                    exec_plan.append((l_i, 0, eff))
                    eff += 1

            engrams = self.engram_modules
            prelude_out: Optional[torch.Tensor] = None

            if acfg.use_attnres:
                blocks: list[torch.Tensor] = [h]
                partial: Optional[torch.Tensor] = None
                bs_blk = max(1, int(acfg.attnres_block_size))
                for step_i, (phys_idx, loop_r, eff_idx) in enumerate(exec_plan):
                    layer = self.layers[phys_idx]
                    srcs = blocks if partial is None else (blocks + [partial])
                    h_in = layer.attn_res_attn(srcs) if hasattr(layer, "attn_res_attn") else srcs[-1]
                    if acfg.use_engram and engrams is not None and str(eff_idx) in engrams:
                        eng_out = engrams[str(eff_idx)](h_in, input_ids)
                        h_in = h_in + eng_out
                        partial = eng_out if partial is None else (partial + eng_out)
                    d_attn = _apply_layer_attn(
                        layer, h_in, position_ids, cache_position, vres_cache=vres_cache, **kwargs
                    )
                    partial = d_attn if partial is None else (partial + d_attn)

                    srcs = blocks + [partial]
                    h_in = layer.attn_res_ffn(srcs)
                    d_ffn = _apply_layer_ffn(layer, h_in)
                    partial = partial + d_ffn

                    if (step_i + 1) % bs_blk == 0:
                        blocks.append(partial)
                        partial = None
                final_srcs = blocks if partial is None else (blocks + [partial])
                h = self.attn_res_final(final_srcs)
                h = self.norm(h)
                return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=None)

            for phys_idx, loop_r, eff_idx in exec_plan:
                layer = self.layers[phys_idx]

                # Recurrent step embedding + prelude injection at start of each loop pass
                if acfg.loop_mode != "none" and phys_idx == acfg.loop_core_start:
                    if loop_r == 0:
                        prelude_out = h
                    step_emb = self.loop_step_embeds[loop_r].to(h.dtype)
                    if acfg.use_mhc:
                        h = h + step_emb.view(1, 1, 1, -1)
                    else:
                        h = h + step_emb.view(1, 1, -1)
                    if loop_r > 0 and prelude_out is not None:
                        h = h + self.loop_inject_alpha.to(h.dtype) * prelude_out

                # Engram conditional N-gram memory (pre-layer residual addition)
                if acfg.use_engram and engrams is not None and str(eff_idx) in engrams:
                    h = h + engrams[str(eff_idx)](h, input_ids)

                # Per-loop router bias pointer swap (zero copy, requires_grad=False)
                swapped_bias = False
                saved_bias_data = None
                if (
                    acfg.loop_mode != "none"
                    and acfg.loop_core_start <= phys_idx < acfg.loop_core_end
                    and layer.is_moe_layer
                    and hasattr(layer.moe, "router_bias_per_loop")
                ):
                    saved_bias_data = layer.moe.router_bias.data
                    layer.moe.router_bias.data = layer.moe.router_bias_per_loop.data[loop_r]
                    swapped_bias = True

                try:
                    h = _run_layer_with_optional_mhc(
                        layer,
                        h,
                        use_mhc=acfg.use_mhc,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        vres_cache=vres_cache,
                        **kwargs,
                    )
                finally:
                    if swapped_bias:
                        if layer.moe.last_expert_counts is not None:
                            layer.moe._loop_expert_counts[loop_r] = layer.moe.last_expert_counts
                        layer.moe.router_bias.data = saved_bias_data

            if acfg.use_mhc:
                h = h.mean(dim=2)
            h = self.norm(h)
            return BaseModelOutputWithPast(last_hidden_state=h, past_key_values=None)

        inner.forward = types.MethodType(_arch_model_forward, inner)

    return model


def set_loop_repeats(model: InfixV1ForCausalLM, new_r: int) -> dict[str, Any]:
    """Expand or adjust recurrent loop count R cleanly (copies loop 0 router bias to new loop)."""
    inner = model.model
    acfg: ArchConfig = model._arch_cfg
    assert acfg.loop_mode != "none", "set_loop_repeats called on non-loop model"
    assert 1 <= new_r <= acfg.loop_max_repeats, f"new_r={new_r} out of [1, {acfg.loop_max_repeats}]"
    old_r = int(inner._loop_repeats)
    if new_r > old_r:
        with torch.no_grad():
            for phys_idx in range(acfg.loop_core_start, acfg.loop_core_end):
                layer = inner.layers[phys_idx]
                if layer.is_moe_layer and hasattr(layer.moe, "router_bias_per_loop"):
                    for r in range(old_r, new_r):
                        layer.moe.router_bias_per_loop[r].copy_(layer.moe.router_bias_per_loop[0])
    inner._loop_repeats = int(new_r)
    acfg.loop_repeats = int(new_r)
    verify_arch_fp32_guard(model)
    return {"old_r": old_r, "new_r": int(new_r)}


def _layer_active_params(layer, num_experts: int, top_k: int) -> int:
    attn_p = sum(p.numel() for p in layer.self_attn.parameters())
    norm_p = sum(p.numel() for p in layer.input_layernorm.parameters())
    norm_p += sum(p.numel() for p in layer.post_attention_layernorm.parameters())
    extra_p = 0
    for attr in ("mhc_attn", "mhc_ffn", "attn_res_attn", "attn_res_ffn", "canon_a", "canon_c"):
        if hasattr(layer, attr):
            extra_p += sum(p.numel() for p in getattr(layer, attr).parameters())
    if layer.is_moe_layer:
        moe = layer.moe
        gate_p = moe.gate.weight.numel()
        if getattr(moe, "router_bias", None) is not None:
            gate_p += moe.router_bias.numel()
        if hasattr(moe, "gate_up_weight"):
            routed_tot = moe.gate_up_weight.numel() + moe.down_proj.weight.numel()
        else:
            routed_tot = moe.gate_proj.weight.numel() + moe.up_proj.weight.numel() + moe.down_proj.weight.numel()
        routed_act = routed_tot * int(top_k) // int(num_experts)
        shared_p = sum(p.numel() for p in layer.share_expert.parameters())
        return attn_p + norm_p + extra_p + gate_p + routed_act + shared_p
    else:
        dense_p = sum(p.numel() for p in layer.mlp.parameters())
        return attn_p + norm_p + extra_p + dense_p


def count_arch_params(model: InfixV1ForCausalLM) -> dict[str, Any]:
    """Count exact unique params and effective active non-embed params per forward token."""
    inner = model.model
    cfg = model.config
    acfg: ArchConfig = getattr(model, "_arch_cfg", ArchConfig())

    total_params = sum(p.numel() for p in model.parameters())
    embed_params = inner.embed_tokens.weight.numel()
    lm_head_params = model.lm_head.weight.numel()
    norm_params = sum(p.numel() for p in inner.norm.parameters())

    # Active compute along execution schedule
    if acfg.loop_mode == "none":
        exec_phys = list(range(len(inner.layers)))
    else:
        R = int(inner._loop_repeats)
        c0, c1 = int(acfg.loop_core_start), int(acfg.loop_core_end)
        exec_phys = list(range(c0)) + list(range(c0, c1)) * R + list(range(c1, len(inner.layers)))

    eff_layers_active = sum(
        _layer_active_params(inner.layers[i], cfg.n_routed_experts, cfg.num_experts_per_tok)
        for i in exec_phys
    )

    mhc_params = sum(p.numel() for n, p in model.named_parameters() if ".mhc_" in n)
    attnres_params = sum(p.numel() for n, p in model.named_parameters() if "attn_res" in n)
    attnres_final_p = sum(p.numel() for p in inner.attn_res_final.parameters()) if hasattr(inner, "attn_res_final") else 0
    canon_params = sum(p.numel() for n, p in model.named_parameters() if ".canon_" in n)
    vres_params = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".vres_logit"))
    mtp_params = sum(p.numel() for p in model.mtp_module.parameters()) if hasattr(model, "mtp_module") else 0

    engram_table_params = 0
    engram_active_params = 0
    if getattr(inner, "engram_modules", None) is not None:
        for eng in inner.engram_modules.values():
            t_p = eng.table.weight.numel()
            engram_table_params += t_p
            engram_active_params += sum(p.numel() for p in eng.parameters()) - t_p

    loop_params = sum(p.numel() for n, p in model.named_parameters() if "loop_" in n or "router_bias_per_loop" in n)
    active_non_embed = eff_layers_active + norm_params + attnres_final_p + engram_active_params + mtp_params

    return {
        "total_params": int(total_params),
        "unique_non_embed": int(total_params - embed_params - lm_head_params),
        "active_non_embed": int(active_non_embed),
        "effective_layers": int(len(exec_phys)),
        "physical_layers": int(len(inner.layers)),
        "loop_repeats": int(getattr(inner, "_loop_repeats", 1)),
        "mhc_params": int(mhc_params),
        "attnres_params": int(attnres_params),
        "canon_params": int(canon_params),
        "vres_params": int(vres_params),
        "mtp_params": int(mtp_params),
        "engram_table_params": int(engram_table_params),
        "engram_active_params": int(engram_active_params),
        "loop_params": int(loop_params),
        "embed_tokens": int(embed_params),
        "lm_head": int(lm_head_params),
    }


def set_arch_telemetry_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle detached diagnostic telemetry kernels on arch variant modules."""
    flag = bool(enabled)
    for mod in model.modules():
        if isinstance(mod, (MHCSublayer, EngramModule, BlockAttnResOp, InfixV1Attention)):
            if hasattr(mod, "record_telemetry"):
                mod.record_telemetry = flag


def collect_arch_telemetry(model: InfixV1ForCausalLM) -> dict[str, float]:
    """Read detached zero-sync telemetry tensors (call ONLY on logging steps!)."""
    out: dict[str, float] = {}
    inner = model.model
    acfg: ArchConfig = getattr(model, "_arch_cfg", ArchConfig())
    if acfg.use_mhc:
        diags, errs = [], []
        for l in inner.layers:
            for sub in (getattr(l, "mhc_attn", None), getattr(l, "mhc_ffn", None)):
                if sub is not None and sub.last_diag_mean is not None:
                    diags.append(float(sub.last_diag_mean.item()))
                    errs.append(float(sub.last_sinkhorn_err.item()))
        if diags:
            out["mhc_diag_mean"] = sum(diags) / len(diags)
            out["mhc_sk_err_max"] = max(errs)
    if acfg.use_attnres:
        ws = []
        for mod in inner.modules():
            if isinstance(mod, BlockAttnResOp) and mod.last_src_last_w is not None:
                ws.append(float(mod.last_src_last_w.item()))
        if ws:
            out["ar_last_w"] = sum(ws) / len(ws)
    if acfg.gated_attn_mode != "none":
        gs = [float(l.self_attn.last_attn_gate_mean.item()) for l in inner.layers if getattr(l.self_attn, "last_attn_gate_mean", None) is not None]
        if gs:
            out["attn_gate_mean"] = sum(gs) / len(gs)
    if acfg.use_value_res:
        ls = [float(l.self_attn.last_vres_lam.item()) for l in inner.layers if getattr(l.self_attn, "last_vres_lam", None) is not None]
        if ls:
            out["vres_lam_mean"] = sum(ls) / len(ls)
    if acfg.use_engram and getattr(inner, "engram_modules", None) is not None:
        gms, gss = [], []
        for eng in inner.engram_modules.values():
            if eng.last_gate_mean is not None:
                gms.append(float(eng.last_gate_mean.item()))
                gss.append(float(eng.last_gate_std.item()))
        if gms:
            out["engram_gate_mean"] = sum(gms) / len(gms)
            out["engram_gate_std"] = sum(gss) / len(gss)
    if acfg.loop_mode != "none" and hasattr(inner, "loop_inject_alpha"):
        out["loop_inject_alpha"] = float(inner.loop_inject_alpha.detach().item())
    return out


# ──────────────────────────────────────────────────────────────────────────
# 4. Patched InfiGrow Operators (fast_npu + FastBF16MasterMuon + mHC + Engram)
# ──────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def grow_experts_patched(
    model: InfixV1ForCausalLM,
    optimizer,
    new_num_experts: int,
    expert_usage_counts: list[torch.Tensor],
    noise_scale: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Width growth (hot-expert dup + relative noise) for fused-MoE patched models."""
    t0 = time.perf_counter()
    old_n = int(model.config.n_routed_experts)
    add_n = int(new_num_experts) - old_n
    assert add_n > 0

    moe_layers = [(i, l.moe) for i, l in enumerate(model.model.layers) if getattr(l, "is_moe_layer", False)]
    assert len(expert_usage_counts) == len(moe_layers)

    device = next(model.parameters()).device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    for ci, (layer_idx, moe) in enumerate(moe_layers):
        counts = expert_usage_counts[ci].to(device)
        src_indices = _select_hot_sources(counts, add_n, old_n)
        prefix = f"model.layers.{layer_idx}.moe"

        # 1. FP32 router gate [E, H]
        old_g = moe.gate.weight
        new_gate = nn.Linear(moe.hidden_size, int(new_num_experts), bias=False).to(device=device, dtype=old_g.dtype)
        new_gate.weight.data.copy_(_expand_tensor_dim0(old_g.data, src_indices, noise_scale, gen, add_noise=True))
        moe.gate = new_gate
        optimizer.expand_param_dim0(f"{prefix}.gate.weight", moe.gate.weight, src_indices)

        # 2. FP32 router_bias [E]
        if moe.use_moe_router_bias:
            new_b = _expand_tensor_dim0(moe.router_bias.data, src_indices, 0.0, gen, add_noise=False)
            moe.router_bias = nn.Parameter(new_b.to(torch.float32), requires_grad=False)
        if hasattr(moe, "router_bias_per_loop"):
            rb_list = [
                _expand_tensor_dim0(moe.router_bias_per_loop.data[r], src_indices, 0.0, gen, add_noise=False)
                for r in range(moe.router_bias_per_loop.shape[0])
            ]
            moe.router_bias_per_loop = nn.Parameter(torch.stack(rb_list, dim=0).to(torch.float32), requires_grad=False)

        # 3. Fused gate_up_weight [E, 2I, H] (noise applied per gate/up half to match unfused!)
        if hasattr(moe, "gate_up_weight"):
            old_gu = moe.gate_up_weight
            half = old_gu.shape[1] // 2
            new_g_part = _expand_tensor_dim0(old_gu.data[:, :half, :], src_indices, noise_scale, gen, add_noise=True)
            new_u_part = _expand_tensor_dim0(old_gu.data[:, half:, :], src_indices, noise_scale, gen, add_noise=True)
            new_gu = nn.Parameter(torch.cat([new_g_part, new_u_part], dim=1).contiguous())
            moe.gate_up_weight = new_gu
            optimizer.expand_param_dim0(f"{prefix}.gate_up_weight", moe.gate_up_weight, src_indices)
        else:
            for pname in ("gate_proj", "up_proj"):
                old_p = getattr(moe, pname)
                _, out_f, in_f = old_p.weight.shape
                new_p = InfixV1MoELinear(int(new_num_experts), in_f, out_f).to(device=device, dtype=old_p.weight.dtype)
                new_p.weight.data.copy_(_expand_tensor_dim0(old_p.weight.data, src_indices, noise_scale, gen, add_noise=True))
                setattr(moe, pname, new_p)
                optimizer.expand_param_dim0(f"{prefix}.{pname}.weight", new_p.weight, src_indices)

        # 4. down_proj [E, H, I]
        old_d = moe.down_proj
        _, out_f, in_f = old_d.weight.shape
        new_d = InfixV1MoELinear(int(new_num_experts), in_f, out_f).to(device=device, dtype=old_d.weight.dtype)
        new_d.weight.data.copy_(_expand_tensor_dim0(old_d.weight.data, src_indices, noise_scale, gen, add_noise=True))
        moe.down_proj = new_d
        optimizer.expand_param_dim0(f"{prefix}.down_proj.weight", new_d.weight, src_indices)

        moe.num_experts = int(new_num_experts)
        moe.last_expert_counts = None

    model.config.n_routed_experts = int(new_num_experts)
    cast_arch_variants_dtype(model, torch.bfloat16)
    verify_arch_fp32_guard(model)
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    return {
        "op": "grow_experts_patched",
        "old_num_experts": old_n,
        "new_num_experts": int(new_num_experts),
        "noise_scale": float(noise_scale),
        "growth_wall_s": time.perf_counter() - t0,
    }


@torch.no_grad()
def grow_depth_stack_patched(
    old_model: InfixV1ForCausalLM,
    old_optimizer,
    target_config: InfixV1Config,
    fast_cfg: FastNPUConfig,
    arch_cfg: ArchConfig,
    device: torch.device,
) -> tuple[InfixV1ForCausalLM, object, dict[str, Any]]:
    """6L -> 10L layer stacking for patched models with FastBF16MasterMuon + mHC + Engram."""
    t0 = time.perf_counter()
    old_layers = int(old_model.config.num_hidden_layers)
    new_layers = int(target_config.num_hidden_layers)
    assert old_layers == 6 and new_layers == 10
    layer_map = list(LAYER_MAP_6_TO_10)

    old_gstate = old_optimizer.export_growth_state()
    old_step_count = int(old_optimizer.step_count)

    # Preserve existing Engram canonical LUT without re-reading tokenizer
    canon_lut = None
    canon_uniq = getattr(old_model, "_engram_n_canon", None)
    if arch_cfg.use_engram and getattr(old_model.model, "engram_modules", None):
        first_eng = next(iter(old_model.model.engram_modules.values()))
        canon_lut = first_eng.canon_lut.detach().clone()

    new_model = InfixV1ForCausalLM(target_config)
    cast_infix_model_dtype(new_model, torch.bfloat16)
    new_model.to(device)
    patch_infix_fast_npu(new_model, fast_cfg)
    apply_arch_variants(
        new_model,
        arch_cfg,
        tokenizer_dir=None,
        canon_lut_override=canon_lut,
        canon_unique_override=canon_uniq,
    )
    new_model.train()

    old_params = dict(old_model.named_parameters())
    new_params = dict(new_model.named_parameters())

    # 1. Global params (+ optional attn_res_final & mtp_module)
    global_keys = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for nk in new_params:
        if nk.startswith("model.attn_res_final.") or nk.startswith("mtp_module."):
            global_keys.append(nk)
    for key in global_keys:
        new_params[key].data.copy_(old_params[key].data)

    # 2. Layer params (including fused qkv/gate_up, mHC, AttnRes, GatedAttn, Canon, VRes!)
    # Note: on 6L->10L, dst_idx=5 (SWA) maps from src_idx=1 (first SWA on 6L, which has no vres_logit)
    fresh_layer_keys: set[str] = set()
    for dst_idx, src_idx in enumerate(layer_map):
        old_p_dict = dict(old_model.model.layers[src_idx].named_parameters())
        new_p_dict = dict(new_model.model.layers[dst_idx].named_parameters())
        diff_new = set(new_p_dict.keys()) - set(old_p_dict.keys())
        diff_old = set(old_p_dict.keys()) - set(new_p_dict.keys())
        assert not diff_old and (not diff_new or diff_new == {"self_attn.vres_logit"}), (
            f"Param mismatch dst={dst_idx} vs src={src_idx}: old_only={diff_old}, new_only={diff_new}"
        )
        for sub_name, new_p in new_p_dict.items():
            if sub_name in diff_new:
                fresh_layer_keys.add(f"model.layers.{dst_idx}.{sub_name}")
                continue
            new_p.data.copy_(old_p_dict[sub_name].data)

    # 3. Engram params (remap 6L sites -> 10L sites by ordered position, e.g. "1"->"1", "4"->"5")
    engram_key_map: dict[str, str] = {}
    if arch_cfg.use_engram and getattr(old_model.model, "engram_modules", None):
        old_sites = list(old_model.model._engram_sites)
        new_sites = list(new_model.model._engram_sites)
        assert len(old_sites) == len(new_sites)
        for os_i, ns_i in zip(old_sites, new_sites):
            old_ep = f"model.engram_modules.{os_i}."
            new_ep = f"model.engram_modules.{ns_i}."
            for nk, np_t in new_params.items():
                if nk.startswith(new_ep):
                    ok = old_ep + nk[len(new_ep) :]
                    np_t.data.copy_(old_params[ok].data)
                    engram_key_map[nk] = ok

    # 4. Migrate optimizer state
    def _mig_muon(item: tuple, master_src: torch.Tensor, is_stacked: bool) -> tuple:
        tag, old_m, old_b = item
        if is_stacked:
            return (tag, master_src.detach().float().clone(), torch.zeros_like(old_b))
        return (tag, old_m.clone(), old_b.clone())

    def _mig_adamw(item: tuple, master_src: torch.Tensor, is_stacked: bool) -> tuple:
        tag, old_master, old_m, old_v = item
        if is_stacked:
            return (tag, master_src.detach().float().clone(), torch.zeros_like(old_m), old_v.clone())
        return (tag, old_master.clone(), old_m.clone(), old_v.clone())

    migrated: dict = {"muon_entries": {}, "muon_slabs": {}, "adamw_entries": {}}

    # Globals (+ attn_res_final & mtp_module)
    for key in global_keys:
        if key in old_gstate["adamw_entries"]:
            migrated["adamw_entries"][key] = _mig_adamw(old_gstate["adamw_entries"][key], new_params[key], False)
        elif key in old_gstate["muon_entries"]:
            migrated["muon_entries"][key] = _mig_muon(old_gstate["muon_entries"][key], new_params[key], False)
    for (ok, st, sp), item in old_gstate["muon_slabs"].items():
        if ok.startswith("mtp_module.") or ok.startswith("model.attn_res_final."):
            migrated["muon_slabs"][(ok, st, sp)] = _mig_muon(item, new_params[ok][st:sp], False)

    # Layers
    for dst_idx, src_idx in enumerate(layer_map):
        is_stacked = dst_idx in STACKED_DEST_LAYERS_6_TO_10
        old_pref = f"model.layers.{src_idx}."
        new_pref = f"model.layers.{dst_idx}."

        for nk in new_params:
            if not nk.startswith(new_pref):
                continue
            if nk in fresh_layer_keys:
                m_f = new_params[nk].detach().float().clone()
                migrated["adamw_entries"][nk] = ("adamw", m_f, torch.zeros_like(m_f), torch.zeros_like(m_f))
                continue
            ok = old_pref + nk[len(new_pref) :]
            if ok in old_gstate["muon_entries"]:
                migrated["muon_entries"][nk] = _mig_muon(old_gstate["muon_entries"][ok], new_params[nk], is_stacked)
            elif ok in old_gstate["adamw_entries"]:
                migrated["adamw_entries"][nk] = _mig_adamw(old_gstate["adamw_entries"][ok], new_params[nk], is_stacked)

        for (ok, st, sp), item in old_gstate["muon_slabs"].items():
            if ok.startswith(old_pref):
                nk = new_pref + ok[len(old_pref) :]
                migrated["muon_slabs"][(nk, st, sp)] = _mig_muon(item, new_params[nk][st:sp], is_stacked)

    # Engram (never stacked — preserve full momentum!)
    for nk, ok in engram_key_map.items():
        if ok in old_gstate["adamw_entries"]:
            migrated["adamw_entries"][nk] = _mig_adamw(old_gstate["adamw_entries"][ok], new_params[nk], False)
        elif ok in old_gstate["muon_entries"]:
            migrated["muon_entries"][nk] = _mig_muon(old_gstate["muon_entries"][ok], new_params[nk], False)
    for (ok, st, sp), item in old_gstate["muon_slabs"].items():
        if ok.startswith("model.engram_modules."):
            for nk, src_ok in engram_key_map.items():
                if src_ok == ok:
                    migrated["muon_slabs"][(nk, st, sp)] = _mig_muon(item, new_params[nk][st:sp], False)

    cast_arch_variants_dtype(new_model, torch.bfloat16)
    verify_arch_fp32_guard(new_model)

    old_opt_ref = old_optimizer
    del old_gstate, old_params, old_model
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    new_optimizer = old_opt_ref.clone_from_growth_state(
        new_model.named_parameters(),
        migrated,
        step_count=old_step_count,
        qkv_sizes_map=extract_qkv_sizes_map(new_model),
    )
    del migrated, old_opt_ref
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()

    return (
        new_model,
        new_optimizer,
        {
            "op": "grow_depth_stack_patched",
            "old_num_layers": old_layers,
            "new_num_layers": new_layers,
            "layer_map": layer_map,
            "growth_wall_s": time.perf_counter() - t0,
        },
    )
