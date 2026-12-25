"""InfiCoScale multi-domain curriculum sampler & schedule definitions for InfiX-V1."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DOMAINS = ("web", "knowledge", "math")

# Exact InfiCoScale phase recipes aligned to InfiGrow stages (119,537,664 total tokens):
#   Phase 1 (0 -> 15.73M):      6L E=32 k=2   -> foundational web-heavy
#   Phase 2 (15.73M -> 28.31M): 6L E=32 k=4   -> introduce long-tail knowledge
#   Phase 3 (28.31M -> 44.04M): 6L E=64 k=4   -> peak knowledge expansion for experts
#   Phase 4a (44.04M -> 100.66M): 10L E=64 k=4 -> balanced + higher math reasoning
#   Phase 4b (100.66M -> 119.54M): annealing + decay -> high-complexity math + knowledge
INFICOSCALE_PHASES: list[dict] = [
    {"name": "phase1_web",       "end_tok": 15_728_640,  "weights": (0.85, 0.10, 0.05)},
    {"name": "phase2_width_k",   "end_tok": 28_311_552,  "weights": (0.65, 0.25, 0.10)},
    {"name": "phase3_width_e",   "end_tok": 44_040_192,  "weights": (0.45, 0.40, 0.15)},
    {"name": "phase4a_depth",    "end_tok": 100_663_296, "weights": (0.50, 0.25, 0.25)},
    {"name": "phase4b_anneal",   "end_tok": 119_537_664, "weights": (0.45, 0.25, 0.30)},
]

# Exact aggregate domain share consumed by INFICOSCALE_PHASES across 58,368 sequences (119,537,664 tok):
#   web: 31,949 / 58,368, knowledge: 14,592 / 58,368, math: 11,827 / 58,368
STATIC_GLOBAL_WEIGHTS = (
    31949.0 / 58368.0,
    14592.0 / 58368.0,
    11827.0 / 58368.0,
)


class MultiDomainDeficitSampler:
    """Deterministic error-diffusion (Bresenham) multi-domain uint32 memmap sampler.

    Guarantees strict 1-epoch consumption per domain and exact token-proportion fidelity
    so static_mix and inficoscale consume virtually identical total tokens per domain.
    """

    def __init__(self, domain_dirs: dict[str, str | Path], seq_len: int) -> None:
        self.seq_len = int(seq_len)
        self.train_bins: dict[str, np.memmap] = {}
        self.val_bins: dict[str, np.memmap] = {}
        self.metas: dict[str, dict] = {}
        self.cursors: dict[str, int] = {}
        self.tokens_consumed: dict[str, int] = {}
        self.deficit: dict[str, float] = {d: 0.0 for d in DOMAINS}

        for d in DOMAINS:
            dd = Path(domain_dirs[d])
            meta = json.loads((dd / "meta.json").read_text(encoding="utf-8"))
            assert meta.get("dtype") == "uint32", f"{d}: expected uint32, got {meta.get('dtype')}"
            self.metas[d] = meta
            self.train_bins[d] = np.memmap(dd / "train.bin", dtype=np.uint32, mode="r")
            self.val_bins[d] = np.memmap(dd / "val.bin", dtype=np.uint32, mode="r")
            self.cursors[d] = 0
            self.tokens_consumed[d] = 0

    def reset_deficit(self) -> None:
        self.deficit = {d: 0.0 for d in DOMAINS}

    def sample_micro_batch(self, mbs: int, weights: tuple[float, float, float]) -> np.ndarray:
        w_sum = sum(weights)
        norm_w = [w / w_sum for w in weights]
        seqs = np.empty((mbs, self.seq_len), dtype=np.int64)
        for i in range(mbs):
            for idx, d in enumerate(DOMAINS):
                self.deficit[d] += norm_w[idx]
            chosen = max(DOMAINS, key=lambda d: self.deficit[d])
            self.deficit[chosen] -= 1.0

            cur = self.cursors[chosen]
            nxt = cur + self.seq_len
            if nxt > len(self.train_bins[chosen]):
                raise RuntimeError(
                    f"1-epoch guard violated on domain {chosen!r}: need {nxt:,} > {len(self.train_bins[chosen]):,}"
                )
            seqs[i] = self.train_bins[chosen][cur:nxt].astype(np.int64, copy=False)
            self.cursors[chosen] = nxt
            self.tokens_consumed[chosen] += self.seq_len
        return seqs

    def total_tokens_consumed(self) -> int:
        return sum(self.tokens_consumed.values())

    def domain_shares(self) -> dict[str, float]:
        tot = max(1, self.total_tokens_consumed())
        return {d: self.tokens_consumed[d] / tot for d in DOMAINS}
