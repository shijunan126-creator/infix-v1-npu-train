#!/usr/bin/env python3
"""Run the 5-model InfiX-V1 scaling law sweep sequentially on a single Ascend 950PR NPU."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1.presets import PRESET_ORDER, get_preset  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="/workspace/infix-v1-train/data/fineweb-edu")
    p.add_argument("--results-dir", type=str, default="/workspace/infix-v1-train/results")
    p.add_argument("--presets", nargs="+", default=PRESET_ORDER, choices=PRESET_ORDER)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--tokens-per-step", type=int, default=32768)
    p.add_argument("--max-steps", type=int, default=384)
    p.add_argument("--eval-interval", type=int, default=48)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=2)
    p.add_argument("--router-bias-gamma", type=float, default=0.003)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--log-every", type=int, default=16)
    p.add_argument("--mini-mbs", type=int, default=4, help="Override micro-batch size for mini preset")
    p.add_argument("--md-mbs", type=int, default=4, help="Override micro-batch size for md preset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.results_dir) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    train_script = REPO_ROOT / "scripts" / "train_single_npu.py"

    t_all = time.perf_counter()
    for preset in args.presets:
        preset_dir = runs_dir / preset
        preset_dir.mkdir(parents=True, exist_ok=True)
        summary_path = preset_dir / "summary.json"
        log_path = preset_dir / "metrics.jsonl"

        if args.skip_existing and summary_path.exists():
            print(f"[SKIP] {preset}: {summary_path} already exists.", flush=True)
            continue

        cfg = get_preset(preset)
        mbs = cfg["default_mbs"]
        if preset == "mini":
            mbs = args.mini_mbs
        elif preset == "md":
            mbs = args.md_mbs
        assert args.tokens_per_step % (args.seq_len * mbs) == 0, (
            f"tokens_per_step={args.tokens_per_step} not divisible by seq_len*mbs={args.seq_len * mbs}"
        )
        ga = args.tokens_per_step // (args.seq_len * mbs)

        cmd = [
            sys.executable,
            str(train_script),
            "--preset", preset,
            "--data-dir", args.data_dir,
            "--seq-len", str(args.seq_len),
            "--micro-batch-size", str(mbs),
            "--grad-accum-steps", str(ga),
            "--max-steps", str(args.max_steps),
            "--lr", str(cfg["default_lr"]),
            "--warmup-ratio", str(args.warmup_ratio),
            "--weight-decay", str(args.weight_decay),
            "--router-bias-gamma", str(args.router_bias_gamma),
            "--eval-interval", str(args.eval_interval),
            "--eval-batches", str(args.eval_batches),
            "--eval-mbs", str(args.eval_mbs),
            "--log-every", str(args.log_every),
            "--log-jsonl", str(log_path),
            "--summary-json", str(summary_path),
            "--seed", str(args.seed),
        ]
        print(f"\n========== SWEEP RUN: {preset} (mbs={mbs}, ga={ga}, lr={cfg['default_lr']:.2e}) ==========", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"========== FINISHED {preset} in {time.perf_counter() - t0:.1f}s ==========\n", flush=True)

    print(f"ALL SWEEP RUNS DONE in {(time.perf_counter() - t_all)/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
