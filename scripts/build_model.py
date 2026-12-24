#!/usr/bin/env python3
"""Build a HuggingFace-compatible InfiX-V1 checkpoint for any scaling preset."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import (  # noqa: E402
    InfixV1ForCausalLM,
    cast_infix_model_dtype,
    count_infix_params,
)
from infix_v1.presets import PRESET_ORDER, build_infix_config, build_infix_config_dict  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESET_ORDER, default="mini")
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--tokenizer-src", type=str, default="/workspace/infix-v1-base-meta")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    tok_src = Path(args.tokenizer_src)

    config_dict = build_infix_config_dict(args.preset)
    config = build_infix_config(args.preset, attn_implementation="eager")

    torch.manual_seed(args.seed)
    print(f"Initializing InfiX-V1 preset={args.preset} (seed={args.seed})...", flush=True)
    model = InfixV1ForCausalLM(config)
    cast_infix_model_dtype(model, torch.bfloat16)

    stats = count_infix_params(model)
    print(f"=== Parameter Breakdown ({args.preset}) ===")
    for k, v in stats.items():
        if k == "num_moe_layers":
            print(f"  {k:22s}: {v}")
        else:
            print(f"  {k:22s}: {v:>14,} ({v/1e6:8.2f} M)")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")

    saved_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    for k, v in config_dict.items():
        saved_cfg[k] = v
    (out_dir / "config.json").write_text(json.dumps(saved_cfg, indent=2) + "\n", encoding="utf-8")

    shutil.copy2(REPO_ROOT / "infix_v1" / "configuration_infix_v1.py", out_dir / "configuration_infix_v1.py")
    shutil.copy2(REPO_ROOT / "infix_v1" / "modeling_infix_v1.py", out_dir / "modeling_infix_v1.py")

    if tok_src.exists():
        for fname in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            src = tok_src / fname
            dst = out_dir / fname
            if src.exists():
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                os.symlink(src, dst)

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file() and not p.is_symlink())
    print(f"DONE. Saved {args.preset} checkpoint to {out_dir} ({total_bytes / (1024**3):.2f} GiB)")


if __name__ == "__main__":
    main()
