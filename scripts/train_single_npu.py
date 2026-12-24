#!/usr/bin/env python3
"""Single-NPU trainer for InfiX-V1 on Ascend 950PR.

Supports:
  - Loading from a saved HuggingFace checkpoint (--model-dir) OR direct in-memory
    initialization from a scaling preset (--preset {xs,sm,s10,md,mini}).
  - Zero-copy uint32 numpy memmap pretraining datasets (--data-dir) with strictly
    1-epoch sequential consumption (or --data-file raw text fallback).
  - BF16MasterAdamW (FP32 master weights & moments, no weight decay on 1D/norm/bias/sink).
  - Aux-loss-free MoE router_bias online balancing update.
  - Periodic held-out validation + structured JSONL & summary JSON logging.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import (  # noqa: E402
    InfixV1ForCausalLM,
    cast_infix_model_dtype,
    count_infix_params,
)
from infix_v1.presets import PRESET_ORDER, build_infix_config, get_preset  # noqa: E402


class BF16MasterAdamW:
    """AdamW with FP32 master weights and FP32 moments for BF16 training."""

    def __init__(
        self,
        named_params,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0

        self.entries = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            master = p.detach().float().clone()
            master.requires_grad = False
            m = torch.zeros_like(master)
            v = torch.zeros_like(master)
            no_wd = p.ndim < 2 or "norm" in name or "softmax_offset" in name or "bias" in name
            wd = 0.0 if no_wd else weight_decay
            self.entries.append((name, p, master, m, v, wd))

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> float:
        total_sq = torch.zeros((), dtype=torch.float32, device=self.entries[0][1].device)
        for _, p, _, _, _, _ in self.entries:
            if p.grad is not None:
                g = p.grad.float()
                total_sq += (g * g).sum()
        total_norm = torch.sqrt(total_sq).item()
        if max_norm > 0.0 and total_norm > max_norm:
            coef = max_norm / (total_norm + 1e-6)
            for _, p, _, _, _, _ in self.entries:
                if p.grad is not None:
                    p.grad.mul_(coef)
        return total_norm

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        b1, b2, eps, lr = self.beta1, self.beta2, self.eps, self.lr
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for _, p, master, m, v, wd in self.entries:
            if p.grad is None:
                continue
            g = p.grad.float()
            if wd != 0.0:
                master.mul_(1.0 - lr * wd)
            m.mul_(b1).add_(g, alpha=1.0 - b1)
            v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(eps)
            master.addcdiv_(m, denom, value=-step_size)
            p.data.copy_(master.to(p.dtype))

    @torch.no_grad()
    def zero_grad(self) -> None:
        for _, p, _, _, _, _ in self.entries:
            p.grad = None


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    if max_steps <= warmup_steps:
        return max_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_packed_text_tokens(tokenizer, data_file: str, total_tokens_needed: int) -> np.ndarray:
    text = Path(data_file).read_text(encoding="utf-8")
    ids = tokenizer.encode(text, add_special_tokens=True)
    if not ids:
        raise ValueError(f"No tokens produced from {data_file}")
    if len(ids) < total_tokens_needed:
        reps = (total_tokens_needed + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:total_tokens_needed]
    else:
        ids = ids[:total_tokens_needed]
    return np.asarray(ids, dtype=np.uint32)


@torch.no_grad()
def run_eval(
    model,
    val_tokens: np.ndarray,
    seq_len: int,
    eval_mbs: int,
    eval_batches: int,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_batches = 0
    chunk_size = eval_mbs * seq_len
    max_batches = min(eval_batches, len(val_tokens) // chunk_size)
    if max_batches <= 0:
        raise ValueError(f"val_tokens ({len(val_tokens)}) too small for eval_mbs={eval_mbs}, seq_len={seq_len}")
    for b in range(max_batches):
        arr = val_tokens[b * chunk_size : (b + 1) * chunk_size].astype(np.int64, copy=True)
        input_ids = torch.from_numpy(arr).view(eval_mbs, seq_len).to(device, non_blocking=True)
        out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        total_loss += float(out.loss.item())
        total_batches += 1
    if was_training:
        model.train()
    return total_loss / total_batches


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model-dir", type=str, help="Path to HF checkpoint directory")
    src.add_argument("--preset", choices=PRESET_ORDER, help="Direct in-memory init from scaling preset")

    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--data-dir", type=str, help="Directory with train.bin, val.bin, meta.json (uint32)")
    data.add_argument("--data-file", type=str, help="Raw text file fallback (tokenized in memory)")

    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=None, help="Defaults to preset default_lr or 3e-4")
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--min-lr", type=float, default=None)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--router-bias-gamma", type=float, default=0.003)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--attn-impl", type=str, default="npu_fusion_attention")
    p.add_argument("--eval-interval", type=int, default=0, help="Evaluate every N steps (0 disables)")
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=2)
    p.add_argument("--skip-step0-eval", action="store_true")
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--log-jsonl", type=str, default="")
    p.add_argument("--summary-json", type=str, default="")
    p.add_argument("--save-dir", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    device = torch.device("npu:0")

    label = args.preset if args.preset else Path(args.model_dir).name
    if args.lr is None:
        lr_max = get_preset(args.preset)["default_lr"] if args.preset else 3e-4
    else:
        lr_max = args.lr
    lr_min = args.min_lr if args.min_lr is not None else lr_max * args.min_lr_ratio
    warmup_steps = (
        args.warmup_steps if args.warmup_steps is not None else max(1, int(round(args.max_steps * args.warmup_ratio)))
    )

    tokens_per_step = args.seq_len * args.micro_batch_size * args.grad_accum_steps
    total_tokens_needed = tokens_per_step * args.max_steps

    # Load dataset
    val_tokens = None
    data_meta = {}
    if args.data_dir:
        dd = Path(args.data_dir)
        data_meta = json.loads((dd / "meta.json").read_text(encoding="utf-8"))
        assert data_meta.get("dtype") == "uint32", f"Expected uint32 bins, got {data_meta.get('dtype')}"
        train_tokens = np.memmap(dd / "train.bin", dtype=np.uint32, mode="r")
        val_tokens = np.memmap(dd / "val.bin", dtype=np.uint32, mode="r")
        if total_tokens_needed > len(train_tokens):
            raise ValueError(
                f"1-epoch guard: need {total_tokens_needed:,} tokens, but train.bin has only {len(train_tokens):,}."
            )
        print(
            f"Loaded memmap dataset {data_meta.get('dataset')} from {dd}: "
            f"train={len(train_tokens):,}, val={len(val_tokens):,}, using {total_tokens_needed:,} (strict 1-epoch)",
            flush=True,
        )
    else:
        tok_src = args.model_dir if args.model_dir else "/workspace/infix-v1-base-meta"
        tok = AutoTokenizer.from_pretrained(tok_src)
        train_tokens = load_packed_text_tokens(tok, args.data_file, total_tokens_needed)
        print(f"Loaded raw text {args.data_file}: {len(train_tokens):,} tokens", flush=True)

    # Load or init model
    if args.preset:
        print(
            f"Initializing InfiX-V1 preset={args.preset} (attn={args.attn_impl}, seed={args.seed}, "
            f"lr={lr_max:.2e}->{lr_min:.2e}, warmup={warmup_steps}, gamma={args.router_bias_gamma}, "
            f"seq={args.seq_len}, mbs={args.micro_batch_size}, ga={args.grad_accum_steps}, gc={args.grad_checkpointing})",
            flush=True,
        )
        cfg = build_infix_config(args.preset, attn_implementation=args.attn_impl)
        model = InfixV1ForCausalLM(cfg)
    else:
        print(
            f"Loading InfiX-V1 from {args.model_dir} (attn={args.attn_impl}, "
            f"lr={lr_max:.2e}->{lr_min:.2e}, warmup={warmup_steps}, gamma={args.router_bias_gamma})",
            flush=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            trust_remote_code=True,
            attn_implementation=args.attn_impl,
            dtype=torch.bfloat16,
        )

    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device)
    model.train()

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    param_stats = count_infix_params(model)
    n_act = param_stats["active_non_embed"]
    n_tot = param_stats["non_embed"]
    print(
        f"Params [{label}]: total={param_stats['total']/1e6:.2f}M | "
        f"non_embed={n_tot/1e6:.2f}M | active_non_embed={n_act/1e6:.2f}M | "
        f"active_total={param_stats['active_total']/1e6:.2f}M",
        flush=True,
    )

    moe_layers = [layer.moe for layer in model.model.layers if getattr(layer, "is_moe_layer", False)]
    attn_layers = [layer.self_attn for layer in model.model.layers]
    init_bias_sum = sum(m.router_bias.abs().sum().item() for m in moe_layers)
    init_sink_sum = sum(a.softmax_offset.abs().sum().item() for a in attn_layers if a.softmax_offset is not None)

    optimizer = BF16MasterAdamW(
        model.named_parameters(),
        lr=lr_max,
        weight_decay=args.weight_decay,
    )

    log_fp = None
    if args.log_jsonl:
        lp = Path(args.log_jsonl)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = lp.open("w", encoding="utf-8")

    def emit(record: dict) -> None:
        if log_fp is not None:
            log_fp.write(json.dumps(record) + "\n")
            log_fp.flush()

    torch.npu.reset_peak_memory_stats(device)
    eval_history: list[dict] = []
    train_losses: list[float] = []
    steady_tok_rates: list[float] = []
    moe_ratios_all: list[float] = []
    sink_means_all: list[float] = []

    def do_eval(step_idx: int) -> dict:
        torch.npu.synchronize(device)
        et0 = time.perf_counter()
        vloss = run_eval(model, val_tokens, args.seq_len, args.eval_mbs, args.eval_batches, device)
        torch.npu.synchronize(device)
        edt = time.perf_counter() - et0
        tokens_seen = step_idx * tokens_per_step
        rec = {
            "type": "eval",
            "preset": label,
            "step": step_idx,
            "tokens_seen": tokens_seen,
            "flops_act": float(6 * n_act * tokens_seen),
            "flops_tot": float(6 * n_tot * tokens_seen),
            "val_loss": float(vloss),
            "val_ppl": float(math.exp(min(vloss, 50.0))),
            "eval_s": float(edt),
            "moe_max_mean": moe_ratios_all[-1] if moe_ratios_all else None,
            "sink_abs_mean": sink_means_all[-1] if sink_means_all else float(init_sink_sum),
        }
        eval_history.append(rec)
        emit(rec)
        print(
            f"[EVAL] {label} step={step_idx:04d} tokens={tokens_seen/1e6:6.2f}M "
            f"flops_act={rec['flops_act']:.3e} val_loss={vloss:.5f} ppl={rec['val_ppl']:.2f} ({edt:.1f}s)",
            flush=True,
        )
        return rec

    # Optional step-0 baseline eval
    if val_tokens is not None and args.eval_interval > 0 and not args.skip_step0_eval:
        do_eval(0)

    cursor = 0
    wall_t0 = time.perf_counter()

    for step in range(1, args.max_steps + 1):
        lr = get_lr(step, args.max_steps, warmup_steps, lr_max, lr_min)
        optimizer.set_lr(lr)
        optimizer.zero_grad()

        step_expert_counts = [
            torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers
        ]

        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        step_loss = 0.0

        for _ in range(args.grad_accum_steps):
            sz = args.micro_batch_size * args.seq_len
            arr = train_tokens[cursor : cursor + sz].astype(np.int64, copy=True)
            cursor += sz
            input_ids = torch.from_numpy(arr).view(args.micro_batch_size, args.seq_len).to(device, non_blocking=True)

            outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            loss = outputs.loss / args.grad_accum_steps
            step_loss += float(loss.item())
            loss.backward()

            for i, m in enumerate(moe_layers):
                if m.last_expert_counts is not None:
                    step_expert_counts[i].add_(m.last_expert_counts.float())

        grad_norm = optimizer.clip_grad_norm_(args.max_grad_norm)
        optimizer.step()

        imbalance_ratios = []
        with torch.no_grad():
            for m, counts in zip(moe_layers, step_expert_counts):
                mean_c = counts.mean()
                if mean_c.item() > 0:
                    imbalance_ratios.append((counts.max() / mean_c).item())
                if args.router_bias_gamma > 0.0:
                    m.router_bias.add_(args.router_bias_gamma * torch.sign(mean_c - counts))

        torch.npu.synchronize(device)
        dt = time.perf_counter() - t0
        step_ms = dt * 1000.0
        tok_per_s = tokens_per_step / max(dt, 1e-9)
        peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
        moe_max_mean = sum(imbalance_ratios) / max(1, len(imbalance_ratios))
        sink_abs_mean = sum(
            a.softmax_offset.abs().mean().item() for a in attn_layers if a.softmax_offset is not None
        ) / max(1, len(attn_layers))

        if not math.isfinite(step_loss) or not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite value at step {step}: loss={step_loss}, grad_norm={grad_norm}")

        train_losses.append(step_loss)
        if step >= 2:
            steady_tok_rates.append(tok_per_s)
        moe_ratios_all.append(moe_max_mean)
        sink_means_all.append(sink_abs_mean)

        tokens_seen = step * tokens_per_step
        emit({
            "type": "train",
            "preset": label,
            "step": step,
            "tokens_seen": tokens_seen,
            "flops_act": float(6 * n_act * tokens_seen),
            "flops_tot": float(6 * n_tot * tokens_seen),
            "train_loss": step_loss,
            "grad_norm": grad_norm,
            "lr": lr,
            "step_ms": step_ms,
            "tok_per_s": tok_per_s,
            "peak_hbm_gb": peak_hbm_gb,
            "moe_max_mean": moe_max_mean,
            "sink_abs_mean": sink_abs_mean,
        })

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            print(
                f"step={step:04d} | loss={step_loss:.4f} | gnorm={grad_norm:.3f} | lr={lr:.2e} | "
                f"ms={step_ms:.1f} | tok/s={tok_per_s:.1f} | hbm={peak_hbm_gb:.2f}G | "
                f"moe={moe_max_mean:.2f} | sink={sink_abs_mean:.5f}",
                flush=True,
            )

        if val_tokens is not None and args.eval_interval > 0 and (step % args.eval_interval == 0 or step == args.max_steps):
            if not eval_history or eval_history[-1]["step"] != step:
                do_eval(step)

    wall_s = time.perf_counter() - wall_t0
    final_bias_sum = sum(m.router_bias.abs().sum().item() for m in moe_layers)
    final_sink_sum = sum(a.softmax_offset.abs().sum().item() for a in attn_layers if a.softmax_offset is not None)
    peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
    steady_tps = sum(steady_tok_rates) / max(1, len(steady_tok_rates)) if steady_tok_rates else 0.0

    summary = {
        "preset": label,
        "dataset": data_meta.get("dataset", args.data_file),
        "params": param_stats,
        "config": {
            "seq_len": args.seq_len,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "tokens_per_step": tokens_per_step,
            "max_steps": args.max_steps,
            "tokens_seen": total_tokens_needed,
            "lr_max": lr_max,
            "lr_min": lr_min,
            "warmup_steps": warmup_steps,
            "weight_decay": args.weight_decay,
            "router_bias_gamma": args.router_bias_gamma,
            "grad_checkpointing": args.grad_checkpointing,
            "attn_impl": args.attn_impl,
            "seed": args.seed,
        },
        "flops_act": float(6 * n_act * total_tokens_needed),
        "flops_tot": float(6 * n_tot * total_tokens_needed),
        "train_loss_start": train_losses[0],
        "train_loss_end": train_losses[-1],
        "final_val_loss": eval_history[-1]["val_loss"] if eval_history else None,
        "final_val_ppl": eval_history[-1]["val_ppl"] if eval_history else None,
        "router_bias_abs_sum_init": init_bias_sum,
        "router_bias_abs_sum_final": final_bias_sum,
        "sink_abs_sum_init": init_sink_sum,
        "sink_abs_sum_final": final_sink_sum,
        "moe_max_mean_final": moe_ratios_all[-1],
        "moe_max_mean_max": max(moe_ratios_all),
        "sink_abs_mean_final": sink_means_all[-1],
        "peak_hbm_gb": peak_hbm_gb,
        "steady_tok_per_s": steady_tps,
        "wall_seconds": wall_s,
        "eval_history": eval_history,
    }

    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if log_fp is not None:
        log_fp.close()

    print(
        f"SUMMARY [{label}]: train_loss {train_losses[0]:.4f}->{train_losses[-1]:.4f} | "
        f"val_loss={summary['final_val_loss']} | steady_tps={steady_tps:.1f} | "
        f"hbm={peak_hbm_gb:.2f}G | moe_final={moe_ratios_all[-1]:.2f} (max={max(moe_ratios_all):.2f}) | "
        f"sink_sum {init_sink_sum:.5f}->{final_sink_sum:.5f} | wall={wall_s:.1f}s",
        flush=True,
    )

    if args.save_dir:
        out = Path(args.save_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out, safe_serialization=True)
        print(f"Saved checkpoint to {out}", flush=True)


if __name__ == "__main__":
    main()
