#!/usr/bin/env python3
"""Single-NPU trainer comparing Static WSD vs InfiGrow 4-stage + WSD on Ascend 950PR."""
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import (  # noqa: E402
    InfixV1ForCausalLM,
    cast_infix_model_dtype,
    count_infix_params,
)
from infix_v1.growth import (  # noqa: E402
    build_stage_config,
    grow_depth_stack,
    grow_experts,
    grow_topk,
    verify_fp32_guard,
)
from infix_v1.muon import BF16MasterMuon  # noqa: E402
from infix_v1.presets import PRESET_ORDER, build_infix_config, get_preset  # noqa: E402


class BF16MasterAdamW:
    """AdamW with FP32 master weights and moments, supporting state migration for InfiGrow."""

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

    def param_group_summary(self) -> dict:
        adamw_numel = sum(p.numel() for _, p, _, _, _, _ in self.entries)
        return {
            "optimizer": "adamw",
            "adamw_tensors": len(self.entries),
            "adamw_params": int(adamw_numel),
        }

    def export_state_by_name(self) -> dict[str, tuple]:
        return {name: ("adamw", master, m, v) for name, _, master, m, v, _ in self.entries}

    def clone_from_migrated_state(
        self,
        named_params,
        migrated_state: dict[str, tuple],
        step_count: int,
    ) -> "BF16MasterAdamW":
        return self.__class__.from_migrated_state(
            named_params,
            migrated_state,
            step_count=step_count,
            lr=self.lr,
            betas=(self.beta1, self.beta2),
            eps=self.eps,
            weight_decay=self.weight_decay,
        )

    @torch.no_grad()
    def expand_param_dim0(self, name: str, new_param, src_indices: torch.Tensor) -> None:
        for idx, (ename, old_p, old_master, old_m, old_v, wd) in enumerate(self.entries):
            if ename == name:
                old_n = old_p.shape[0]
                add_n = src_indices.shape[0]
                new_shape = (old_n + add_n, *old_p.shape[1:])
                new_master = new_param.detach().float().clone()
                new_master[:old_n].copy_(old_master)
                new_m = torch.zeros(new_shape, dtype=old_m.dtype, device=old_m.device)
                new_m[:old_n].copy_(old_m)
                new_v = torch.empty(new_shape, dtype=old_v.dtype, device=old_v.device)
                new_v[:old_n].copy_(old_v)
                new_v[old_n:].copy_(old_v.index_select(0, src_indices))
                self.entries[idx] = (name, new_param, new_master, new_m, new_v, wd)
                return
        raise KeyError(f"Parameter {name!r} not found in BF16MasterAdamW")

    @classmethod
    def from_migrated_state(
        cls,
        named_params,
        migrated_state: dict[str, tuple],
        step_count: int,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
    ) -> "BF16MasterAdamW":
        obj = cls.__new__(cls)
        obj.lr = lr
        obj.beta1, obj.beta2 = betas
        obj.eps = eps
        obj.weight_decay = weight_decay
        obj.step_count = int(step_count)
        obj.entries = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            item = migrated_state[name]
            if item[0] == "adamw":
                _, master, m, v = item
            else:
                master, m, v = item
            master.requires_grad = False
            no_wd = p.ndim < 2 or "norm" in name or "softmax_offset" in name or "bias" in name
            wd = 0.0 if no_wd else weight_decay
            obj.entries.append((name, p, master, m, v, wd))
        return obj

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


def get_wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return max_lr * step / warmup_steps
    decay_start = total_steps - decay_steps
    if decay_steps > 0 and step > decay_start:
        progress = (step - decay_start) / max(1, decay_steps)
        progress = min(1.0, max(0.0, progress))
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return max_lr


def get_infigrow_wsd_lr(
    step: int,
    total_steps: int,
    stage_bounds: list[int],
    warmup_steps: int,
    rewarmup_steps: list[int],
    decay_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if step <= stage_bounds[0]:
        if warmup_steps > 0 and step <= warmup_steps:
            return max_lr * step / warmup_steps
        return max_lr

    if step <= stage_bounds[1]:
        local = step - stage_bounds[0]
        rw = rewarmup_steps[0]
        if rw > 0 and local <= rw:
            start = 0.1 * max_lr
            return start + (max_lr - start) * (local / rw)
        return max_lr

    if step <= stage_bounds[2]:
        local = step - stage_bounds[1]
        rw = rewarmup_steps[1]
        if rw > 0 and local <= rw:
            start = 0.1 * max_lr
            return start + (max_lr - start) * (local / rw)
        return max_lr

    local = step - stage_bounds[2]
    rw = rewarmup_steps[2]
    if rw > 0 and local <= rw:
        start = 0.05 * max_lr
        return start + (max_lr - start) * (local / rw)

    decay_start = total_steps - decay_steps
    if decay_steps > 0 and step > decay_start:
        progress = (step - decay_start) / max(1, decay_steps)
        progress = min(1.0, max(0.0, progress))
        return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    return max_lr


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
    p.add_argument("--mode", choices=["static_wsd", "infigrow_wsd"], required=True)
    p.add_argument("--preset", choices=PRESET_ORDER, default="md")
    p.add_argument("--data-dir", type=str, default="/workspace/infix-v1-train/data/fineweb-edu-120m")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--stage-steps", nargs=4, type=int, default=[240, 192, 240, 1152])
    p.add_argument("--rewarmup-steps", nargs=3, type=int, default=[24, 32, 96])
    p.add_argument("--iso-token-step", type=int, default=1536)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=77)
    p.add_argument("--decay-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--router-bias-gamma", type=float, default=0.003)
    p.add_argument("--noise-scale", type=float, default=0.01)
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--muon-lr-mult", type=float, default=1.0)
    p.add_argument("--no-nesterov", action="store_true")
    p.add_argument("--attn-impl", type=str, default="npu_fusion_attention")
    p.add_argument("--eval-interval", type=int, default=96)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=2)
    p.add_argument("--log-every", type=int, default=32)
    p.add_argument("--log-jsonl", type=str, default="")
    p.add_argument("--summary-json", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _stage_of_step(step: int, stage_bounds: list[int]) -> int:
    for idx, b in enumerate(stage_bounds):
        if step <= b:
            return idx + 1
    return 4


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    device = torch.device("npu:0")

    preset_cfg = get_preset(args.preset)
    lr_max = args.lr if args.lr is not None else float(preset_cfg["default_lr"])
    lr_min = lr_max * args.min_lr_ratio

    if args.mode == "static_wsd":
        total_steps = args.max_steps if args.max_steps is not None else 1536
        stage_bounds = [total_steps] * 4
    else:
        stage_bounds = [
            args.stage_steps[0],
            sum(args.stage_steps[:2]),
            sum(args.stage_steps[:3]),
            sum(args.stage_steps[:4]),
        ]
        total_steps = stage_bounds[-1]
        if args.max_steps is not None:
            assert args.max_steps == total_steps, f"max_steps={args.max_steps} != sum(stage_steps)={total_steps}"

    decay_steps = max(1, int(round(total_steps * args.decay_ratio)))
    tokens_per_step = args.seq_len * args.micro_batch_size * args.grad_accum_steps
    total_tokens_needed = tokens_per_step * total_steps

    dd = Path(args.data_dir)
    data_meta = json.loads((dd / "meta.json").read_text(encoding="utf-8"))
    assert data_meta.get("dtype") == "uint32", f"Expected uint32 bins, got {data_meta.get('dtype')}"
    train_tokens = np.memmap(dd / "train.bin", dtype=np.uint32, mode="r")
    val_tokens = np.memmap(dd / "val.bin", dtype=np.uint32, mode="r")
    if total_tokens_needed > len(train_tokens):
        raise ValueError(
            f"1-epoch guard: need {total_tokens_needed:,} tokens, but train.bin has only {len(train_tokens):,}."
        )

    if args.optimizer == "muon":
        mode_tag = "static_muon_wsd" if args.mode == "static_wsd" else "infigrow_muon_wsd"
        label = f"{args.preset}_{mode_tag}"
    else:
        label = f"{args.preset}_{args.mode}"
    print(
        f"Run [{label}] opt={args.optimizer} data={data_meta.get('dataset')} train={len(train_tokens):,} val={len(val_tokens):,} "
        f"using={total_tokens_needed:,} steps={total_steps} tok/step={tokens_per_step} "
        f"lr={lr_max:.2e}->{lr_min:.2e} warmup={args.warmup_steps} decay={decay_steps}",
        flush=True,
    )

    if args.mode == "static_wsd":
        cfg = build_infix_config(args.preset, attn_implementation=args.attn_impl)
        print(f"Initializing static model preset={args.preset} (10L, E=64, k=4)", flush=True)
    else:
        cfg = build_stage_config(
            args.preset,
            num_layers=6,
            n_routed_experts=32,
            num_experts_per_tok=2,
            attn_implementation=args.attn_impl,
        )
        print(
            f"Initializing InfiGrow Stage 1 model (6L, E=32, k=2) stage_steps={args.stage_steps} "
            f"rewarmup={args.rewarmup_steps} noise_scale={args.noise_scale}",
            flush=True,
        )

    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    verify_fp32_guard(model)
    model.to(device)
    model.train()

    if args.optimizer == "muon":
        optimizer = BF16MasterMuon(
            model.named_parameters(),
            lr=lr_max,
            momentum=args.muon_momentum,
            ns_steps=args.muon_ns_steps,
            nesterov=not args.no_nesterov,
            lr_mult=args.muon_lr_mult,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = BF16MasterAdamW(model.named_parameters(), lr=lr_max, weight_decay=args.weight_decay)
    print(f"Optimizer summary [{label}]: {json.dumps(optimizer.param_group_summary())}", flush=True)

    def _refresh_layers():
        moe_l = [layer.moe for layer in model.model.layers if getattr(layer, "is_moe_layer", False)]
        attn_l = [layer.self_attn for layer in model.model.layers]
        p_stats = count_infix_params(model)
        return moe_l, attn_l, p_stats

    moe_layers, attn_layers, param_stats = _refresh_layers()
    print(
        f"Initial params [{label}]: total={param_stats['total']/1e6:.2f}M | "
        f"non_embed={param_stats['non_embed']/1e6:.2f}M | "
        f"active_non_embed={param_stats['active_non_embed']/1e6:.2f}M",
        flush=True,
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
    growth_events: list[dict] = []
    train_losses: list[float] = []
    steady_tok_rates: list[float] = []
    stage_tok_rates: dict[int, list[float]] = {1: [], 2: [], 3: [], 4: []}
    moe_ratios_all: list[float] = []
    sink_means_all: list[float] = []

    cum_flops_act = 0.0
    cum_flops_tot = 0.0
    wall_train_s = 0.0
    stage2_expert_counts: list[torch.Tensor] | None = None

    def do_eval(step_idx: int, tag: str = "periodic") -> dict:
        torch.npu.synchronize(device)
        et0 = time.perf_counter()
        vloss = run_eval(model, val_tokens, args.seq_len, args.eval_mbs, args.eval_batches, device)
        torch.npu.synchronize(device)
        edt = time.perf_counter() - et0
        tokens_seen = step_idx * tokens_per_step
        stage = 4 if args.mode == "static_wsd" else _stage_of_step(max(1, step_idx), stage_bounds)
        rec = {
            "type": "eval",
            "tag": tag,
            "run": label,
            "mode": args.mode,
            "stage": stage,
            "step": step_idx,
            "tokens_seen": tokens_seen,
            "flops_act": float(cum_flops_act),
            "flops_tot": float(cum_flops_tot),
            "wall_train_s": float(wall_train_s),
            "num_layers": int(model.config.num_hidden_layers),
            "n_routed_experts": int(model.config.n_routed_experts),
            "top_k": int(model.config.num_experts_per_tok),
            "active_non_embed": int(param_stats["active_non_embed"]),
            "non_embed": int(param_stats["non_embed"]),
            "val_loss": float(vloss),
            "val_ppl": float(math.exp(min(vloss, 50.0))),
            "eval_s": float(edt),
            "moe_max_mean": moe_ratios_all[-1] if moe_ratios_all else None,
            "sink_abs_mean": sink_means_all[-1] if sink_means_all else 0.0,
        }
        eval_history.append(rec)
        emit(rec)
        print(
            f"[EVAL:{tag}] {label} st={stage} step={step_idx:04d} tok={tokens_seen/1e6:6.2f}M "
            f"C_act={cum_flops_act:.3e} val_loss={vloss:.5f} ppl={rec['val_ppl']:.2f} "
            f"wall={wall_train_s:.1f}s ({edt:.1f}s)",
            flush=True,
        )
        return rec

    do_eval(0, tag="step0")

    cursor = 0
    wall_t0 = time.perf_counter()

    for step in range(1, total_steps + 1):
        stage = 4 if args.mode == "static_wsd" else _stage_of_step(step, stage_bounds)
        if args.mode == "static_wsd":
            lr = get_wsd_lr(step, total_steps, args.warmup_steps, decay_steps, lr_max, lr_min)
        else:
            lr = get_infigrow_wsd_lr(
                step, total_steps, stage_bounds, args.warmup_steps, args.rewarmup_steps, decay_steps, lr_max, lr_min
            )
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
            for i, (m, counts) in enumerate(zip(moe_layers, step_expert_counts)):
                mean_c = counts.mean()
                if mean_c.item() > 0:
                    imbalance_ratios.append((counts.max() / mean_c).item())
                if args.router_bias_gamma > 0.0:
                    m.router_bias.add_(args.router_bias_gamma * torch.sign(mean_c - counts))
                if args.mode == "infigrow_wsd" and stage == 2:
                    if stage2_expert_counts is None:
                        stage2_expert_counts = [
                            torch.zeros(mm.num_experts, dtype=torch.float32, device=device) for mm in moe_layers
                        ]
                    stage2_expert_counts[i].add_(counts)

        torch.npu.synchronize(device)
        dt = time.perf_counter() - t0
        wall_train_s += dt
        step_ms = dt * 1000.0
        tok_per_s = tokens_per_step / max(dt, 1e-9)
        peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
        moe_max_mean = sum(imbalance_ratios) / max(1, len(imbalance_ratios))
        sink_abs_mean = sum(
            a.softmax_offset.abs().mean().item() for a in attn_layers if a.softmax_offset is not None
        ) / max(1, len(attn_layers))

        n_act = float(param_stats["active_non_embed"])
        n_tot = float(param_stats["non_embed"])
        cum_flops_act += 6.0 * n_act * tokens_per_step
        cum_flops_tot += 6.0 * n_tot * tokens_per_step

        if not math.isfinite(step_loss) or not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite value at step {step}: loss={step_loss}, grad_norm={grad_norm}")

        train_losses.append(step_loss)
        if step >= 2:
            steady_tok_rates.append(tok_per_s)
            stage_tok_rates[stage].append(tok_per_s)
        moe_ratios_all.append(moe_max_mean)
        sink_means_all.append(sink_abs_mean)

        tokens_seen = step * tokens_per_step
        emit({
            "type": "train",
            "run": label,
            "mode": args.mode,
            "stage": stage,
            "step": step,
            "tokens_seen": tokens_seen,
            "flops_act": float(cum_flops_act),
            "flops_tot": float(cum_flops_tot),
            "wall_train_s": float(wall_train_s),
            "train_loss": step_loss,
            "grad_norm": grad_norm,
            "lr": lr,
            "step_ms": step_ms,
            "tok_per_s": tok_per_s,
            "peak_hbm_gb": peak_hbm_gb,
            "moe_max_mean": moe_max_mean,
            "sink_abs_mean": sink_abs_mean,
        })

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            print(
                f"st={stage} step={step:04d} | loss={step_loss:.4f} | gnorm={grad_norm:.3f} | lr={lr:.2e} | "
                f"ms={step_ms:.1f} | tok/s={tok_per_s:.1f} | hbm={peak_hbm_gb:.2f}G | "
                f"moe={moe_max_mean:.2f} | sink={sink_abs_mean:.5f} | C_act={cum_flops_act:.3e}",
                flush=True,
            )

        is_growth_step = args.mode == "infigrow_wsd" and step in stage_bounds[:3]
        need_periodic_eval = (
            args.eval_interval > 0
            and (
                step % args.eval_interval == 0
                or step == total_steps
                or (args.mode == "infigrow_wsd" and step == args.iso_token_step)
            )
        )
        if need_periodic_eval and not is_growth_step:
            tag = "final" if step == total_steps else ("iso_tok" if step == args.iso_token_step else "periodic")
            do_eval(step, tag=tag)

        if is_growth_step:
            n_act_before = int(param_stats["active_non_embed"])
            n_tot_before = int(param_stats["non_embed"])
            pre_ev = do_eval(step, tag=f"pre_growth_{stage_bounds[:3].index(step) + 1}")

            if step == stage_bounds[0]:
                info = grow_topk(model, new_top_k=4)
                moe_layers, attn_layers, param_stats = _refresh_layers()
                g_idx = 1
            elif step == stage_bounds[1]:
                assert stage2_expert_counts is not None, "Missing Stage 2 expert usage counts"
                info = grow_experts(
                    model,
                    optimizer,
                    new_num_experts=64,
                    expert_usage_counts=stage2_expert_counts,
                    noise_scale=args.noise_scale,
                    seed=args.seed,
                )
                stage2_expert_counts = None
                moe_layers, attn_layers, param_stats = _refresh_layers()
                g_idx = 2
            else:
                target_cfg = build_stage_config(
                    args.preset,
                    num_layers=10,
                    n_routed_experts=64,
                    num_experts_per_tok=4,
                    attn_implementation=args.attn_impl,
                )
                model, optimizer, info = grow_depth_stack(model, optimizer, target_cfg, device)
                moe_layers, attn_layers, param_stats = _refresh_layers()
                g_idx = 3

            verify_fp32_guard(model)
            wall_train_s += float(info["growth_wall_s"])
            post_ev = do_eval(step, tag=f"post_growth_{g_idx}")
            event = {
                "growth_idx": g_idx,
                "step": step,
                "tokens_seen": tokens_seen,
                "cum_flops_act": float(cum_flops_act),
                "n_act_before": n_act_before,
                "n_act_after": int(param_stats["active_non_embed"]),
                "n_tot_before": n_tot_before,
                "n_tot_after": int(param_stats["non_embed"]),
                "pre_val_loss": float(pre_ev["val_loss"]),
                "post_val_loss": float(post_ev["val_loss"]),
                "delta_val_loss": float(post_ev["val_loss"] - pre_ev["val_loss"]),
                "fp32_guard_ok": True,
                **info,
            }
            growth_events.append(event)
            emit({"type": "growth", **event})
            print(
                f"[GROWTH {g_idx} OK] {info['op']} | step={step} | "
                f"N_act {n_act_before/1e6:.2f}M->{param_stats['active_non_embed']/1e6:.2f}M | "
                f"val_loss {pre_ev['val_loss']:.5f}->{post_ev['val_loss']:.5f} (delta={event['delta_val_loss']:+.5f}) | "
                f"wall={info['growth_wall_s']:.2f}s | [DTYPE CHECK OK]",
                flush=True,
            )

    wall_s = time.perf_counter() - wall_t0
    peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
    steady_tps = sum(steady_tok_rates) / max(1, len(steady_tok_rates)) if steady_tok_rates else 0.0
    stage_tps = {str(k): (sum(v) / len(v) if v else None) for k, v in stage_tok_rates.items()}

    summary = {
        "run": label,
        "mode": args.mode,
        "preset": args.preset,
        "dataset": data_meta.get("dataset"),
        "params": param_stats,
        "config": {
            "seq_len": args.seq_len,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "tokens_per_step": tokens_per_step,
            "total_steps": total_steps,
            "stage_steps": args.stage_steps if args.mode == "infigrow_wsd" else [total_steps],
            "rewarmup_steps": args.rewarmup_steps if args.mode == "infigrow_wsd" else [],
            "tokens_seen": total_tokens_needed,
            "lr_max": lr_max,
            "lr_min": lr_min,
            "warmup_steps": args.warmup_steps,
            "decay_steps": decay_steps,
            "decay_ratio": args.decay_ratio,
            "weight_decay": args.weight_decay,
            "router_bias_gamma": args.router_bias_gamma,
            "noise_scale": args.noise_scale if args.mode == "infigrow_wsd" else None,
            "optimizer": args.optimizer,
            "muon_momentum": args.muon_momentum if args.optimizer == "muon" else None,
            "muon_ns_steps": args.muon_ns_steps if args.optimizer == "muon" else None,
            "muon_lr_mult": args.muon_lr_mult if args.optimizer == "muon" else None,
            "muon_nesterov": (not args.no_nesterov) if args.optimizer == "muon" else None,
            "attn_impl": args.attn_impl,
            "seed": args.seed,
        },
        "optimizer_groups": optimizer.param_group_summary(),
        "flops_act": float(cum_flops_act),
        "flops_tot": float(cum_flops_tot),
        "train_loss_start": train_losses[0],
        "train_loss_end": train_losses[-1],
        "final_val_loss": eval_history[-1]["val_loss"],
        "final_val_ppl": eval_history[-1]["val_ppl"],
        "moe_max_mean_final": moe_ratios_all[-1],
        "moe_max_mean_max": max(moe_ratios_all),
        "sink_abs_mean_final": sink_means_all[-1],
        "peak_hbm_gb": peak_hbm_gb,
        "steady_tok_per_s": steady_tps,
        "stage_steady_tok_per_s": stage_tps,
        "wall_train_seconds": wall_train_s,
        "wall_seconds": wall_s,
        "growth_events": growth_events,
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
        f"val_loss={summary['final_val_loss']:.5f} ppl={summary['final_val_ppl']:.2f} | "
        f"C_act={cum_flops_act:.4e} | steady_tps={steady_tps:.1f} | hbm={peak_hbm_gb:.2f}G | "
        f"moe_final={moe_ratios_all[-1]:.2f} | wall_train={wall_train_s:.1f}s wall={wall_s:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
