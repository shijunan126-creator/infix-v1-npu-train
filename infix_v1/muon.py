"""Hybrid Muon (Newton-Schulz 5-step) + AdamW optimizer for InfiX-V1 (single-NPU).

Follows the Moonlight / InfiX-V1 Muon convention:
  - Muon on 2D hidden linear matrices (attention q/k/v/o, dense MLP, shared expert)
    and 3D routed MoE expert tensors [E, out, in] (batched Newton-Schulz in BF16).
  - RMS-matched update scaling: 0.2 * sqrt(max(m, n)) so LR and weight decay match AdamW.
  - FP32 master-weight AdamW on embeddings, lm_head, FP32 router gates, 1D norms, and sinks.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


def is_muon_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim not in (2, 3):
        return False
    if "embed_tokens" in name or "lm_head" in name or name.endswith(".moe.gate.weight"):
        return False
    if ".mhc_" in name:
        return False
    if "engram" in name and ("table" in name or "conv" in name or "norm" in name):
        return False
    if "loop_" in name:
        return False
    if ".canon_" in name or "attn_res" in name or "vres_logit" in name:
        return False
    if ".g_proj." in name and param.shape[0] <= 32:
        return False
    return True


def _no_weight_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2 or "norm" in name or "softmax_offset" in name or "bias" in name:
        return True
    if ".mhc_" in name and ("alpha" in name or "b_" in name):
        return True
    if "engram" in name and "table" in name:
        return True
    if "loop_" in name:
        return True
    if ".canon_" in name or "attn_res" in name or "vres_logit" in name:
        return True
    return False


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization for 2D [m, n] or batched 3D [E, m, n] tensors."""
    assert G.ndim in (2, 3), f"Expected 2D or 3D tensor, got shape {tuple(G.shape)}"
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.to(torch.bfloat16)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.transpose(-2, -1)

    # Normalize each matrix by its Frobenius norm (computed in FP32 to avoid BF16 underflow/overflow).
    norm = X.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7).to(torch.bfloat16)
    X = X / norm

    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.transpose(-2, -1)
    return X.float()


class BF16MasterMuon:
    """Hybrid Muon (hidden 2D/3D matrices) + AdamW (embed/head/gate/1D) with FP32 master weights."""

    def __init__(
        self,
        named_params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
        lr_mult: float = 1.0,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.ns_steps = int(ns_steps)
        self.nesterov = bool(nesterov)
        self.lr_mult = float(lr_mult)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count = 0

        self.muon_entries: list[tuple[str, nn.Parameter, torch.Tensor, torch.Tensor, float]] = []
        self.adamw_entries: list[tuple[str, nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, float]] = []

        for name, p in named_params:
            if not p.requires_grad:
                continue
            master = p.detach().float().clone()
            master.requires_grad = False
            wd = 0.0 if _no_weight_decay(name, p) else self.weight_decay
            if is_muon_param(name, p):
                buf = torch.zeros_like(master)
                self.muon_entries.append((name, p, master, buf, wd))
            else:
                m = torch.zeros_like(master)
                v = torch.zeros_like(master)
                self.adamw_entries.append((name, p, master, m, v, wd))

    def param_group_summary(self) -> dict[str, Any]:
        muon_numel = sum(p.numel() for _, p, _, _, _ in self.muon_entries)
        adamw_numel = sum(p.numel() for _, p, _, _, _, _ in self.adamw_entries)
        return {
            "optimizer": "muon",
            "muon_tensors": len(self.muon_entries),
            "muon_params": int(muon_numel),
            "adamw_tensors": len(self.adamw_entries),
            "adamw_params": int(adamw_numel),
            "adamw_names_sample": [n for n, _, _, _, _, _ in self.adamw_entries[:8]],
            "momentum": self.momentum,
            "ns_steps": self.ns_steps,
            "nesterov": self.nesterov,
            "lr_mult": self.lr_mult,
        }

    def export_state_by_name(self) -> dict[str, tuple]:
        state: dict[str, tuple] = {}
        for name, _, master, buf, _ in self.muon_entries:
            state[name] = ("muon", master, buf)
        for name, _, master, m, v, _ in self.adamw_entries:
            state[name] = ("adamw", master, m, v)
        return state

    def clone_from_migrated_state(
        self,
        named_params,
        migrated_state: dict[str, tuple],
        step_count: int,
    ) -> "BF16MasterMuon":
        obj = self.__class__.__new__(self.__class__)
        obj.lr = self.lr
        obj.momentum = self.momentum
        obj.ns_steps = self.ns_steps
        obj.nesterov = self.nesterov
        obj.lr_mult = self.lr_mult
        obj.beta1 = self.beta1
        obj.beta2 = self.beta2
        obj.eps = self.eps
        obj.weight_decay = self.weight_decay
        obj.step_count = int(step_count)
        obj.muon_entries = []
        obj.adamw_entries = []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            item = migrated_state[name]
            wd = 0.0 if _no_weight_decay(name, p) else obj.weight_decay
            if item[0] == "muon":
                _, master, buf = item
                master.requires_grad = False
                obj.muon_entries.append((name, p, master, buf, wd))
            else:
                _, master, m, v = item
                master.requires_grad = False
                obj.adamw_entries.append((name, p, master, m, v, wd))
        return obj

    @torch.no_grad()
    def expand_param_dim0(
        self,
        name: str,
        new_param: nn.Parameter,
        src_indices: torch.Tensor,
    ) -> None:
        for idx, (ename, old_p, old_master, old_buf, wd) in enumerate(self.muon_entries):
            if ename == name:
                old_n = old_p.shape[0]
                add_n = src_indices.shape[0]
                new_shape = (old_n + add_n, *old_p.shape[1:])
                new_master = new_param.detach().float().clone()
                new_master[:old_n].copy_(old_master)
                new_buf = torch.zeros(new_shape, dtype=old_buf.dtype, device=old_buf.device)
                new_buf[:old_n].copy_(old_buf)
                self.muon_entries[idx] = (name, new_param, new_master, new_buf, wd)
                return

        for idx, (ename, old_p, old_master, old_m, old_v, wd) in enumerate(self.adamw_entries):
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
                self.adamw_entries[idx] = (name, new_param, new_master, new_m, new_v, wd)
                return

        raise KeyError(f"Parameter {name!r} not found in BF16MasterMuon")

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> float:
        dev = self.muon_entries[0][1].device if self.muon_entries else self.adamw_entries[0][1].device
        total_sq = torch.zeros((), dtype=torch.float32, device=dev)
        for _, p, _, _, _ in self.muon_entries:
            if p.grad is not None:
                g = p.grad.float()
                total_sq += (g * g).sum()
        for _, p, _, _, _, _ in self.adamw_entries:
            if p.grad is not None:
                g = p.grad.float()
                total_sq += (g * g).sum()
        total_norm = torch.sqrt(total_sq).item()
        if max_norm > 0.0 and total_norm > max_norm:
            coef = max_norm / (total_norm + 1e-6)
            for _, p, _, _, _ in self.muon_entries:
                if p.grad is not None:
                    p.grad.mul_(coef)
            for _, p, _, _, _, _ in self.adamw_entries:
                if p.grad is not None:
                    p.grad.mul_(coef)
        return total_norm

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        lr = self.lr
        lr_muon = lr * self.lr_mult
        mu = self.momentum
        ns_steps = self.ns_steps
        nesterov = self.nesterov

        # 1. Muon updates on 2D/3D hidden matrices
        for _, p, master, buf, wd in self.muon_entries:
            if p.grad is None:
                continue
            g = p.grad.float()
            if wd != 0.0:
                master.mul_(1.0 - lr_muon * wd)
            buf.mul_(mu).add_(g)
            update_in = g.add(buf, alpha=mu) if nesterov else buf
            u = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
            rms_scale = 0.2 * math.sqrt(max(master.shape[-2], master.shape[-1]))
            master.add_(u, alpha=-lr_muon * rms_scale)
            p.data.copy_(master.to(p.dtype))

        # 2. AdamW updates on embeddings, lm_head, router gates, norms, and sinks
        b1, b2, eps = self.beta1, self.beta2, self.eps
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        step_size = lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for _, p, master, m, v, wd in self.adamw_entries:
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
        for _, p, _, _, _ in self.muon_entries:
            p.grad = None
        for _, p, _, _, _, _ in self.adamw_entries:
            p.grad = None
