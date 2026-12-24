#!/usr/bin/env python3
"""Verification suite for single-NPU trainable InfiX-V1."""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from transformers import AutoModelForCausalLM, AutoTokenizer


def cast_infix_model_dtype(model: torch.nn.Module, dtype: torch.dtype = torch.bfloat16) -> None:
    model.to(dtype=dtype)
    for name, param in model.named_parameters():
        if (
            name.endswith(".moe.gate.weight")
            or name.endswith(".moe.router_bias")
            or name.endswith(".self_attn.softmax_offset")
        ):
            param.data = param.data.to(torch.float32)


def test_hf_load_and_generate(model_dir: str, device: torch.device):
    print("=== Test 1: HF Load + Tokenizer + Generate ===")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
        attn_implementation="npu_fusion_attention",
        dtype=torch.bfloat16,
    )
    print(
        f"Raw from_pretrained dtypes: "
        f"gate={model.model.layers[1].moe.gate.weight.dtype}, "
        f"router_bias={model.model.layers[1].moe.router_bias.dtype}, "
        f"softmax_offset={model.model.layers[0].self_attn.softmax_offset.dtype}"
    )
    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device).eval()

    inputs = tok("The capital of France is", return_tensors="pt")
    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    print(f"Generate OK: {tok.decode(out[0], skip_special_tokens=True)!r}")
    return model


def test_architecture_audit(model):
    print("=== Test 2: Architecture Audit ===")
    cfg = model.config
    expected_types = [
        "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
        "full_attention", "full_attention",
    ]
    assert cfg.num_hidden_layers == 10
    assert cfg.layer_types == expected_types
    assert not cfg.tie_word_embeddings
    assert model.model.embed_tokens.weight.data_ptr() != model.lm_head.weight.data_ptr()
    assert cfg.sliding_window == 512 and cfg.qk_layernorm and cfg.softmax_type == "learnable"
    assert cfg.scoring_func == "sigmoid" and cfg.norm_topk_prob and cfg.routed_scaling_factor == 2.0
    assert cfg.use_moe_router_bias and cfg.need_fp32_gate

    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        assert attn.rotary_emb.rotary_dim == 64
        assert attn.softmax_offset is not None and attn.softmax_offset.dtype == torch.float32
        if expected_types[i] == "full_attention":
            assert not attn.is_sliding and attn.head_dim == 128 and attn.v_head_dim == 128
            assert attn.rotary_emb.rope_theta == 10000000.0
        else:
            assert attn.is_sliding and attn.head_dim == 192 and attn.v_head_dim == 128
            assert attn.rotary_emb.rope_theta == 50000.0 and attn.sliding_window == 512
        if i == 0:
            assert not layer.is_moe_layer
        else:
            assert layer.is_moe_layer and layer.moe.gate.weight.dtype == torch.float32
            assert layer.moe.router_bias.dtype == torch.float32 and not layer.moe.router_bias.requires_grad
            assert layer.moe.limit == (16.0 if i >= 7 else 0.0)
            assert layer.share_expert.limit == (16.0 if i == 9 else 0.0)
    print("PASS: All 10 layers match InfiX-V1 architectural invariants.")


def test_fused_vs_eager_parity(model, device: torch.device):
    torch.manual_seed(123)
    B, S = 1, 640
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.softmax_offset.copy_(torch.randn_like(layer.self_attn.softmax_offset) * 0.5)
            if layer.is_moe_layer:
                layer.moe.router_bias.copy_(torch.randn_like(layer.moe.router_bias) * 0.1)
    model.train()

    print("=== Test 3a: Single-Layer Isolated Parity (S=640 > window=512) ===")
    pos_ids = torch.arange(S, device=device).unsqueeze(0)
    idx_ar = torch.arange(S, device=device)
    causal_bool = idx_ar[None, :] <= idx_ar[:, None]
    swa_bool = causal_bool & ((idx_ar[:, None] - idx_ar[None, :]) < model.config.sliding_window)

    for idx in (4, 7, 9):
        layer = model.model.layers[idx]
        x0 = torch.randn(B, S, model.config.hidden_size, dtype=torch.bfloat16, device=device)
        dy = torch.randn_like(x0)
        mask_eager = (swa_bool if layer.attention_type == "sliding_attention" else causal_bool)[None, None]

        def run_attn(impl: str, mask):
            model.zero_grad(set_to_none=True)
            model.config._attn_implementation = impl
            x = x0.detach().clone().requires_grad_(True)
            y, _ = layer.self_attn(x, attention_mask=mask, position_ids=pos_ids)
            (y.float() * dy.float()).sum().backward()
            torch.npu.synchronize(device)
            return y.float().detach().clone(), layer.self_attn.q_proj.weight.grad.float().clone(), layer.self_attn.softmax_offset.grad.float().clone()

        ya_f, gq_f, gs_f = run_attn("npu_fusion_attention", None)
        ya_e, gq_e, gs_e = run_attn("eager", mask_eager)

        def run_moe(use_npu: bool):
            model.zero_grad(set_to_none=True)
            layer.moe.use_npu_moe = use_npu
            x = x0.detach().clone().requires_grad_(True)
            y = layer.moe(x)
            (y.float() * dy.float()).sum().backward()
            torch.npu.synchronize(device)
            return y.float().detach().clone(), layer.moe.last_expert_counts.clone(), layer.moe.gate.weight.grad.float().clone(), layer.moe.gate_proj.weight.grad.float().clone()

        ym_f, cm_f, gg_f, gp_f = run_moe(True)
        ym_e, cm_e, gg_e, gp_e = run_moe(False)
        cd = int((cm_f - cm_e).abs().sum().item())
        vals = {
            "attn_out": F.cosine_similarity(ya_f.flatten(), ya_e.flatten(), dim=0).item(),
            "q_grad": F.cosine_similarity(gq_f.flatten(), gq_e.flatten(), dim=0).item(),
            "sink_grad": F.cosine_similarity(gs_f.flatten(), gs_e.flatten(), dim=0).item(),
            "moe_out": F.cosine_similarity(ym_f.flatten(), ym_e.flatten(), dim=0).item(),
            "gate_grad": F.cosine_similarity(gg_f.flatten(), gg_e.flatten(), dim=0).item(),
            "gp_grad": F.cosine_similarity(gp_f.flatten(), gp_e.flatten(), dim=0).item(),
        }
        print(f"  L{idx}: cnt_diff={cd} " + " ".join(f"{k}={v:.6f}" for k, v in vals.items()))
        assert cd == 0 and all(v > 0.999 for v in vals.values())

    print("=== Test 3b: End-to-End 10-Layer Parity (S=640 > window=512) ===")
    input_ids = torch.randint(0, model.config.vocab_size, (B, S), device=device)

    def run_mode(attn_impl: str, use_npu_moe: bool):
        model.zero_grad(set_to_none=True)
        model.config._attn_implementation = attn_impl
        for layer in model.model.layers:
            if layer.is_moe_layer:
                layer.moe.use_npu_moe = use_npu_moe
        out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        out.loss.backward()
        torch.npu.synchronize(device)
        counts = [layer.moe.last_expert_counts.clone() for layer in model.model.layers if layer.is_moe_layer]
        grads = {
            f"L{i}.{n}": t.grad.float().clone()
            for i in (4, 7, 9)
            for n, t in [
                ("q_proj", model.model.layers[i].self_attn.q_proj.weight),
                ("softmax_offset", model.model.layers[i].self_attn.softmax_offset),
                ("gate", model.model.layers[i].moe.gate.weight),
                ("moe.gate_proj", model.model.layers[i].moe.gate_proj.weight),
                ("share.gate_proj", model.model.layers[i].share_expert.gate_proj.weight),
            ]
        }
        return out.logits.float().detach().clone(), out.loss.item(), counts, grads

    lf, loss_f, cf, gf = run_mode("npu_fusion_attention", True)
    le, loss_e, ce, ge = run_mode("eager", False)
    logits_cos = F.cosine_similarity(lf.flatten(), le.flatten(), dim=0).item()
    print(f"loss_fused={loss_f:.6f} loss_eager={loss_e:.6f} diff={abs(loss_f-loss_e):.6f} logits_cos={logits_cos:.6f}")
    print(f"Routing count L1-diff (L1..L9): {[int((a - b).abs().sum().item()) for a, b in zip(cf, ce)]}")
    assert logits_cos > 0.999 and abs(loss_f - loss_e) < 0.02
    for k in gf:
        cos = F.cosine_similarity(gf[k].flatten(), ge[k].flatten(), dim=0).item()
        thresh = 0.95 if (".gate" in k and ".share." not in k) else 0.99
        print(f"  {k:22s}: cos={cos:.6f} (thresh={thresh:.2f})")
        assert cos > thresh
    print("PASS: All verification tests succeeded!")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default="/workspace/infix-v1-train/ckpt-mini-1.9b")
    args = p.parse_args()
    dev = torch.device("npu:0")
    model = test_hf_load_and_generate(args.model_dir, dev)
    test_architecture_audit(model)
    test_fused_vs_eager_parity(model, dev)


if __name__ == "__main__":
    main()
