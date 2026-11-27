#!/usr/bin/env python3
# sushi-test: tier=tool
"""Oracle for the qwen3_5 (dense Qwen3.8-27B) port, on a TINY random model.

Run from a torch venv that carries the arch (transformers >= 5.20 has
transformers.models.qwen3_5):

  1. `build`  — a random Qwen3_5ForCausalLM at toy geometry, saved in the
     real checkpoint's naming (model.language_model.*, top-level lm_head),
     so the engine loads it verbatim as a dense bf16 source.
  2. `dump`   — the reference forward: full-prefill logits, stepwise-decode
     logits, and the per-layer residual streams (the bisect instrument).

  venv/bin/python tests/qwen35/dump_qwen35_fixtures.py build --out ~/.sushi/runs/qwen35-tiny/attn \
      [--interval 1 --layers 2]   # attention-only variant
  venv/bin/python tests/qwen35/dump_qwen35_fixtures.py dump --hf ~/.sushi/runs/qwen35-tiny/attn \
      --out ~/.sushi/runs/qwen35-tiny/attn-fixture.safetensors [--dtype f32|bf16]
  QWEN35_TEST_MODEL=~/.sushi/runs/qwen35-tiny/attn \
  QWEN35_FIXTURE=~/.sushi/runs/qwen35-tiny/attn-fixture-bf16.safetensors \
      zig build test -Dtest-filter="qwen35 fixture"

The reference is the transformers Qwen3_5 implementation, which the shipped
Qwen3.8-27B checkpoint documents: zero-centered RMSNorms (1 + w), gated full
attention with qk-norm, partial scalar RoPE and a plain sigmoid output gate
(modeling_qwen3_5.py applies `attn_output * sigmoid(gate)` — `output_gate_type`
describes the GDN norm-gate's swish, which RMSNormGated hardcodes as silu),
GatedDeltaNet linear layers, SwiGLU MLPs.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file
from safetensors.torch import save_file as save_torch

REF_DTYPE = torch.bfloat16 if os.environ.get("QWEN35_REF_DTYPE", "f32") == "bf16" else torch.float32

TINY = dict(
    vocab_size=128,
    hidden_size=256,
    num_hidden_layers=8,
    full_attention_interval=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    intermediate_size=512,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_conv_kernel_dim=4,
    mamba_ssm_dtype="float32",
    rms_norm_eps=1e-6,
    hidden_act="silu",
    attn_output_gate=True,
    output_gate_type="swish",
    partial_rotary_factor=0.25,
    rope_parameters={"rope_theta": 10000000.0, "rope_type": "default", "partial_rotary_factor": 0.25,
                     "mrope_section": [3, 3, 2], "mrope_interleaved": True},
    max_position_embeddings=4096,
    bos_token_id=1,
    eos_token_id=1,
    attention_bias=False,
)

T_PREFILL = 14
T_DECODE = 6


def layer_types(layers, interval):
    return ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)]


def make_model(interval=4, layers=8):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    tiny = dict(TINY, num_hidden_layers=layers, full_attention_interval=interval)
    cfg = Qwen3_5TextConfig(**tiny)
    cfg._attn_implementation = "eager"
    torch.manual_seed(7)
    m = Qwen3_5ForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 0.05)
            elif n.endswith("A_log"):
                p.uniform_(-2.0, 0.5)
            elif n.endswith("dt_bias"):
                p.normal_(0, 0.5)
            elif "norm" in n:
                p.normal_(0, 0.2)  # zero-centered norms: gamma = 1 + w
            else:
                p.normal_(0, 0.2)
    return cfg, m


def hf_name(k):
    if k == "lm_head.weight" or k.startswith("model.language_model."):
        return k
    assert k.startswith("model."), k
    return "model.language_model." + k[len("model."):]
def build(out, interval=4, layers=8, zero=None, clone_layer0=False):
    cfg, m = make_model(interval, layers)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if clone_layer0:
        with torch.no_grad():
            params = dict(m.named_parameters())
            for n, p in params.items():
                if ".layers.1." in n:
                    src = n.replace(".layers.1.", ".layers.0.")
                    if src in params:
                        p.copy_(params[src])
    if zero:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if any(z in n for z in zero):
                    p.zero_()
    sd = {}
    for k, v in m.state_dict().items():
        nk = hf_name(k)
        # The engine's mlx_conv1d reads [O, K, I]; HF Conv1d stores [O, 1, K]
        # (the qwen4 pack converter applies the same transpose).
        if nk.endswith("linear_attn.conv1d.weight") and v.dim() == 3:
            v = v.transpose(1, 2).contiguous()
        if v.dtype in (torch.float32, torch.bfloat16, torch.float16):
            v = v.to(torch.bfloat16)
        sd[nk] = v.contiguous()
    save_torch(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model.safetensors" for k in sd}}, indent=2))
    text_cfg = dict(TINY, num_hidden_layers=layers, full_attention_interval=interval)
    text_cfg["model_type"] = "qwen3_5_text"
    text_cfg["layer_types"] = layer_types(layers, interval)
    text_cfg["mtp_num_hidden_layers"] = 0
    text_cfg["dtype"] = "bfloat16"
    full = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "text_config": text_cfg, "tie_word_embeddings": False,
            "transformers_version": "5.23.0"}
    (out / "config.json").write_text(json.dumps(full, indent=2))
    print(f"wrote {len(sd)} tensors to {out}")


def dump(hf, out, ref_dtype=None):
    hf = Path(hf)
    src_cfg = json.loads((hf / "config.json").read_text())["text_config"]
    cfg, m = make_model(src_cfg["full_attention_interval"], src_cfg["num_hidden_layers"])
    index = json.loads((hf / "model.safetensors.index.json").read_text())
    from safetensors.torch import load_file as load_torch
    saved = {}
    for f in sorted(set(index["weight_map"].values())):
        saved.update(load_torch(str(Path(hf) / f)))
    sd = m.state_dict()
    with torch.no_grad():
        for k, v in saved.items():
            tk = k
            if tk.startswith("model.language_model."):
                tk = "model." + tk[len("model.language_model."):]
            if tk not in sd:
                raise SystemExit(f"reference model lacks {tk}")
            t = v
            if tk.endswith("conv1d.weight") and t.dim() == 3:
                t = t.transpose(1, 2)  # saved [O, K, I] back to HF [O, 1, K]
            if t.shape != sd[tk].shape:
                raise SystemExit(f"{tk}: {tuple(t.shape)} vs {tuple(sd[tk].shape)}")
            sd[tk].copy_(t.to(sd[tk].dtype))
    m.load_state_dict(sd)
    m.float().eval()
    if ref_dtype is not None:
        m.to(ref_dtype)

    torch.manual_seed(3)
    ids = torch.randint(2, TINY["vocab_size"], (1, T_PREFILL + T_DECODE))
    with torch.no_grad():
        full = m(input_ids=ids, use_cache=False, output_hidden_states=True)
        logits_full = full.logits[0].float().numpy()
        hs = [h[0].float().numpy() for h in full.hidden_states]
        pre = m(input_ids=ids[:, :T_PREFILL], use_cache=True)
        pkv = pre.past_key_values
        dec = []
        for t in range(T_PREFILL, T_PREFILL + T_DECODE):
            step = m(input_ids=ids[:, t:t + 1], past_key_values=pkv, use_cache=True)
            pkv = step.past_key_values
            dec.append(step.logits[0, -1].float().numpy())
    fixture = {
        "input_ids": ids[0].numpy().astype(np.int32),
        "logits_full": logits_full.astype(np.float32),
        "logits_prefill_last": pre.logits[0, -1].float().numpy().astype(np.float32),
        "logits_decode": np.stack(dec).astype(np.float32),
    }
    for i, h in enumerate(hs):
        fixture[f"stream_{i}"] = h.astype(np.float32)
    save_file(fixture, out)
    print(f"wrote {out} ({len(fixture)} tensors, ref dtype {ref_dtype if ref_dtype is not None else REF_DTYPE})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--interval", type=int, default=4)
    b.add_argument("--layers", type=int, default=8)
    b.add_argument("--zero", nargs="*", default=None, help="zero params whose name contains any of these substrings")
    b.add_argument("--clone-layer0", action="store_true", help="copy layer 0's weights into layer 1")
    d = sub.add_parser("dump")
    d.add_argument("--hf", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--dtype", choices=["f32", "bf16"], default=None)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.out, args.interval, args.layers, args.zero, args.clone_layer0)
    else:
        dt = torch.bfloat16 if args.dtype == "bf16" else (torch.float32 if args.dtype == "f32" else REF_DTYPE)
        dump(args.hf, args.out, dt)


if __name__ == "__main__":
    main()
