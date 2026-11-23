# Architecture: Inkling-2-Mini (`inkling2_loop`)

## The model

Inkling-2-Mini (Thinking Machines) is a 24-layer looped trunk: relative-position attention with a
short key/value convolution, a 3-pass looped core (layers 6..18 re-visited with learned controllers
and cross-pass messages), attention-residual query mixes, and 128 routed experts per layer stored as
EXL3 trellis banks. The official checkpoint ships mixed precision (NVFP4 on layers 0-19, MXFP8 on
20-23), a standalone `mtp.safetensors` sidecar (3-layer Markov-headed drafter), and a 23-layer PE
vision tower. Reference graph: llama.cpp `src/models/inkling2.cpp` (PR #32695, local checkout
`/Users/johnny/repos/ai/llamacpp`); the vLLM copy is `vllm/models/inkling2/nvidia/dspark.py`.

Text-only bring-up is what this document describes; vision and convert are separate phases (see
"Not done").

### Geometry (from `src/fixtures/model-configs/inkling2_loop.json`)

| | |
|---|---|
| layers / hidden / vocab | 24 / 2304 / 201024 (unpadded 200058) |
| attention heads | 24 q, 8 kv, head_dim 128 |
| relative position | d_rel 16, extent 1024, log scaling floor 8192 alpha 0.1 |
| local (SWA) layers | `local_layer_ids` = all but 5, 11, 17, 23; window 1024 |
| short conv | `sconv_kernel_size` 4 on k/v (and attn/mlp stream convs) |
| loop | `core_start` 6, `core_end` 18, `num_passes` 3, `gate_rank` 64, fixed |
| attn_res | `n_layers_per_attn_res_block` 6, values normalized |
| experts | 128 routed, top-8, 0 shared, intermediate 1152 |
| MoE knobs | gate softcap 4.0, up softcap 25.0, route_scale 8.0, gate bias on selection |
| logits | final_logit_softcapping 30.0 |
| norms | rms eps 1e-6, value norm without gamma |
| clips | qk L2 22.627416997969522, rel L2 8.0 |

## Code map

| File | Role |
|---|---|
| `src/inkling2/arch.zig` | registry face: facts, pack layout (`model.llm`), MoE routing seam, dispatch |
| `inkling2_config.zig` | `parseFamily`: text/loop/mtp/vision config + quantization stamp |
| `inkling2_chat.zig` | chat template rendering (thinking by default) |
| `inkling2_load.zig` | dense-shard walk, expert stacking, MTP sidecar, resident bill |
| `inkling2_engine.zig` | `initInkling2` / `bindInkling2Layers`: binds every weight, log line |
| `inkling2_state.zig` | `State.Layer` per real layer (all f32, pre-transposed at bind) |
| `inkling2_attention.zig` | `relAttention`: relpos table, sink row, SWA/full band, softmax scale |
| `inkling2_forward.zig` | `forwardInkling2With`: the whole visit (loop, attn_res, MoE, head) |
| `inkling2_mtp.zig` / `inkling2_drafter.zig` | step-7 MTP head, KV cache, markov step, drafter prong |
| `inkling2_bill.zig`, `inkling2_sched.zig`, `inkling2_prefix.zig`, `inkling2_flags.zig` | billing/scheduling/prefix/flag slots |
| `inkling2_media.zig` | vision stub (step 8) |
| shared: `src/mtp_round.zig`, `src/ssm_cache.zig`, `src/moe_router.zig` | pinned MTP round driver, conv/ring cache entries, sigmoid-bias router |

## Trunk rules

### Attention

Each real layer is either **local** (SWA, 20 layers: everything except 5, 11, 17, 23) or **full**
(4 layers, one per attn_res block). The split changes which input norms exist: local layers norm the
three attention inputs with `attn_norm` (one shared norm, three separate norms when a loop message
is present), full layers norm q/k/v individually (`q/k/v_input_norm`).

- Projections: `wq_du` [2304,3072], `wk_dv`/`wv_dv` [2304,1024], `wo_ud` [3072,2304]; all bound
  pre-transposed, compute in f32.
- Relative position: `rel_proj` [16,1024] builds the (S, extent+1) bias table — the extra column is
  the out-of-range slot the reference zero-pads into, so `−t` lands on it. `relAttention`
  owns the whole fold: sink zero row appended last, distance `d = r + n − S − i` clamped
  [0, extent], causal `i ≤ r + n − S`, band `i ≥ r + n − S − window + 1` on local layers, and the
  softmax scale `(qk + bias)/sqrt(head_dim)` (the ggml `soft_max` kernel applies scale to
  `qk + kq_b` + mask). The forward applies none of this itself.
- Gate and value: `gate_attn` [2304,3072] gates the attention output; the value path uses a
  gamma-less value norm (`use_value_norm_no_gamma`), with per-head `q_scale`/`rel_scale` and a
  learned `sink_proj` [2304,24] zero row.
- Short convolution: `k_conv`/`v_conv` taps [4, C] f32 run over the k/v stream (kernel 4); the
  per-layer ring entry holds the last window as `[3, 6656]` f32 (k+v+attn-post+mlp-post rows),
  initialized from `hist_zeros` on a cold cache.

### The looped core

Layers 6..18 run three times per forward (`num_passes` 3). Visits are already expanded by the
scheduler (`passOf` replaces `pass`); the forward keeps prelude state and restarts it on pass ≥ 2:

- **mix(bank, bank_last, query)** — the shared primitive (also used by attn_res): concat the
  saved block states in reverse push order, one RMS norm over the last axis (no gamma), score
  `states @ queryᵀ / sqrt(2304)`, softmax over the state axis, weighted sum back.
- **Cross-pass messages**: row pair `2·(real − core_start)` of `cross_q`/`cross_kv_q` produce
  `m_attn` (attn, mlp rows) and `m_kv` (k, v rows) mixed from the pass-1 bank.
- **control(cur, message, module)**: `h = rmsNorm([cur; message])` → `down[module]` (4608→64) →
  `gain = tanh(h·gain_w)`, `forget = tanh(h·forget_w)` → `(1−forget)·cur + gain·message`.
  Modules 0/1/2 (attn q, k, v) are applied to the attention inputs before their norms on core
  visits of pass ≥ 2; module 3 (mlp) is applied to the FFN input after the attn_res mix.
- Controllers exist for real layers 6..17 only (12 layers × 4 modules).

### attn_res

Every real layer > 0 mixes the visit's state bank with a learned query before its inputs:
`attn_res.attn_queries.{0..22}` maps entry N to real layer N+1 (one row on local layers, three
— q, k, v — on full layers). The FFN input is likewise mixed with its own `mlp_query` row. Before
the final norm, the stream is mixed once more with the top-level `output_query`. All queries bind
as-stored f32.

### Routed experts

- Routing: sigmoid scores in f32 end to end (`moe_scores_f32`), gate bias on selection only,
  weights renormalized over the picked 8 and scaled by `route_scale` 8.0. The fused
  `.sigmoid_bias` top-k kernel is used when the geometry fits; otherwise the composed chain in
  `src/moe_router.zig` (`sigmoidBiasRoutingChain`). The dense router is widened to f32 once at
  load (`moe.widensRouter`).
- Per expert: gate/up pre-activations pass their softcaps (4.0 / 25.0), then the EXL3 trellis
  decode (U16 `[E, in/16, out/16, n]`, F16 suh/svh with the mcg multiplier folded into suh,
  codebook mcg, n=64 window w16 — the serving decode defaults `expert_quant_rate.n = 64` /
  `expert_quant_window = .w16`, so converted banks must be produced with `--experts-k 4
  --window 16`). Decode runs through the SITU fused kernel on the decode path (rows == 1).
- FFN chain per visit: attn_res mlp mix → control(messages[3]) → ffn_norm → MoE → ffn_post conv →
  `cur = ffn_inp + cur` residual.

### Logits

`cur` → final RMS norm → `lmHeadProject` → logit softcap 30.0 → slice to `unpadded_vocab`
(200058). `skip_lm_head` returns the mixed+normed stream for drafter/tap use.

## What loads

`inkling2_load`'s `weightShards` walk accepts every layout the arch reads: the EXL3 pack's
`dense-*` trunk, the converted pack's `model-trunk-*` plus its pre-stacked `layer-*` banks, and
the encoder's staged single-layer source (`trunk`/`experts`/`globals.safetensors`). keeps()
filters trunk keys under `model.llm.*` (minus the routed leaves), the EXL3 pack's
`exl3-layer-NN.safetensors` leaves stack into `switch_mlp` at load (`stackLayerExperts`, gated on
`quantization_config.format == "inkling2-mini-exl3-v1"`), and `residentLoadBytes` bills the same
set — a converted pack's `(weight, scales, biases)` triples bill as the bf16 matrix their
dequantization leaves resident. `initInkling2` materializes those triples (`materializeAffine`,
presence-gated on the `.scales` sibling) before any bind, and the `mtp.safetensors` sidecar is
read separately, only when the resolved `mtp_override` keeps it (`skips_mtp_weights_when_off`
drops its bytes from map and bill under `--no-mtp`).

## MTP (step 7)

The pack's sidecar is a served head: 3 layers, hidden 2304, block_size 8, `markov_rank` 256
(`rnn_hidden`), local layers {0, 2}, window 1024, target taps [5, 23, 41, 48] into the trunk.
`inkling2_mtp.zig` binds the head, its KV cache, warmup, and the markov step/context/gate/fold;
`inkling2_drafter.zig` exposes it as a `.mtp` prong (cache, forward, appendHistory, draftSelect);
`src/mtp_round.zig` runs the pinned verify/accept/rollback round shared with qwen4/mimo. Feature
taps are captured per visit as `[1, rows, 4·2304]` (concatenation of the four tap points) into the
spec-conv input slot. Serve flags: `--mtp` / `--no-mtp` (forced on when the head ships).

## Vision tower

A 23-layer PE transformer over patch-20 grids, merge-2 into the text hidden: `inkling2_vision.zig`
binds all 422 `model.visual.*` keys across both dense shards (shape-guarded — a wrong pack fails
at load) and runs the reference graph — patchify in the linear's input order, position embeddings
resized in-graph to the actual grid (ggml half-pixel bilinear, identity at the shipped 32×32), CLS
concat, `ln_pre`, axial 2-D RoPE (θ=10000) over the blocks with `ls` gamma residuals and exact
GELU, drop CLS, the 2×2 merge as a plain reshape (consecutive rows are one merge block in the
processor's order), `proj_in → GELU → proj_out → [1, N/4, 2304]`. The processor
(`inkling2_media.zig`) pads to a multiple of 40 without ever upscaling and normalizes mean/std
0.5 with the padded area at the reference's −128.5/127.5. The template pads one image part with
`<|unused_200054|>` (id 200054, `image_token_id` stamped when `vision_config` ships); the tower's
rows enter the RAW embedding stream before the embed norm through the shared
`applyVisionEmbeddingsWith` (`inkling2_forward.zig`), the splice every other arch uses. Images
only — no video. The `qv_*` geometry the encode bill and tower-fit check read is stamped from
`vision_config` in `parseFamily`.

## Oracle and fixtures

- `src/fixtures/model-configs/inkling2_loop.json` — full config (serving fixture).
- `src/inkling2/arch_tests.zig` — dispatch and config-fact assertions.
- Contracts (session artifacts): `local://inkling2-wire-fixes.md` (attention wiring),
  `local://inkling2-loop-contract.md`, `local://inkling2-attnres-contract.md`,
  `local://inkling2-moe-contract.md`, `local://inkling2-mtp-contract.md`,
  `local://inkling2-vision-contract.md` (step 8).
- Gates: `zig build test-build -Dtest-filter=inkling2 && ./zig-out/tests/test-rest` (23/23), then
  the full `zig build test-build`.

## Packs on this box

- Official source: `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/6e7c8248…/`
  (mixed NVFP4/MXFP8, one 19.5 GB shard + `mtp.safetensors`).
- Served pack: `~/.sushi/models/grant-ai/Inkling-2-Mini-EXL3-4bpw` (dense-* trunk + exl3-layer-NN
  banks, 16.15 GB; model-settings.json pins ctx 120000, kv 4, mtp on, vision off).

## Not done

- **Convert** (step 9): encoder-side inkling2 support and the converted-pack load path both
  landed; a real convert run of the official mixed-precision source is in progress, with
  serve + kld verification and the encoder batch's commit to follow.
- **KLD/quality tooling**: `inkling2_kld.zig` is a stub; the numeric comparison against a
  reference model is step 11.
