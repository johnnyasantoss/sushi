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

#### Numerics contract (proven 2026-11-24 against the reference)

The softmax input is `qk/sqrt(head_dim) + bias` — the relative-position bias enters **unscaled**,
and the attention-sink column's logit is exactly **0** (its K/V row is the appended zero row). The
`(qk + bias)/sqrt(head_dim)` form — inherited from the PR-era contract text, which claimed the
reference's soft_max does `scale*(qk+kq_b)` — dilutes the bias by `sqrt(128) ≈ 11.3`, neutralizes
the table's key suppression, pins attention to old prompt keys, and was **the** garbage-output root
cause. Offline reconstruction from our own stage dumps: correct form sums to 357.7 against the
reference's `kqv_out-0` sum of 356.36 (0.4% = quant noise); the wrong form gives 815/852 (230%
off). The unit test's naive reference encodes the same semantics.

Verified element-wise against `llama-eval-callback`'s dump of the Q8_0 artifact:

| stage | ours vs reference | note |
|---|---|---|
| `Qcur-0` (post-clip Q) | 216/216 samples, median abs 0.0027 | head mapping `j = h*3+s`, row slice `x = 3*t+s` (blocked) |
| `Kcur-0` | identity mapping, median 0.0037 | kv-head axis direct |
| `Vcur-0` | kv-head `j//3` | value-normed, sums match 0.7% |
| rel-bias table (pre-gather) | exact: −5,252,503 vs −5,253,102 (sums) | `tbl == node_67` |
| used-bias pairing (bias+mask node) | median 0.0083 under `x=3t+s, d=t−i` | alternatives score 0.9–3.3 |
| `attn0` (attention output) | **was** 815 vs 356 → fixed to ≈357 | the divergence this contract names |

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

### Split-verify: the byte-equality contract (added 2026-11-24)

Speculative output must equal `enable_mtp:false` decode bit-for-bit, and a wide (rows>1) verify
forward **cannot** provide that: MLX GEMM rounding is shape-dependent — measured `last_out` row0
drift of **0.113 off a bit-equal state**, growing through the loop's bf16 boundary crossings until
it flipped top1/top2 at off39 (first divergence at pos40/token15, straddling the think-penalty
margin). The fix is a **split verify**: a marked spec-verify block runs each gate row as its own
rows=1 decode tick (`Ctx.verify_rows` + `setVerifyRows` in `inkling2_state.zig:205-220`, called
from `mtp_round.zig:1610`; the split branch + `splitVerifyRows` in `inkling2_forward.zig:333-393`
slices `token_ids` row-by-row, re-enters the forward, and re-assembles `[1,T,V]` logits and tap
rows), and the rollback capture **accumulates** across split rows so `ssmRollbackFromCapture`
slices serial's own window values — which also dissolves the earlier2.9e-6 `win` drift (that drift
was capture *content* computed at rows=2, not slice math; `ssm_cache.zig:648-661` was always
correct). Post-fix evidence: 33 committed-row pairs with logits row0 **bit-equal** to the serial
tick, wide forwards only at warmup+prefill, `proof.sh` prints `ok: byte-identical` with the
default think-penalty armed (127 markers) AND at `think_penalty=0`.

The gate-vs-sampler axis is dead after the split: `verifyArgmax` runs **after**
`thinkShiftRows`+`penaltyShiftRows` (`mtp_round.zig:1639-1640`), so it compares exactly the
shifted+suppressed logits serial's greedy draw argmaxes (the dsv41 round's `probsAllPositions`
pattern, `dsv41_serving.zig:283-292`, is the stochastic twin).

Acceptance after the split: **0.04/round, 3.2–3.6% per-token** (`per_draft_pct` IS per-token —
accepts/drafted; avg 1.33 drafts/round, NOT 8-token blocks) — which resolved the open TAPS lead:
the `hidden_states[visit+1]` contract comment at `inkling2_forward.zig:405-415` was the
misleading artifact — vLLM reads `target_layer_ids [5,23,41]` as the AttnRes partial **entering**
each visit, so the stash moved to `v + 1 == ids[ti]` (capturing after visits 4/22/40; the `48`
sentinel stays `final`). Taps feed the drafter only, so equality was A/B-proven (proof
`ok: byte-identical` with the edit), and acceptance went **3.6% → 16.1% per-token (4.5×),
0.04 → 0.23 per-round (5.75×), accepts 1 → 9**, with the adaptive gate no longer disabling MTP
mid-run (`runtime_disabled=false`). Still below the engine test's ≥0.5/round floor — the
draft-quality tail remains the repo's next bar. Lesson: when port docs disagree with the
reference stack, resolve by an **equality-gated A/B measurement** (drafts are equality-neutral
with an exact gate — one build + one proof run), not by re-reading conventions.

### Effort-dependent quality (measured 2026-11-24)

At the default effort (face folds to xhigh → digit **0.99**, one token different from the
references' absent-effort **0.9**) some prompts derail: the canonical France question forks at a
soft token5 (':' vs ' a' — rows=1-vs-batched MLX GEMM shape-dependence,10/600 positions where the
capture's argmax differs from the serve's) into the Eiffel-Tower hallucination and a re-read loop
that never closes (ser600: finish=length,0 channel-closes in600; best-ever `end_message` rank14),
while the batched capture route and both references answer at the same digit (Q8@0.99 rlen252
stop; omlx@0.9 rlen265), our pack answers at0.9 (closes by72 despite the pos18 flip), and low
answers both sides (ours rlen218 vs oracle rlen221, near-identical reasoning). Evidence: `/tmp/ink2/{ser600,ser260,code2,q8fr,q8code,sushi_low,oracle_low,oracle600}.json`,
`/tmp/kld_orac2` (40-token trajectory, ranks ≤4 everywhere), `/tmp/oracle_traj_top5.json`.
**Diagnosis RESOLVED (agent EffortQuality, full report in the plan's Session-learnings):** no
forward bug — the pos18 flip is pack precision (Q8 agrees with omlx within0.02–0.16 nats at every
probed position; ours reverses Answer/Need by Δ−2.00 nats only there; sharp positions match,
sweep9/9), the non-termination is a rows=1-serve GEMM-fork attractor at token5 (channel-close
tokens unreachable: `end_message` best rank14, gap≥7.62 nats, teacher-forced on the serve's own
path), and the digit difference (0.99 vs0.9) is what puts our default prompt on the fork-prone
route — the batched capture route answers at the SAME0.99. Interim workaround: `reasoning_effort:
"low"`. **RESOLVED by user decision (2026-11-24): the default now renders0.9** — the face serves
{low, medium, high, xhigh} with `default = .high` (word high → digit0.9, byte-identical to the
references' absent-effort render; `inkling2_chat.zig:13-25`); the dashboard preview map carries
all four digits. Acceptance for the change: settings filter93/0, inkling223/23, lint PASS, proof
byte-identical. **Caveat (measured after the change): the serve still does NOT answer the exact
France QUESTION at any digit** — run1==run2 byte-identical Eiffel-Tower loops (rlen1255) — the
"answers by72 at0.9" evidence was the BATCHED CAPTURE route, not the rows=1 serve; only the
capture/reference routes and the rephrasings/sky/low paths answer. The rows=1-serve vs
capture-route rounding difference (10/600 positions) remains the open quality gap; the digit fix
buys prompt parity with the references, not a serve-path answer for this prompt.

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

## Reference stack & diagnostics (how to re-verify)

- **llama.cpp**: repo `/Users/johnny/repos/ai/llamacpp` (remote is `upstream`, NOT `origin`). PR
  #32695's checkout (`build-pr-32695/`) is BEHIND — upstream/master has the merged looped arch
  (`LLM_ARCH_INKLING2_LOOP`, `src/models/inkling2-loop.cpp`). Built in the git worktree
  `/Users/johnny/repos/ai/llamacpp-master` (cmake; ships `llama-server` and `llama-eval-callback` —
  the PR build dir has neither).
- **Artifact**: `ggml-org/Inkling-2-Mini-GGUF` Q8_0 at `/tmp/inkling2-gguf/` (26.5 GB) — arch
  `inkling2_loop`, the converter lineage shared with lmstudio-community (metadata
  `loop.start/end/count`; tensors `blk.N.loop_{q,k,v,ffn}_ctrl_*` and per-layer
  `loop_msg_query[2304,4]` with cols (q,k,v,ffn)). HF/our-pack storage differs (two globals
  `middle_cycle_cross_pass_*`, blocked row `2i` pairs) but the two are semantically equal: the HF
  snapshot and the grant pack are byte-identical (cos 1.0, max diff 0.0), and our blocked indexing
  matches the mlx-serve oracle's release path exactly (`plugin.zig:770-774`:
  `reshape(core,2,hidden)` row pairs, concat [q | kv | mlp]). The ggml-org GGUF's `loop_msg_query`
  columns match NO HF row (max cos 0.065) — its converter packages differently; not our concern.
- **Vocab**: HF tokenizer == GGUF tokenizer, verified id-by-id for every prompt + oracle
  continuation id (0/67 mismatches; `68014='\n\n'`, `13='.'`, `200001=<|message_model|>`).
- **Logit probes**: llama-server `/v1/completions` accepts **int-id array prompts** (LM Studio's
  does NOT — it stringifies them); `max_tokens:1, logprobs:3` returns the top-3 at any prefix =
  per-row reference logits for prefixes `ids[:k]`. `echo` returns generated-only (no prompt
  logprobs in current builds); the legacy `/completion` endpoint likewise.
- **Stage dumps**: `llama-eval-callback -m <gguf> -p <text> -n1 --temp0` prints every `cb()` stage
  (`Qcur/Kcur/Vcur/Rcur/kq_b/kqv_out/attn_out/ffn_inp/ffn_moe_*/ffn_out/l_out/result_norm/
  result_output`, per visit) plus all graph nodes. The print format: reversed-ne nesting with
  trailing 1s collapsed, threshold 6 per axis with `...` jumps (positions
  `{0,1,2,n-3,n-2,n-1}`), and a layout-independent **`sum =` line per block** — sums are the
  exact check; printed samples are for pairing questions.
- **The method that found the bug** (reusable): (1) prove the reference is sane first (coherent
  generation + vocab id-check); (2) build a per-position divergence profile — only deterministic
  or structural positions are comparable, content positions are arbitrary guesses on both sides;
  (3) stage-ladder by SUMS upstream-first (permutation/shape blind: validated Q/K/V/bias while
  hiding any layout error); (4) element-wise samples for pairing/layout questions (brute-force
  candidate mappings against the printed values); (5) a variant matrix (toggle bias scaling, sink,
  mask) against the reference sum to name the exact op.
- **Effort digit in rendered prompts** (authoritative digits from the fixture's `effort_map`:
  low=**0.2**, medium=**0.7**, high=**0.9**, xhigh=**0.99**): the template defaults
  `reasoning_effort` to **0.9 only when undefined** (`chat_template.jinja:5`); sushi's chat face
  offers {low, medium, xhigh} with high/max FOLDING to xhigh (`inkling2_chat.zig:16`) — so a
  silent serve request renders **xhigh → 0.99**, a `kld capture` (passes a word → low) renders
  **0.2**, and the oracle/fixture (no effort kwarg) renders **0.9**. The face's default arm was
  `.high` (unoffered → `checkTable` refused every effort save; fixed to `.xhigh`, presentation
  only — silent requests always folded to xhigh anyway). When comparing a capture against the
  oracle, align the digit: swap `prompt_ids[10]17→24` or render at high. "high"/0.9 is unreachable
  through the serve path (fold + `ladderEffortFor` rewrite). Never eyeball id lists — decode them:
  `uv run --quiet --with tokenizers python3 -c 'from tokenizers import Tokenizer; tk=Tokenizer.from_file("<pack>/tokenizer.json"); print(tk.decode([200010,24,17]))'`.
- **kld `logits.f32` is POST-softcap** (values ≤ 30) — invert before any linear analysis:
  `raw = 30*atanh(c/30)`. `kld capture` also prints mean strict NLL per run — a free one-number
  health check (France3-token continuation: NLL 12.85 when broken vs near-0 when correct).
- **Batching-vs-history split** (reusable trick): put the decode context INTO `prompt_ids`
  (e.g. `prompt_ids = render+[200001], continuation_ids=[200008]`) so the same context is scored
  by the multi-row forward's last row, then diff against the teacher-forced decode-step row —
  equal wrongness exonerates batching; this pinned the break to a specific token entering context
  (later superseded by the scaling root cause, but the split stands).
- **Head-binding check** (fast, offline): invert the softcap, least-squares fit `logits = W·h` on
  ~30k vocab rows — held-out residual 0.0037 with the unembed vs 0.687 with the embed proves the
  head is right and the wrongness is in the hidden; adding a vocab-bias column changes nothing.
- **Cross-check corroboration**: InklingTrace's full line-by-line audit vs BOTH llama.cpp
  `inkling2.cpp:211-514` and upstream mlx-serve `plugins/inkling2/{layers,plugin}.zig` matched
  everywhere else (mix, block save, restart/bank `prelude+1`, message rows, input-norm order,
  clips, tau, sink col, conv offsets/scales, final mix→final_norm→head) — only the softmax-input
  scaling diverged, consistent with the numerics contract above. The audit was fooled by our OWN
  `relAttention` doc comment asserting the wrong form "because the reference scales after the
  bias add" — structure matched, order did not; the comment is corrected with the warning
  inline. **Verify ORDER against a running reference, never against comments.**
- **Recurrence catcher (the3-message sweep)**: probe the oracle's chat top-10 at three prompt
  lengths (16/20/27 tokens, effort-digit parity from above) + one `kld capture` with
  `continuation_ids` = the oracle's greedy ids, and compare per-position ranks. Signature
  reading: prompt-side regression → pos0 ranks degrade at any length; attention/generation-side
  regression → pos0 fine + pos1+ collapsing with rank worsening as context grows; batching bug →
  multi-row ≠ decode on the same context (the split trick above). Localizes the side in minutes
  with no reference internals. **Before-picture (broken forward, oracle lp ≈ 0.00 everywhere):
  pos0 rank 1/2/2 (lp −0.23/−1.51/−1.07), pos1 rank 127/2599/18270 (lp −9.26/−14.01/−21.63),
  pos2 rank 504/72/2008, top-1 `'.'` (13) at every pos ≥ 1 — post-fix acceptance target: all
  ranks ≈ 1–2 at every position and length.**
  **POST-FIX RESULT (2026-11-24, after the numerics + split-verify + tap fixes): all nine probes
  rank 1 with lp ≈ 0 (pos0/pos1/pos2 × renders16/20/27 = 1/1/1 each; mean strict NLL 0.0016) —
  the target is met with margin.**
- **Audit rule (sharper form, from InklingQuality)**: when auditing numerics, **quote the
  reference's expression, not just its op list** — both versions of the bug contained the same
  three operations (qk product, bias add, scale) in the same sequence with identical comments and
  shape arithmetic, so a structural reader confirms "scale is applied to the softmax input" on
  both sides and cannot see WHICH SIDE of the bias add the factor sits. Op-by-op matching
  verifies topology; scale-placement bugs live inside a single expression and need (a) the
  reference kernel's actual formula or (b) a numeric differential. Mirror-image trap:
  `attn_res_normalize_values` looked like a missing flag but is a gate (upstream
  `config.zig:299` REFUSES configs where it isn't true; the conversion defaults it True; our
  `mix()` always norms) — a full detour.
- **Refuted candidates — do not re-probe** (numbers from the stage dumps): (a) attn0 healthy —
  row L2 31.7/42.8/48.0, cross-pos cos mean .86; gate sigmoid mean .346, not pinned; (b) no
  loop-mix collapse — stage-ladder cross-pos cos .57–.74 through the stack, row L2 grows
  11→41→149→209, no degenerate attractor direction (cos(mean,'.') ≤ .27); (c) lm_head provenance
  clean — pack embed/unembed BYTE-IDENTICAL to the official HF source (max abs diff 0.0),
  unembed row-norm ≈1.0, embed ≈48 (=√2304), not tied, real matrix; head math exonerated
  end-to-end (offline `final@unembed.T` vs dumped logits: max abs 0.12, mean 0.0066 = bf16
  noise; softcap replay max 0.18) — the divergence was upstream in `final`; (d) the expert
  stacker's lexicographic-order permutation — REFUTED: `stackLayerExperts` places leaves by
  `std.fmt.parseInt` numeric id (`dst_off = expert * expect_bytes`, `inkling2_load.zig:33-43/:211`),
  enforces exactly `experts` leaves per bank (:215-220), and asserts every per-module `mcg`
  scalar == fixed `MCG_MULT` before dropping it (:172-185) — a successful load proves all
  128×3×24 mcg scalars matched, which also closes the plan's mcg-fold risk. (All four exonerated;
  the divergence was the attention scaling, inside `final`'s computation.)
- **Template differential harness** (the prompt-side proof): `zig build test-build
  -Doptimize=ReleaseFast -Dtest-filter="template differential"` then
  `uv run --python 3.14 --with transformers==5.22.2 --with jinja2==3.1.6 python3 -I
  tests/template_differential.py cases <file.jsonl>` (lines `{"t","m","x","tools","agp"}`) →
  `{'same':4}` for the France prompt across effort variants. The pinned fixture differs from the
  pack template ONLY at the documented dictsort workaround (char 6169, `inkling2_chat.zig:9-11`);
  the RAW pack template fails the engine (`unsupported filter 'dictsort'`) and plain jinja2 can't
  compile it (`{% generation %}` tag) — render via transformers' `_compile_jinja_template`, and
  don't co-pin `tokenizers==0.22.2` with transformers 5.22.2.
- **kld capture hygiene**: self-NLL from a prompt-only capture (the model scoring its OWN greedy
  tokens) is meaningless as a quality signal; the loop is ~10 s (0.8 s after load) — the cheapest
  re-measure after any forward edit.

## Hard-won learnings & gotchas

- **Registry line rule**: `src/arch/registry.zig`'s per-arch `model_types` must MIRROR the chat
  face's `model_types` exactly — `lineModelTypes` (lines) and `ofModelType`/`served_model_types`
  (chat faces) feed different lists, and three tests assert the mirror. inkling2's line shipped
  with only `inkling2_loop` (missing `_text`), breaking `gate_text` and two registry tests.
- **Filter-masked tests**: gates that run `zig build test-build -Dtest-filter=inkling2 &&
  test-rest` only execute MATCHING tests — a green filtered gate says nothing about the rest of
  the suite. Full `test-rest` ≈ 11–15 min (background it); current state 2699/2701 with two
  pre-existing out-of-scope failures (`qwen35_load` dflashRowBounds, `settings_api` effort) that
  every historical gate had silently skipped.
- **GGUF forensics (gguf-py)**: field parts are `[keylen, key, type, subtype?, count,
  (len,bytes)|elem…]` — string-array elements come in `(len, bytes)` PAIRS; `t.data` for quantized
  tensors is byte-packed (needs dequant before reshape); a full rewrite must rename KEYS
  (`inkling2_loop.` → `inkling2.`), not just values, and pass `raw_dtype` without `raw_shape`.
- **Arch-name lineages**: `inkling2` (PR-era C++) vs `inkling2_loop` (merged master + every
  current converter). Artifacts and loaders from different lineages do not mix — the PR build
  rejects `inkling2_loop` GGUFs outright ("unknown model architecture").
- **`moe_seq_offset` must advance ABSOLUTELY** (offset = accumulated rows): the conv windows, tau
  and rel-table reads all index through it (commit `546db1786a`).
- **`control()` norms per half**: the loop controller RMS-norms `cur` and `message` SEPARATELY
  over their own `dim` before the concat (`ggml_rms_norm` runs per half on a fresh axis); a joint
  norm over `2*dim` is wrong (matches master's `inkling2-loop.cpp`; uncommitted fix in
  `inkling2_forward.zig`).
- **Workspace/tooling gotchas**: bash `grep/tail/cat` are policy-blocked (use the grep/read tools
  or python); every `tests/lib/boot.sh` run leaves a stale `/tmp/sushi-gpu.lock.d` (`rm -rf` +
  `pkill -f 'bin/sushi'` before each boot; NEVER kill a running `sushi convert`); LM Studio
  (`lms`) grabs the GPU and kills a llama-server on the same box; subagents die at the 1 h cap —
  resume via `write agent://<id>` with their on-disk artifacts pinned, never restart from scratch;
  the `SUSHI_INK_DUMP` probe (env-gated stage dumper in `inkling2_forward.zig`/
  `inkling2_attention.zig`) is temporary and must be removed before the final commit.
- **Oracle endpoints**: port **1337 = oMLX** (`Bearer local`, model `Inkling-2-Mini-oQ4e-mtp`;
  chat is its only logprobs route — integer `logprobs:10` → HTTP 400, use `logprobs:true` +
  `top_logprobs:N`; `/v1/completions` returns null even with `echo:true`); port **1234 = LM
  Studio** (different ids, chat/completions logprobs null, `content:""` with only
  `reasoning_content:"The"` — do not trust it as an oracle). **MANDATORY before any sushi boot:
  `POST /v1/models/Inkling-2-Mini-oQ4e-mtp/unload`** (frees ~15.5 GB — with omlx loaded, sushi's
  preflight failed `InsufficientMemory … 16.7 GB available`); reload with
  `POST /v1/models/{id}/load`. oMLX's memory guard: if it refuses the oracle pack by ~130 MB
  while LM Studio holds RAM, `POST /admin/api/global-settings {"memory_guard_tier":"aggressive"}`
  unblocks it — **restore `balanced` afterwards** (done 2026-11-24).
- **`sushi_boot` must NOT be piped** (`sushi_boot … | tail -3` runs it in a subshell, and
  boot.sh's EXIT trap kills the freshly booted server the moment the subshell exits — symptom:
  empty `PORT=`, log ending "Shutting down gracefully…"). Source `tests/lib/boot.sh`, call
  `sushi_boot` in the foreground, curl, then `sushi_stop 0` — all in ONE bash call.
- **`SUSHI_HIDDEN_OUT` is broken for inkling2**: `HiddenCaptureNotBf16` — inkling2 residuals are
  f32 and `hidden_capture.zig` demands bf16 at every boundary; boundary dumps need a bf16 cast at
  `inkling2_forward.zig:330/:833` before that diagnostic can run (known gap, not yet done).
- **Drift forensics**: never use `kvk` (bf16) to detect state drift — bf16 masks ~1e-6 f32
  noise; `win` (f32, pre-clip) is the witness. A `win DIFF` on a *draft* row is legitimate
  (hypothetical draft-included state, never committed); only committed rows must be bit-equal to
  serial ticks. MTP rounds are NOT run-to-run reproducible (the EV-planner's ext-round fires at
  different round numbers across boots) — never correlate round numbers across logs; reconstruct
  from the same log's `[mtp-round]` lines (`--log-level debug` required; proof boots info-only).
- **Stale-artifact trap**: when a boot leg fails, `eq_*.json`/`logpath` files from the previous
  run remain — always check mtimes before trusting a comparison (an unvalidated claim nearly
  entered a report this way). Back-to-back boots hit transient `InsufficientMemory`; settle with
  omlx unload + `pkill` + `sleep 6`. The omlx unload **requires** `Authorization: Bearer local`
  (without it: silent 401 → later boot fails with `InsufficientMemory`).
- **atuin**: output capture is disabled in config — only `atuin_history` (command text) works, not
  output search.
- **Subagent failures → revive, never respawn**: a subagent killed by network/inference issues or
  the 1 h runtime cap keeps its full context — resume it with `write agent://<id>` and pin its
  on-disk artifacts; its session is where the hard-won knowledge lives (a fresh spawn re-derives
  everything at full cost). Require every revived agent to end its report with a dense
  "## Learnings" section (fact + why + evidence location) so discoveries flow back into this doc
  and the plan instead of dying with the session.
- **Struggling subagents = insufficient docs**: when an agent cannot find or grok the architecture,
  that is a documentation gap, not an agent failure — close it here (this file and the plan) the
  moment a struggle is observed, so the next agent starts from the doc rather than the archaeology.

## Packs on this box

- Official source: `~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/6e7c8248…/`
  (mixed NVFP4/MXFP8, one 19.5 GB shard + `mtp.safetensors`).
- Served pack: `~/.sushi/models/grant-ai/Inkling-2-Mini-EXL3-4bpw` (dense-* trunk + exl3-layer-NN
  banks, 16.15 GB; model-settings.json pins ctx 120000, kv 4, mtp on, vision off).

## Not done

- **Convert (step 9)**: LANDED — `src/encoder` gained the `inkling2` arch (source.zig arm,
  geometry, stages, trunk classification) and a full convert of the official source completed
  (14 GB pack: layer-0..23, mtp unindexed,146 triples,216 banks,422 vision tensors,
  quantization{affine,8,64}); verified by the tiny-fixture encoder test.
- **KLD/quality tooling**: `kld capture/compare` work for inkling2 (used throughout the
  2026-11-24 diagnosis: teacher-forced trajectories, per-row logits); the offline
  `inkling2_kld.zig` stub and a recorded kld-vs-reference number remain step-11 follow-ups,
  together with the bench record (bench.sh staged at /tmp/ink2/bench.sh).
- **MTP byte-equality after the attention fix**: in flight — speculative output must again match
  `enable_mtp:false` bit-for-bit (contract from step 7), with acceptance recorded per-round and
  per-token.
- **Raw `<|message_model|>` leak check**: a pre-fix proof run showed the head token raw in
  `content` — confirm the suppress masks exempt/strip it correctly once the forward is stable
  (`src/tokenizer.zig` reservedOutputIds / `TemplateFacts.emits` / the role_token dict;
  inkling2 `image_token_id` is 200054, unrelated). The latest post-fix content is clean
  ("Paris is the capital of France.") — verify across reply shapes (head-first replies) before
  the final commit.
