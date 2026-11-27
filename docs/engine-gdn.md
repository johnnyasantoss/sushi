# Engine: the shared GatedDeltaNet block (`src/gdn.zig`)

The linear-attention (GatedDeltaNet, GDN) block is shared code: `src/gdn.zig` (kernels, routing,
the composed fallbacks, the per-model scratch, the numeric tests) and `src/gdn_decode.zig` (the
fused decode/verify step, the verify fold, replay, `logicalSsmCapture`). It moved out of
`src/qwen4/qwen4_gdn.zig` when a second arch (qwen3_5, `Qwen3_8-27B`) began serving the same
block; no arch names are allowed in either file (the seam guard reads shared handles for arch
terms — `gdn` left qwen4's `seam_terms` in `src/arch/registry.zig`).

## How an arch uses it

- Forward: `gdn.gatedDeltaNetProjected(trunk, x, la, ssm, layer_idx, batch, seq_len, is_prefill,
  projected, skip_output)` — the signature is the one the move preserved, bit-identical numerics.
- Gate compile: the arch's `State.compile` and KLD-after-load call `gdn.compileGdnGate(trunk)`
  when `config.linear_num_key_heads > 0` (it is a no-op on a trunk without GDN layers).
- Per-model state: `Trunk.gdn_scratch: gdn.Scratch` (q_scale, k_scale, eps, ones_w, compiled_gate),
  lazily built on first use inside `gdn.zig`, freed by `Trunk.deinitTrunk` → `gdn.deinitScratch`.
  Nothing on an arch's `State` and nothing for an arch to init or free.
- Prefill route: `gdnPrefillRoute(long_ctx, …)` — the NAX pipelined kernel binds per-arch
  geometry facts the eligibility gate cannot check, so `arch/life.zig` arms it for a
  `long_ctx_gated` config (`gdnSetPipelinedArch`); qwen4's qwen35 twin can never take it.
- Verify fold: `gdnVerifyFoldFor`, rollback via `ssmRollbackFromCapture`; test parity helpers
  live in the arch test files, not here.

## Diagnostics

- `QWEN4_GDN_CHECK=1` (qwen4 names it; docs/envvar.md row) runs the composed prework beside the
  fused kernels and logs per-component max |diff|. The shared block carries only an armed flag
  (`gdn_check_on`, set by `gdnCheckDiagOn` from the arch's own env read).
- `QWEN4_STANDIN=gdn_recur` (ablation) declines the fused decode/verify-recurrence arm the same
  way: the arch sets the shared `gdn_standin_recur` flag from its stand-in parser.

## Tests

The GDN numeric tests moved with the code (bottom of `src/gdn.zig`, plus the decode test in
`src/gdn_decode.zig`); qwen4's `arch_tests.zig` registers both files, so the arch drop test and
the per-arch single-arch builds run them for qwen4. Filter with
`zig build test -Doptimize=ReleaseFast -Dtest-filter=gdn -Dtest-filter=GDN -Dtest-filter=conv1d`.
