//! Qwen3.8-27B's launch face (the `flags` slot of `arch.zig`). It owns no launch flags of its own and
//! adds no `--think` words: the Qwen effort words are already declared by qwen4 (same Qwen3.8 family),
//! and its `chat.effort` table serves `--think`/`reasoning_effort` for qwen3_5 requests.
