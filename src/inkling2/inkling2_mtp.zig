//! Inkling-2-Mini's MTP head — the DSpark Markov drafter the pack ships in its unindexed
//! `mtp.safetensors` sidecar (54 tensors, all BF16). The math follows vLLM's
//! `Inkling2MarkovHead` / `Inkling2DSparkDecoder` / `Inkling2DraftLayer` (pinned
//! `vllm/models/inkling2/nvidia/dspark.py` at d39baa18) exactly:
//!
//!   * The trunk's four `target_layer_ids` hiddens ride `capture_hidden(_all)` as ONE
//!     `4 * hidden` feature row per token: `[tap 5, tap 23, tap 41, final-norm]` — the last
//!     tap is the id==depth sentinel: vLLM stores the target's FINAL-NORM OUTPUT for it
//!     (`configs.py`: "the last id … is its final-norm output"; `model.py` appends `out`
//!     after the layer loop), which is exactly what `capture_hidden` carries here.
//!   * Context: `mix(features, row, dflare_norm)` = RMSNorm of the `fuse_alpha[row]`-weighted
//!     sum of the four taps, projected by `k_proj_ctx`/`v_proj_ctx` (K per-head-normed and
//!     RoPE'd at its absolute position, V bare) into the request's context KV — the repo's
//!     DFlash `appendContext` protocol.
//!   * Draft block: `embed_block` = the shared target embedding of the anchor token at row 0,
//!     `mask_embed` on rows 1..block-1; three dense layers (fused-add input layernorm,
//!     self-attn over context+block K/V with per-head q/k norm, RoPE theta and the local
//!     window, fused-add post-attn layernorm, SwiGLU MLP), then the fused-add final `norm`.
//!     Block K/V transit the cache's spare capacity and are truncated back out — only
//!     committed context stays.
//!   * Markov head: `context()` = fp32 `rnn_bias + [hidden ; f_rnn] @ rnn_proj[:, 2r:].T`
//!     over all block rows at once; `step()` = `[state ; markov_w1(prev)] @ rnn_proj[:, :2r].T`
//!     + context[i] through `markov_gate` (every intermediate rounded to bf16, as the
//!     reference's triton kernel does); `bias = fold_bias + latent @ fold.T` with
//!     `fold = lm_head @ hidden_out` derived at load; combined logits =
//!     `softcap * tanh(bf16(base + bias) / softcap)` — the target lm_head in bf16.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const trunk_mod = @import("../trunk.zig");
const mtp_mod = @import("../mtp.zig");
const inkling2_config = @import("inkling2_config.zig");

const Trunk = trunk_mod.Trunk;
const KVCache = trunk_mod.KVCache;
const MtpCfg = inkling2_config.Config.Mtp;

/// One feature row carries every `target_layer_ids` tap: `[5, 23, 41, final]`.
pub const TAPS: usize = 4;

fn empty() mlx.mlx_array {
    return .{ .ctx = null };
}

fn retain(a: mlx.mlx_array) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_array_set(&o, a));
    return o;
}

fn mm(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, a, b, s));
    return out;
}

fn addArr(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, a, b, s));
    return out;
}

fn toF32(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(a) == .float32) return try retain(a);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, .float32, s));
    return out;
}

fn toBf16(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    if (mlx.mlx_array_dtype(a) == .bfloat16) return try retain(a);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, .bfloat16, s));
    return out;
}

/// Rows `[lo, hi)` of `axis` of `x` (rank ≤ 4).
fn sliceAxis(s: mlx.mlx_stream, x: mlx.mlx_array, axis: usize, lo: c_int, hi: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const rank: usize = sh.len;
    std.debug.assert(axis < rank and rank <= 4);
    var start: [4]c_int = @splat(0);
    var stop: [4]c_int = undefined;
    var strides: [4]c_int = @splat(1);
    for (0..rank) |d| stop[d] = sh[d];
    start[axis] = lo;
    stop[axis] = hi;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &start, rank, &stop, rank, &strides, rank, s));
    return out;
}

fn concat(s: mlx.mlx_stream, parts: []const mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    for (parts) |p| _ = mlx.mlx_vector_array_append_value(vec, p);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, s));
    return out;
}

/// `[out, in]` as stored → the owned `[in, out]` copy the matmul reads (dtype kept).
fn boundT(s: mlx.mlx_stream, w: mlx.mlx_array) !mlx.mlx_array {
    var t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, w, &[_]c_int{ 1, 0 }, 2, s));
    return t;
}

fn shapeIs(a: mlx.mlx_array, want: []const c_int) bool {
    const sh = mlx.getShape(a);
    if (sh.len != want.len) return false;
    for (sh, want) |g, w| if (g != w) return false;
    return true;
}

// ── One draft layer ────────────────────────────────────────────────────────

pub const Layer = struct {
    /// `[dim]` f32 — the fused-add input norm.
    input_ln: mlx.mlx_array = empty(),
    post_ln: mlx.mlx_array = empty(),
    /// The `fuse_alpha[row]`-weighted context mix's RMS weight (vLLM `dflare_norm`).
    dflare: mlx.mlx_array = empty(),
    /// `[dim, qh*hd]` / `[dim, kv*hd]` / `[qh*hd, dim]` bf16 (stored `[out, in]`, transposed).
    q_w: mlx.mlx_array = empty(),
    k_w: mlx.mlx_array = empty(),
    v_w: mlx.mlx_array = empty(),
    o_w: mlx.mlx_array = empty(),
    /// `[dim, kv*hd]` bf16 — the context branch's projections (stored `[out, in]`).
    k_ctx_w: mlx.mlx_array = empty(),
    v_ctx_w: mlx.mlx_array = empty(),
    /// `[hd]` f32 per-head norms.
    q_norm: mlx.mlx_array = empty(),
    k_norm: mlx.mlx_array = empty(),
    k_norm_ctx: mlx.mlx_array = empty(),
    /// `[dim, inter]` / `[inter, dim]` bf16 SwiGLU (stored `[out, in]`).
    gate_w: mlx.mlx_array = empty(),
    up_w: mlx.mlx_array = empty(),
    down_w: mlx.mlx_array = empty(),
};

// ── The module head (one per loaded model) ─────────────────────────────────

pub const Mtp = struct {
    layers: []Layer = &.{},
    /// The decoder's final norm `[dim]` f32.
    norm: mlx.mlx_array = empty(),
    /// `[dim]` bf16 — the learned mask row of `embed_block`.
    mask_embed: mlx.mlx_array = empty(),
    /// `[taps, taps]` f32 — `softmax(fuse_weight, dim=-1)`.
    fuse_alpha: mlx.mlx_array = empty(),
    /// `[vocab, rank]` bf16 — the vocab-row embedding of the previous token (map alias,
    /// never freed here: the weight map outlives the head).
    markov_w1: mlx.mlx_array = empty(),
    /// `[2*rank, 3*rank]` f32 — `rnn_proj[:, :2*rank].T`.
    rnn_step_w: mlx.mlx_array = empty(),
    /// `[2*hidden, 3*rank]` f32 — `rnn_proj[:, 2*rank:].T`.
    rnn_ctx_w: mlx.mlx_array = empty(),
    /// `[3*rank]` f32.
    rnn_bias: mlx.mlx_array = empty(),
    /// `[rank, vocab]` f32 — `(lm_head @ hidden_out).T`; `[vocab]` f32 — the bias fold.
    /// Derived once at load (the reference folds in fp64; f32 accumulation rounds to the
    /// same bf16 storage).
    fold_w: mlx.mlx_array = empty(),
    fold_b: mlx.mlx_array = empty(),
    /// The f_rnn mix weight: `markov_head.dflare_norm` `[dim]` f32 (fuse row -1).
    markov_dflare: mlx.mlx_array = empty(),
    cfg: MtpCfg,
    eps: f32,
    softcap: f32,
    /// The stream every op runs on — the trunk's own.
    s: mlx.mlx_stream,
    /// The module's live per-request state, installed by `Cache.activate` so the shared
    /// `draftSelect` (which carries no cache) reads this step's markov bias.
    live: ?*const Req = null,
    /// Everything bound or derived here EXCEPT `markov_w1`, freed exactly once.
    owned: []mlx.mlx_array = &.{},

    pub fn deinit(self: *Mtp, allocator: std.mem.Allocator) void {
        for (self.owned) |a| _ = mlx.mlx_array_free(a);
        allocator.free(self.owned);
        self.owned = &.{};
        if (self.layers.len > 0) allocator.free(self.layers);
        self.layers = &.{};
        self.live = null;
    }
};

fn keep(allocator: std.mem.Allocator, owned: *std.ArrayList(mlx.mlx_array), a: mlx.mlx_array) !void {
    try owned.append(allocator, a);
}

/// The head out of the weight map, or null when the sidecar was not loaded (no
/// `layers.0.*` in the map). `lm_head` is the trunk's `[vocab, dim]` BF16 unembed the
/// fold derives from.
pub fn bind(
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    config: *const model.ModelConfig,
    weights: *const trunk_mod.Weights,
    lm_head: mlx.mlx_array,
) !?Mtp {
    const c = config.inkling2 orelse return null;
    const m = c.mtp orelse return null;
    if (weights.get("layers.0.input_layernorm.weight") == null) return null;

    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    errdefer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(allocator);
    }

    var head: Mtp = .{ .cfg = m, .eps = config.rms_norm_eps, .softcap = c.softcap, .s = s };

    // The three draft layers: 15 tensors each, every projection stored [out, in].
    head.layers = try allocator.alloc(Layer, m.layers);
    for (head.layers) |*l| l.* = .{};
    errdefer allocator.free(head.layers);
    var buf: [160]u8 = undefined;
    var nbuf: [192]u8 = undefined;
    for (0..m.layers) |i| {
        const l = &head.layers[i];
        const pfx = try std.fmt.bufPrint(&buf, "layers.{d}.", .{i});
        {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}input_layernorm.weight", .{pfx})) orelse return error.MissingWeight;
            const f = try toF32(s, w);
            try keep(allocator, &owned, f);
            l.input_ln = f;
        }
        {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}post_attention_layernorm.weight", .{pfx})) orelse return error.MissingWeight;
            const f = try toF32(s, w);
            try keep(allocator, &owned, f);
            l.post_ln = f;
        }
        {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}dflare_norm.weight", .{pfx})) orelse return error.MissingWeight;
            const f = try toF32(s, w);
            try keep(allocator, &owned, f);
            l.dflare = f;
        }
        inline for (.{ "q_proj", "k_proj", "v_proj", "o_proj" }) |nm| {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}self_attn.{s}.weight", .{ pfx, nm })) orelse return error.MissingWeight;
            const t = try boundT(s, w);
            try keep(allocator, &owned, t);
            if (std.mem.eql(u8, nm, "q_proj")) l.q_w = t else if (std.mem.eql(u8, nm, "k_proj")) l.k_w = t else if (std.mem.eql(u8, nm, "v_proj")) l.v_w = t else l.o_w = t;
        }
        inline for (.{ "q_norm", "k_norm", "k_norm_ctx" }) |nm| {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}self_attn.{s}.weight", .{ pfx, nm })) orelse return error.MissingWeight;
            const f = try toF32(s, w);
            try keep(allocator, &owned, f);
            if (std.mem.eql(u8, nm, "q_norm")) l.q_norm = f else if (std.mem.eql(u8, nm, "k_norm")) l.k_norm = f else l.k_norm_ctx = f;
        }
        inline for (.{ "k_proj_ctx", "v_proj_ctx" }) |nm| {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}self_attn.{s}.weight", .{ pfx, nm })) orelse return error.MissingWeight;
            const t = try boundT(s, w);
            try keep(allocator, &owned, t);
            if (std.mem.eql(u8, nm, "k_proj_ctx")) l.k_ctx_w = t else l.v_ctx_w = t;
        }
        inline for (.{ "gate_proj", "up_proj", "down_proj" }) |nm| {
            const w = weights.get(try std.fmt.bufPrint(&nbuf, "{s}mlp.{s}.weight", .{ pfx, nm })) orelse return error.MissingWeight;
            const t = try boundT(s, w);
            try keep(allocator, &owned, t);
            if (std.mem.eql(u8, nm, "gate_proj")) l.gate_w = t else if (std.mem.eql(u8, nm, "up_proj")) l.up_w = t else l.down_w = t;
        }
    }

    // Decoder top level: `norm`, `mask_embed`, `fuse_weight → fuse_alpha`.
    {
        const w = weights.get("norm.weight") orelse return error.MissingWeight;
        const f = try toF32(s, w);
        try keep(allocator, &owned, f);
        head.norm = f;
    }
    {
        const w = weights.get("mask_embed") orelse return error.MissingWeight;
        if (!shapeIs(w, &.{@intCast(c.dim)})) return error.MissingWeight;
        const r = try retain(w);
        try keep(allocator, &owned, r);
        head.mask_embed = r;
    }
    {
        const w = weights.get("fuse_weight") orelse return error.MissingWeight;
        const f = try toF32(s, w);
        defer _ = mlx.mlx_array_free(f);
        const ash = mlx.getShape(f);
        var soft = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(soft);
        try mlx.check(mlx.mlx_softmax_axis(&soft, f, @intCast(ash.len - 1), true, s));
        try keep(allocator, &owned, soft);
        head.fuse_alpha = soft;
    }

    // The Markov head.
    head.markov_w1 = weights.get("markov_head.markov_w1.weight") orelse return error.MissingWeight;
    {
        const w = weights.get("markov_head.dflare_norm.weight") orelse return error.MissingWeight;
        const f = try toF32(s, w);
        try keep(allocator, &owned, f);
        head.markov_dflare = f;
    }
    {
        const w = weights.get("markov_head.rnn_proj.weight") orelse return error.MissingWeight;
        const sh = mlx.getShape(w);
        if (sh.len != 2 or sh[0] != @as(c_int, @intCast(3 * m.markov_rank))) return error.MissingWeight;
        const step_slice = try sliceAxis(s, w, 1, 0, @intCast(2 * m.markov_rank));
        defer _ = mlx.mlx_array_free(step_slice);
        const step_t = try boundT(s, step_slice);
        defer _ = mlx.mlx_array_free(step_t);
        const step_f = try toF32(s, step_t);
        try keep(allocator, &owned, step_f);
        head.rnn_step_w = step_f;
        const ctxp = try sliceAxis(s, w, 1, @intCast(2 * m.markov_rank), sh[1]);
        defer _ = mlx.mlx_array_free(ctxp);
        const ctx_t = try boundT(s, ctxp);
        defer _ = mlx.mlx_array_free(ctx_t);
        const ctx_f = try toF32(s, ctx_t);
        try keep(allocator, &owned, ctx_f);
        head.rnn_ctx_w = ctx_f;
    }
    {
        const w = weights.get("markov_head.rnn_proj.bias") orelse return error.MissingWeight;
        const f = try toF32(s, w);
        try keep(allocator, &owned, f);
        head.rnn_bias = f;
    }

    // Derived: the fold against the trunk lm_head. `fold_w` is stored transposed
    // `[rank, vocab]` so a step is one `latent @ fold_w`.
    {
        const hw = weights.get("markov_head.hidden_out.weight") orelse return error.MissingWeight;
        const hb = weights.get("markov_head.hidden_out.bias") orelse return error.MissingWeight;
        const l32 = try toF32(s, lm_head);
        defer _ = mlx.mlx_array_free(l32);
        const hw32 = try toF32(s, hw);
        defer _ = mlx.mlx_array_free(hw32);
        const fw = try mm(s, l32, hw32); // [vocab, rank]
        defer _ = mlx.mlx_array_free(fw);
        const fw_t = try boundT(s, fw); // [rank, vocab]
        defer _ = mlx.mlx_array_free(fw_t);
        const fw_bf = try toBf16(s, fw_t);
        try keep(allocator, &owned, fw_bf);
        head.fold_w = fw_bf;
        const hb32 = try toF32(s, hb);
        defer _ = mlx.mlx_array_free(hb32);
        const fb = try mm(s, l32, hb32); // [vocab]
        defer _ = mlx.mlx_array_free(fb);
        const fb_bf = try toBf16(s, fb);
        try keep(allocator, &owned, fb_bf);
        head.fold_b = fb_bf;
    }

    const out = head;
    head.owned = &.{}; // moved into `out`; the errdefer must not free it
    head.layers = &.{};
    return out;
}

// ── Per-request state ──────────────────────────────────────────────────────

const Block = struct {
    /// Absolute head position of the anchor row (== `kv.step` after the round's appends).
    anchor: usize,
    /// `[1, block, vocab]` bf16 — the target lm_head over every block row.
    base_logits: mlx.mlx_array = empty(),
    /// `[1, block, dim]` bf16 — the decoder's post-norm block hiddens.
    hidden: mlx.mlx_array = empty(),
    /// `[block, 3*rank]` f32 — the precomputed `markov_head.context(...)` rows.
    ctx_rows: mlx.mlx_array = empty(),

    fn deinit(self: *Block) void {
        if (self.base_logits.ctx != null) _ = mlx.mlx_array_free(self.base_logits);
        if (self.hidden.ctx != null) _ = mlx.mlx_array_free(self.hidden);
        if (self.ctx_rows.ctx != null) _ = mlx.mlx_array_free(self.ctx_rows);
        const a = self.anchor;
        self.* = .{ .anchor = a };
    }
};

/// The head's per-request half: the context KV cache, the markov recurrence state and the
/// round's memoized draft block. Everything here is request-local — no module swap.
pub const Req = struct {
    kv: KVCache,
    /// The recurrent `state` `[rank]` bf16; zeroed at every chain start (the reference
    /// starts each draft round from zeros).
    state: mlx.mlx_array = empty(),
    /// The memoized round: block hiddens, base logits, markov context rows.
    block: ?Block = null,
    /// The last step's markov bias `[vocab]` bf16, read back by `draftSelect`.
    last_bias: mlx.mlx_array = empty(),

    pub fn init(allocator: std.mem.Allocator, layers: u32) !Req {
        return .{ .kv = try KVCache.init(allocator, layers) };
    }

    pub fn deinit(self: *Req) void {
        if (self.state.ctx != null) _ = mlx.mlx_array_free(self.state);
        if (self.last_bias.ctx != null) _ = mlx.mlx_array_free(self.last_bias);
        if (self.block) |*b| b.deinit();
        self.kv.deinit();
    }

    /// The head cache keeps no rows past `len`: the draft tail goes with it.
    pub fn truncate(self: *Req, len: usize, s: mlx.mlx_stream) !void {
        if (self.kv.step > len) {
            try self.kv.truncate(len, s);
            if (self.block) |*b| b.deinit();
            self.block = null;
        }
    }

    /// The committed context rows ride the prefix cache's eval batch.
    pub fn appendEvalArrays(self: *const Req, vec: mlx.mlx_vector_array) void {
        self.kv.appendEvalArrays(vec);
    }
};

// ── The math ───────────────────────────────────────────────────────────────

/// vLLM `mix_rmsnorm`: RMSNorm (f32) of the `alpha`-weighted sum of the four taps, rounded
/// once to bf16. `features` is `[1, rows, 4*dim]`, `alpha` `[taps]`.
fn mix(s: mlx.mlx_stream, features: mlx.mlx_array, alpha: mlx.mlx_array, weight: mlx.mlx_array, eps: f32) !mlx.mlx_array {
    const sh = mlx.getShape(features);
    const h = sh[2];
    const tw: c_int = @divTrunc(h, @as(c_int, @intCast(TAPS)));
    var acc: ?mlx.mlx_array = null;
    defer {
        if (acc) |a| _ = mlx.mlx_array_free(a);
    }
    for (0..TAPS) |t| {
        const tc: c_int = @intCast(t);
        const tap = try sliceAxis(s, features, 2, tc * tw, (tc + 1) * tw);
        defer _ = mlx.mlx_array_free(tap);
        const tap32 = try toF32(s, tap);
        defer _ = mlx.mlx_array_free(tap32);
        const av = try sliceAxis(s, alpha, 0, tc, tc + 1);
        defer _ = mlx.mlx_array_free(av);
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_reshape(&sc, av, &[_]c_int{ 1, 1, 1 }, 1, s));
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, tap32, sc, s));
        if (acc == null) {
            acc = try retain(scaled);
        } else {
            const sum = try addArr(s, acc.?, scaled);
            _ = mlx.mlx_array_free(acc.?);
            acc = sum;
        }
    }
    const mixed = acc.?;
    var normed = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(normed);
    try mlx.check(mlx.mlx_fast_rms_norm(&normed, mixed, weight, eps, s));
    return toBf16(s, normed);
}

/// `fuse_alpha[row]` as a `[taps]` vector (caller frees).
fn fuseRow(s: mlx.mlx_stream, head: *const Mtp, row: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(head.fuse_alpha);
    var start: [2]c_int = .{ row, 0 };
    var stop: [2]c_int = .{ row + 1, sh[1] };
    var strides: [2]c_int = .{ 1, 1 };
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_slice(&r, head.fuse_alpha, &start, 2, &stop, 2, &strides, 2, s));
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, r, &[_]c_int{sh[1]}, 1, s));
    return flat;
}

/// The block's input: the target's normalized anchor embedding at row 0, `mask_embed` on
/// the rest (vLLM `embed_block`).
fn embedBlock(target: *Trunk, head: *const Mtp, anchor_id: mlx.mlx_array, block: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var id2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(id2);
    try mlx.check(mlx.mlx_reshape(&id2, anchor_id, &[_]c_int{ 1, 1 }, 2, s));
    const e = try target.embedding(id2);
    defer _ = mlx.mlx_array_free(e);
    const en = try target.rmsNorm(e, target.arch_state.inkling2.embed_norm);
    defer _ = mlx.mlx_array_free(en);
    const dh: c_int = @intCast(mlx.getShape(head.mask_embed)[0]);
    var mask3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask3);
    try mlx.check(mlx.mlx_reshape(&mask3, head.mask_embed, &[_]c_int{ 1, 1, dh }, 3, s));
    var mask_rows = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mask_rows);
    const mshape = [_]c_int{ 1, block - 1, dh };
    try mlx.check(mlx.mlx_broadcast_to(&mask_rows, mask3, &mshape, 3, s));
    const parts = [_]mlx.mlx_array{ en, mask_rows };
    return concat(s, &parts, 1);
}

/// The additive `[1, 1, block, kv_len]` window mask of a local draft layer: every query
/// sees the LAST `window` keys of the request (vLLM `block_decode_attention` — the passed
/// `window` already counts the block), which is the block plus its back-window over
/// context; null when the whole cache fits.
fn windowMask(s: mlx.mlx_stream, block: c_int, kv_len: c_int, window: c_int) !?mlx.mlx_array {
    if (kv_len <= window) return null;
    var keys = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keys);
    try mlx.check(mlx.mlx_arange(&keys, 0, @floatFromInt(kv_len), 1, .float32, s));
    const cutoff = mlx.mlx_array_new_float(@floatFromInt(kv_len - window));
    defer _ = mlx.mlx_array_free(cutoff);
    var allowed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(allowed);
    try mlx.check(mlx.mlx_greater_equal(&allowed, keys, cutoff, s));
    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);
    const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(ninf);
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_where(&row, allowed, zero, ninf, s));
    var row4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row4);
    const rshape = [_]c_int{ 1, 1, 1, kv_len };
    try mlx.check(mlx.mlx_reshape(&row4, row, &rshape, 4, s));
    var full = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(full);
    const fshape = [_]c_int{ 1, 1, block, kv_len };
    try mlx.check(mlx.mlx_broadcast_to(&full, row4, &fshape, 4, s));
    return try toBf16(s, full);
}

/// One block forward: three draft layers over the context + block K/V, then the final
/// fused-add norm. Block K/V ride the cache's spare capacity and are truncated back out;
/// on return `req.block.?.hidden` holds the post-norm block hiddens.
fn blockForward(head: *Mtp, req: *Req, target: *Trunk, x0: mlx.mlx_array, block: c_int, s: mlx.mlx_stream) !void {
    const m = head.cfg;
    const hd: c_int = @intCast(m.head_dim);
    const qh: c_int = @intCast(m.heads);
    const kvh: c_int = @intCast(m.kv_heads);
    const ctx_len: c_int = @intCast(req.kv.step);
    const kv_len = ctx_len + block;
    const window: c_int = @intCast(m.window + m.block);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const perm = [_]c_int{ 0, 2, 1, 3 };
    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    var residual: ?mlx.mlx_array = null;
    defer {
        if (residual) |a| _ = mlx.mlx_array_free(a);
    }
    var cur = x0;
    defer {
        if (cur.ctx != null) _ = mlx.mlx_array_free(cur);
    }

    for (head.layers, 0..) |*l, li| {
        // Fused-add pre-norm: `residual += x; x = norm(residual)` (the first layer takes
        // the block input as the residual itself).
        if (residual == null) {
            residual = cur;
            cur = empty();
        } else {
            const sum = try addArr(s, residual.?, cur);
            _ = mlx.mlx_array_free(cur);
            _ = mlx.mlx_array_free(residual.?);
            residual = sum;
            cur = empty();
        }
        cur = try target.rmsNorm(residual.?, l.input_ln);

        // Self-attention: q/k per-head norm + RoPE, v bare; K/V = committed context (already
        // roped at its positions) + this block's fresh K/V through the cache's spare capacity.
        const qb = try mm(s, cur, l.q_w);
        defer _ = mlx.mlx_array_free(qb);
        const kb = try mm(s, cur, l.k_w);
        defer _ = mlx.mlx_array_free(kb);
        const vb = try mm(s, cur, l.v_w);
        defer _ = mlx.mlx_array_free(vb);
        var qh4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qh4);
        {
            var q4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q4);
            try mlx.check(mlx.mlx_reshape(&q4, qb, &[_]c_int{ 1, block, qh, hd }, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&qh4, q4, &perm, 4, s));
        }
        var kh4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kh4);
        {
            var k4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k4);
            try mlx.check(mlx.mlx_reshape(&k4, kb, &[_]c_int{ 1, block, kvh, hd }, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&kh4, k4, &perm, 4, s));
        }
        var vh4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vh4);
        {
            var v4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v4);
            try mlx.check(mlx.mlx_reshape(&v4, vb, &[_]c_int{ 1, block, kvh, hd }, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&vh4, v4, &perm, 4, s));
        }
        {
            var n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n);
            try mlx.check(mlx.mlx_fast_rms_norm(&n, qh4, l.q_norm, head.eps, s));
            const nb = try toBf16(s, n);
            defer _ = mlx.mlx_array_free(nb);
            var roped = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(roped);
            try mlx.check(mlx.mlx_fast_rope(&roped, nb, hd, false, .{ .value = m.rope_theta, .has_value = true }, 1.0, ctx_len, .{ .ctx = null }, s));
            const r2 = try retain(roped);
            _ = mlx.mlx_array_free(qh4);
            qh4 = r2;
        }
        {
            var n = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(n);
            try mlx.check(mlx.mlx_fast_rms_norm(&n, kh4, l.k_norm, head.eps, s));
            const nb = try toBf16(s, n);
            defer _ = mlx.mlx_array_free(nb);
            var roped = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(roped);
            try mlx.check(mlx.mlx_fast_rope(&roped, nb, hd, false, .{ .value = m.rope_theta, .has_value = true }, 1.0, ctx_len, .{ .ctx = null }, s));
            const r2 = try retain(roped);
            _ = mlx.mlx_array_free(kh4);
            kh4 = r2;
        }
        const q_s = try toBf16(s, qh4);
        defer _ = mlx.mlx_array_free(q_s);
        const k_s = try toBf16(s, kh4);
        defer _ = mlx.mlx_array_free(k_s);
        const v_s = try toBf16(s, vh4);
        defer _ = mlx.mlx_array_free(v_s);

        var view = try req.kv.update(@intCast(li), k_s, v_s, s, 0);
        defer view.deinit();

        const mask = if (m.isLocal(li)) try windowMask(s, block, kv_len, window) else null;
        defer {
            if (mask) |mo| _ = mlx.mlx_array_free(mo);
        }

        var attn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn);
        if (mask) |mo| {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn, q_s, view.k, view.v, attn_scale, "array", mo, .{ .ctx = null }, false, s));
        } else {
            try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn, q_s, view.k, view.v, attn_scale, "", none_mask, .{ .ctx = null }, false, s));
        }
        var at = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(at);
        try mlx.check(mlx.mlx_transpose_axes(&at, attn, &perm, 4, s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, at, &[_]c_int{ 1, block, qh * hd }, 3, s));
        const o = try mm(s, flat, l.o_w);
        defer _ = mlx.mlx_array_free(o);
        {
            const sum = try addArr(s, residual.?, o);
            _ = mlx.mlx_array_free(residual.?);
            residual = sum;
            const rn = try target.rmsNorm(residual.?, l.post_ln);
            _ = mlx.mlx_array_free(cur);
            cur = rn;
        }

        // SwiGLU MLP: `silu(gate) * up` in fp32, rounded once (vLLM `silu_and_mul`).
        const g = try mm(s, cur, l.gate_w);
        defer _ = mlx.mlx_array_free(g);
        const u = try mm(s, cur, l.up_w);
        defer _ = mlx.mlx_array_free(u);
        const act = blk: {
            const g32 = try toF32(s, g);
            defer _ = mlx.mlx_array_free(g32);
            const uf = try toF32(s, u);
            defer _ = mlx.mlx_array_free(uf);
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, g32, s));
            var gs = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gs);
            try mlx.check(mlx.mlx_multiply(&gs, g32, sig, s));
            var prod = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(prod);
            try mlx.check(mlx.mlx_multiply(&prod, gs, uf, s));
            break :blk try toBf16(s, prod);
        };
        defer _ = mlx.mlx_array_free(act);
        const d = try mm(s, act, l.down_w);
        _ = mlx.mlx_array_free(cur);
        cur = d;
    }

    // Evict the block K/V — the context cache must be exactly as it was.
    try req.kv.truncate(@intCast(ctx_len), s);

    // Final fused-add norm → the block hiddens the lm_head and the markov context read.
    const sum = try addArr(s, residual.?, cur);
    defer _ = mlx.mlx_array_free(sum);
    const out = try target.rmsNorm(sum, head.norm);
    defer _ = mlx.mlx_array_free(out);
    if (req.block == null) return error.MtpBlockMissing;
    req.block.?.hidden = try retain(out);
}

/// `markov_head.context`: fp32 `rnn_bias + [hidden ; f_rnn] @ rnn_proj[:, 2r:].T` over every
/// block row at once — `[block, 3*rank]`, stored on the round's memo.
fn markovContext(head: *const Mtp, hidden_block: mlx.mlx_array, f_rnn: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const dim: c_int = @intCast(head.cfg.dim);
    const h32 = try toF32(s, hidden_block);
    defer _ = mlx.mlx_array_free(h32);
    const sh = mlx.getShape(h32); // [1, block, dim]
    const block = sh[1];
    var fr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fr);
    try mlx.check(mlx.mlx_reshape(&fr, f_rnn, &[_]c_int{ 1, 1, dim }, 3, s));
    var frb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(frb);
    const bshape = [_]c_int{ 1, block, dim };
    try mlx.check(mlx.mlx_broadcast_to(&frb, fr, &bshape, 3, s));
    const parts = [_]mlx.mlx_array{ h32, frb };
    const inputs = try concat(s, &parts, 2); // [1, block, 2*dim]
    defer _ = mlx.mlx_array_free(inputs);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const fshape = [_]c_int{ block, 2 * dim };
    try mlx.check(mlx.mlx_reshape(&flat, inputs, &fshape, 2, s));
    const proj = try mm(s, flat, head.rnn_ctx_w); // [block, 3*rank]
    defer _ = mlx.mlx_array_free(proj);
    return addArr(s, proj, head.rnn_bias); // fp32 bias broadcasts over the rows
}

/// `markov_gate` exactly as the reference's triton kernel: every intermediate rounded to
/// bf16 (round-to-nearest-even, which `astype` performs), the arithmetic in fp32. Returns
/// owned `[rank]` state and `[1, rank]` latent.
fn markovGate(head: *const Mtp, raw: mlx.mlx_array, state: mlx.mlx_array, s: mlx.mlx_stream) !struct { state: mlx.mlx_array, latent: mlx.mlx_array } {
    const rank: c_int = @intCast(head.cfg.markov_rank);
    const g0 = try sliceAxis(s, raw, 1, 0, rank);
    defer _ = mlx.mlx_array_free(g0);
    const c0 = try sliceAxis(s, raw, 1, rank, 2 * rank);
    defer _ = mlx.mlx_array_free(c0);
    const o0 = try sliceAxis(s, raw, 1, 2 * rank, 3 * rank);
    defer _ = mlx.mlx_array_free(o0);
    const gate_b = try toBf16(s, g0);
    defer _ = mlx.mlx_array_free(gate_b);
    const cand_b = try toBf16(s, c0);
    defer _ = mlx.mlx_array_free(cand_b);
    const out_b = try toBf16(s, o0);
    defer _ = mlx.mlx_array_free(out_b);

    const st32 = try toF32(s, state);
    defer _ = mlx.mlx_array_free(st32);
    const one = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one);
    const zero = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero);

    // gate = round_bf16(1 / (1 + exp(-round_bf16(raw_g))))
    const gate_f = try toF32(s, gate_b);
    defer _ = mlx.mlx_array_free(gate_f);
    var neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg);
    try mlx.check(mlx.mlx_subtract(&neg, zero, gate_f, s));
    var e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(e);
    try mlx.check(mlx.mlx_exp(&e, neg, s));
    var denom = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(denom);
    try mlx.check(mlx.mlx_add(&denom, one, e, s));
    var inv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inv);
    try mlx.check(mlx.mlx_divide(&inv, one, denom, s));
    const gate = try toBf16(s, inv);
    defer _ = mlx.mlx_array_free(gate);
    const gate32 = try toF32(s, gate);
    defer _ = mlx.mlx_array_free(gate32);

    // cand = round_bf16(tanh(round_bf16(raw_c)))
    const cand_f = try toF32(s, cand_b);
    defer _ = mlx.mlx_array_free(cand_f);
    var th = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(th);
    try mlx.check(mlx.mlx_tanh(&th, cand_f, s));
    const cand = try toBf16(s, th);
    defer _ = mlx.mlx_array_free(cand);
    const cand32 = try toF32(s, cand);
    defer _ = mlx.mlx_array_free(cand32);

    // keep = round(gate * state); update = round(round(1 - gate) * cand)
    var keep_m = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(keep_m);
    try mlx.check(mlx.mlx_multiply(&keep_m, gate32, st32, s));
    const keep_bf = try toBf16(s, keep_m);
    defer _ = mlx.mlx_array_free(keep_bf);
    var om = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(om);
    try mlx.check(mlx.mlx_subtract(&om, one, gate32, s));
    const omr = try toBf16(s, om);
    defer _ = mlx.mlx_array_free(omr);
    const om32 = try toF32(s, omr);
    defer _ = mlx.mlx_array_free(om32);
    var upd_m = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(upd_m);
    try mlx.check(mlx.mlx_multiply(&upd_m, om32, cand32, s));
    const upd = try toBf16(s, upd_m);
    defer _ = mlx.mlx_array_free(upd);

    var new_m = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(new_m);
    try mlx.check(mlx.mlx_add(&new_m, keep_bf, upd, s));
    const new_state = try toBf16(s, new_m); // ownership moves to the caller

    // latent = round_bf16(tanh(round_bf16(raw_o)))
    const out_f = try toBf16(s, o0);
    defer _ = mlx.mlx_array_free(out_f);
    const out32 = try toF32(s, out_f);
    defer _ = mlx.mlx_array_free(out32);
    var tho = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(tho);
    try mlx.check(mlx.mlx_tanh(&tho, out32, s));
    const latent = try toBf16(s, tho);
    return .{ .state = new_state, .latent = latent };
}

/// `softcap * tanh(bf16(base + bias) / softcap)` — bf16 in, bf16 out (vLLM `add_softcap`).
fn addSoftcap(s: mlx.mlx_stream, base: mlx.mlx_array, bias: mlx.mlx_array, cap: f32) !mlx.mlx_array {
    var sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sum);
    try mlx.check(mlx.mlx_add(&sum, base, bias, s)); // bf16 + bf16 → bf16 (one round)
    const sum32 = try toF32(s, sum);
    defer _ = mlx.mlx_array_free(sum32);
    const cap_a = mlx.mlx_array_new_float(cap);
    defer _ = mlx.mlx_array_free(cap_a);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_divide(&scaled, sum32, cap_a, s));
    var th = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(th);
    try mlx.check(mlx.mlx_tanh(&th, scaled, s));
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, cap_a, th, s));
    return toBf16(s, out);
}

/// The last id of `id_arr` (any shape) as an owned `[1]` int32 row.
fn lastId(s: mlx.mlx_stream, id_arr: mlx.mlx_array) !mlx.mlx_array {
    const sh = mlx.getShape(id_arr);
    var n: c_int = 1;
    for (sh) |d| n *= d;
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, id_arr, &[_]c_int{n}, 1, s));
    return sliceAxis(s, flat, 0, n - 1, n);
}

/// One append of committed history: every layer's context K/V for the rows' feature taps.
/// `first_pos` is the absolute head position of row 0 (the rows are contiguous).
pub fn appendRows(head: *Mtp, req: *Req, features: mlx.mlx_array, first_pos: usize) !void {
    const s = head.s;
    const m = head.cfg;
    const sh = mlx.getShape(features);
    const dim: c_int = @intCast(m.dim);
    const hd: c_int = @intCast(m.head_dim);
    const kvh: c_int = @intCast(m.kv_heads);
    if (sh.len != 3 or sh[2] != @as(c_int, @intCast(TAPS)) * dim) return error.MtpFeatureWidth;
    const rows = sh[1];
    const perm = [_]c_int{ 0, 2, 1, 3 };
    for (head.layers, 0..) |*l, li| {
        const alpha = try fuseRow(s, head, @intCast(li));
        defer _ = mlx.mlx_array_free(alpha);
        const ctx = try mix(s, features, alpha, l.dflare, head.eps);
        defer _ = mlx.mlx_array_free(ctx);
        const k = try mm(s, ctx, l.k_ctx_w);
        defer _ = mlx.mlx_array_free(k);
        var k4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k4);
        try mlx.check(mlx.mlx_reshape(&k4, k, &[_]c_int{ 1, rows, kvh, hd }, 4, s));
        var kh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kh);
        try mlx.check(mlx.mlx_transpose_axes(&kh, k4, &perm, 4, s));
        var kn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kn);
        try mlx.check(mlx.mlx_fast_rms_norm(&kn, kh, l.k_norm_ctx, head.eps, s));
        const knb = try toBf16(s, kn);
        defer _ = mlx.mlx_array_free(knb);
        var kroped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kroped);
        try mlx.check(mlx.mlx_fast_rope(&kroped, knb, hd, false, .{ .value = m.rope_theta, .has_value = true }, 1.0, @intCast(first_pos), .{ .ctx = null }, s));
        const v = try mm(s, ctx, l.v_ctx_w);
        defer _ = mlx.mlx_array_free(v);
        var v4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v4);
        try mlx.check(mlx.mlx_reshape(&v4, v, &[_]c_int{ 1, rows, kvh, hd }, 4, s));
        var vh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vh);
        try mlx.check(mlx.mlx_transpose_axes(&vh, v4, &perm, 4, s));
        const vbf = try toBf16(s, vh);
        defer _ = mlx.mlx_array_free(vbf);
        var view = try req.kv.update(@intCast(li), kroped, vbf, s, 0);
        view.deinit();
    }
}

/// The head's history append (`appendHistory` / the `.none` forward): every row becomes
/// committed context at `rope_offset + row`.
pub fn appendHistory(head: *Mtp, req: *Req, hidden: mlx.mlx_array, rope_offset: c_int) !void {
    try appendRows(head, req, hidden, @intCast(rope_offset));
}

/// ONE draft step of a round (vLLM speculator loop, one call per step):
/// chain start (`host_ids != null`) appends the round's committed rows, derives `f_rnn`
/// from the anchor's features, rebuilds the block and drafts row 0; later steps read the
/// memoized block at `rope_offset - anchor`.
pub fn step(
    head: *Mtp,
    req: *Req,
    target: *Trunk,
    id_arr: mlx.mlx_array,
    hidden: mlx.mlx_array,
    rope_offset: c_int,
    want: mtp_mod.StepWant,
    host_ids: ?[]const u32,
) !mtp_mod.StepOut {
    const s = head.s;
    const m = head.cfg;
    const block: c_int = @intCast(m.block);
    const dim: c_int = @intCast(m.dim);
    const rank: c_int = @intCast(m.markov_rank);
    const hsh = mlx.getShape(hidden);
    if (hsh.len != 3) return error.MtpHiddenShape;
    const rows: c_int = hsh[1];
    // The 4-tap feature width matters only where `hidden` IS the features: the chain-start
    // history/anchor rows and the history-only append. A later draft step's `hidden` is the
    // round's dim-wide scratch (the block carries this step's own input) and is never read.
    if ((host_ids != null or want == .none) and hsh[2] != @as(c_int, @intCast(TAPS)) * dim) {
        return error.MtpFeatureWidth;
    }

    // A history-only append (the deferred stash): every row is committed context.
    if (want == .none) {
        try appendRows(head, req, hidden, @intCast(rope_offset));
        return .{ .logits = empty(), .hidden_next = empty(), .rerank_x = empty() };
    }

    const chain_start = host_ids != null;
    if (chain_start) {
        // Rows [0, rows-1) are committed history; the LAST row is the anchor's feature
        // input — the shared bookkeeping counts it past `mtpRoundOff0`, so it never lands
        // in the context (the reference reads it out of band in `prepare_context_anchor`).
        if (rows > 1) {
            const hist = try sliceAxis(s, hidden, 1, 0, rows - 1);
            defer _ = mlx.mlx_array_free(hist);
            try appendRows(head, req, hist, @intCast(rope_offset));
        }
        const anchor: usize = @as(usize, @intCast(rope_offset)) + @as(usize, @intCast(rows - 1));
        if (req.kv.step != anchor) return error.MtpPositionGap;
        if (req.block) |*b| b.deinit();
        req.block = .{ .anchor = anchor };

        // f_rnn = mix(anchor features, fuse row -1, markov dflare_norm) (vLLM `compute_f_rnn`).
        const afeat = try sliceAxis(s, hidden, 1, rows - 1, rows);
        defer _ = mlx.mlx_array_free(afeat);
        const last_row = try fuseRow(s, head, @intCast(TAPS - 1));
        defer _ = mlx.mlx_array_free(last_row);
        const f_rnn = try mix(s, afeat, last_row, head.markov_dflare, head.eps);
        defer _ = mlx.mlx_array_free(f_rnn); // [1, 1, dim]

        // The anchor token: the last id (t1) — the block's row 0 embedding and step 0's `prev`.
        const anchor_id = try lastId(s, id_arr);
        defer _ = mlx.mlx_array_free(anchor_id);

        // The reference starts every draft round's recurrence from zeros.
        if (req.state.ctx != null) _ = mlx.mlx_array_free(req.state);
        var zs = mlx.mlx_array_new();
        {
            // The errdefer ends before the store below: from `req.state = zs` on, the
            // handle is the owner's and a later failure must not free it.
            errdefer _ = mlx.mlx_array_free(zs);
            try mlx.check(mlx.mlx_zeros(&zs, &[_]c_int{rank}, 1, .bfloat16, s));
        }
        req.state = zs;

        const x0 = try embedBlock(target, head, anchor_id, block, s);
        // `blockForward` consumes x0: it releases the wrapper when the residual chain takes
        // it over (or at its own exit), so this call must NOT also free it.
        try blockForward(head, req, target, x0, block, s);
        if (req.block == null) return error.MtpBlockMissing;
        const bl = try target.lmHeadProject(req.block.?.hidden, false);
        req.block.?.base_logits = bl;
        req.block.?.ctx_rows = try markovContext(head, req.block.?.hidden, f_rnn, s);
    }

    const bp: *Block = if (req.block) |*p| p else return error.MtpStepOrder;
    // At a chain start the markov step runs AT the anchor (i = 0) even when the chain also
    // carries committed-history rows — `rope_offset` then points at row0, not the anchor.
    // `kv.step == anchor` above already proved the positions line up.
    const i: c_int = if (chain_start) 0 else rope_offset - @as(c_int, @intCast(bp.anchor));
    if (!chain_start) {
        if (i < 1) return error.MtpStepOrder;
        const ui: usize = @intCast(i);
        if (ui >= @as(usize, m.block)) return error.MtpStepOrder;
    }

    // markov_step(state, prev, context[i]) — prev is the last id (t1 at step 0, the
    // previous draft after it), exactly the reference's loop.
    const prev_id = try lastId(s, id_arr);
    defer _ = mlx.mlx_array_free(prev_id);
    var prev_e = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prev_e);
    try mlx.check(mlx.mlx_take_axis(&prev_e, head.markov_w1, prev_id, 0, s)); // [1, rank]
    if (req.state.ctx == null) {
        var zs0 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zs0);
        try mlx.check(mlx.mlx_zeros(&zs0, &[_]c_int{rank}, 1, .bfloat16, s));
        req.state = zs0;
    }
    var st1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(st1);
    try mlx.check(mlx.mlx_reshape(&st1, req.state, &[_]c_int{ 1, rank }, 2, s));
    const sparts = [_]mlx.mlx_array{ st1, prev_e };
    const inputs = try concat(s, &sparts, 1); // [1, 2*rank]
    defer _ = mlx.mlx_array_free(inputs);
    const in32 = try toF32(s, inputs);
    defer _ = mlx.mlx_array_free(in32);
    const proj = try mm(s, in32, head.rnn_step_w); // [1, 3*rank] fp32
    defer _ = mlx.mlx_array_free(proj);
    const ctx_i = try sliceAxis(s, bp.ctx_rows, 0, i, i + 1); // [1, 3*rank]
    defer _ = mlx.mlx_array_free(ctx_i);
    const raw = try addArr(s, proj, ctx_i);
    defer _ = mlx.mlx_array_free(raw);
    var gated = try markovGate(head, raw, req.state, s);
    defer _ = mlx.mlx_array_free(gated.latent);
    if (req.state.ctx != null) _ = mlx.mlx_array_free(req.state);
    req.state = gated.state; // ownership moves in
    gated.state = empty();

    // bias = fold_bias + latent @ fold.T (bf16, as the reference stores it).
    const bias0 = try mm(s, gated.latent, head.fold_w); // [1, vocab]
    defer _ = mlx.mlx_array_free(bias0);
    const bias = try addArr(s, bias0, head.fold_b);
    if (req.last_bias.ctx != null) _ = mlx.mlx_array_free(req.last_bias);
    req.last_bias = bias; // kept for `draftSelect`

    const hb = bp.hidden;
    const next_row: c_int = @min(i + 1, block - 1);
    const hidden_next = try sliceAxis(s, hb, 1, next_row, next_row + 1);
    switch (want) {
        .logits => {
            const base_row = try sliceAxis(s, bp.base_logits, 1, i, i + 1);
            defer _ = mlx.mlx_array_free(base_row);
            const logits = try addSoftcap(s, base_row, req.last_bias, head.softcap);
            return .{ .logits = logits, .hidden_next = hidden_next, .rerank_x = empty() };
        },
        .mixed => {
            const rerank_x = try sliceAxis(s, hb, 1, i, i + 1);
            return .{ .logits = empty(), .hidden_next = hidden_next, .rerank_x = rerank_x };
        },
        .none => {
            _ = mlx.mlx_array_free(hidden_next);
            return .{ .logits = empty(), .hidden_next = empty(), .rerank_x = empty() };
        },
    }
}

/// The exact draft proposal behind a `.mixed` step: `argmax(base + bias)` with the
/// suppression mask applied — the softcap is monotone, so the argmax reads the raw sum.
/// `bias` is the step's markov bias, installed by the last `step` through `live`.
pub fn draftSelect(head: *Mtp, target: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    const s = head.s;
    var logits = try target.lmHeadProject(x, false);
    defer _ = mlx.mlx_array_free(logits);
    if (head.live) |r| {
        if (r.last_bias.ctx != null) {
            const b = try addArr(s, logits, r.last_bias);
            _ = mlx.mlx_array_free(logits);
            logits = b;
        }
    }
    if (suppress_mask) |m| {
        const ninf = mlx.mlx_array_new_float(-std.math.inf(f32));
        defer _ = mlx.mlx_array_free(ninf);
        var masked = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(masked);
        try mlx.check(mlx.mlx_where(&masked, m, ninf, logits, s));
        _ = mlx.mlx_array_free(logits);
        logits = masked;
    }
    var amax = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(amax);
    try mlx.check(mlx.mlx_argmax_axis(&amax, logits, 2, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, amax, .int32, s));
    return out;
}

/// The pre-request warm: one short round (no window mask) and one long round (the local
/// layers' windowed mask) over zero features, so every draft pipeline JITs before the
/// first request instead of inside it.
pub fn warm(allocator: std.mem.Allocator, config: *const model.ModelConfig, target: *Trunk) !void {
    const c = config.inkling2 orelse return;
    const m = c.mtp orelse return;
    const head = if (target.arch_state.inkling2.mtp) |*hp| hp else return;
    const s = head.s;
    const dim: c_int = @intCast(m.dim);
    for ([_]usize{ 8, 1100 }) |n| {
        var req = try Req.init(allocator, m.layers);
        defer req.deinit();
        var feats = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(feats);
        try mlx.check(mlx.mlx_zeros(&feats, &[_]c_int{ 1, @intCast(n), @as(c_int, @intCast(TAPS)) * dim }, 3, .bfloat16, s));
        try appendRows(head, &req, feats, 0);
        var hid = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hid);
        {
            const one = try sliceAxis(s, feats, 1, @intCast(n - 1), @intCast(n));
            defer _ = mlx.mlx_array_free(one);
            try mlx.check(mlx.mlx_array_set(&hid, one));
        }
        var id: i32 = 0;
        const ids = mlx.mlx_array_new_data(&id, &[_]c_int{1}, 1, .int32);
        defer _ = mlx.mlx_array_free(ids);
        const out = try step(head, &req, target, ids, hid, @intCast(n), .logits, &.{0});
        defer {
            if (out.logits.ctx != null) _ = mlx.mlx_array_free(out.logits);
            if (out.hidden_next.ctx != null) _ = mlx.mlx_array_free(out.hidden_next);
            if (out.rerank_x.ctx != null) _ = mlx.mlx_array_free(out.rerank_x);
        }
        try mlx.check(mlx.mlx_array_eval(out.logits));
        try mlx.check(mlx.mlx_array_eval(out.hidden_next));
    }
    log.info("[inkling2] MTP head warmed: two draft rounds (short + windowed) JIT every pipeline\n", .{});
}
