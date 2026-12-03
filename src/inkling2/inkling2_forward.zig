//! Inkling-2-Mini forward (steps 3–5: the relative-position attention, the looped core and
//! the `attn_res` block query mix).
//! Every loop-expanded visit norms its input (one shared norm on a local layer without loop
//! messages, three on a local layer with them and always three on a full one), runs the split
//! q/k/v/R/t projections, convolves k/v and the gated output over the entry's history window,
//! updates the visit's KV view, reads the padded bias table through `relAttention`, and pushes
//! the attention residual — the first visit of an `attn_res` block starting a fresh stream,
//! later ones adding into it. The loop core saves the prelude state at its first visit,
//! restarts every later pass from it and mixes the previous pass's blocks into the attention
//! inputs as controller-gated messages; the `attn_res` mix (5) re-derives the attention inputs
//! from the block outputs on a real layer above 0 and mixes the output query into the head's
//! input. The routed experts (6) then take the post-attention stream: the `attn_res` mlp query
//! mixes the block outputs, the loop's mlp message controls that mix where a pass carries one,
//! the mlp norm feeds the f32 sigmoid-bias router and the SITU experts, and the convolved
//! result adds back into the stream — the entry-window writeback collecting all four channels'
//! convolve-replaced tails together.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const dflash = @import("../dflash.zig");
const ink = @import("inkling2_attention.zig");
const inkling2_state = @import("inkling2_state.zig");
const sushi_exl3 = @import("sushi_exl3");
const arch_moe = @import("../arch/moe.zig");
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;

// ── op shorthands, the same shape `inkling2_attention`'s private ones take ──

fn toF32(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, .float32, s));
    return out;
}

fn toBf16(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, .bfloat16, s));
    return out;
}

fn matmul(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, a, b, s));
    return out;
}

fn reshape(s: mlx.mlx_stream, a: mlx.mlx_array, shape: []const c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, a, shape.ptr, shape.len, s));
    return out;
}

fn transpose(s: mlx.mlx_stream, a: mlx.mlx_array, axes: []const c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_transpose_axes(&out, a, axes.ptr, axes.len, s));
    return out;
}

fn add(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, a, b, s));
    return out;
}

fn subtract(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_subtract(&out, a, b, s));
    return out;
}

fn multiply(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, a, b, s));
    return out;
}

fn sigmoid(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sigmoid(&out, a, s));
    return out;
}

fn zeros(s: mlx.mlx_stream, shape: []const c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_zeros(&out, shape.ptr, shape.len, .float32, s));
    return out;
}
fn concat(s: mlx.mlx_stream, parts: []const mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    const vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, axis, s));
    return out;
}

// ── the looped core's helpers (step 4; reference inkling2.cpp:212-237) ──

/// A second wrapper around `a`'s array: every snapshot held across statements owns its own
/// handle — copying the struct would alias the ctx and double-free at the owners' ends.
fn ownRef(a: mlx.mlx_array) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_array_set(&o, a));
    return o;
}

fn tanh(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_tanh(&out, a, s));
    return out;
}

fn softmax(s: mlx.mlx_stream, a: mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_softmax_axis(&out, a, axis, false, s));
    return out;
}

/// The two query rows `mix` reads out of a `(rows, dim)` cross-pass table.
fn queryRows(s: mlx.mlx_stream, table: mlx.mlx_array, row: usize) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const r: c_int = @intCast(row);
    const dim: c_int = @intCast(mlx.getShape(table)[1]);
    try mlx.check(mlx.mlx_slice(&out, table, &[_]c_int{ r, 0 }, 2, &[_]c_int{ r + 2, dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return out;
}

/// One message stream: row `j` of a `(2, S, dim)` mix result as a bare `(S, dim)` view.
fn messageRow(s: mlx.mlx_stream, m: mlx.mlx_array, j: usize) !mlx.mlx_array {
    const sh = mlx.getShape(m);
    var sl = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sl);
    const r: c_int = @intCast(j);
    try mlx.check(mlx.mlx_slice(&sl, m, &[_]c_int{ r, 0, 0 }, 3, &[_]c_int{ r + 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, sl, &[_]c_int{ sh[1], sh[2] }, 2, s));
    return out;
}

/// Attention over the depth (reference inkling2.cpp:212-225): every bank state and
/// `bank_last` normed as one `(n_states, S, dim)` block, scored against the query's rows
/// (2 for a cross-pass message, 1 or 3 for an `attn_res` mix) with the `1/sqrt(dim)`
/// kq_scale inside the softmax, and weighted back to `(rows, S, dim)` f32.
fn mix(
    self: *Trunk,
    s: mlx.mlx_stream,
    bank: []const mlx.mlx_array,
    bank_last: mlx.mlx_array, // (S, dim) f32
    query: mlx.mlx_array, // (rows, dim) f32
    ones_dim: mlx.mlx_array, // (dim,) all-ones: the gamma-less state norm
    inv_sqrt: mlx.mlx_array, // (1,) 1/sqrt(dim): the softmax kq_scale
) !mlx.mlx_array {
    // states = every bank item in REVERSE push order, `bank_last` last (the reference
    // prepends each block onto the running concat). Each block carries a leading size-1
    // state axis so the concat builds (n_states, S, dim), not a flat (n_states*S, dim).
    const sh = mlx.getShape(bank_last);
    const blk = [_]c_int{ 1, sh[0], sh[1] };
    var states = try reshape(s, bank_last, &blk);
    defer _ = mlx.mlx_array_free(states);
    for (bank) |b| {
        const b3 = try reshape(s, b, &blk);
        defer _ = mlx.mlx_array_free(b3);
        const nxt = try concat(s, &[_]mlx.mlx_array{ b3, states }, 0);
        _ = mlx.mlx_array_free(states);
        states = nxt;
    }
    const normed = try self.rmsNorm(states, ones_dim);
    _ = mlx.mlx_array_free(states);
    states = normed;
    // scores[s, t, q] = sum_d states[s,t,d] * query[q,d] / sqrt(dim)
    const qt = try transpose(s, query, &[_]c_int{ 1, 0 });
    defer _ = mlx.mlx_array_free(qt);
    const scores = try matmul(s, states, qt);
    defer _ = mlx.mlx_array_free(scores);
    const scaled = try multiply(s, scores, inv_sqrt);
    defer _ = mlx.mlx_array_free(scaled);
    // softmax over the state axis per (query row, token), then weight the states back:
    // (S, 2, n_states) @ (S, n_states, dim) batches over tokens -> (S, 2, dim)
    const sw = try transpose(s, scaled, &[_]c_int{ 1, 2, 0 });
    defer _ = mlx.mlx_array_free(sw);
    const probs = try softmax(s, sw, 2);
    defer _ = mlx.mlx_array_free(probs);
    const states_t = try transpose(s, states, &[_]c_int{ 1, 0, 2 });
    defer _ = mlx.mlx_array_free(states_t);
    const out_t = try matmul(s, probs, states_t);
    defer _ = mlx.mlx_array_free(out_t);
    return try transpose(s, out_t, &[_]c_int{ 1, 0, 2 });
}

/// The loop message controller (reference inkling2.cpp:228-237): `h = D·[rms(cur); rms(message)]`
/// — each half gamma-less RMS'd on its OWN `dim` before the join (the reference concats on a
/// fresh axis, so `ggml_rms_norm` runs over `ne[0] = n_embd` per half; a joint norm over
/// `2·dim` would scale the halves against each other) — then
/// `out = (1 − tanh(F·h))·cur + tanh(G·h)·message`.
fn control(
    self: *Trunk,
    s: mlx.mlx_stream,
    cur: mlx.mlx_array,
    message: mlx.mlx_array, // (S, dim) f32
    m: *const inkling2_state.State.CtrlModule,
    ones_dim: mlx.mlx_array, // (dim,) all-ones: the gamma-less half norm and the (1 − forget) subtractand
) !mlx.mlx_array {
    const cur_n = try self.rmsNorm(cur, ones_dim);
    defer _ = mlx.mlx_array_free(cur_n);
    const msg_n = try self.rmsNorm(message, ones_dim);
    defer _ = mlx.mlx_array_free(msg_n);
    const joined = try concat(s, &[_]mlx.mlx_array{ cur_n, msg_n }, 1);
    defer _ = mlx.mlx_array_free(joined);
    const h1 = try matmul(s, joined, m.down);
    defer _ = mlx.mlx_array_free(h1);
    const gain_w = try matmul(s, h1, m.gain);
    defer _ = mlx.mlx_array_free(gain_w);
    const gain = try tanh(s, gain_w);
    defer _ = mlx.mlx_array_free(gain);
    const forget_w = try matmul(s, h1, m.forget);
    defer _ = mlx.mlx_array_free(forget_w);
    const forget = try tanh(s, forget_w);
    defer _ = mlx.mlx_array_free(forget);
    const kept = try subtract(s, ones_dim, forget); // 1 − forget, the ones row broadcasts
    defer _ = mlx.mlx_array_free(kept);
    const kc = try multiply(s, kept, cur);
    defer _ = mlx.mlx_array_free(kc);
    const gm = try multiply(s, gain, message);
    defer _ = mlx.mlx_array_free(gm);
    return try add(s, kc, gm);
}

/// The `[rows, C]` history slice one convolution reads: a fresh view of `state.hist_zeros` on a
/// new chunk (the `[visits, rows, C]` block), else of the entry's stored `[rows, C]` window.
/// Always a NEW handle — `convolve` frees the one it is handed and replaces it with the next
/// chunk's tail, which the entry-window writeback then reads back out of it.
fn histSlice(s: mlx.mlx_stream, base: mlx.mlx_array, v: usize, rows: c_int, c0: c_int, c1: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (mlx.getShape(base).len == 3) {
        const vs: c_int = @intCast(v);
        try mlx.check(mlx.mlx_slice(&out, base, &[_]c_int{ vs, 0, c0 }, 3, &[_]c_int{ vs + 1, rows, c1 }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        // The visit axis comes back as a kept size-1 dim: convolve wants the bare [rows, C] window.
        var bare = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bare);
        try mlx.check(mlx.mlx_reshape(&bare, out, &[_]c_int{ rows, c1 - c0 }, 2, s));
        _ = mlx.mlx_array_free(out);
        return bare;
    } else {
        try mlx.check(mlx.mlx_slice(&out, base, &[_]c_int{ 0, c0 }, 2, &[_]c_int{ rows, c1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    }
    return out;
}

// ── split verify (see the branch in `forwardInkling2With`) ──
// A marked verify block runs one row per pass; the capture arm then appends each
// row's window inputs onto the same `[1, (K-1)+T, C]` rollback contract, so the
// slice at `1 + accepted` still names the window after the accepted row — built
// from rows=1 ticks, exactly the values the serial decode would hold.
threadlocal var split_active: bool = false;
threadlocal var split_row: usize = 0;

/// Runs a `[1, T]` verify block as T sequential `[1, 1]` decode ticks and
/// re-assembles their capped logits (`[1, T, V]`) and tap rows (`[1, T, 4*dim]`).
/// Every row's arithmetic is bit-identical to the serial tick it verifies
/// against (the property the two runs' shared rows=1 forwards already show),
/// so the greedy gate decides on the same logits serial would sample and a
/// rejected round's restored state is serial's own.
fn splitVerifyRows(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array, rows: c_int) anyerror!mlx.mlx_array {
    const s = self.s;
    split_active = true;
    defer split_active = false;
    const saved_all = ctx.capture_hidden_all;
    defer ctx.capture_hidden_all = saved_all;
    // `capture_hidden` (the last row's taps) needs no redirect: each row pass
    // overwrites the caller's handle, so the final value is the last row's —
    // the multi-row contract. `capture_hidden_all` must hold EVERY row's taps,
    // so rows write a temp the parent joins.
    var row_all: mlx.mlx_array = .{ .ctx = null };
    defer {
        if (row_all.ctx != null) _ = mlx.mlx_array_free(row_all);
    }
    if (saved_all != null) row_all = mlx.mlx_array_new();

    var logits_parts: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (logits_parts.items) |a| _ = mlx.mlx_array_free(a);
        logits_parts.deinit(self.allocator);
    }
    var tap_parts: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (tap_parts.items) |a| _ = mlx.mlx_array_free(a);
        tap_parts.deinit(self.allocator);
    }

    for (0..@as(usize, @intCast(rows))) |j| {
        split_row = j;
        var row_ids = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row_ids);
        const j_c: c_int = @intCast(j);
        const start = [_]c_int{ 0, j_c };
        const stop = [_]c_int{ 1, j_c + 1 };
        const stride = [_]c_int{ 1, 1 };
        try mlx.check(mlx.mlx_slice(&row_ids, token_ids, &start, 2, &stop, 2, &stride, 2, s));
        if (saved_all != null) ctx.capture_hidden_all = &row_all;
        const lg = try forwardInkling2With(self, ctx, row_ids);
        try logits_parts.append(self.allocator, lg);
        if (saved_all != null and row_all.ctx != null) try tap_parts.append(self.allocator, try ownRef(row_all));
    }
    if (saved_all) |target| {
        if (tap_parts.items.len > 0) {
            const all = try concat(s, tap_parts.items, 1);
            defer _ = mlx.mlx_array_free(all);
            try mlx.check(mlx.mlx_array_set(target, all));
        }
    }
    return try concat(s, logits_parts.items, 1);
}

pub fn forwardInkling2With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    if (comptime !@hasField(@TypeOf(self.arch_state), "inkling2")) return error.UnimplementedInkling2Forward;
    const state = &self.arch_state.inkling2;
    const c = self.config.inkling2 orelse return error.MissingInkling2Config;
    const s = self.s;
    const eps = self.config.rms_norm_eps;

    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    if (ctx.arch_ctx.inkling2.stream_in) |stream| {
        try mlx.check(mlx.mlx_array_set(&h, stream));
    } else {
        _ = mlx.mlx_array_free(h);
        h = try self.embedding(token_ids);
    }
    // The tower's rows land at the image pads of the RAW embedding stream, before the
    // embed norm — the splice every other arch takes (qwen4_forward.zig:1897); the helper
    // frees `h` and returns the spliced replacement, or `h` itself off prefill.
    h = try self.applyVisionEmbeddingsWith(ctx, h, token_ids);
    var emb_normed = try self.rmsNorm(h, state.embed_norm);
    _ = mlx.mlx_array_free(h);
    h = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(emb_normed);

    const entries = ctx.ssm_entries orelse return error.UnimplementedInkling2SsmState;
    // A rejected round's rollback restores windows through the shared `[1, K-1, C]` helper
    // (the GDN batch convention); inkling2's windows carry no batch axis — squeeze the
    // restored shape back so `histSlice`'s 2-D branch and the writeback stay consistent.
    for (entries) |*e| {
        if (e.conv_state.ctx != null and mlx.getShape(e.conv_state).len == 3) {
            const sh = mlx.getShape(e.conv_state);
            var sq = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(sq);
            const sq_shape = [_]c_int{ sh[1], sh[2] };
            try mlx.check(mlx.mlx_reshape(&sq, e.conv_state, &sq_shape, 2, s));
            _ = mlx.mlx_array_free(e.conv_state);
            e.conv_state = sq;
        }
    }
    if (ctx.batch_slots != null) return error.UnimplementedInkling2BatchedDecode;
    const offset: usize = ctx.moe_seq_offset.*;
    const rows: c_int = @intCast(mlx.getShape(token_ids)[1]);
    // A marked spec-verify block runs its rows as sequential rows=1 decode ticks:
    // one wide forward's GEMM shapes round differently than the serial decode the
    // gate compares against (measured: `last_out` row0 off by 0.113 on a
    // bit-equal state at off27), and those roundings both flip greedy argmaxes
    // at near-ties and drift the f32 conv windows the rollback restores.
    if (ctx.arch_ctx.inkling2.verify_rows and rows > 1) {
        return splitVerifyRows(self, ctx, token_ids, rows);
    }
    const fresh = offset == 0;
    const off_c: c_int = @intCast(offset);

    const heads: c_int = @intCast(c.heads);
    const kvh: c_int = @intCast(c.kv_heads);
    const hd: c_int = @intCast(c.head_dim);
    const dim: c_int = @intCast(c.dim);
    const drel: c_int = @intCast(c.d_rel);
    const extent: c_int = @intCast(c.rel_extent);
    const window: c_int = @intCast(c.window);
    const kconv: c_int = @intCast(c.sconv_kernel);
    const kvch: c_int = kvh * hd;
    const visits: usize = self.config.num_hidden_layers;
    const hrows: c_int = kconv - 1;
    const floor: f32 = @floatFromInt(c.log_floor);

    // The loop works the residual stream row-major (S, 2304); only the head's input and the
    // returned logits carry the batch axis.
    var cur = try reshape(s, emb_normed, &[_]c_int{ rows, dim });
    _ = mlx.mlx_array_free(emb_normed);
    emb_normed = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(cur);
    // Boundary zero (the kld/capture input slot): the residual entering the first layer —
    // the embed-normed stream, before any visit (qwen35_forward.zig:40).
    if (ctx.capture_layers) |cl| if (cl.input) |slot| {
        _ = mlx.mlx_array_set(slot, cur);
    };

    // MTP feature taps (step 7): when a capture is armed, the four `target_layer_ids`
    // hiddens ride `capture_hidden(_all)` as ONE `4*dim` feature row per token —
    // `[tap 5, tap 23, tap 41, final-norm]`. The first three are the residual stream AFTER
    // their visit completes (the repo's DFlash contract — `hidden_states[i+1]` semantics,
    // `model_handle.zig:25-28`); the id==depth sentinel (48) is the trunk's FINAL-NORM
    // OUTPUT, matching vLLM's target capture exactly (`Inkling2DSparkConfig`: "the last id,
    // the target's num_layer_visits, is its final-norm output"; `model.py` appends `out`
    // after the layer loop) — which is `final` below, the very vector the lm_head consumes.
    // (vLLM reads the first three taps as the AttnRes partial ENTERING each visit — one
    // visit earlier than this contract's after-visit reading; ids and sentinel follow the
    // contract as written, and the discrepancy is flagged for the runtime KLD check.)
    const mtp_taps: ?[3]usize = if (c.mtp) |mp| blk: {
        if (mp.n_targets != 4) break :blk null; // one feature row is exactly four taps
        if (ctx.capture_hidden == null and ctx.capture_hidden_all == null) break :blk null;
        break :blk .{ mp.targets[0], mp.targets[1], mp.targets[2] };
    } else null;
    var tap_rows: [3]?mlx.mlx_array = .{ null, null, null };
    defer for (&tap_rows) |*t| {
        if (t.*) |a| _ = mlx.mlx_array_free(a);
    };

    // The pre-attention snapshots the loop messages (step 4) and the `attn_res` mix (step 5)
    // read; each appended snapshot is owned by the list and freed with it.
    var blocks: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (blocks.items) |a| _ = mlx.mlx_array_free(a);
        blocks.deinit(self.allocator);
    }

    // ── the loop's cross-pass state (step 4): the prelude every core pass restarts from
    //    and the previous pass's core blocks its messages mix over — every wrapper here is
    //    owned by this forward and freed exactly once below ──
    var prelude_blocks: std.ArrayList(mlx.mlx_array) = .empty;
    var bank: std.ArrayList(mlx.mlx_array) = .empty;
    var prelude_cur: mlx.mlx_array = .{ .ctx = null };
    var bank_last: mlx.mlx_array = .{ .ctx = null };
    defer {
        for (prelude_blocks.items) |a| _ = mlx.mlx_array_free(a);
        prelude_blocks.deinit(self.allocator);
        for (bank.items) |a| _ = mlx.mlx_array_free(a);
        bank.deinit(self.allocator);
        if (prelude_cur.ctx != null) _ = mlx.mlx_array_free(prelude_cur);
        if (bank_last.ctx != null) _ = mlx.mlx_array_free(bank_last);
    }

    // The gamma-less RMS weights the loop's norms take (the reference ships no gamma for
    // either one) and the mix softmax's 1/sqrt(dim) kq_scale.
    var ones_dim = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_dim);
    try mlx.check(mlx.mlx_ones(&ones_dim, &[_]c_int{ dim }, 1, .float32, s));
    const kq_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dim)));
    const inv_sqrt = mlx.mlx_array_new_data(&kq_scale, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(inv_sqrt);

    // The routed experts (step 6, bound by 6A): every real layer's EXL3 bank and dense router.
    const moe_ws = state.moe orelse return error.MissingInkling2Moe;

    for (0..visits) |v| {
        const real = c.realLayer(v);
        const l = &state.layers[real];
        const local = c.isLocal(real);

        // ── the looped core (step 4, reference inkling2.cpp:307-351): pass 1 saves the
        //    prelude state every later pass restarts from; passes 2+ bank the previous
        //    pass's core blocks and mix them into this visit's messages ──
        const pass = c.passOf(v);
        var messages: [4]?mlx.mlx_array = .{ null, null, null, null };
        defer {
            for (messages) |m| {
                if (m) |a| _ = mlx.mlx_array_free(a);
            }
        }
        if (pass >= 1 and real == @as(usize, c.loop.core_start)) {
            if (pass == 1) {
                // save: own the snapshots — `blocks`/`cur` keep flowing and freeing theirs
                prelude_cur = try ownRef(cur);
                for (blocks.items) |a| {
                    const cp = try ownRef(a);
                    errdefer _ = mlx.mlx_array_free(cp);
                    try prelude_blocks.append(self.allocator, cp);
                }
            } else {
                // restart (reference :329-333): the previous pass's core blocks — past the
                // prelude and its core_start snapshot — become the bank, then the stream
                // returns to the prelude state. Every new snapshot is owned before the
                // source wrappers are freed; the prelude's wrappers stay with the prelude.
                for (bank.items) |a| _ = mlx.mlx_array_free(a);
                bank.clearRetainingCapacity();
                if (bank_last.ctx != null) _ = mlx.mlx_array_free(bank_last);
                bank_last = .{ .ctx = null };
                for (blocks.items[prelude_blocks.items.len + 1 ..]) |a| {
                    const cp = try ownRef(a);
                    errdefer _ = mlx.mlx_array_free(cp);
                    try bank.append(self.allocator, cp);
                }
                bank_last = try ownRef(cur);
                _ = mlx.mlx_array_free(cur);
                cur = .{ .ctx = null };
                for (blocks.items) |a| _ = mlx.mlx_array_free(a);
                blocks.clearRetainingCapacity();
                for (prelude_blocks.items) |a| {
                    const cp = try ownRef(a);
                    errdefer _ = mlx.mlx_array_free(cp);
                    try blocks.append(self.allocator, cp);
                }
                cur = try ownRef(prelude_cur);
            }
        }
        if (pass >= 2) {
            // rows: (attn, mlp) from the cross-pass queries, (k, v) from the kv ones
            // (reference :336-350); message j takes its module's row.
            const row: usize = 2 * (real - @as(usize, c.loop.core_start));
            const q_attn = try queryRows(s, state.middle_cycle_cross_pass_queries, row);
            defer _ = mlx.mlx_array_free(q_attn);
            const q_kv = try queryRows(s, state.middle_cycle_cross_pass_kv_queries, row);
            defer _ = mlx.mlx_array_free(q_kv);
            const m_attn = try mix(self, s, bank.items, bank_last, q_attn, ones_dim, inv_sqrt);
            defer _ = mlx.mlx_array_free(m_attn);
            const m_kv = try mix(self, s, bank.items, bank_last, q_kv, ones_dim, inv_sqrt);
            defer _ = mlx.mlx_array_free(m_kv);
            messages[0] = try messageRow(s, m_attn, 0); // attn/q
            messages[1] = try messageRow(s, m_kv, 0); // k
            messages[2] = try messageRow(s, m_kv, 1); // v
            messages[3] = try messageRow(s, m_attn, 1); // mlp — step 6 applies it (reference :460-464)
        }

        // ── attention inputs: the stream three times, re-derived from the `attn_res`
        //    block query mix on a real layer above 0 (step 5, reference :363-372), then
        //    loop messages control each one before its norm (reference :374-393) ──
        const has_msg = messages[0] != null;
        var inputs = [_]mlx.mlx_array{ cur, cur, cur };
        var inputs_owned = [_]bool{ false, false, false };
        defer {
            for (inputs, inputs_owned) |a, o| {
                if (o) _ = mlx.mlx_array_free(a);
            }
        }
        if (real > 0) {
            // reference :367-372: `mixed = mix(blocks, cur, attn_query)`; row 0 feeds all
            // three inputs on a local layer (one row exists), row j (q, k, v) on a full one.
            const mixed = try mix(self, s, blocks.items, cur, l.attn_res.attn_query, ones_dim, inv_sqrt);
            defer _ = mlx.mlx_array_free(mixed);
            for (0..3) |j| {
                inputs[j] = try messageRow(s, mixed, if (local) 0 else j);
                inputs_owned[j] = true;
            }
        }
        if (has_msg) {
            // the messages enter before the input norms, so each input becomes its own stream
            for (0..3) |j| {
                const cm = switch (j) {
                    0 => &l.ctrl.attn,
                    1 => &l.ctrl.k,
                    else => &l.ctrl.v,
                };
                const ctl = try control(self, s, inputs[j], messages[j].?, cm, ones_dim);
                if (inputs_owned[j]) _ = mlx.mlx_array_free(inputs[j]);
                inputs[j] = ctl;
                inputs_owned[j] = true;
            }
        }

        // ── input norms (reference :382-393): one shared norm on a local layer without
        //    messages, three on a local layer with them and always three on a full one —
        //    each taken to a single f32 view for the matmul paths ──
        const cur_bf = try toBf16(s, inputs[0]);
        defer _ = mlx.mlx_array_free(cur_bf);
        const norm0 = try self.rmsNorm(cur_bf, if (local) l.attn_norm else l.q_input_norm);
        defer _ = mlx.mlx_array_free(norm0);
        const normed0_f = try toF32(s, norm0);
        defer _ = mlx.mlx_array_free(normed0_f);
        var owned1: ?mlx.mlx_array = null;
        var owned2: ?mlx.mlx_array = null;
        defer {
            if (owned1) |a| _ = mlx.mlx_array_free(a);
            if (owned2) |a| _ = mlx.mlx_array_free(a);
        }
        var normed1_f = normed0_f;
        var normed2_f = normed0_f;
        if (!local or has_msg) {
            // three separate norms: the full layer's q/k/v input norms, the local layer's
            // one attn_norm over each message-controlled input (reference :382-385, :389-392)
            var cast1: ?mlx.mlx_array = null;
            var cast2: ?mlx.mlx_array = null;
            defer {
                if (cast1) |a| _ = mlx.mlx_array_free(a);
                if (cast2) |a| _ = mlx.mlx_array_free(a);
            }
            const bf1: mlx.mlx_array = if (has_msg) blk: {
                cast1 = try toBf16(s, inputs[1]);
                break :blk cast1.?;
            } else cur_bf;
            const bf2: mlx.mlx_array = if (has_msg) blk: {
                cast2 = try toBf16(s, inputs[2]);
                break :blk cast2.?;
            } else cur_bf;
            const n1 = try self.rmsNorm(bf1, if (local) l.attn_norm else l.k_input_norm);
            defer _ = mlx.mlx_array_free(n1);
            owned1 = try toF32(s, n1);
            const n2 = try self.rmsNorm(bf2, if (local) l.attn_norm else l.v_input_norm);
            defer _ = mlx.mlx_array_free(n2);
            owned2 = try toF32(s, n2);
            normed1_f = owned1.?;
            normed2_f = owned2.?;
        }

        // ── q: project, fold heads, L2-clip per head, log-scale on a full layer, fold to
        //    (kv_heads, 3S, head_dim) for the grouped read ──
        const q = try matmul(s, normed0_f, l.wq_du);
        defer _ = mlx.mlx_array_free(q);
        const q2 = try reshape(s, q, &[_]c_int{ rows, heads, hd });
        defer _ = mlx.mlx_array_free(q2);
        const q3 = try transpose(s, q2, &[_]c_int{ 1, 0, 2 });
        defer _ = mlx.mlx_array_free(q3);
        const q4 = try ink.clipL2(s, q3, l.q_scale, c.q_clip, eps);
        defer _ = mlx.mlx_array_free(q4);
        var q5 = q4;
        var q5_owned = false;
        defer {
            if (q5_owned) _ = mlx.mlx_array_free(q5);
        }
        if (!local) {
            q5 = try ink.logScaleTau(s, q4, off_c, rows, floor, c.log_alpha);
            q5_owned = true;
        }
        const q6 = try transpose(s, q5, &[_]c_int{ 1, 0, 2 });
        defer _ = mlx.mlx_array_free(q6);
        const q7 = try reshape(s, q6, &[_]c_int{ rows, kvh, 3, hd });
        defer _ = mlx.mlx_array_free(q7);
        const q8t = try transpose(s, q7, &[_]c_int{ 1, 0, 2, 3 });
        defer _ = mlx.mlx_array_free(q8t);
        const q8 = try reshape(s, q8t, &[_]c_int{ kvh, rows * 3, hd });
        defer _ = mlx.mlx_array_free(q8);

        // ── k: project (dynamic taps on a full layer), convolve over the window's k channel,
        //    then L2-clip per head — no per-head scale on k ──
        const k = try matmul(s, normed1_f, l.wk_dv);
        defer _ = mlx.mlx_array_free(k);
        var k_dyn: ?mlx.mlx_array = null;
        defer {
            if (k_dyn) |a| _ = mlx.mlx_array_free(a);
        }
        if (!local) {
            const kd = try matmul(s, normed1_f, l.k_weight_proj.?);
            defer _ = mlx.mlx_array_free(kd);
            k_dyn = try reshape(s, kd, &[_]c_int{ rows, kvh, kconv });
        }
        if (!fresh and entries[v].conv_state.ctx == null) return error.MissingInkling2ConvState;
        const base = if (fresh) state.hist_zeros else entries[v].conv_state;
        var hk = try histSlice(s, base, v, hrows, 0, kvch);
        defer _ = mlx.mlx_array_free(hk);
        const kwin = try ink.convolve(s, &l.k_conv, &hk, k, k_dyn, kvh, hd);
        defer _ = mlx.mlx_array_free(kwin);
        const k1 = try reshape(s, kwin, &[_]c_int{ rows, kvh, hd });
        defer _ = mlx.mlx_array_free(k1);
        const k2 = try transpose(s, k1, &[_]c_int{ 1, 0, 2 });
        defer _ = mlx.mlx_array_free(k2);
        const k3 = try ink.clipL2(s, k2, null, c.q_clip, eps);
        defer _ = mlx.mlx_array_free(k3);
        const k4 = try toBf16(s, k3);
        defer _ = mlx.mlx_array_free(k4);
        const k_rows = try reshape(s, k4, &[_]c_int{ 1, kvh, rows, hd });
        defer _ = mlx.mlx_array_free(k_rows);

        // ── v: project (dynamic taps on a full layer), convolve over the v channel, then the
        //    gamma-less value RMS per (token, head) — no clip on v ──
        const v0 = try matmul(s, normed2_f, l.wv_dv);
        defer _ = mlx.mlx_array_free(v0);
        var v_dyn: ?mlx.mlx_array = null;
        defer {
            if (v_dyn) |a| _ = mlx.mlx_array_free(a);
        }
        if (!local) {
            const vd = try matmul(s, normed2_f, l.v_weight_proj.?);
            defer _ = mlx.mlx_array_free(vd);
            v_dyn = try reshape(s, vd, &[_]c_int{ rows, kvh, kconv });
        }
        var hv = try histSlice(s, base, v, hrows, kvch, 2 * kvch);
        defer _ = mlx.mlx_array_free(hv);
        const vwin = try ink.convolve(s, &l.v_conv, &hv, v0, v_dyn, kvh, hd);
        defer _ = mlx.mlx_array_free(vwin);
        const v1 = try reshape(s, vwin, &[_]c_int{ rows, kvh, hd });
        defer _ = mlx.mlx_array_free(v1);
        const v2 = try toBf16(s, v1);
        defer _ = mlx.mlx_array_free(v2);
        const v3 = try self.rmsNorm(v2, state.ones_v);
        defer _ = mlx.mlx_array_free(v3);
        const v4 = try transpose(s, v3, &[_]c_int{ 1, 0, 2 });
        defer _ = mlx.mlx_array_free(v4);
        const v_rows = try reshape(s, v4, &[_]c_int{ 1, kvh, rows, hd });
        defer _ = mlx.mlx_array_free(v_rows);

        // ── the visit's KV: a local layer reads at most the sliding-window tail, a full layer
        //    the whole prefix ──
        const total: c_int = off_c + rows;
        const sliding = trunk.slidingViewFor(&self.config, total, rows);
        const max_kv: u32 = if (local) sliding.span else 0;
        var view = try ctx.cache.update(@intCast(v), k_rows, v_rows, s, max_kv);
        defer view.deinit();

        // ── R: the relative-position projection → per-head bias columns, padded on the last
        //    axis with the out-of-range slot the clamped distance can land on ──
        const r0 = try matmul(s, normed0_f, l.wr_du);
        defer _ = mlx.mlx_array_free(r0);
        const r1 = try reshape(s, r0, &[_]c_int{ rows, heads, drel });
        defer _ = mlx.mlx_array_free(r1);
        const r2 = try transpose(s, r1, &[_]c_int{ 1, 0, 2 });
        defer _ = mlx.mlx_array_free(r2);
        const r3 = try ink.clipL2(s, r2, l.rel_scale, c.rel_clip, eps);
        defer _ = mlx.mlx_array_free(r3);
        var r4 = r3;
        var r4_owned = false;
        defer {
            if (r4_owned) _ = mlx.mlx_array_free(r4);
        }
        if (!local) {
            r4 = try ink.logScaleTau(s, r3, off_c, rows, floor, c.log_alpha);
            r4_owned = true;
        }
        const b0 = try matmul(s, r4, l.rel_proj);
        defer _ = mlx.mlx_array_free(b0);
        const zcol = try zeros(s, &[_]c_int{ heads, rows, 1 });
        defer _ = mlx.mlx_array_free(zcol);
        const b1 = try concat(s, &[_]mlx.mlx_array{ b0, zcol }, 2);
        defer _ = mlx.mlx_array_free(b1);
        const b2 = try reshape(s, b1, &[_]c_int{ kvh, 3, rows, extent + 1 });
        defer _ = mlx.mlx_array_free(b2);
        const b3 = try transpose(s, b2, &[_]c_int{ 0, 2, 1, 3 });
        defer _ = mlx.mlx_array_free(b3);
        var table = try reshape(s, b3, &[_]c_int{ kvh, rows * 3, extent + 1 });
        defer _ = mlx.mlx_array_free(table);

        // ── t: the per-query sink logit, folded the same way and broadcast-subtracted from
        //    every table column — the padded slot reads −t, as the reference does ──
        const t0 = try matmul(s, normed0_f, l.sink_proj);
        defer _ = mlx.mlx_array_free(t0);
        const t1 = try reshape(s, t0, &[_]c_int{ rows, kvh, 3 });
        defer _ = mlx.mlx_array_free(t1);
        const t2 = try transpose(s, t1, &[_]c_int{ 1, 0, 2 });
        defer _ = mlx.mlx_array_free(t2);
        const t3 = try reshape(s, t2, &[_]c_int{ kvh, rows * 3, 1 });
        defer _ = mlx.mlx_array_free(t3);
        const table_biased = try subtract(s, table, t3);
        _ = mlx.mlx_array_free(table);
        table = table_biased;

        // ── attention over the visit's view: distances, the causal/band mask and the appended
        //    sink column all live inside relAttention ──
        const attn0 = try ink.relAttention(s, view, q8, table, 0, rows, local, window, extent);
        defer _ = mlx.mlx_array_free(attn0);
        const a1 = try reshape(s, attn0, &[_]c_int{ kvh, rows, 3, hd });
        defer _ = mlx.mlx_array_free(a1);
        const a2 = try transpose(s, a1, &[_]c_int{ 1, 0, 2, 3 });
        defer _ = mlx.mlx_array_free(a2);
        const attn = try reshape(s, a2, &[_]c_int{ rows, heads, hd });
        defer _ = mlx.mlx_array_free(attn);

        // ── sigmoid-gated output, projected back and convolved into the attn-post channel ──
        const g0 = try matmul(s, normed0_f, l.gate_attn);
        defer _ = mlx.mlx_array_free(g0);
        const g1 = try reshape(s, g0, &[_]c_int{ rows, heads, hd });
        defer _ = mlx.mlx_array_free(g1);
        const gate = try sigmoid(s, g1);
        defer _ = mlx.mlx_array_free(gate);
        const gated = try multiply(s, attn, gate);
        defer _ = mlx.mlx_array_free(gated);
        const g2 = try reshape(s, gated, &[_]c_int{ rows, heads * hd });
        defer _ = mlx.mlx_array_free(g2);
        const g3 = try toBf16(s, g2);
        defer _ = mlx.mlx_array_free(g3);
        const o0 = try matmul(s, g3, l.wo_ud);
        defer _ = mlx.mlx_array_free(o0);
        const o1 = try toF32(s, o0);
        defer _ = mlx.mlx_array_free(o1);
        var hap = try histSlice(s, base, v, hrows, 2 * kvch, 2 * kvch + dim);
        defer _ = mlx.mlx_array_free(hap);
        var contrib = try ink.convolve(s, &l.attn_sconv, &hap, o1, null, kvh, hd);
        defer _ = mlx.mlx_array_free(contrib);

        // ── attention residual: a block's first visit starts a fresh stream from the snapshot,
        //    later ones add the contribution into the pre-attention stream; the routed experts
        //    take this post-attention stream as their residual input ──
        var inp = cur;
        cur = .{ .ctx = null };
        defer _ = mlx.mlx_array_free(inp);
        if (v % @as(usize, c.res_block) == 0) {
            try blocks.append(self.allocator, inp);
            inp = .{ .ctx = null };
            cur = contrib;
            contrib = .{ .ctx = null };
        } else {
            cur = try add(s, inp, contrib);
        }

        // ── routed experts (step 6, reference inkling2.cpp:456-485): the post-attention stream
        //    is the FFN's residual input; the `attn_res` mlp query mixes the block outputs, the
        //    loop's mlp message controls that mix where a pass carries one, the mlp norm feeds
        //    the f32 sigmoid-bias router and the SITU experts, and the convolved result adds
        //    back into the stream ──
        const ffn_inp = cur;
        cur = .{ .ctx = null };
        defer _ = mlx.mlx_array_free(ffn_inp);
        const mixed = try mix(self, s, blocks.items, ffn_inp, l.attn_res.mlp_query, ones_dim, inv_sqrt);
        defer _ = mlx.mlx_array_free(mixed);
        const mixed_r = try reshape(s, mixed, &[_]c_int{ rows, dim });
        defer _ = mlx.mlx_array_free(mixed_r);
        var stream = mixed_r;
        var stream_owned = false;
        defer {
            if (stream_owned) _ = mlx.mlx_array_free(stream);
        }
        if (messages[3]) |msg| {
            // pass>=2 core visits only (reference :461-464); the mix stands without one.
            stream = try control(self, s, mixed_r, msg, &l.ctrl.mlp, ones_dim);
            stream_owned = true;
        }
        const mlp_bf = try toBf16(s, stream);
        defer _ = mlx.mlx_array_free(mlp_bf);
        const normed = try self.rmsNorm(mlp_bf, l.mlp_norm);
        defer _ = mlx.mlx_array_free(normed);
        const normed_f = try toF32(s, normed);
        defer _ = mlx.mlx_array_free(normed_f);
        const router_x = try reshape(s, normed_f, &[_]c_int{ 1, rows, dim });
        defer _ = mlx.mlx_array_free(router_x);
        const mw = &moe_ws[real];
        const logits = if (try arch_moe.routerLogits(self, router_x, mw)) |given| given else try mw.router.apply(self.linearCtx(), router_x);
        defer _ = mlx.mlx_array_free(logits);
        const bias = mw.expert_bias orelse return error.MissingInkling2ExpertBias;
        const routing = try arch_moe.biasRouting(self, logits, bias);
        defer _ = mlx.mlx_array_free(routing.inds);
        defer _ = mlx.mlx_array_free(routing.norm_scores);
        defer if (routing.gate_logit.ctx != null) {
            _ = mlx.mlx_array_free(routing.gate_logit);
        };
        // The convert step's activation capture records this layer's MLP input rows and
        // global expert ids here, exactly where the generic MoE path records its own
        // (`observeGateUp` is a no-op with no collector armed). Both sides are flattened
        // to [rows, dim]/[rows, top_k]: the routing hands back [1, rows, top_k].
        if (self.imatrix) |col| {
            const xsh = mlx.getShape(normed);
            const x2 = try reshape(s, normed, &[_]c_int{ rows, @intCast(xsh[xsh.len - 1]) });
            defer _ = mlx.mlx_array_free(x2);
            const ish = mlx.getShape(routing.inds);
            const ids2d = try reshape(s, routing.inds, &[_]c_int{ rows, @intCast(ish[ish.len - 1]) });
            defer _ = mlx.mlx_array_free(ids2d);
            try col.observeGateUp(real, x2, ids2d);
        }
        const expert_x = try reshape(s, normed, &[_]c_int{ 1, rows, dim });
        defer _ = mlx.mlx_array_free(expert_x);
        const ffn = if (self.expert_stream != null)
            try self.moeMLPStreamedWithRouting(
                ctx,
                expert_x,
                mw,
                @intCast(real),
                routing.inds,
                routing.norm_scores,
                logits,
                c.gate_softcap,
                c.up_softcap,
            )
        else
            try sushi_exl3.moeSitu(s, expert_x, mw.routedBank(), routing.inds, routing.norm_scores, self.config.expertDecode(), false, c.gate_softcap, c.up_softcap);
        defer _ = mlx.mlx_array_free(ffn);
        const ffn2 = try reshape(s, ffn, &[_]c_int{ rows, dim });
        defer _ = mlx.mlx_array_free(ffn2);
        var hffn = try histSlice(s, base, v, hrows, 2 * kvch + dim, 2 * kvch + 2 * dim);
        defer _ = mlx.mlx_array_free(hffn);
        const ffn_out = try ink.convolve(s, &l.mlp_sconv, &hffn, ffn2, null, kvh, hd);
        defer _ = mlx.mlx_array_free(ffn_out);

        // PLD spec-verify capture (step 7): the conv1d input `[1, (K-1)+T, 6656]` — the
        // pre-verify window above the four chunk inputs (the row convention
        // `ssmRollbackFromCapture` slices at `1+accepted`) — so a rejected round rolls the
        // windows back without a re-forward. Armed only by `ctx.capture_ssm_seq` (the verify
        // pass); a fresh entry has no window yet, and the round-end cleanup frees it.
        if (ctx.capture_ssm_seq and entries[v].conv_state.ctx != null and
            mlx.getShape(entries[v].conv_state).len == 2 and mlx.getShape(entries[v].conv_state)[0] == hrows)
        {
            const ffn2_32 = try toF32(s, ffn2); // the capture rides the windows' f32
            defer _ = mlx.mlx_array_free(ffn2_32);
            const chunk4 = try concat(s, &[_]mlx.mlx_array{ k, v0, o1, ffn2_32 }, 1); // (T, 6656)
            defer _ = mlx.mlx_array_free(chunk4);
            if (split_active and split_row > 0 and entries[v].spec_conv_input.ctx != null) {
                // A split verify's later rows continue the accumulated capture:
                // [pre-verify window | row0 … row{split_row}], keeping the
                // `[1, (K-1)+T, C]` contract the rollback slice at
                // `1 + accepted` reads (rows=1 tick inputs — serial's own values).
                const prev = entries[v].spec_conv_input;
                const psh = mlx.getShape(prev);
                const c2 = try reshape(s, chunk4, &[_]c_int{ 1, rows, psh[2] });
                defer _ = mlx.mlx_array_free(c2);
                const joined = try concat(s, &[_]mlx.mlx_array{ prev, c2 }, 1);
                _ = mlx.mlx_array_free(prev);
                entries[v].spec_conv_input = joined;
            } else {
                const combined = try concat(s, &[_]mlx.mlx_array{ entries[v].conv_state, chunk4 }, 0); // (K-1+T, 6656)
                defer _ = mlx.mlx_array_free(combined);
                const cap_shape = [_]c_int{ 1, hrows + rows, 2 * kvch + 2 * dim };
                const cap = try reshape(s, combined, &cap_shape);
                if (entries[v].spec_conv_input.ctx != null) _ = mlx.mlx_array_free(entries[v].spec_conv_input);
                entries[v].spec_conv_input = cap;
            }
        }

        // ── entry-window writeback: the four convolved channels' next history rows — k, v,
        //    attn-post and now ffn-post — replacing the entry's stored window ──
        var win = try concat(s, &[_]mlx.mlx_array{ hk, hv, hap, hffn }, 1);
        errdefer _ = mlx.mlx_array_free(win);
        if (entries[v].conv_state.ctx != null) _ = mlx.mlx_array_free(entries[v].conv_state);
        entries[v].conv_state = win;
        entries[v].initialized = true;
        win = .{ .ctx = null };

        cur = try add(s, ffn_inp, ffn_out);

        // The capture contract (`hidden_states[visit+1]`, model_handle.zig:25-28): the
        // residual after this visit's FFN add — the boundary the kld/capture chain reads
        // for the next layer (qwen35_forward.zig:83). Matched on the VISIT index: the
        // loop-expanded depth is what `target_layer_ids`-style ids address. The row is
        // shaped `[1, rows, hidden]` — the DFlash reader concatenates on axis 2 and
        // slices dim 2; the hidden-capture writer accepts either shape, and a forward
        // with no capture armed never reaches this branch.
        if (ctx.capture_layers) |cl| {
            for (cl.ids, 0..) |id, ki| {
                if (@as(usize, id) == v) {
                    var cap = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(cap);
                    const cap_shape = [_]c_int{ 1, rows, dim };
                    try mlx.check(mlx.mlx_reshape(&cap, cur, &cap_shape, 3, s));
                    _ = mlx.mlx_array_set(&cl.out[ki], cap);
                    _ = mlx.mlx_array_free(cap);
                }
            }
        }

        // Tap stash: the stream ENTERING visits 5/23/41 — the reference's AttnRes
        // partial (vLLM reads the taps one visit earlier than the after-visit
        // reading; see `mtp_taps` above). Taps feed the drafter only: the gate is
        // rows=1-exact, so this cannot move byte-equality.
        if (mtp_taps) |ids| {
            for (0..3) |ti| if (v + 1 == ids[ti]) {
                if (tap_rows[ti]) |old| _ = mlx.mlx_array_free(old);
                tap_rows[ti] = null;
                var r = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(r);
                try mlx.check(mlx.mlx_array_set(&r, cur));
                tap_rows[ti] = r;
            };
        }
    }

    // Every forward consumes its rows on the sequence axis (the qwen4/mimo/qwen35 rule):
    // the next visit's conv window, sliding view and log-scale tau read the absolute
    // position. Without this the offset stays 0 and the MTP rollback's
    // `truncate(snap + 1 + accepted)` collapses the KV to the committed rows alone.
    ctx.moe_seq_offset.* += @intCast(rows);

    // ── final mix (step 5, reference inkling2.cpp:489): the output query mixes the block
    //    outputs and the stream into the head's input — blocks is never empty (visit 0
    //    always pushes), so every request takes this path ──
    {
        const mixed = try mix(self, s, blocks.items, cur, state.output_query, ones_dim, inv_sqrt);
        defer _ = mlx.mlx_array_free(mixed);
        const cur_m = try reshape(s, mixed, &[_]c_int{ rows, dim });
        _ = mlx.mlx_array_free(cur);
        cur = cur_m;
    }

    // ── final norm, then the capped head ──
    var final: mlx.mlx_array = undefined;
    {
        const cur_bf = try toBf16(s, cur);
        defer _ = mlx.mlx_array_free(cur_bf);
        _ = mlx.mlx_array_free(cur);
        cur = .{ .ctx = null };
        const flat = try reshape(s, cur_bf, &[_]c_int{ 1, rows, dim });
        defer _ = mlx.mlx_array_free(flat);
        final = try self.rmsNorm(flat, self.final_norm);
    }
    errdefer _ = mlx.mlx_array_free(final);
    // The id==depth sentinel (48 on this pack): the reference stores the target's
    // FINAL-NORM OUTPUT for it — the very vector the lm_head consumes
    // (`Inkling2DSparkConfig`: "the last id … is its final-norm output"; `model.py`
    // appends `out` after the layer loop) — which the in-visit capture cannot reach
    // (visits run 0..depth-1). Only a capture armed with an id equal to the visit
    // count reads it (DFlash's); a KLD capture's ids stop at depth-1, the MTP taps
    // ride `capture_hidden`, and normal generation arms no capture at all.
    if (ctx.capture_layers) |cl| {
        for (cl.ids, 0..) |id, ki| {
            if (@as(usize, id) == visits) _ = mlx.mlx_array_set(&cl.out[ki], final);
        }
    }
    if (mtp_taps != null) {
        // `[1, rows, 4*dim]` = the three stashed taps + the final-norm output, handed to
        // the armed capture targets — one feature row per token for the Markov drafter.
        var parts: [4]mlx.mlx_array = undefined;
        var nparts: usize = 0;
        defer {
            for (parts[0..nparts]) |p| _ = mlx.mlx_array_free(p);
        }
        for (0..3) |ti| {
            const t = tap_rows[ti] orelse return error.MissingInkling2MtpTap;
            parts[nparts] = try reshape(s, t, &[_]c_int{ 1, rows, dim });
            nparts += 1;
        }
        parts[nparts] = try ownRef(final);
        nparts += 1;
        const feats = try concat(s, &parts, 2);
        defer _ = mlx.mlx_array_free(feats);
        if (ctx.capture_hidden_all) |target| {
            try mlx.check(mlx.mlx_array_set(target, feats));
        }
        if (ctx.capture_hidden) |target| {
            const fsh = mlx.getShape(feats);
            var last = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last);
            const st3 = [_]c_int{ 0, rows - 1, 0 };
            const sp3 = [_]c_int{ 1, rows, fsh[2] };
            const ss3 = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&last, feats, &st3, 3, &sp3, 3, &ss3, 3, s));
            try mlx.check(mlx.mlx_array_set(target, last));
        }
    }
    if (ctx.skip_lm_head) return final;
    var logits = try self.lmHeadProject(final, ctx.argmax_only);
    _ = mlx.mlx_array_free(final);
    final = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(logits);
    const capped = try dflash.applyLogitTransforms(logits, 1.0, c.softcap, s);
    _ = mlx.mlx_array_free(logits);
    logits = .{ .ctx = null };
    // The head keeps its padded width (201024): the sampler masks the padding rows past
    // `unpadded_vocab` itself, the same padded logits every other arch hands back.
    return capped;
}
