//! Inkling-2-Mini forward (step 3: the relative-position attention). Every loop-expanded visit
//! norms its input (one shared norm on a local layer, three on a full one), runs the split
//! q/k/v/R/t projections, convolves k/v and the gated output over the entry's history window,
//! updates the visit's KV view, reads the padded bias table through `relAttention`, and pushes
//! the attention residual — the first visit of an `attn_res` block starting a fresh stream,
//! later ones adding into it. The loop core (4), the `attn_res` mix (5) and the routed experts
//! (6) land in their own steps: until then a layer's FFN passes its residual through untouched
//! and the ffn-post history channel stays zeros.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const dflash = @import("../dflash.zig");
const ink = @import("inkling2_attention.zig");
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
    var emb_normed = try self.rmsNorm(h, state.embed_norm);
    _ = mlx.mlx_array_free(h);
    h = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(emb_normed);

    const entries = ctx.ssm_entries orelse return error.UnimplementedInkling2SsmState;
    if (ctx.batch_slots != null) return error.UnimplementedInkling2BatchedDecode;
    const offset: usize = ctx.moe_seq_offset.*;
    const rows: c_int = @intCast(mlx.getShape(token_ids)[1]);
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

    // The ffn-post history channel never moves in step 3: one shared zero block per forward.
    var ffn_zeros = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ffn_zeros);
    try mlx.check(mlx.mlx_zeros(&ffn_zeros, &[_]c_int{ hrows, dim }, 2, .float32, s));

    // The pre-attention snapshots the `attn_res` mix (step 5) reads; each appended snapshot is
    // owned by the list and freed with it.
    var blocks: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (blocks.items) |a| _ = mlx.mlx_array_free(a);
        blocks.deinit(self.allocator);
    }

    for (0..visits) |v| {
        const real = c.realLayer(v);
        const l = &state.layers[real];
        const local = c.isLocal(real);

        // ── input norms (reference: one shared norm on a local layer, three on a full one),
        //    each taken to a single f32 view for the matmul paths ──
        const cur_bf = try toBf16(s, cur);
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
        if (!local) {
            const n1 = try self.rmsNorm(cur_bf, l.k_input_norm);
            defer _ = mlx.mlx_array_free(n1);
            owned1 = try toF32(s, n1);
            const n2 = try self.rmsNorm(cur_bf, l.v_input_norm);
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

        // ── entry-window writeback: the three convolved channels' next history rows plus the
        //    (still zero) ffn-post block, replacing the entry's stored window ──
        var win = try concat(s, &[_]mlx.mlx_array{ hk, hv, hap, ffn_zeros }, 1);
        errdefer _ = mlx.mlx_array_free(win);
        if (entries[v].conv_state.ctx != null) _ = mlx.mlx_array_free(entries[v].conv_state);
        entries[v].conv_state = win;
        entries[v].initialized = true;
        win = .{ .ctx = null };

        // ── attention residual: a block's first visit starts a fresh stream from the snapshot,
        //    later ones add the contribution into the pre-attention stream. The FFN is steps
        //    4–6 — cur carries the attention residual only ──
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
