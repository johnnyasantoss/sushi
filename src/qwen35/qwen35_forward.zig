//! Dense Qwen3.8-27B forward: one bf16 residual stream, standard RMSNorms, GatedDeltaNet on the linear
//! layers and gated full attention every `full_attention_interval`-th layer, dense MLPs (BF16 source) or
//! single-expert EXL3 banks (converted pack). No hyper-connections, PLE, QSA or n-gram; text-only bring-up
//! (scalar RoPE — M-RoPE sections collapse for text; the vision tower and MTP head are later phases).
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const gdn = @import("../gdn.zig");
const ssm_cache = @import("../ssm_cache.zig");
const forward_diag = @import("../forward_diag.zig");
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;
const FullAttnWeights = trunk.FullAttnWeights;
const KVCache = trunk.KVCache;
const DenseKVView = trunk.DenseKVView;
const MAX_BATCH_ROWS = trunk.MAX_BATCH_ROWS;
const layerCap = forward_diag.layerCap;

pub fn forwardQwen35With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    const ml = self.moe_layers.?;
    const cfg = &self.config;
    const offset = ctx.moe_seq_offset.*;
    const entries = ctx.ssm_entries orelse return error.MissingSsmEntries;
    self.spec_capture_ssm = ctx.capture_ssm_seq;
    defer self.spec_capture_ssm = false;

    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    if (ctx.arch_ctx.qwen35.stream_in) |stream| {
        try mlx.check(mlx.mlx_array_set(&h, stream));
    } else {
        _ = mlx.mlx_array_free(h);
        h = try self.embedding(token_ids);
    }
    const x_shape = mlx.getShape(h);
    const batch: c_int = x_shape[0];
    const seq_len: c_int = x_shape[1];
    const is_prefill = seq_len > 1;

    // Boundary zero: the residual entering the first layer.
    if (ctx.capture_layers) |cl| if (cl.input) |slot| {
        _ = mlx.mlx_array_set(slot, h);
    };

    const none_mask = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(none_mask);

    for (0..layerCap(cfg.num_hidden_layers)) |layer_idx| {
        const li: u32 = @intCast(layer_idx);
        const lw = &ml[layer_idx];
        const entry = &entries[layer_idx];

        const normed = try self.rmsNorm(h, lw.input_norm);
        defer _ = mlx.mlx_array_free(normed);
        const attn_out = switch (lw.attn) {
            .linear => |*la| try gdn.gatedDeltaNetProjected(self, normed, la, entry, layer_idx, batch, seq_len, is_prefill, null, false),
            .full => |*fa| try qwen35AttnWith(self, ctx, normed, fa, li, @intCast(offset), batch, seq_len, is_prefill, none_mask),
        };
        defer _ = mlx.mlx_array_free(attn_out);
        {
            var h_new = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&h_new, h, attn_out, self.s));
            _ = mlx.mlx_array_free(h);
            h = h_new;
        }

        const ff_normed = try self.rmsNorm(h, lw.post_attn_norm);
        defer _ = mlx.mlx_array_free(ff_normed);
        const mlp_out = switch (lw.mlp) {
            .moe => |*mw| if (self.expert_stream != null)
                try self.moeMLPStreamed(ctx, ff_normed, mw, @intCast(layer_idx))
            else
                try self.moeMLP(ff_normed, mw),
            .dense => |*dw| try self.denseMLP(ff_normed, dw),
        };
        defer _ = mlx.mlx_array_free(mlp_out);
        {
            var h_new = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&h_new, h, mlp_out, self.s));
            _ = mlx.mlx_array_free(h);
            h = h_new;
        }

        if (ctx.capture_layers) |cl| {
            for (cl.ids, 0..) |id, k| {
                if (id == li) _ = mlx.mlx_array_set(&cl.out[k], h);
            }
        }
    }
    ctx.moe_seq_offset.* += @intCast(seq_len);

    const final = try self.rmsNorm(h, self.final_norm);
    _ = mlx.mlx_array_free(h);
    h = .{ .ctx = null };
    errdefer _ = mlx.mlx_array_free(final);
    if (ctx.capture_hidden_all) |target| try ssm_cache.capturePrefillHidden(self.s, target, final, true);
    if (ctx.capture_hidden) |target| try ssm_cache.capturePrefillHiddenLast(self.s, target, final, true);
    if (ctx.skip_lm_head) return final;
    const logits = try self.lmHeadProject(final, ctx.argmax_only);
    _ = mlx.mlx_array_free(final);
    return logits;
}

/// Gated full attention over separate q/k/v projections: qk-norm, partial scalar RoPE, causal SDPA,
/// the swish (or sigmoid) output gate, then o_proj. Batched decode appends per slot and reads a padded stack.
fn qwen35AttnWith(
    self: *Trunk,
    ctx: *ForwardCtx,
    x: mlx.mlx_array,
    fa: *const FullAttnWeights,
    layer: u32,
    offset: c_int,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    none_mask: mlx.mlx_array,
) !mlx.mlx_array {
    const cfg = &self.config;
    const h_count: c_int = @intCast(cfg.num_attention_heads);
    const kv_h: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    const rope_dims: c_int = @intFromFloat(@as(f32, @floatFromInt(hd)) * cfg.partial_rotary_factor);
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const flat_shape = [_]c_int{ batch, seq_len, h_count * hd };
    const perm = [_]c_int{ 0, 2, 1, 3 };

    const q_proj = try self.qmatmul(x, &fa.q);
    defer _ = mlx.mlx_array_free(q_proj);
    var queries = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(queries);
    var gate = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate);
    if (cfg.attn_output_gate) {
        // q_proj outputs [B, S, 2*H*D]: split into queries + gate, the gate kept 4-D (copy-free elementwise).
        const q_gate_shape = [_]c_int{ batch, seq_len, h_count, hd * 2 };
        var q_gate_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_gate_r);
        try mlx.check(mlx.mlx_reshape(&q_gate_r, q_proj, &q_gate_shape, 4, self.s));
        var split_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(split_vec);
        try mlx.check(mlx.mlx_split(&split_vec, q_gate_r, 2, -1, self.s));
        if (mlx.mlx_vector_array_size(split_vec) != 2) return error.UnexpectedSplitCount;
        try mlx.check(mlx.mlx_vector_array_get(&queries, split_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&gate, split_vec, 1));
    } else {
        const q_shape = [_]c_int{ batch, seq_len, h_count, hd };
        try mlx.check(mlx.mlx_reshape(&queries, q_proj, &q_shape, 4, self.s));
    }

    const k_proj = try self.qmatmul(x, &fa.k);
    defer _ = mlx.mlx_array_free(k_proj);
    const v_proj = try self.qmatmul(x, &fa.v);
    defer _ = mlx.mlx_array_free(v_proj);
    const kv_shape = [_]c_int{ batch, seq_len, kv_h, hd };
    var k_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_r);
    var v_r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_r);
    try mlx.check(mlx.mlx_reshape(&k_r, k_proj, &kv_shape, 4, self.s));
    try mlx.check(mlx.mlx_reshape(&v_r, v_proj, &kv_shape, 4, self.s));
    var v_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_t);
    try mlx.check(mlx.mlx_transpose_axes(&v_t, v_r, &perm, 4, self.s));

    const q_normed = try self.rmsNorm(queries, fa.q_norm);
    defer _ = mlx.mlx_array_free(q_normed);
    const k_normed = try self.rmsNorm(k_r, fa.k_norm);
    defer _ = mlx.mlx_array_free(k_normed);
    var q_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_t);
    var k_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_t);
    try mlx.check(mlx.mlx_transpose_axes(&q_t, q_normed, &perm, 4, self.s));
    try mlx.check(mlx.mlx_transpose_axes(&k_t, k_normed, &perm, 4, self.s));

    const rope_base = mlx.mlx_optional_float{ .value = cfg.rope_theta, .has_value = true };
    var q_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_rope);
    var k_rope = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_rope);
    if (ctx.batch_rope_offsets) |off_arr| {
        try mlx.check(mlx.mlx_fast_rope_dynamic(&q_rope, q_t, rope_dims, false, rope_base, 1.0, off_arr, .{ .ctx = null }, self.s));
        try mlx.check(mlx.mlx_fast_rope_dynamic(&k_rope, k_t, rope_dims, false, rope_base, 1.0, off_arr, .{ .ctx = null }, self.s));
    } else {
        try mlx.check(mlx.mlx_fast_rope(&q_rope, q_t, rope_dims, false, rope_base, 1.0, offset, .{ .ctx = null }, self.s));
        try mlx.check(mlx.mlx_fast_rope(&k_rope, k_t, rope_dims, false, rope_base, 1.0, offset, .{ .ctx = null }, self.s));
    }

    if (ctx.batch_slots) |slots| {
        var attn_out_b = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(attn_out_b);
        var cache_buf: [MAX_BATCH_ROWS]*KVCache = undefined;
        for (slots, 0..) |slot_ctx, i| cache_buf[i] = slot_ctx.cache;
        try KVCache.appendFromStacked(k_rope, v_t, cache_buf[0..slots.len], layer, self.s, 0, self.batched_kv_append_override orelse true);
        const dense_views = try self.allocator.alloc(DenseKVView, slots.len);
        defer {
            for (dense_views) |*dv| dv.deinit();
            self.allocator.free(dense_views);
        }
        for (dense_views) |*dv| dv.* = .{ .k = .{ .ctx = null }, .v = .{ .ctx = null }, .owned = false };
        const kv_len_buf = try self.allocator.alloc(i32, slots.len);
        defer self.allocator.free(kv_len_buf);
        var kv_max: c_int = 0;
        for (slots, 0..) |slot_ctx, i| {
            dense_views[i] = try slot_ctx.cache.denseView(layer, self.s);
            const klen: c_int = mlx.getShape(dense_views[i].k)[2];
            kv_len_buf[i] = klen;
            if (klen > kv_max) kv_max = klen;
        }
        const stacked_k = try self.padAndStackBatchedKV(dense_views, true, kv_max);
        defer _ = mlx.mlx_array_free(stacked_k);
        const stacked_v = try self.padAndStackBatchedKV(dense_views, false, kv_max);
        defer _ = mlx.mlx_array_free(stacked_v);
        const stacked_mask = try self.buildBatchedDecodeMask(kv_len_buf, kv_max, seq_len);
        defer _ = mlx.mlx_array_free(stacked_mask);
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out_b, q_rope, stacked_k, stacked_v, attn_scale, "array", stacked_mask, .{ .ctx = null }, false, self.s));
        return qwen35AttnTail(self, attn_out_b, gate, fa, flat_shape);
    }

    var kv_view = try ctx.cache.update(layer, k_rope, v_t, self.s, 0);
    defer kv_view.deinit();
    var attn_out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_out);
    if (is_prefill) {
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "causal", none_mask, .{ .ctx = null }, false, self.s));
    } else {
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&attn_out, q_rope, kv_view.k, kv_view.v, attn_scale, "", none_mask, .{ .ctx = null }, false, self.s));
    }
    return qwen35AttnTail(self, attn_out, gate, fa, flat_shape);
}

/// Transpose [B,H,S,D] -> [B,S,H,D], apply the output gate (swish for qwen3_5, sigmoid where declared),
/// flatten the contiguous product, project o_proj.
fn qwen35AttnTail(
    self: *Trunk,
    attn_out: mlx.mlx_array,
    gate: mlx.mlx_array,
    fa: *const FullAttnWeights,
    flat_shape: [3]c_int,
) !mlx.mlx_array {
    const perm_back = [_]c_int{ 0, 2, 1, 3 };
    var attn_t = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_t);
    try mlx.check(mlx.mlx_transpose_axes(&attn_t, attn_out, &perm_back, 4, self.s));

    if (self.config.attn_output_gate) {
        var gate_act = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate_act);
        // The qwen3_5 attention output gate is a PLAIN sigmoid: transformers'
        // modeling_qwen3_5.py applies `attn_output * sigmoid(gate)` with no
        // config switch, and the checkpoint's `output_gate_type: "swish"`
        // describes only the GatedDeltaNet norm-gate (RMSNormGated hardcodes
        // silu there — the gdn arms key off kda_sigmoid_out_gate, which stays
        // false for qwen3_5 so the norm-gate keeps its swish). The old swish
        // here (g·sigmoid(g)) was the MLP activation, not this gate — the
        // tiny-fixture parity test pinned this exact divergence.
        try mlx.check(mlx.mlx_sigmoid(&gate_act, gate, self.s));
        var gated_4d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated_4d);
        try mlx.check(mlx.mlx_multiply(&gated_4d, attn_t, gate_act, self.s));
        var gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gated);
        try mlx.check(mlx.mlx_reshape(&gated, gated_4d, &flat_shape, 3, self.s));
        return self.qmatmul(gated, &fa.o);
    }
    var attn_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(attn_flat);
    try mlx.check(mlx.mlx_reshape(&attn_flat, attn_t, &flat_shape, 3, self.s));
    return self.qmatmul(attn_flat, &fa.o);
}
