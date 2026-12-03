//! Inkling-2-Mini's serve path: the trunk shell the server drives, with the bring-up weights bound into it.
//! The trunk's aliasable fields take the weight map's handles — `model_load` keeps the map alive for the trunk's
//! lifetime and `deinitTrunk` frees only what a load builds (`lm_head_wt`), never what it binds — and the arch's
//! own extras (the embedding norm and every per-layer attention array, each an owned f32 copy) live in `State`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const trunk = @import("../trunk.zig");
const kv_quant = @import("../kv_quant.zig");
const imatrix_capture = @import("../imatrix.zig");
const layer_weights = @import("../layer_weights.zig");
const arch_moe = @import("../arch/moe.zig");
const inkling2_state = @import("inkling2_state.zig");
const inkling2_attention = @import("inkling2_attention.zig");
const inkling2_mtp = @import("inkling2_mtp.zig");
const inkling2_load = @import("inkling2_load.zig");
const sushi_exl3 = @import("sushi_exl3");
const Trunk = trunk.Trunk;
const Weights = trunk.Weights;

fn bound(weights: *const Weights, name: []const u8) !mlx.mlx_array {
    return weights.get(name) orelse {
        log.err("inkling2_loop: missing weight {s}\n", .{name});
        return error.MissingWeight;
    };
}

fn ownRef(a: mlx.mlx_array) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_array_set(&o, a));
    return o;
}

/// `model.llm.layers.{n}{suffix}` formatted into the caller's scratch buffer.
fn lname(buf: *[256]u8, n: usize, comptime suffix: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "model.llm.layers.{d}" ++ suffix, .{n});
}

/// A stored `[out,in]` projection as the owned f32 `[in,out]` copy the row-major forward reads.
fn boundT(weights: *const Weights, name: []const u8, s: mlx.mlx_stream) !mlx.mlx_array {
    const w = try bound(weights, name);
    var f = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, w, .float32, s));
    var t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, f, &[_]c_int{ 1, 0 }, 2, s));
    return t;
}

/// An as-stored f32 copy: the input norms, the clip scales, `rel_proj` (the matmul's right
/// operand, already `[in,out]`) and the full layers' conv `static_w` (`[K,C]`, rows = lags).
fn boundF32(weights: *const Weights, name: []const u8, s: mlx.mlx_stream) !mlx.mlx_array {
    const w = try bound(weights, name);
    var f = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, w, .float32, s));
    return f;
}

/// An as-stored f32 block query (step 5): a stored `(dim,)` vector is reshaped to `(1, dim)`
/// so every query reads as rows × dim; a stored `(rows, dim)` block query passes through.
fn boundQuery(weights: *const Weights, name: []const u8, s: mlx.mlx_stream) !mlx.mlx_array {
    const f = try boundF32(weights, name, s);
    errdefer _ = mlx.mlx_array_free(f);
    if (mlx.getShape(f).len == 1) {
        const dim: c_int = mlx.getShape(f)[0];
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, f, &[_]c_int{ 1, dim }, 2, s));
        _ = mlx.mlx_array_free(f);
        return out;
    }
    return f;
}

/// A stored `[C,1,K]` short-conv weight as `[K,C]` f32 taps with row l = lag l. The reshape
/// drops the singleton, the lag axis reverses (stored column j holds lag K−1−j — the conv1d
/// kernel order), and the transpose lays the lags out as rows.
fn boundTaps(weights: *const Weights, name: []const u8, s: mlx.mlx_stream) !mlx.mlx_array {
    const w = try bound(weights, name);
    const sh = mlx.getShape(w);
    const ch: c_int = sh[0];
    const k: usize = @intCast(sh[2]);
    std.debug.assert(k <= 16);
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, w, &[_]c_int{ ch, @intCast(k) }, 2, s));
    var lags: [16]i32 = undefined;
    for (0..k) |i| lags[i] = @intCast(k - 1 - i);
    const idx = mlx.mlx_array_new_data(&lags, &[_]c_int{@intCast(k)}, 1, .int32);
    defer _ = mlx.mlx_array_free(idx);
    var rev = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rev);
    try mlx.check(mlx.mlx_take_axis(&rev, flat, idx, 1, s));
    var t = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(t);
    try mlx.check(mlx.mlx_transpose_axes(&t, rev, &[_]c_int{ 1, 0 }, 2, s));
    var f = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, t, .float32, s));
    return f;
}

/// Bind every per-layer array `State.Layer` carries for each REAL layer, plus the value-norm
/// ones and the fresh-request history zeros. The layer slice lands in `state` before the first
/// bind, so `initInkling2`'s error path `deinit`s whatever bound so far.
fn bindInkling2Layers(
    allocator: std.mem.Allocator,
    config: model.ModelConfig,
    weights: *const Weights,
    s: mlx.mlx_stream,
    state: *inkling2_state.State,
) !void {
    const c = config.inkling2 orelse return error.MissingInkling2Config;
    state.layers = try allocator.alloc(inkling2_state.State.Layer, c.layers);
    // `alloc` leaves the slots undefined and each layer binds only its own branch's arrays —
    // default every field to a null handle first so a mid-bind error path (and the eval vector
    // below, which skips nulls) never sees garbage.
    for (state.layers) |*l| l.* = .{};
    // 1/sqrt(K+1): the static-case denominator `convolve` scales by; a dynamic field
    // derives its own (1/sqrt(2K+1)) from it inside the call.
    const static_denom: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.sconv_kernel + 1)));
    var buf: [256]u8 = undefined;
    for (0..c.layers) |i| {
        const l = &state.layers[i];
        const local = c.isLocal(i);
        l.wq_du = try boundT(weights, try lname(&buf, i, ".attn.wq_du.weight"), s);
        l.wk_dv = try boundT(weights, try lname(&buf, i, ".attn.wk_dv.weight"), s);
        l.wv_dv = try boundT(weights, try lname(&buf, i, ".attn.wv_dv.weight"), s);
        l.wo_ud = try boundT(weights, try lname(&buf, i, ".attn.wo_ud.weight"), s);
        l.gate_attn = try boundT(weights, try lname(&buf, i, ".attn.gate_attn.weight"), s);
        l.wr_du = try boundT(weights, try lname(&buf, i, ".attn.wr_du.weight"), s);
        l.sink_proj = try boundT(weights, try lname(&buf, i, ".attn.attn_sink_proj.weight"), s);
        l.q_scale = try boundF32(weights, try lname(&buf, i, ".attn.q_l2_clip.scale"), s);
        l.rel_scale = try boundF32(weights, try lname(&buf, i, ".attn.rel_l2_clip.scale"), s);
        l.rel_proj = try boundF32(weights, try lname(&buf, i, ".attn.rel_logits_proj.proj"), s);
        if (local) {
            l.attn_norm = try boundF32(weights, try lname(&buf, i, ".attn_norm.weight"), s);
            l.k_conv.taps = try boundTaps(weights, try lname(&buf, i, ".attn.k_sconv.weight"), s);
            l.v_conv.taps = try boundTaps(weights, try lname(&buf, i, ".attn.v_sconv.weight"), s);
        } else {
            l.q_input_norm = try boundF32(weights, try lname(&buf, i, ".q_input_norm.weight"), s);
            l.k_input_norm = try boundF32(weights, try lname(&buf, i, ".k_input_norm.weight"), s);
            l.v_input_norm = try boundF32(weights, try lname(&buf, i, ".v_input_norm.weight"), s);
            l.k_conv.taps = try boundF32(weights, try lname(&buf, i, ".attn.k_sconv.static_w"), s);
            l.v_conv.taps = try boundF32(weights, try lname(&buf, i, ".attn.v_sconv.static_w"), s);
            l.k_weight_proj = try boundT(weights, try lname(&buf, i, ".attn.k_sconv.weight_proj"), s);
            l.v_weight_proj = try boundT(weights, try lname(&buf, i, ".attn.v_sconv.weight_proj"), s);
        }
        l.k_conv.static_scale = static_denom;
        l.v_conv.static_scale = static_denom;
        l.attn_sconv.taps = try boundTaps(weights, try lname(&buf, i, ".attn_sconv.weight"), s);
        l.attn_sconv.static_scale = static_denom;
        l.mlp_sconv.taps = try boundTaps(weights, try lname(&buf, i, ".mlp_sconv.weight"), s);
        l.mlp_sconv.static_scale = static_denom;
        l.mlp_norm = try boundF32(weights, try lname(&buf, i, ".mlp_norm.weight"), s);
        // The attn_res block queries (step 5): `attn_queries.{i-1}` for every real layer
        // above 0 (the pack ships none for layer 0), `mlp_queries.{i}` for all of them —
        // as-stored f32, the (dim,) rows reshaped to (1, dim) at bind.
        if (i > 0) {
            const aname = try std.fmt.bufPrint(&buf, "model.llm.attn_res.attn_queries.{d}", .{i - 1});
            l.attn_res.attn_query = try boundQuery(weights, aname, s);
        }
        const mname = try std.fmt.bufPrint(&buf, "model.llm.attn_res.mlp_queries.{d}", .{i});
        l.attn_res.mlp_query = try boundQuery(weights, mname, s);
        // The loop controllers exist only on the core's real layers (pack: 6..17); the
        // forward reads `ctrl` on a pass2+ core visit.
        if (i >= @as(usize, c.loop.core_start) and i < @as(usize, c.loop.core_end)) {
            inline for (.{ "attn", "k", "v", "mlp" }) |mn| {
                const dst = &@field(l.ctrl, mn);
                dst.down = try boundT(weights, try lname(&buf, i, ".controllers." ++ mn ++ ".down_weight"), s);
                dst.gain = try boundT(weights, try lname(&buf, i, ".controllers." ++ mn ++ ".gain_weight"), s);
                dst.forget = try boundT(weights, try lname(&buf, i, ".controllers." ++ mn ++ ".forget_weight"), s);
            }
        }
    }
    // The value norm ships no gamma: an all-ones f32 weight over head_dim.
    var ones = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ones);
    try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{@intCast(c.head_dim)}, 1, .float32, s));
    state.ones_v = ones;
    ones = .{ .ctx = null };
    // The fresh per-visit window: every loop-expanded visit x (K-1) rows x the four channels
    // (k, v, attn-post, ffn-post), f32 zeros a new request's slots slice.
    var zeros = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(zeros);
    {
        const kvch: c_int = @intCast(c.kv_heads * c.head_dim);
        const ch: c_int = 2 * kvch + 2 * @as(c_int, @intCast(c.dim));
        const hrows: c_int = @intCast(c.sconv_kernel - 1);
        const visits: c_int = @intCast(config.num_hidden_layers);
        try mlx.check(mlx.mlx_zeros(&zeros, &[_]c_int{ visits, hrows, ch }, 3, .float32, s));
    }
    state.hist_zeros = zeros;
    zeros = .{ .ctx = null };
}

/// The routed experts (step 6A): per REAL layer, the resident EXL3 switch bank out of the weight
/// map's `switch_mlp` keys, or an empty bank for streaming, plus the pack's dense router and its
/// F32 selection bias. The router is assembled exactly as the trunk's generic MoE branch does;
/// `shell.moe_layers` stays null, option B. The router is then transposed and widened to f32
/// once, mirroring the trunk's load-time widen under the arch's `widensRouter` hook, and the
/// layer binds: `bindLinears` solves the router `Linear` (the default `arch/moe.routerLogits`
/// path applies it), `bindSwitchParams` prices the banks into `switch_qp` for the forward's
/// per-bank params, and `bindSharedGeometry` declines immediately (inkling has no shared expert).
/// Every array here is either a weight-map alias (freed with the map) or a router copy appended
/// to `owned` (State's `moe_owned`, evaluated with the shell and freed in `State.deinit`).
fn bindInkling2Moe(
    allocator: std.mem.Allocator,
    config: model.ModelConfig,
    weights: *Weights,
    s: mlx.mlx_stream,
    state: *inkling2_state.State,
) !void {
    const c = config.inkling2 orelse return error.MissingInkling2Config;
    state.moe = try allocator.alloc(trunk.MoeMlpWeights, c.layers);
    const banks = state.moe.?;
    var owned: std.ArrayList(mlx.mlx_array) = .empty;
    errdefer {
        for (owned.items) |a| _ = mlx.mlx_array_free(a);
        owned.deinit(allocator);
    }
    var buf: [256]u8 = undefined;
    for (0..c.layers) |i| {
        const li: u32 = @intCast(i);
        var bank_ragged: ?sushi_exl3.Ragged = null;
        var gate_w = mlx.mlx_array_new();
        var gate_s = mlx.mlx_array_new();
        var gate_b = mlx.mlx_array_new();
        var up_w = mlx.mlx_array_new();
        var up_s = mlx.mlx_array_new();
        var up_b = mlx.mlx_array_new();
        var down_w = mlx.mlx_array_new();
        var down_s = mlx.mlx_array_new();
        var down_b = mlx.mlx_array_new();
        if (!config.expert_streaming) {
            const bank = try trunk.loadSwitchMlpBank(weights, &buf, "model.llm", li, true, &config, s);
            bank_ragged = bank.ragged;
            gate_w, gate_s, gate_b = .{ bank.gate_w, bank.gate_s, bank.gate_b };
            up_w, up_s, up_b = .{ bank.up_w, bank.up_s, bank.up_b };
            down_w, down_s, down_b = .{ bank.down_w, bank.down_s, bank.down_b };
        }
        banks[i] = .{
            .router_w = try bound(weights, try lname(&buf, i, ".mlp.gate.weight")),
            .router_s = mlx.mlx_array_new(),
            .router_b = mlx.mlx_array_new(),
            .exl3_ragged = bank_ragged,
            .switch_gate_w = gate_w,
            .switch_gate_s = gate_s,
            .switch_gate_b = gate_b,
            .switch_up_w = up_w,
            .switch_up_s = up_s,
            .switch_up_b = up_b,
            .switch_down_w = down_w,
            .switch_down_s = down_s,
            .switch_down_b = down_b,
            .shared_gate_w = mlx.mlx_array_new(),
            .shared_gate_s = mlx.mlx_array_new(),
            .shared_gate_b = mlx.mlx_array_new(),
            .shared_up_w = mlx.mlx_array_new(),
            .shared_up_s = mlx.mlx_array_new(),
            .shared_up_b = mlx.mlx_array_new(),
            .shared_down_w = mlx.mlx_array_new(),
            .shared_down_s = mlx.mlx_array_new(),
            .shared_down_b = mlx.mlx_array_new(),
            .shared_expert_gate_w = null,
            .shared_expert_gate_s = null,
            .shared_expert_gate_b = null,
            .expert_bias = try bound(weights, try lname(&buf, i, ".mlp.gate.bias")),
            .route_norm = config.moe_route_norm,
            .route_scale = config.router_scaling_factor,
        };
        const mw = &banks[i];
        try layer_weights.maybeTransposeForBf16(&mw.router_w, mw.router_s, &owned, allocator, s);
        // Routing is f32 end to end (the arch's `moe` hooks): widen the router once here rather
        // than per forward, exactly as the trunk's binder does.
        if (arch_moe.widensRouter(&config) and mw.router_s.ctx == null and mlx.mlx_array_dtype(mw.router_w) != .float32) {
            var w32 = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(w32);
            try mlx.check(mlx.mlx_astype(&w32, mw.router_w, .float32, s));
            try owned.append(allocator, w32);
            mw.router_w = w32;
        }
        try layer_weights.bindLinears(mw, &config);
        layer_weights.bindSwitchParams(mw, &config);
        try layer_weights.bindSharedGeometry(mw, &config, s);
    }
    state.moe_owned = try owned.toOwnedSlice(allocator);
}

/// The convert step's trunk quantization: `(weight, scales, biases)` triples in the map
/// dequantized to the stored matrix before any bind reads it — the codes and the scale
/// factors free, so the bound map holds what a BF16 pack would carry. Presence-gated on
/// the `.scales` sibling: an EXL3 pack or a staged BF16 source has none and passes through.
fn materializeAffine(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *Weights, s: mlx.mlx_stream) !void {
    const c = config.inkling2 orelse return;
    if (c.trunk_bits == 0) return;
    var bases: std.ArrayList([]const u8) = .empty;
    defer bases.deinit(allocator);
    {
        var it = weights.map.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            if (std.mem.endsWith(u8, k, ".scales")) try bases.append(allocator, k[0 .. k.len - ".scales".len]);
        }
    }
    for (bases.items) |base| {
        var wb: [320]u8 = undefined;
        const wname = try std.fmt.bufPrint(&wb, "{s}.weight", .{base});
        var sb: [320]u8 = undefined;
        const sname = try std.fmt.bufPrint(&sb, "{s}.scales", .{base});
        var bb: [320]u8 = undefined;
        const bname = try std.fmt.bufPrint(&bb, "{s}.biases", .{base});
        const q = weights.map.get(wname) orelse continue;
        const scales = weights.map.get(sname) orelse continue;
        const biases = weights.map.get(bname) orelse continue;
        const matrix = try kv_quant.dequantizeAffine(s, q, scales, biases, c.trunk_group, @intCast(c.trunk_bits));
        errdefer _ = mlx.mlx_array_free(matrix);
        for ([_][]const u8{ sname, bname, wname }) |n| {
            if (weights.map.fetchRemove(n)) |kv| {
                _ = mlx.mlx_array_free(kv.value);
                allocator.free(kv.key);
            }
        }
        const owned = try allocator.dupe(u8, wname);
        errdefer allocator.free(owned);
        try weights.map.put(owned, matrix);
    }
}

/// The shell trunk + the bring-up bindings: embedding, its norm, the final norm, the head, and
/// every per-layer attention array the forward reads out of `State`.
pub fn initInkling2(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *Weights, s: mlx.mlx_stream) !Trunk {
    var shell = try trunk.initModuleShell(allocator, config, s);
    errdefer {
        shell.arch_state.inkling2.deinit(allocator);
        shell.deinitTrunk();
    }
    // The capture and warmup forwards reach the trunk through `defaultCtx`, which reads the
    // SHELL's entries; the serve path attaches per-slot ones instead (scheduler.zig mirrors
    // this predicate). A module shell therefore carries its own for every off-slot forward —
    // without them the kld capture's staged loads and the generic warmup refuse.
    if (config.needsSsmEntries()) {
        const entries = try allocator.alloc(trunk.SSMCacheEntry, config.num_hidden_layers);
        for (entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        shell.ssm_entries = entries;
    }
    // The convert step's activation capture: armed from the environment (the capture sets
    // `imatrix.rows_request` around each staged load), null otherwise — the generic init
    // arms the same collector through its expert-stream parts, and a streamed load arms its
    // engine there too. This arch builds its own shell, so it must do both here: with no
    // engine the forward meets `expert_stream == null` and reads banks this load never bound.
    if (config.expert_streaming) {
        const parts = try Trunk.initExpertStream(allocator, &config, s);
        shell.expert_stream = parts.engine;
        shell.imatrix = parts.imatrix;
    } else {
        shell.imatrix = try imatrix_capture.Collector.forModel(allocator, s, config.model_type, config.num_hidden_layers, @intCast(config.num_experts));
    }
    try materializeAffine(allocator, config, weights, s);
    try inkling2_load.materializeFp8(allocator, weights, s);
    const emb = try bound(weights, "model.llm.embed.weight");
    const embed_norm = try bound(weights, "model.llm.embed_norm.weight");
    const norm = try bound(weights, "model.llm.norm.weight");
    const head = try bound(weights, "model.llm.unembed.weight");
    // The pack stores these dense bf16: the shell's null-ctx scale/bias placeholders already say so to
    // `embedding` and `lmHeadProject`, which then reads the head through the transposed view it holds.
    _ = mlx.mlx_array_free(shell.emb_w);
    _ = mlx.mlx_array_free(shell.final_norm);
    _ = mlx.mlx_array_free(shell.lm_head_w);
    shell.emb_w = emb;
    shell.final_norm = norm;
    shell.lm_head_w = head;
    shell.lm_head_wt = try trunk.transposeBf16Weight(head, s);
    shell.arch_state.inkling2.embed_norm = try ownRef(embed_norm);
    try bindInkling2Layers(allocator, config, weights, s, &shell.arch_state.inkling2);
    // The routed experts (step 6A): banks and routers land on State before the eval vector below,
    // so `initInkling2`'s error path deinitializes whatever bound so far.
    try bindInkling2Moe(allocator, config, weights, s, &shell.arch_state.inkling2);
    // The loop's cross-pass message queries (top level in the pack, F32 stored).
    shell.arch_state.inkling2.middle_cycle_cross_pass_queries = try boundF32(weights, "model.llm.middle_cycle_cross_pass_queries", s);
    shell.arch_state.inkling2.middle_cycle_cross_pass_kv_queries = try boundF32(weights, "model.llm.middle_cycle_cross_pass_kv_queries", s);
    // The attn_res output query (step 5, reference inkling2.cpp:489): the final mix's query.
    shell.arch_state.inkling2.output_query = try boundQuery(weights, "model.llm.attn_res.output_query", s);
    // The MTP head (step 7): bound from the sidecar's 54 tensors when the load kept them
    // (`mtp_override == false` drops them in `inkling2_load.weights`); the map probe inside
    // `bind` is what decides — no sidecar, no head, and `headOf` then refuses the drafter.
    if (config.mtp_override != false) {
        if (try inkling2_mtp.bind(allocator, s, &config, weights, head)) |m| {
            shell.arch_state.inkling2.mtp = m;
            log.info("[inkling2] MTP head bound: {d} draft layers, markov rank {d}, block {d}, fuse {d} taps\n", .{ m.cfg.layers, m.cfg.markov_rank, m.cfg.block, inkling2_mtp.TAPS });
        }
    }
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        const st = &shell.arch_state.inkling2;
        for ([_]mlx.mlx_array{ emb, norm, head, shell.lm_head_wt, st.embed_norm }) |a| {
            _ = mlx.mlx_vector_array_append_value(vec, a);
        }
        // Every bound layer array — projections, scales, norms, conv taps, dynamic tap banks —
        // plus the two per-forward shared blocks, evaluated together with the shell's own.
        for (st.layers) |*l| {
            const li = @typeInfo(@TypeOf(l.*)).@"struct";
            inline for (li.field_names, li.field_types) |name, F| {
                const val = @field(l.*, name);
                if (F == mlx.mlx_array) {
                    if (val.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, val);
                } else if (F == ?mlx.mlx_array) {
                    if (val) |a| {
                        if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a);
                    }
                } else if (F == inkling2_attention.ConvSpec) {
                    if (val.taps.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, val.taps);
                }
            }
        }
        // The loop controllers and the attn_res block queries nest under `Layer` (the
        // inline-for above sees only the top fields) and the cross-pass queries and the
        // output query sit at the state's top level: append all of them explicitly so
        // the load evaluates them with everything else.
        for (st.layers) |*l| {
            inline for (.{ "attn", "k", "v", "mlp" }) |mn| {
                const cm = @field(l.ctrl, mn);
                if (cm.down.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, cm.down);
                if (cm.gain.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, cm.gain);
                if (cm.forget.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, cm.forget);
            }
            if (l.attn_res.attn_query.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, l.attn_res.attn_query);
            if (l.attn_res.mlp_query.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, l.attn_res.mlp_query);
        }
        if (st.middle_cycle_cross_pass_queries.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, st.middle_cycle_cross_pass_queries);
        if (st.middle_cycle_cross_pass_kv_queries.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, st.middle_cycle_cross_pass_kv_queries);
        if (st.output_query.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, st.output_query);
        // The MTP head's bound and derived arrays (the fold's matmuls ride along), so the
        // load evaluates them with everything else instead of inside the first draft.
        if (st.mtp) |*mh| {
            for (mh.owned) |a| {
                if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a);
            }
        }
        if (st.ones_v.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, st.ones_v);
        if (st.hist_zeros.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, st.hist_zeros);
        // The MoE banks: the widened/transposed router copies are the only lazy work the bind
        // made; the stacked switch banks and the router/bias aliases are already evaluated but
        // ride along the way the trunk's own `appendWeightArrays` carries its layer arrays.
        if (st.moe) |moe_banks| {
            for (moe_banks) |mw| {
                const mi = @typeInfo(@TypeOf(mw)).@"struct";
                inline for (mi.field_names, mi.field_types) |name, F| {
                    const val = @field(mw, name);
                    if (F == mlx.mlx_array) {
                        if (val.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, val);
                    } else if (F == ?mlx.mlx_array) {
                        if (val) |a| {
                            if (a.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, a);
                        }
                    }
                }
            }
        }
        try mlx.check(mlx.mlx_eval(vec));
    }
    log.info("[inkling2] trunk bound: embed {d}x{d}, head {d}x{d}, {d} layers\n", .{
        @as(u64, @intCast(mlx.getShape(emb)[0])),  @as(u64, @intCast(mlx.getShape(emb)[1])),
        @as(u64, @intCast(mlx.getShape(head)[0])), @as(u64, @intCast(mlx.getShape(head)[1])),
        shell.arch_state.inkling2.layers.len,
    });
    return shell;
}
