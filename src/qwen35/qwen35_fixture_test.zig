//! The qwen3_5 tiny fixture: the engine's dense bf16 forward vs the transformers
//! `Qwen3_5` oracle on a TINY random model (see `tests/qwen35/dump_qwen35_fixtures.py`).
//!
//!   QWEN35_TEST_MODEL=~/.sushi/runs/qwen35-tiny/mix \
//!   QWEN35_FIXTURE=~/.sushi/runs/qwen35-tiny/mix-bf16.safetensors \
//!     zig build test -Dtest-filter="qwen35 fixture"
//!
//! The fixture carries the full-prefill logits and the stepwise-decode logits of
//! the reference (bf16 reference by default — the shipped checkpoint's dtype).
//! These pin the whole forward end to end: every layer's attention/GDN/MLP math
//! feeds them, so a per-op bug shows as a cos collapse. The build script's
//! `--interval 1 --layers 2` variant isolates the gated attention from the GDN.
//!
//! Pinned bars (qwen4 fixture precedent): logits 0.995. The zero-centered norm
//! fold is asserted directly against the raw checkpoint weights.
//!
//! NOTE on the engine's layer-capture hook (`CaptureLayers`): `mlx_array_set`
//! does not retain, so a captured mid-graph stream can alias a buffer the graph
//! donates once the forward frees it — per-layer stream compares through that
//! hook are diagnostic-only and are deliberately not pinned here.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const model_handle = @import("../model_handle.zig");
const test_support = @import("../test_support.zig");
const gdn = @import("../gdn.zig");
const testing = std.testing;
const qwen35ReadF32 = test_support.qwen4ReadF32;
const ForwardCtx = model_handle.ForwardCtx;
const KVCache = trunk.KVCache;
const SSMCacheEntry = trunk.SSMCacheEntry;
const Trunk = trunk.Trunk;

const RowCmp = struct { min_cos: f64 };

fn compareRows(a: []const f32, b: []const f32, rows: usize, width: usize) RowCmp {
    var r: RowCmp = .{ .min_cos = 1.0 };
    for (0..rows) |i| {
        const x = a[i * width ..][0..width];
        const y = b[i * width ..][0..width];
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (x, y) |u, v| {
            dot += @as(f64, u) * v;
            na += @as(f64, u) * u;
            nb += @as(f64, v) * v;
        }
        const cos = dot / (@sqrt(na) * @sqrt(nb) + 1e-30);
        if (cos < r.min_cos) r.min_cos = cos;
    }
    return r;
}

const Qwen35TestSlot = struct {
    cache: KVCache,
    off: usize = 0,
    entries: []SSMCacheEntry,
    ctx: ForwardCtx = undefined,

    fn init(alloc: std.mem.Allocator, n_layers: u32) !*Qwen35TestSlot {
        const sl = try alloc.create(Qwen35TestSlot);
        sl.* = .{
            .cache = try KVCache.init(alloc, n_layers),
            .entries = try alloc.alloc(SSMCacheEntry, n_layers),
        };
        for (sl.entries) |*e| e.* = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        sl.ctx = .{ .cache = &sl.cache, .moe_seq_offset = &sl.off, .ssm_entries = sl.entries, .capture_hidden = null, .vision_embeddings = null };
        return sl;
    }

    fn deinit(sl: *Qwen35TestSlot, alloc: std.mem.Allocator) void {
        for (sl.entries) |*e| {
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        }
        alloc.free(sl.entries);
        sl.cache.deinit();
        alloc.destroy(sl);
    }

    fn forward(sl: *Qwen35TestSlot, xfm: *Trunk, ids: []const i32) !mlx.mlx_array {
        const shape = [_]c_int{ 1, @intCast(ids.len) };
        const arr = mlx.mlx_array_new_data(@ptrCast(ids.ptr), &shape, 2, .int32);
        defer _ = mlx.mlx_array_free(arr);
        return xfm.forwardWith(&sl.ctx, arr);
    }
};

test "qwen35 fixture: dense bf16 source tracks the transformers reference (QWEN35_FIXTURE)" {
    const model_dir = std.c.getenv("QWEN35_TEST_MODEL") orelse return error.SkipZigTest;
    const fixture_path = std.c.getenv("QWEN35_FIXTURE") orelse return error.SkipZigTest;
    try mlx.requireGpu();
    const allocator = testing.allocator;
    const s = mlx.gpuStream();
    const io = std.Io.Threaded.global_single_threaded.io();

    var config = try model_mod.parseConfig(io, allocator, std.mem.span(model_dir));
    defer if (config.ngram_table_path) |p| allocator.free(p);
    var weights = try model_mod.loadWeights(io, allocator, std.mem.span(model_dir));
    defer weights.deinit();
    model_mod.resolveWeightPrefix(&config, &weights);
    var xfm = try Trunk.init(io, allocator, config, &weights);
    defer xfm.deinit();
    gdn.compileGdnGate(&xfm);

    // The zero-centered norm fold: every residual norm must hold (1 + w).
    if (config.norm_has_offset) {
        var nb: [256]u8 = undefined;
        const prefix = config.weight_prefix;
        for (xfm.moe_layers.?, 0..) |*lw, li| {
            const raw_in = weights.get(try std.fmt.bufPrint(&nb, "{s}.layers.{d}.input_layernorm.weight", .{ prefix, li })) orelse return error.MissingFixtureTensor;
            const raw_post = weights.get(try std.fmt.bufPrint(&nb, "{s}.layers.{d}.post_attention_layernorm.weight", .{ prefix, li })) orelse return error.MissingFixtureTensor;
            const want_in = try qwen35ReadF32(allocator, raw_in, s);
            defer allocator.free(want_in);
            const want_post = try qwen35ReadF32(allocator, raw_post, s);
            defer allocator.free(want_post);
            const got_in = try qwen35ReadF32(allocator, lw.input_norm, s);
            defer allocator.free(got_in);
            const got_post = try qwen35ReadF32(allocator, lw.post_attn_norm, s);
            defer allocator.free(got_post);
            var din: f32 = 0;
            var dpost: f32 = 0;
            for (want_in, got_in) |wv, gv| din = @max(din, @abs(wv + 1 - gv));
            for (want_post, got_post) |wv, gv| dpost = @max(dpost, @abs(wv + 1 - gv));
            try testing.expect(din < 0.01 and dpost < 0.01);
        }
    }

    var fx = try model_mod.loadWeightsSingleFile(allocator, std.mem.span(fixture_path));
    defer fx.deinit();
    const ids_arr = fx.get("input_ids") orelse return error.MissingFixtureTensor;
    try mlx.check(mlx.mlx_array_eval(ids_arr));
    const total: usize = @intCast(mlx.mlx_array_size(ids_arr));
    const ids_src = mlx.mlx_array_data_int32(ids_arr) orelse return error.Unreadable;
    const t_prefill: usize = total - 6; // the fixture's decode steps
    const v: usize = @intCast(config.vocab_size);

    const slot = try Qwen35TestSlot.init(allocator, config.num_hidden_layers);
    defer slot.deinit(allocator);

    // Full prefill vs the reference logits.
    const logits_ref = try qwen35ReadF32(allocator, fx.get("logits_full") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(logits_ref);
    const out = try slot.forward(&xfm, ids_src[0..t_prefill]);
    defer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_array_eval(out));
    const ours_full = try qwen35ReadF32(allocator, out, s);
    defer allocator.free(ours_full);
    const rl = compareRows(ours_full, logits_ref[0 .. t_prefill * v], t_prefill, v);
    std.debug.print("[qwen35 fixture] prefill logits: min row cos {d:.5}\n", .{rl.min_cos});
    try testing.expect(rl.min_cos > 0.995);

    // Stepwise decode off the live cache vs the reference's cached decode.
    const ref_dec = try qwen35ReadF32(allocator, fx.get("logits_decode") orelse return error.MissingFixtureTensor, s);
    defer allocator.free(ref_dec);
    for (0..6) |k| {
        const d_out = try slot.forward(&xfm, ids_src[t_prefill + k ..][0..1]);
        defer _ = mlx.mlx_array_free(d_out);
        try mlx.check(mlx.mlx_array_eval(d_out));
        const ours = try qwen35ReadF32(allocator, d_out, s);
        defer allocator.free(ours);
        const rd = compareRows(ours, ref_dec[k * v ..][0..v], 1, v);
        std.debug.print("[qwen35 fixture] decode step {d}: cos {d:.5}\n", .{ k, rd.min_cos });
        try testing.expect(rd.min_cos > 0.995);
    }
}
