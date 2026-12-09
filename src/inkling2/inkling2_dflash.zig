//! Inkling-2-Mini's DFlash2 assistant: the pack's own `dflash2/` sidecar, loaded and bound to the
//! looped trunk. The sidecar ships modelopt NVFP4 (U8 nibble codes + E4M3 per-16 block scales +
//! one F32 per-tensor global), which the shared loader's dense/affine paths cannot read, so
//! `materializeNvfp4` decodes every quantized linear to BF16 in the weight map first; the shared
//! `dflash.loadDflashFrom` then builds the model exactly as it does for a BF16-shipped assistant
//! (quantized to the load's affine width, the Qwen resident form).
//! The four taps address the loop-EXPANDED depth (24 bound layers, 48 visits): validation accepts
//! `id <= depth`, the id==depth sentinel being the trunk's final-norm output — the fourth capture
//! the reference stores (`Inkling2DSparkConfig`: "the last id … is its final-norm output").
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const trunk_mod = @import("../trunk.zig");
const dflash_mod = @import("../dflash.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const model_load = @import("../model_load/streaming.zig");

const Trunk = trunk_mod.Trunk;
const ModelConfig = model.ModelConfig;

// ── modelopt NVFP4 decode (the reference's op order: (e2m1 x block scale) x global) ──

const e2m1_mag = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

fn e2m1Value(nibble: u4) f32 {
    const mag = e2m1_mag[nibble & 7];
    return if ((nibble & 8) != 0) -mag else mag;
}

/// F8_E4M3FN as the reference decoder reads it (the encoder's byte rule, through the shared
/// EXL3 format helpers so serving carries no encoder dependency): the byte reinterpreted as an
/// f16 subnormal/normal pair scaled by 256; the all-ones byte is NaN.
fn e4m3Value(b: u8) !f32 {
    if ((b & 0x7F) == 0x7F) return error.NonFiniteSourceWeight;
    const h_bits: u16 = (@as(u16, b & 0x7F) << 7) | (@as(u16, b & 0x80) << 8);
    return @import("sushi_exl3").format.f16BitsToF32(h_bits) * 256.0;
}

/// f32 -> bf16 bits, round-to-nearest-even (the cast a BF16-shipped assistant would have taken).
fn bf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    var out: u32 = bits >> 16;
    const rem: u32 = bits & 0xFFFF;
    if (rem > 0x8000 or (rem == 0x8000 and (out & 1) == 1)) out += 1;
    return @truncate(out);
}

/// Dequantize the sidecar's NVFP4 linears before the shared loader reads them: a U8 nibble-packed
/// `<name>.weight` with its `<name>.weight_scale` (one E4M3 per 16 columns) and optional
/// `<name>.weight_scale_2` (one F32 global) becomes the BF16 matrix a BF16 assistant would carry;
/// the scale keys leave the map. A companion key on anything but a U8 weight is refused by name
/// rather than served as raw codes.
pub fn materializeNvfp4(allocator: std.mem.Allocator, map: *model_weights.Weights, _: mlx.mlx_stream) !void {
    var bases: std.ArrayList([]const u8) = .empty;
    defer bases.deinit(allocator);
    {
        var it = map.map.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            if (key.len > "_scale".len and std.mem.endsWith(u8, key, ".weight_scale"))
                try bases.append(allocator, key[0 .. key.len - "_scale".len]); // "<name>.weight"
        }
    }
    for (bases.items) |base| {
        // The collected names slice the map's SCALE keys, which the removes below free —
        // copy to the stack first so every lookup and the re-key survive them.
        var wbuf: [320]u8 = undefined;
        const wname = try std.fmt.bufPrint(&wbuf, "{s}", .{base});
        var sbuf: [320]u8 = undefined;
        const sname = try std.fmt.bufPrint(&sbuf, "{s}_scale", .{wname});
        const q = map.map.get(wname) orelse continue;
        const scales = map.map.get(sname) orelse return error.MissingAssistantWeights;
        if (mlx.mlx_array_dtype(q) != .uint8 or mlx.mlx_array_dtype(scales) != .uint8) return error.UnsupportedAssistantQuant;
        const wsh = mlx.getShape(q);
        const ssh = mlx.getShape(scales);
        if (wsh.len != 2 or ssh.len != 2 or wsh[1] <= 0 or @rem(wsh[1], 2) != 0) return error.UnsupportedAssistantQuant;
        const rows: usize = @intCast(wsh[0]);
        const pcols: usize = @intCast(wsh[1]);
        const cols = pcols * 2;
        if (cols % 16 != 0 or ssh[0] != wsh[0] or @as(usize, @intCast(ssh[1])) != cols / 16) return error.UnsupportedAssistantQuant;
        var factor: f32 = 1.0;
        var gbuf: [320]u8 = undefined;
        const gname = try std.fmt.bufPrint(&gbuf, "{s}_2", .{sname});
        if (map.map.get(gname)) |g| {
            const gsh = mlx.getShape(g);
            if (mlx.mlx_array_dtype(g) != .float32 or gsh.len != 1 or gsh[0] != 1) return error.UnsupportedAssistantQuant;
            try mlx.check(mlx.mlx_array_eval(g));
            const gp = mlx.mlx_array_data_float32(g) orelse return error.MlxArrayDataNull;
            factor = gp[0];
            if (!std.math.isFinite(factor) or factor <= 0) return error.NonFiniteSourceWeight;
        }
        try mlx.check(mlx.mlx_array_eval(q));
        try mlx.check(mlx.mlx_array_eval(scales));
        const wp = mlx.mlx_array_data_uint8(q) orelse return error.MlxArrayDataNull;
        const sp = mlx.mlx_array_data_uint8(scales) orelse return error.MlxArrayDataNull;
        const out = try allocator.alloc(u16, rows * cols);
        defer allocator.free(out);
        const sc_cols = cols / 16;
        for (0..rows) |r| {
            const w_row = wp[r * pcols ..][0..pcols];
            const s_row = sp[r * sc_cols ..][0..sc_cols];
            for (0..cols) |c| {
                const byte = w_row[c / 2];
                const nib: u4 = @truncate(if (c % 2 == 0) byte & 0x0F else byte >> 4);
                const v = e2m1Value(nib) * (try e4m3Value(s_row[c / 16])) * factor;
                if (!std.math.isFinite(v)) return error.NonFiniteSourceWeight;
                out[r * cols + c] = bf16Bits(v);
            }
        }
        var dense = try mlx.newData(out.ptr, &.{ @intCast(rows), @intCast(cols) }, .bfloat16);
        errdefer _ = mlx.mlx_array_free(dense);
        for ([_][]const u8{ gname, sname, wname }) |n| {
            if (map.map.fetchRemove(n)) |kv| {
                _ = mlx.mlx_array_free(kv.value);
                allocator.free(kv.key);
            }
        }
        const owned = try allocator.dupe(u8, wname);
        errdefer allocator.free(owned);
        try map.map.put(owned, dense);
        dense = .{ .ctx = null };
    }
}

/// The pack's `dflash2/` assistant for `xfm`: NVFP4 linears materialized to BF16, then the shared
/// DFlash2 builder on the model's own stream.
pub fn loadAssistant(io: std.Io, allocator: std.mem.Allocator, xfm: *Trunk, dir: []const u8) !dflash_mod.DflashModel {
    var cfg = try dflash_mod.parseConfig(io, allocator, dir);
    errdefer cfg.deinit(allocator);
    var weights = try model_weights.loadWeights(io, allocator, dir);
    defer weights.deinit();
    try materializeNvfp4(allocator, &weights, xfm.s);
    return dflash_mod.loadDflashFrom(allocator, cfg, &weights, dflash_mod.quantBitsFromEnv(), xfm.s);
}

/// Inkling's side of the bind: the sidecar pairs with this trunk, and its taps address the
/// loop-expanded depth — `config.num_hidden_layers` IS the visit count (48 over 24 bound layers),
/// so `<= depth` is the range: the id==depth sentinel names the final-norm output captured after
/// the loop (the shared `validateTargetLayers` is strict `<` and would refuse it). All-sliding is
/// required because the assistant serves with a physical window trim.
pub fn bindAssistant(allocator: std.mem.Allocator, xfm: *Trunk, d: *dflash_mod.DflashModel, _: trunk_mod.KVQuantConfig, _: *tokenizer_mod.Tokenizer) !bool {
    _ = allocator;
    const cfg = &d.config;
    if (!cfg.isDflash2() or cfg.hidden_size != xfm.config.hidden_size or cfg.mask_token_id >= xfm.config.vocab_size)
        return error.DflashTargetMismatch;
    for (cfg.layer_types) |kind| if (kind != .sliding_attention) return error.DflashWindowUnsupported;
    const depth = xfm.config.num_hidden_layers;
    for (cfg.target_layer_ids) |id| if (id > depth) {
        log.err("[inkling-dflash] target_layer_ids {any} past the loop-expanded depth {d}\n", .{ cfg.target_layer_ids, depth });
        return error.DflashTargetLayerOutOfRange;
    };
    if (d.selector) |*sel| {
        const rows: u32 = @intCast(mlx.getShape(sel.pred_codebook)[0]);
        if (xfm.config.vocab_size > rows) return error.DflashTargetMismatch;
    }
    d.sliding_serving = true;
    log.info("[inkling-dflash] DFlash2 bound: {d} taps {any} over {d} visits, block {d}, window {d}\n", .{
        cfg.target_layer_ids.len, cfg.target_layer_ids, depth, cfg.block_size, cfg.sliding_window,
    });
    return true;
}

/// The load settled its drafter: stamp the assistant's request terms (window, capture rows,
/// `dflash_loaded` — without which no request ever picks the round), or say what it decodes with.
pub fn drafterChosen(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, drafter_dir: []const u8, no_drafter: bool, mtp_on: bool) !void {
    if (drafter_dir.len > 0) {
        try model_load.stampDflashRequestTerms(io, allocator, config, drafter_dir);
        log.info("[inkling-dflash] resident assistant at {s}; window {d} MiB, capture {d} KiB/token\n", .{
            drafter_dir, config.dflash.window_bytes >> 20, config.dflash.capture_bytes_per_token >> 10,
        });
        return;
    }
    const why: []const u8 = if (no_drafter) "--no-drafter" else "no dflash2/ sidecar beside the pack";
    log.info("[spec] Inkling-2-Mini decodes with {s} ({s})\n", .{ if (mtp_on) "MTP" else "plain ticks", why });
}

pub fn logDflashReady(block_size: u32) void {
    log.info("[spec] Inkling-2-Mini decodes with DFlash2 ({d}..{d} rows per round)\n", .{ dflash_mod.minRows(), block_size });
}

test "inkling2 dflash: an NVFP4 sidecar linear materializes to the reference's BF16 values" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    // One row, 16 logical columns (8 packed bytes: nibble c in byte c/2), one E4M3 block scale
    // of 1.0, a 2.0 global — every value is e2m1(c) * 1.0 * 2.0.
    const codes = [_]u8{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE };
    const scale = [_]u8{0x38};
    const global = [_]f32{2.0};
    var w = model_weights.Weights.init(a);
    defer w.deinit();
    try w.map.put(try a.dupe(u8, "fc.weight"), mlx.mlx_array_new_data(&codes, &.{ 1, 8 }, 2, .uint8));
    try w.map.put(try a.dupe(u8, "fc.weight_scale"), mlx.mlx_array_new_data(&scale, &.{ 1, 1 }, 2, .uint8));
    try w.map.put(try a.dupe(u8, "fc.weight_scale_2"), mlx.mlx_array_new_data(&global, &.{1}, 1, .float32));

    try materializeNvfp4(a, &w, s);
    const dense = w.get("fc.weight").?;
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(dense));
    try t.expect(w.get("fc.weight_scale") == null);
    try t.expect(w.get("fc.weight_scale_2") == null);
    try t.expectEqualSlices(c_int, &.{ 1, 16 }, mlx.getShape(dense));
    try mlx.check(mlx.mlx_array_eval(dense));
    const got = mlx.mlx_array_data_bfloat16(dense).?[0..16];
    const want = [_]f32{ 0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0 };
    for (got, want) |g, wv| try t.expectEqual(@as(u16, @truncate(@as(u32, @bitCast(wv)) >> 16)), g);
}

test "inkling2 dflash: the bind accepts the sentinel tap at the expanded depth and refuses past it" {
    const t = std.testing;
    const a = t.allocator;
    var xfm: Trunk = undefined;
    xfm.config = .{
        .model_type = "inkling2_loop",
        .hidden_size = 2304,
        .vocab_size = 201024,
        .num_hidden_layers = 48,
    };
    var taps = [_]u32{ 5, 23, 41, 48 };
    var types = [_]dflash_mod.LayerType{ .sliding_attention, .sliding_attention, .sliding_attention, .sliding_attention, .sliding_attention };
    var d = dflash_mod.DflashModel{
        .allocator = a,
        .s = .{ .ctx = null },
        .config = .{
            .hidden_size = 2304,
            .num_hidden_layers = 5,
            .num_attention_heads = 32,
            .num_key_value_heads = 8,
            .head_dim = 128,
            .intermediate_size = 6912,
            .rms_norm_eps = 1e-6,
            .rope_theta = 10000,
            .sliding_window = 2048,
            .layer_types = &types,
            .block_size = 8,
            .mask_token_id = 200056,
            .target_layer_ids = &taps,
            .selector_rank = 256,
            .selector_top_k = 16,
            .conv_kernel_size = 2,
            .conv_group_size = 16,
        },
        .fc = .{ .w = .{}, .scales = .{}, .biases = .{} },
        .enc_norm = .{},
        .final_norm = .{},
        .layers = &.{},
    };
    var tok: tokenizer_mod.Tokenizer = undefined;
    try t.expect(try bindAssistant(a, &xfm, &d, trunk_mod.KVQuantConfig.dense, &tok));
    try t.expect(d.sliding_serving);

    // Past the depth: one visit too far.
    var bad = [_]u32{ 5, 23, 41, 49 };
    d.config.target_layer_ids = &bad;
    try t.expectError(error.DflashTargetLayerOutOfRange, bindAssistant(a, &xfm, &d, trunk_mod.KVQuantConfig.dense, &tok));

    // A mask outside the trunk's vocab never pairs.
    d.config.target_layer_ids = &taps;
    d.config.mask_token_id = 201024;
    try t.expectError(error.DflashTargetMismatch, bindAssistant(a, &xfm, &d, trunk_mod.KVQuantConfig.dense, &tok));
}
