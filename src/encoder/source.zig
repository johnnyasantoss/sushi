const std = @import("std");
const mlx = @import("mlx_host").mlx;
const format = @import("sushi_exl3").format;
const st = @import("safetensors.zig");

pub const Arch = enum {
    qwen4_exp,
    mimo_v2,
    glm5_next,
    deepseek_v41,
    hy_v4_flash,
    step5_vl,
    inkling2,

    pub fn defaultTrunkBits(self: Arch) u32 {
        return switch (self) {
            .qwen4_exp, .mimo_v2, .inkling2 => 8,
            .glm5_next => 6,
            .deepseek_v41 => 4,
            .hy_v4_flash, .step5_vl => 6,
        };
    }

    pub fn defaultTrunkGroup(self: Arch) u32 {
        return switch (self) {
            .qwen4_exp, .mimo_v2 => 64,
            .glm5_next, .deepseek_v41, .hy_v4_flash, .step5_vl => 128,
            .inkling2 => 64,
        };
    }

    pub fn expertPrefix(self: Arch, mtp: bool) []const u8 {
        return switch (self) {
            .qwen4_exp => if (mtp) "language_model.mtp" else "language_model.model",
            .mimo_v2 => "model",
            .glm5_next => "model.language_model",
            .deepseek_v41 => "layers",
            .hy_v4_flash, .step5_vl => "model.layers",
            // Inkling-2 serves and converts under the checkpoint's own names; its MTP head is the
            // standalone `mtp.safetensors` sidecar, never a prefixed expert shard.
            .inkling2 => "model.llm",
        };
    }
};

pub const ProjRole = enum(u8) {
    gate = 0,
    up = 1,
    down = 2,

    pub fn suffix(self: ProjRole) []const u8 {
        return switch (self) {
            .gate => "gate_proj",
            .up => "up_proj",
            .down => "down_proj",
        };
    }

    pub fn shortName(self: ProjRole) []const u8 {
        return switch (self) {
            .gate => "gate",
            .up => "up",
            .down => "down",
        };
    }
};

pub const TrunkAction = union(enum) {
    retain_source,
    retain_plus_one,
    retain_conv_last,
    retain_channels_last,
    affine: struct { bits: u32, group_size: u32, override_in_config: bool },
};

pub const AffineTriple = struct {
    weight: []u32,
    scales: []u16,
    biases: []u16,
    rows: usize,
    w_cols: usize,
    s_cols: usize,

    pub fn deinit(self: *AffineTriple, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.scales);
        allocator.free(self.biases);
    }
};

pub fn identifyConfigJson(allocator: std.mem.Allocator, raw_json: []const u8) !Arch {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_json, .{}) catch return error.UnknownSourceFormat;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnknownSourceFormat;
    const root = parsed.value.object;
    const mt_val = root.get("model_type") orelse blk: {
        if (root.get("text_config")) |tc| {
            if (tc == .object) if (tc.object.get("model_type")) |v| break :blk v;
        }
        return error.UnknownSourceFormat;
    };
    if (mt_val != .string) return error.UnknownSourceFormat;
    const mt = mt_val.string;
    if (std.mem.eql(u8, mt, "qwen4_exp") or std.mem.eql(u8, mt, "qwen4_exp_text") or
        std.mem.eql(u8, mt, "qwen4_moe") or std.mem.eql(u8, mt, "qwen4_moe_text")) return .qwen4_exp;
    if (std.mem.eql(u8, mt, "mimo_v2")) return .mimo_v2;
    if (std.mem.eql(u8, mt, "glm5_next") or std.mem.eql(u8, mt, "glm5_next_text")) return .glm5_next;
    if (std.mem.eql(u8, mt, "deepseek_v41")) return .deepseek_v41;
    if (std.mem.eql(u8, mt, "hy_v4_flash")) return .hy_v4_flash;
    if (std.mem.eql(u8, mt, "step5_vl") or std.mem.eql(u8, mt, "step5")) return .step5_vl;
    if (std.mem.eql(u8, mt, "inkling2_loop") or std.mem.eql(u8, mt, "inkling2_loop_text")) return .inkling2;
    return error.ArchitectureUnsupported;
}

pub fn identifySourceDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !Arch {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".gguf")) return error.ModelFormatUnsupported;
    }
    const cfg_bytes = dir.readFileAlloc(io, "config.json", allocator, .limited(16 * 1024 * 1024)) catch return error.UnknownSourceFormat;
    defer allocator.free(cfg_bytes);
    return identifyConfigJson(allocator, cfg_bytes);
}

pub fn decodeBf16ToF32(raw_u16: []const u16, out: []f32) !void {
    if (raw_u16.len == 0) return error.EmptyTensor;
    if (out.len != raw_u16.len) return error.ShapeMismatch;
    for (raw_u16, out) |w, *dst| {
        if ((w & 0x7F80) == 0x7F80) return error.NonFiniteSourceWeight;
        dst.* = @bitCast(@as(u32, w) << 16);
    }
}

pub fn publicFromBf16(raw_u16: []const u16, out_rows: usize, in_cols: usize, out_public: []f32) !void {
    if (out_rows == 0 or in_cols == 0) return error.EmptyTensor;
    const total = std.math.mul(usize, out_rows, in_cols) catch return error.ShapeMismatch;
    if (raw_u16.len != total or out_public.len != total) return error.ShapeMismatch;
    // Square tiles keep both the row reads and the transposed writes in cache.
    const tile = 32;
    var r0: usize = 0;
    while (r0 < out_rows) : (r0 += tile) {
        const r1 = @min(r0 + tile, out_rows);
        var c0: usize = 0;
        while (c0 < in_cols) : (c0 += tile) {
            const c1 = @min(c0 + tile, in_cols);
            for (r0..r1) |r| for (c0..c1) |c| {
                const w = raw_u16[r * in_cols + c];
                if ((w & 0x7F80) == 0x7F80) return error.NonFiniteSourceWeight;
                out_public[c * out_rows + r] = @bitCast(@as(u32, w) << 16);
            };
        }
    }
}

pub fn decodeFp8E4m3Byte(b: u8) !f32 {
    if ((b & 0x7F) == 0x7F) return error.NonFiniteSourceWeight;
    const h_bits: u16 = (@as(u16, b & 0x7F) << 7) | (@as(u16, b & 0x80) << 8);
    return format.f16BitsToF32(h_bits) * 256.0;
}

pub fn decodeFp8Block(codes: []const u8, scales: []const f32, rows: usize, cols: usize, block: usize, out: []f32) !void {
    if (rows == 0 or cols == 0 or block == 0) return error.EmptyTensor;
    const total = std.math.mul(usize, rows, cols) catch return error.ShapeMismatch;
    if (codes.len != total or out.len != total) return error.ShapeMismatch;
    const s_rows = (rows + block - 1) / block;
    const s_cols = (cols + block - 1) / block;
    if (scales.len != s_rows * s_cols) return error.ShapeMismatch;
    for (scales) |s| if (!std.math.isFinite(s)) return error.NonFiniteSourceWeight;

    for (0..rows) |r| {
        const sr = (r / block) * s_cols;
        for (0..cols) |c| {
            const v = (try decodeFp8E4m3Byte(codes[r * cols + c])) * scales[sr + c / block];
            if (!std.math.isFinite(v)) return error.NonFiniteSourceWeight;
            out[r * cols + c] = v;
        }
    }
}

const e2m1_mag = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

pub fn e2m1Value(nibble: u4) f32 {
    const mag = e2m1_mag[nibble & 7];
    return if ((nibble & 8) != 0) -mag else mag;
}

pub fn e8m0Value(code: u8) !f32 {
    if (code == 0) return 0.0;
    if (code == 255) return error.NonFiniteSourceWeight;
    return @bitCast(@as(u32, code) << 23);
}

/// UE8M0 as the reference NVFP4/MXFP8 decoder reads it: `2^(code - 127)` for every
/// code but the NaN byte — including 0, which is `2^-127`, not zero (the KV/MXFP4
/// reader above treats 0 as zero; the two formats genuinely differ here).
pub fn ue8m0Scale(code: u8) !f32 {
    if (code == 255) return error.NonFiniteSourceWeight;
    if (code == 0) return 0x1p-127;
    return @bitCast(@as(u32, code) << 23);
}

pub fn decodeMxfp4(weight: []const u8, scale: []const u8, out_rows: usize, in_cols: usize, out: []f32) !void {
    if (out_rows == 0 or in_cols == 0) return error.EmptyTensor;
    if (in_cols % 32 != 0) return error.GeometryUnsupported;
    const half_cols = in_cols / 2;
    const scale_cols = in_cols / 32;
    if (weight.len != out_rows * half_cols or scale.len != out_rows * scale_cols or out.len != out_rows * in_cols) {
        return error.ShapeMismatch;
    }
    for (0..out_rows) |r| {
        const w_row = weight[r * half_cols ..][0..half_cols];
        const s_row = scale[r * scale_cols ..][0..scale_cols];
        const dst_row = out[r * in_cols ..][0..in_cols];
        for (0..scale_cols) |sb| {
            const sc = try e8m0Value(s_row[sb]);
            for (0..16) |b_idx| {
                const byte = w_row[sb * 16 + b_idx];
                const lo = e2m1Value(@truncate(byte & 0x0F)) * sc;
                const hi = e2m1Value(@truncate(byte >> 4)) * sc;
                if (!std.math.isFinite(lo) or !std.math.isFinite(hi)) return error.NonFiniteSourceWeight;
                dst_row[sb * 32 + b_idx * 2] = lo;
                dst_row[sb * 32 + b_idx * 2 + 1] = hi;
            }
        }
    }
}

pub fn publicFromMxfp4(weight: []const u8, scale: []const u8, out_rows: usize, in_cols: usize, out_public: []f32) !void {
    if (out_rows == 0 or in_cols == 0) return error.EmptyTensor;
    if (in_cols % 32 != 0) return error.GeometryUnsupported;
    const half_cols = in_cols / 2;
    const scale_cols = in_cols / 32;
    if (weight.len != out_rows * half_cols or scale.len != out_rows * scale_cols or out_public.len != in_cols * out_rows) {
        return error.ShapeMismatch;
    }
    for (0..out_rows) |r| {
        const w_row = weight[r * half_cols ..][0..half_cols];
        const s_row = scale[r * scale_cols ..][0..scale_cols];
        for (0..scale_cols) |sb| {
            const sc = try e8m0Value(s_row[sb]);
            for (0..16) |b_idx| {
                const byte = w_row[sb * 16 + b_idx];
                const lo = e2m1Value(@truncate(byte & 0x0F)) * sc;
                const hi = e2m1Value(@truncate(byte >> 4)) * sc;
                if (!std.math.isFinite(lo) or !std.math.isFinite(hi)) return error.NonFiniteSourceWeight;
                const c0 = sb * 32 + b_idx * 2;
                out_public[c0 * out_rows + r] = lo;
                out_public[(c0 + 1) * out_rows + r] = hi;
            }
        }
    }
}

pub fn quantizeAffineBf16(
    allocator: std.mem.Allocator,
    raw_bf16: []const u16,
    rows: usize,
    cols: usize,
    bits: u32,
    group_size: u32,
) !AffineTriple {
    if (rows == 0 or cols == 0) return error.EmptyTensor;
    if (raw_bf16.len != rows * cols) return error.ShapeMismatch;
    if (bits != 2 and bits != 3 and bits != 4 and bits != 5 and bits != 6 and bits != 8) return error.GeometryUnsupported;
    if (group_size != 32 and group_size != 64 and group_size != 128) return error.GeometryUnsupported;
    if (cols % group_size != 0 or (cols * bits) % 32 != 0) return error.GeometryUnsupported;
    for (raw_bf16) |w| if ((w & 0x7F80) == 0x7F80) return error.NonFiniteSourceWeight;

    const w_cols = cols * bits / 32;
    const s_cols = cols / group_size;
    const weight = try allocator.alloc(u32, rows * w_cols);
    errdefer allocator.free(weight);
    const scales = try allocator.alloc(u16, rows * s_cols);
    errdefer allocator.free(scales);
    const biases = try allocator.alloc(u16, rows * s_cols);
    errdefer allocator.free(biases);

    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);

    const chunk_rows: usize = 4096;
    var r0: usize = 0;
    while (r0 < rows) {
        const r1 = @min(rows, r0 + chunk_rows);
        const nr: c_int = @intCast(r1 - r0);
        const nc: c_int = @intCast(cols);
        const wb = mlx.mlx_array_new_data(raw_bf16[r0 * cols ..].ptr, &[_]c_int{ nr, nc }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(wb);

        var vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_quantize(
            &vec,
            wb,
            mlx.mlx_optional_int.some(@intCast(group_size)),
            mlx.mlx_optional_int.some(@intCast(bits)),
            "affine",
            .{},
            cpu,
        ));
        if (mlx.mlx_vector_array_size(vec) != 3) return error.UnexpectedQuantizeOutput;
        var q_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_arr);
        var s_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(s_arr);
        var b_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b_arr);
        try mlx.check(mlx.mlx_vector_array_get(&q_arr, vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&s_arr, vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&b_arr, vec, 2));
        try mlx.check(mlx.mlx_array_eval(q_arr));
        try mlx.check(mlx.mlx_array_eval(s_arr));
        try mlx.check(mlx.mlx_array_eval(b_arr));

        const q_ptr = mlx.mlx_array_data_uint32(q_arr).?;
        const s_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(s_arr).?);
        const b_ptr: [*]const u16 = @ptrCast(mlx.mlx_array_data_bfloat16(b_arr).?);
        const w_count = (r1 - r0) * w_cols;
        const s_count = (r1 - r0) * s_cols;
        @memcpy(weight[r0 * w_cols ..][0..w_count], q_ptr[0..w_count]);
        @memcpy(scales[r0 * s_cols ..][0..s_count], s_ptr[0..s_count]);
        @memcpy(biases[r0 * s_cols ..][0..s_count], b_ptr[0..s_count]);
        for (scales[r0 * s_cols ..][0..s_count]) |sv| if ((sv & 0x7F80) == 0x7F80) return error.NonFiniteAffineGrid;
        for (biases[r0 * s_cols ..][0..s_count]) |bv| if ((bv & 0x7F80) == 0x7F80) return error.NonFiniteAffineGrid;
        r0 = r1;
    }
    return .{
        .weight = weight,
        .scales = scales,
        .biases = biases,
        .rows = rows,
        .w_cols = w_cols,
        .s_cols = s_cols,
    };
}

fn qwenIsVisual(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "model.visual.") or std.mem.startsWith(u8, key, "vision_tower.");
}

fn qwenRetainedAction(key: []const u8, dtype: []const u8, shape: []const usize) ?TrunkAction {
    if (!std.mem.eql(u8, dtype, "BF16")) return null;
    if (shape.len == 1 and std.mem.endsWith(u8, key, ".weight") and !qwenIsVisual(key) and !std.mem.endsWith(u8, key, ".linear_attn.norm.weight")) {
        const stem = key[0 .. key.len - ".weight".len];
        const leaf = stem[(std.mem.lastIndexOfScalar(u8, stem, '.') orelse 0)..];
        if (std.mem.indexOf(u8, leaf, "norm") != null) return .retain_plus_one;
    }
    if (shape.len == 3 and shape[1] == 1 and std.mem.endsWith(u8, key, ".conv1d.weight")) return .retain_conv_last;
    if (shape.len == 5 and std.mem.endsWith(u8, key, "patch_embed.proj.weight")) return .retain_channels_last;
    return null;
}

pub fn trunkSpecForTensor(arch: Arch, key: []const u8, dtype: []const u8, shape: []const usize, trunk_bits: u32, trunk_group: u32) TrunkAction {
    if (arch == .qwen4_exp) if (qwenRetainedAction(key, dtype, shape)) |action| return action;
    if (!std.mem.eql(u8, dtype, "BF16") or shape.len != 2 or !std.mem.endsWith(u8, key, ".weight")) {
        return .retain_source;
    }
    switch (arch) {
        .qwen4_exp => {
            if (std.mem.startsWith(u8, key, "model.visual.") or
                std.mem.startsWith(u8, key, "vision_tower.") or
                std.mem.endsWith(u8, key, ".block_inject_weight.weight") or
                std.mem.endsWith(u8, key, ".mlp.gate.weight") or
                std.mem.endsWith(u8, key, ".mlp.shared_expert_gate.weight") or
                shape[0] < 32 or shape[1] % 64 != 0)
            {
                return .retain_source;
            }
            if (std.mem.endsWith(u8, key, ".embed_tokens.weight")) {
                return .{ .affine = .{ .bits = trunk_bits, .group_size = 64, .override_in_config = trunk_group != 64 } };
            }
            const gs: u32 = if (shape[1] % trunk_group == 0) trunk_group else 64;
            return .{ .affine = .{ .bits = trunk_bits, .group_size = gs, .override_in_config = gs != trunk_group } };
        },
        .glm5_next => {
            const numel = shape[0] * shape[1];
            if (numel <= 1048576 or
                shape[1] % trunk_group != 0 or
                std.mem.indexOf(u8, key, ".mlp.gate.") != null or
                std.mem.indexOf(u8, key, ".hc_") != null or
                std.mem.indexOf(u8, key, ".mlp.experts.") != null)
            {
                return .retain_source;
            }
            return .{ .affine = .{ .bits = trunk_bits, .group_size = trunk_group, .override_in_config = true } };
        },
        .deepseek_v41, .hy_v4_flash, .step5_vl => return .retain_source,
        .mimo_v2 => {
            if (std.mem.eql(u8, key, "lm_head.weight") or
                std.mem.eql(u8, key, "model.embed_tokens.weight") or
                (std.mem.startsWith(u8, key, "model.layers.") and std.mem.endsWith(u8, key, ".self_attn.o_proj.weight")))
            {
                if (shape[1] % trunk_group != 0) return .retain_source;
                return .{ .affine = .{ .bits = trunk_bits, .group_size = trunk_group, .override_in_config = false } };
            }
            return .retain_source;
        },
        .inkling2 => {
            // The vision tower and the router stay as stored (the engine reads both raw);
            // everything else the switch reaches is a 2-D BF16 `.weight` under `model.llm.`
            // (embed, unembed, the split attention projections). Norms, the sconv taps, the
            // clip scales, `rel_logits_proj`, the controllers (`*_weight`, no dot) and the
            // F32 queries are filtered by the dtype/rank/suffix gate above.
            if (std.mem.startsWith(u8, key, "model.visual.") or
                std.mem.endsWith(u8, key, ".mlp.gate.weight") or
                shape[0] < 32 or shape[1] % 64 != 0)
            {
                return .retain_source;
            }
            const gs: u32 = if (shape[1] % trunk_group == 0) trunk_group else 64;
            return .{ .affine = .{ .bits = trunk_bits, .group_size = gs, .override_in_config = gs != trunk_group } };
        },
    }
}

pub const TensorLoc = struct {
    shard_idx: usize,
    data_start: u64,
    start: u64,
    end: u64,
    dtype: []u8,
    shape: []usize,
};

pub const SafetensorsSource = struct {
    allocator: std.mem.Allocator,
    root_path: []u8,
    shards: [][]u8,
    tensors: std.StringHashMap(TensorLoc),

    pub fn open(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !SafetensorsSource {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try dir.realPath(io, &path_buf);
        const root_path = try allocator.dupe(u8, path_buf[0..path_len]);
        errdefer allocator.free(root_path);

        var shard_names = std.ArrayList([]u8).empty;
        errdefer {
            for (shard_names.items) |s| allocator.free(s);
            shard_names.deinit(allocator);
        }

        if (dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(32 * 1024 * 1024))) |idx_raw| {
            defer allocator.free(idx_raw);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_raw, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensorsIndex;
            const wm = parsed.value.object.get("weight_map") orelse return error.BadSafetensorsIndex;
            if (wm != .object) return error.BadSafetensorsIndex;
            var seen = std.StringHashMap(void).init(allocator);
            defer seen.deinit();
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) return error.BadSafetensorsIndex;
                const fname = e.value_ptr.*.string;
                if (!seen.contains(fname)) {
                    const dup = try allocator.dupe(u8, fname);
                    try shard_names.append(allocator, dup);
                    try seen.put(dup, {});
                }
            }
        } else |_| {
            try shard_names.ensureUnusedCapacity(allocator, 1);
            shard_names.appendAssumeCapacity(try allocator.dupe(u8, "model.safetensors"));
        }

        var tensors = std.StringHashMap(TensorLoc).init(allocator);
        errdefer {
            var it = tensors.iterator();
            while (it.next()) |e| {
                allocator.free(e.key_ptr.*);
                allocator.free(e.value_ptr.dtype);
                allocator.free(e.value_ptr.shape);
            }
            tensors.deinit();
        }

        for (shard_names.items, 0..) |fname, s_idx| {
            const full = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root_path, fname }, 0);
            defer allocator.free(full);
            const fd = std.c.open(full.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.SourceOpenFailed;
            defer _ = std.c.close(fd);

            var len_buf: [8]u8 = undefined;
            try preadAll(fd, &len_buf, 0);
            const hdr_len = std.mem.readInt(u64, &len_buf, .little);
            if (hdr_len > 64 * 1024 * 1024) return error.BadSafetensorsHeader;
            const hdr = try allocator.alloc(u8, hdr_len);
            defer allocator.free(hdr);
            try preadAll(fd, hdr, 8);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensorsHeader;
            var it = parsed.value.object.iterator();
            while (it.next()) |entry| {
                if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
                if (tensors.contains(entry.key_ptr.*)) continue;
                if (entry.value_ptr.* != .object) return error.BadSafetensorsHeader;
                const obj = entry.value_ptr.*.object;
                const dt = obj.get("dtype") orelse return error.BadSafetensorsHeader;
                const sh = obj.get("shape") orelse return error.BadSafetensorsHeader;
                const offs = obj.get("data_offsets") orelse return error.BadSafetensorsHeader;
                if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2) return error.BadSafetensorsHeader;
                const shape = try allocator.alloc(usize, sh.array.items.len);
                errdefer allocator.free(shape);
                for (sh.array.items, 0..) |d, i| {
                    if (d != .integer or d.integer < 0) return error.BadSafetensorsHeader;
                    shape[i] = @intCast(d.integer);
                }
                const lo = offs.array.items[0];
                const hi = offs.array.items[1];
                if (lo != .integer or hi != .integer) return error.BadSafetensorsHeader;
                const start = std.math.cast(u64, lo.integer) orelse return error.BadSafetensorsHeader;
                const end = std.math.cast(u64, hi.integer) orelse return error.BadSafetensorsHeader;
                try tensors.ensureUnusedCapacity(1);
                const key = try allocator.dupe(u8, entry.key_ptr.*);
                errdefer allocator.free(key);
                tensors.putAssumeCapacity(key, .{
                    .shard_idx = s_idx,
                    .data_start = 8 + hdr_len,
                    .start = start,
                    .end = end,
                    .dtype = try allocator.dupe(u8, dt.string),
                    .shape = shape,
                });
            }
        }
        return .{
            .allocator = allocator,
            .root_path = root_path,
            .shards = try shard_names.toOwnedSlice(allocator),
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *SafetensorsSource) void {
        var it = self.tensors.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            self.allocator.free(e.value_ptr.dtype);
            self.allocator.free(e.value_ptr.shape);
        }
        self.tensors.deinit();
        for (self.shards) |s| self.allocator.free(s);
        self.allocator.free(self.shards);
        self.allocator.free(self.root_path);
    }

    pub fn readRange(self: *const SafetensorsSource, loc: TensorLoc, rel_offset: u64, dst: []u8) !void {
        if (rel_offset + dst.len > loc.end - loc.start) return error.TruncatedSafetensors;
        var path_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
        const s = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ self.root_path, self.shards[loc.shard_idx] });
        path_buf[s.len] = 0;
        const fd = std.c.open(path_buf[0..s.len :0].ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SourceOpenFailed;
        defer _ = std.c.close(fd);
        try preadAll(fd, dst, loc.data_start + loc.start + rel_offset);
    }

    /// Streams one routed expert's public weight `[in_dim, out_dim]` in f32 without loading the whole shard.
    pub fn readExpertPublic(
        self: *const SafetensorsSource,
        allocator: std.mem.Allocator,
        arch: Arch,
        layer: u32,
        mtp: bool,
        role: ProjRole,
        expert: usize,
        in_dim: usize,
        out_dim: usize,
        dst_public: []f32,
    ) !void {
        if (dst_public.len != in_dim * out_dim) return error.ShapeMismatch;
        var key_buf: [192]u8 = undefined;
        switch (arch) {
            .qwen4_exp, .hy_v4_flash => {
                // Hy4-Flash fuses gate and up as Qwen does, `[E, 2I, in]` gate rows first, and has no MTP bank.
                if (arch == .hy_v4_flash and mtp) return error.MissingTensor;
                const pfx = if (arch == .hy_v4_flash) "model.layers" else if (mtp) "mtp.layers" else "model.language_model.layers";
                const leaf = if (role == .down) "down_proj" else "gate_up_proj";
                const key = try std.fmt.bufPrint(&key_buf, "{s}.{d}.mlp.experts.{s}", .{ pfx, layer, leaf });
                const loc = self.tensors.get(key) orelse return error.MissingTensor;
                if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 3) return error.UnknownDtype;
                const exp_rows: usize = if (role == .down) out_dim else out_dim * 2;
                if (expert >= loc.shape[0] or loc.shape[1] != exp_rows or loc.shape[2] != in_dim) return error.BadShape;
                const row_offset: usize = if (role == .up) out_dim else 0;
                const byte_offset: u64 = @intCast(((expert * exp_rows) + row_offset) * in_dim * 2);
                const raw_u16 = try allocator.alloc(u16, out_dim * in_dim);
                defer allocator.free(raw_u16);
                try self.readRange(loc, byte_offset, std.mem.sliceAsBytes(raw_u16));
                try publicFromBf16(raw_u16, out_dim, in_dim, dst_public);
            },
            .glm5_next => {
                const key = try std.fmt.bufPrint(&key_buf, "model.language_model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, expert, role.suffix() });
                const loc = self.tensors.get(key) orelse return error.MissingTensor;
                if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 2) return error.UnknownDtype;
                if (loc.shape[0] != out_dim or loc.shape[1] != in_dim) return error.BadShape;
                const raw_u16 = try allocator.alloc(u16, out_dim * in_dim);
                defer allocator.free(raw_u16);
                try self.readRange(loc, 0, std.mem.sliceAsBytes(raw_u16));
                try publicFromBf16(raw_u16, out_dim, in_dim, dst_public);
            },
            .mimo_v2 => {
                var skey_buf: [192]u8 = undefined;
                const wkey = try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.experts.{d}.{s}.weight", .{ layer, expert, role.suffix() });
                const skey = try std.fmt.bufPrint(&skey_buf, "model.layers.{d}.mlp.experts.{d}.{s}.weight_scale", .{ layer, expert, role.suffix() });
                try self.readMxfp4Public(allocator, wkey, "U8", skey, "U8", out_dim, in_dim, dst_public);
            },
            .step5_vl => {
                // Step-5 stores 3 separate 3D BF16 banks: `model.layers.{L}.moe.{gate,up,down}_proj.weight` (`[E, out, in]`).
                if (mtp) return error.MissingTensor;
                const key = try std.fmt.bufPrint(&key_buf, "model.layers.{d}.moe.{s}.weight", .{ layer, role.suffix() });
                const loc = self.tensors.get(key) orelse return error.MissingTensor;
                if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 3) return error.UnknownDtype;
                if (expert >= loc.shape[0] or loc.shape[1] != out_dim or loc.shape[2] != in_dim) return error.BadShape;
                const byte_offset: u64 = @intCast(expert * out_dim * in_dim * 2);
                const raw_u16 = try allocator.alloc(u16, out_dim * in_dim);
                defer allocator.free(raw_u16);
                try self.readRange(loc, byte_offset, std.mem.sliceAsBytes(raw_u16));
                try publicFromBf16(raw_u16, out_dim, in_dim, dst_public);
            },
            .deepseek_v41 => {
                // `mtp` reads DSpark stage `layer`'s experts.
                var skey_buf: [192]u8 = undefined;
                const name = switch (role) {
                    .gate => "w1",
                    .up => "w3",
                    .down => "w2",
                };
                const pfx = if (mtp) "mtp" else "layers";
                const wkey = try std.fmt.bufPrint(&key_buf, "{s}.{d}.ffn.experts.{d}.{s}.weight", .{ pfx, layer, expert, name });
                const skey = try std.fmt.bufPrint(&skey_buf, "{s}.{d}.ffn.experts.{d}.{s}.scale", .{ pfx, layer, expert, name });
                try self.readMxfp4Public(allocator, wkey, "I8", skey, "F8_E8M0", out_dim, in_dim, dst_public);
            },
            .inkling2 => {
                // The official checkpoint stores the routed experts quantized per layer: NVFP4
                // (U8 nibble-packed in-dim, E4M3 block scales per 16, an F32 `amax`/`outer_scale_denominator`
                // global per expert) on layers 0..19, MXFP8 (E4M3 weights, U8 UE8M0 scales per 32) above.
                // `w13` fuses gate rows (stored even) and up rows (stored odd); `w2` is down as stored.
                if (mtp) return error.ExpertIndexUnsupported;
                const w13 = role != .down;
                const leaf: []const u8 = if (w13) "w13_weight" else "w2_weight";
                const key = try std.fmt.bufPrint(&key_buf, "model.llm.layers.{d}.mlp.experts.{s}", .{ layer, leaf });
                const loc = self.tensors.get(key) orelse return error.MissingTensor;
                if (loc.shape.len != 3) return error.BadShape;
                const rows: usize = if (w13) out_dim * 2 else out_dim;
                const cols: usize = in_dim;
                if (rows == 0 or cols == 0 or expert >= loc.shape[0] or loc.shape[1] != rows) return error.BadShape;
                const nvfp4 = std.mem.eql(u8, loc.dtype, "U8");
                if (!nvfp4 and !std.mem.eql(u8, loc.dtype, "F8_E4M3")) return error.UnknownDtype;
                if (nvfp4 and cols % 16 != 0) return error.GeometryUnsupported;
                if (!nvfp4 and cols % 32 != 0) return error.GeometryUnsupported;
                const packed_cols: usize = if (nvfp4) cols / 2 else cols;
                if (loc.shape[2] != packed_cols) return error.BadShape;

                var skey_buf: [192]u8 = undefined;
                const skey = try std.fmt.bufPrint(&skey_buf, "{s}_scale", .{key});
                const sloc = self.tensors.get(skey) orelse return error.MissingTensor;
                const scale_cols: usize = if (nvfp4) cols / 16 else cols / 32;
                const want_scale_dtype: []const u8 = if (nvfp4) "F8_E4M3" else "U8";
                if (!std.mem.eql(u8, sloc.dtype, want_scale_dtype) or
                    sloc.shape.len != 3 or sloc.shape[0] != loc.shape[0] or sloc.shape[1] != rows or sloc.shape[2] != scale_cols)
                {
                    return error.BadShape;
                }

                // NVFP4's per-expert global: every value carries `amax[expert] / outer_scale_denominator`.
                var factor: f32 = 1.0;
                var akey_buf: [224]u8 = undefined;
                const akey = try std.fmt.bufPrint(&akey_buf, "{s}_amax", .{key});
                if (nvfp4) {
                    var dkey_buf: [224]u8 = undefined;
                    const dkey = try std.fmt.bufPrint(&dkey_buf, "{s}_outer_scale_denominator", .{key});
                    const aloc = self.tensors.get(akey) orelse return error.MissingTensor;
                    const dloc = self.tensors.get(dkey) orelse return error.MissingTensor;
                    if (!std.mem.eql(u8, aloc.dtype, "F32") or aloc.shape.len != 1 or aloc.shape[0] < expert + 1) return error.BadShape;
                    if (!std.mem.eql(u8, dloc.dtype, "F32") or dloc.shape.len != 1 or dloc.shape[0] < 1) return error.BadShape;
                    var a_raw: [4]u8 = undefined;
                    var d_raw: [4]u8 = undefined;
                    try self.readRange(aloc, @intCast(expert * 4), &a_raw);
                    try self.readRange(dloc, 0, &d_raw);
                    const amax = @as(f32, @bitCast(std.mem.readInt(u32, &a_raw, .little)));
                    const denom = @as(f32, @bitCast(std.mem.readInt(u32, &d_raw, .little)));
                    if (!std.math.isFinite(amax) or amax < 0 or !std.math.isFinite(denom) or denom <= 0) return error.NonFiniteSourceWeight;
                    factor = amax / denom;
                } else if (self.tensors.contains(akey)) {
                    return error.UnexpectedQuantCompanion;
                }

                const w_len = rows * packed_cols;
                const w_bytes = try allocator.alloc(u8, w_len);
                defer allocator.free(w_bytes);
                try self.readRange(loc, @intCast(expert * w_len), w_bytes);
                const s_len = rows * scale_cols;
                const s_bytes = try allocator.alloc(u8, s_len);
                defer allocator.free(s_bytes);
                try self.readRange(sloc, @intCast(expert * s_len), s_bytes);

                for (0..out_dim) |r| {
                    const stored: usize = if (!w13) r else if (role == .up) 2 * r + 1 else 2 * r;
                    const w_row = w_bytes[stored * packed_cols ..][0..packed_cols];
                    const s_row = s_bytes[stored * scale_cols ..][0..scale_cols];
                    for (0..cols) |c| {
                        const v: f32 = if (nvfp4) blk: {
                            const byte = w_row[c / 2];
                            const nib: u4 = @truncate(if (c % 2 == 0) byte & 0x0F else byte >> 4);
                            const sc_raw = s_row[c / 16];
                            if ((sc_raw & 0x80) != 0) return error.NonFiniteSourceWeight;
                            // (e2m1 x block scale) x global, in that order — the reference's op order.
                            break :blk e2m1Value(nib) * (try decodeFp8E4m3Byte(sc_raw)) * factor;
                        } else blk: {
                            break :blk (try decodeFp8E4m3Byte(w_row[c])) * (try ue8m0Scale(s_row[c / 32]));
                        };
                        if (!std.math.isFinite(v)) return error.NonFiniteSourceWeight;
                        dst_public[c * out_dim + r] = v;
                    }
                }
            },
        }
    }

    /// A dense linear `<base>.weight` `[out, in]` as the public `[in, out]` f32: BF16, or F8_E4M3 codes with one
    /// F8_E8M0 scale per square block (the block from the scale's shape: DeepSeek-V4.1's are 32 x 32).
    pub fn readLinearPublic(self: *const SafetensorsSource, allocator: std.mem.Allocator, base: []const u8, out_dim: usize, in_dim: usize, dst_public: []f32) !void {
        if (dst_public.len != in_dim * out_dim) return error.ShapeMismatch;
        var key_buf: [192]u8 = undefined;
        const wloc = self.tensors.get(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{base})) orelse return error.MissingTensor;
        if (wloc.shape.len != 2 or wloc.shape[0] != out_dim or wloc.shape[1] != in_dim) return error.BadShape;
        if (std.mem.eql(u8, wloc.dtype, "BF16")) {
            const raw = try allocator.alloc(u16, out_dim * in_dim);
            defer allocator.free(raw);
            try self.readRange(wloc, 0, std.mem.sliceAsBytes(raw));
            return publicFromBf16(raw, out_dim, in_dim, dst_public);
        }
        if (!std.mem.eql(u8, wloc.dtype, "F8_E4M3")) return error.UnknownDtype;
        const sloc = self.tensors.get(try std.fmt.bufPrint(&key_buf, "{s}.scale", .{base})) orelse return error.MissingTensor;
        if (!std.mem.eql(u8, sloc.dtype, "F8_E8M0") or sloc.shape.len != 2) return error.UnknownDtype;
        const s_rows = sloc.shape[0];
        const s_cols = sloc.shape[1];
        const block = (out_dim + s_rows - 1) / s_rows;
        if ((in_dim + block - 1) / block != s_cols) return error.BadShape;
        const codes = try allocator.alloc(u8, out_dim * in_dim);
        defer allocator.free(codes);
        const scale_codes = try allocator.alloc(u8, s_rows * s_cols);
        defer allocator.free(scale_codes);
        try self.readRange(wloc, 0, codes);
        try self.readRange(sloc, 0, scale_codes);
        const scales = try allocator.alloc(f32, s_rows * s_cols);
        defer allocator.free(scales);
        for (scales, scale_codes) |*o, c| o.* = try e8m0Value(c);
        const tile = 32;
        var r0: usize = 0;
        while (r0 < out_dim) : (r0 += tile) {
            var c0: usize = 0;
            while (c0 < in_dim) : (c0 += tile) for (r0..@min(r0 + tile, out_dim)) |r| for (c0..@min(c0 + tile, in_dim)) |c| {
                const v = (try decodeFp8E4m3Byte(codes[r * in_dim + c])) * scales[(r / block) * s_cols + c / block];
                if (!std.math.isFinite(v)) return error.NonFiniteSourceWeight;
                dst_public[c * out_dim + r] = v;
            };
        }
    }

    /// A tensor's stored bytes.
    pub fn readAllAlloc(self: *const SafetensorsSource, allocator: std.mem.Allocator, name: []const u8) ![]u8 {
        const loc = self.tensors.get(name) orelse return error.MissingTensor;
        const bytes = try allocator.alloc(u8, loc.end - loc.start);
        errdefer allocator.free(bytes);
        try self.readRange(loc, 0, bytes);
        return bytes;
    }

    /// An e2m1 weight `[out, in / 2]` bytes (low nibble first) with one e8m0 scale per 32 columns, as the public `[in, out]` f32.
    fn readMxfp4Public(
        self: *const SafetensorsSource,
        allocator: std.mem.Allocator,
        weight_key: []const u8,
        weight_dtype: []const u8,
        scale_key: []const u8,
        scale_dtype: []const u8,
        out_dim: usize,
        in_dim: usize,
        dst_public: []f32,
    ) !void {
        const wloc = self.tensors.get(weight_key) orelse return error.MissingTensor;
        const sloc = self.tensors.get(scale_key) orelse return error.MissingTensor;
        if (!std.mem.eql(u8, wloc.dtype, weight_dtype) or !std.mem.eql(u8, sloc.dtype, scale_dtype)) return error.UnknownDtype;
        if (wloc.shape.len != 2 or sloc.shape.len != 2) return error.BadShape;
        if (wloc.shape[0] != out_dim or wloc.shape[1] != in_dim / 2 or sloc.shape[0] != out_dim or sloc.shape[1] != in_dim / 32) return error.BadShape;
        const w_bytes = try allocator.alloc(u8, out_dim * (in_dim / 2));
        defer allocator.free(w_bytes);
        const s_bytes = try allocator.alloc(u8, out_dim * (in_dim / 32));
        defer allocator.free(s_bytes);
        try self.readRange(wloc, 0, w_bytes);
        try self.readRange(sloc, 0, s_bytes);
        try publicFromMxfp4(w_bytes, s_bytes, out_dim, in_dim, dst_public);
    }
};

/// macOS `pread` returns EINVAL when `nbyte >= 2 GiB`; cap each syscall at 1 GiB (matches `pack.read_chunk`).
pub const pread_chunk: usize = 1 << 30;

pub fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    try preadAllChunked(fd, dst, offset, pread_chunk);
}

fn preadAllChunked(fd: std.c.fd_t, dst: []u8, offset: u64, max_chunk: usize) !void {
    std.debug.assert(max_chunk > 0 and max_chunk <= std.math.maxInt(c_int));
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(dst.len - done, max_chunk);
        const pos = std.math.add(u64, offset, done) catch return error.SourceReadFailed;
        const off = std.math.cast(std.c.off_t, pos) orelse return error.SourceReadFailed;
        const got = std.c.pread(fd, dst[done..].ptr, want, off);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SourceReadFailed;
        }
        if (got == 0) return error.TruncatedSafetensors;
        done += @intCast(got);
    }
}

test "source: BF16, FP8-block and MXFP4 readers match the reference dequant fixtures" {
    const t = std.testing;
    var file = try st.parse(t.allocator, st.sources);
    defer file.deinit(t.allocator);

    const bf16_raw = st.slice(u16, file.tensors.get("bf16.raw").?);
    const bf16_want = st.slice(f32, file.tensors.get("bf16.f32").?);
    const bf16_pub_want = st.slice(f32, file.tensors.get("bf16.public").?);
    const bf16_got = try t.allocator.alloc(f32, bf16_want.len);
    defer t.allocator.free(bf16_got);
    try decodeBf16ToF32(bf16_raw, bf16_got);
    try t.expectEqualSlices(f32, bf16_want, bf16_got);

    const bf16_pub_got = try t.allocator.alloc(f32, bf16_pub_want.len);
    defer t.allocator.free(bf16_pub_got);
    try publicFromBf16(bf16_raw, 32, 128, bf16_pub_got);
    try t.expectEqualSlices(f32, bf16_pub_want, bf16_pub_got);

    const fp8_codes = file.tensors.get("fp8.weight").?.bytes;
    const fp8_scales = st.slice(f32, file.tensors.get("fp8.scale").?);
    const fp8_want = st.slice(f32, file.tensors.get("fp8.f32").?);
    const fp8_got = try t.allocator.alloc(f32, fp8_want.len);
    defer t.allocator.free(fp8_got);
    try decodeFp8Block(fp8_codes, fp8_scales, 160, 256, 128, fp8_got);
    try t.expectEqualSlices(f32, fp8_want, fp8_got);

    const mxfp4_w = file.tensors.get("mxfp4.weight").?.bytes;
    const mxfp4_s = file.tensors.get("mxfp4.scale").?.bytes;
    const mxfp4_want = st.slice(f32, file.tensors.get("mxfp4.f32").?);
    const mxfp4_pub_want = st.slice(f32, file.tensors.get("mxfp4.public").?);
    const mxfp4_got = try t.allocator.alloc(f32, mxfp4_want.len);
    defer t.allocator.free(mxfp4_got);
    try decodeMxfp4(mxfp4_w, mxfp4_s, 64, 128, mxfp4_got);
    try t.expectEqualSlices(f32, mxfp4_want, mxfp4_got);

    const mxfp4_pub_got = try t.allocator.alloc(f32, mxfp4_pub_want.len);
    defer t.allocator.free(mxfp4_pub_got);
    try publicFromMxfp4(mxfp4_w, mxfp4_s, 64, 128, mxfp4_pub_got);
    try t.expectEqualSlices(f32, mxfp4_pub_want, mxfp4_pub_got);

    try t.expectError(error.NonFiniteSourceWeight, decodeFp8E4m3Byte(0x7F));
    try t.expectError(error.NonFiniteSourceWeight, decodeFp8E4m3Byte(0xFF));
    try t.expectError(error.NonFiniteSourceWeight, e8m0Value(0xFF));
}

test "source: trunk affine quantization matches mlx_quantize bit for bit" {
    const t = std.testing;
    var file = try st.parse(t.allocator, st.sources);
    defer file.deinit(t.allocator);

    const bf16_raw = st.slice(u16, file.tensors.get("bf16.raw").?);
    const Case = struct { prefix: []const u8, bits: u32, gs: u32 };
    const cases = [_]Case{
        .{ .prefix = "affine_q8_g64", .bits = 8, .gs = 64 },
        .{ .prefix = "affine_q6_g128", .bits = 6, .gs = 128 },
        .{ .prefix = "affine_q4_g64", .bits = 4, .gs = 64 },
    };
    for (cases) |c| {
        var triple = try quantizeAffineBf16(t.allocator, bf16_raw, 32, 128, c.bits, c.gs);
        defer triple.deinit(t.allocator);
        var kbuf: [64]u8 = undefined;
        const want_w = st.slice(u32, file.tensors.get(try std.fmt.bufPrint(&kbuf, "{s}.weight", .{c.prefix})).?);
        const want_s = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&kbuf, "{s}.scales", .{c.prefix})).?);
        const want_b = st.slice(u16, file.tensors.get(try std.fmt.bufPrint(&kbuf, "{s}.biases", .{c.prefix})).?);
        try t.expectEqualSlices(u32, want_w, triple.weight);
        try t.expectEqualSlices(u16, want_s, triple.scales);
        try t.expectEqualSlices(u16, want_b, triple.biases);
    }
}

test "source: architecture identification and per-tensor trunk rules match served packs and refuse unknown sources" {
    const t = std.testing;
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"model_type\":\"qwen4_exp\"}"));
    try t.expectEqual(Arch.mimo_v2, try identifyConfigJson(t.allocator, "{\"model_type\":\"mimo_v2\"}"));
    try t.expectEqual(Arch.glm5_next, try identifyConfigJson(t.allocator, "{\"model_type\":\"glm5_next\"}"));
    try t.expectError(error.ArchitectureUnsupported, identifyConfigJson(t.allocator, "{\"model_type\":\"llama\"}"));
    try t.expectError(error.UnknownSourceFormat, identifyConfigJson(t.allocator, "{}"));

    const q_in_proj_a = trunkSpecForTensor(.qwen4_exp, "language_model.model.layers.0.linear_attn.in_proj_a.weight", "BF16", &.{ 48, 2560 }, 8, 64);
    try t.expectEqual(@as(u32, 64), q_in_proj_a.affine.group_size);
    try t.expect(!q_in_proj_a.affine.override_in_config);
    const q_lm_head = trunkSpecForTensor(.qwen4_exp, "lm_head.weight", "BF16", &.{ 248320, 2560 }, 8, 64);
    try t.expectEqual(@as(u32, 64), q_lm_head.affine.group_size);
    const q_hc_up = trunkSpecForTensor(.qwen4_exp, "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "BF16", &.{ 10240, 320 }, 8, 64);
    try t.expectEqual(@as(u32, 64), q_hc_up.affine.group_size);
    const q_router = trunkSpecForTensor(.qwen4_exp, "language_model.model.layers.0.mlp.gate.weight", "BF16", &.{ 512, 2560 }, 8, 64);
    try t.expect(q_router == .retain_source);

    const glm_q = trunkSpecForTensor(.glm5_next, "model.language_model.layers.0.self_attn.q_proj.weight", "BF16", &.{ 4096, 4096 }, 6, 128);
    try t.expectEqual(@as(u32, 6), glm_q.affine.bits);
    try t.expectEqual(@as(u32, 128), glm_q.affine.group_size);
    const glm_small = trunkSpecForTensor(.glm5_next, "model.language_model.layers.3.self_attn.indexer.wk.weight", "BF16", &.{ 128, 4096 }, 6, 128);
    try t.expect(glm_small == .retain_source);

    const mimo_o = trunkSpecForTensor(.mimo_v2, "model.layers.0.self_attn.o_proj.weight", "BF16", &.{ 4096, 12288 }, 8, 64);
    try t.expectEqual(@as(u32, 8), mimo_o.affine.bits);
    const mimo_qkv = trunkSpecForTensor(.mimo_v2, "model.layers.0.self_attn.qkv_proj.weight", "F8_E4M3", &.{ 14848, 4096 }, 8, 64);
    try t.expect(mimo_qkv == .retain_source);
}

test "source: SafetensorsSource streams per-expert public weights for Qwen, GLM and MiMo and refuses GGUF" {
    const t = std.testing;
    const io = t.io;
    var file = try st.parse(t.allocator, st.sources);
    defer file.deinit(t.allocator);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = "GGUF" });
    try t.expectError(error.ModelFormatUnsupported, identifySourceDir(t.allocator, io, tmp.dir));
    try tmp.dir.deleteFile(io, "model.gguf");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"mimo_v2\"}" });
    try t.expectEqual(Arch.mimo_v2, try identifySourceDir(t.allocator, io, tmp.dir));

    const bf16_raw = file.tensors.get("bf16.raw").?.bytes;
    const mxfp4_w = file.tensors.get("mxfp4.weight").?.bytes;
    const mxfp4_s = file.tensors.get("mxfp4.scale").?.bytes;
    var payload = std.ArrayList(u8).empty;
    defer payload.deinit(t.allocator);
    try payload.appendSlice(t.allocator, bf16_raw);
    try payload.appendSlice(t.allocator, mxfp4_w);
    try payload.appendSlice(t.allocator, mxfp4_s);

    const b_end = bf16_raw.len;
    const mw_end = b_end + mxfp4_w.len;
    const ms_end = mw_end + mxfp4_s.len;
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(t.allocator);
    try hdr.print(t.allocator,
        \\{{"model.language_model.layers.0.mlp.experts.gate_up_proj":{{"dtype":"BF16","shape":[1,32,128],"data_offsets":[0,{d}]}},
        \\"model.language_model.layers.3.mlp.experts.0.gate_proj.weight":{{"dtype":"BF16","shape":[32,128],"data_offsets":[0,{d}]}},
        \\"model.layers.1.mlp.experts.0.gate_proj.weight":{{"dtype":"U8","shape":[64,64],"data_offsets":[{d},{d}]}},
        \\"model.layers.1.mlp.experts.0.gate_proj.weight_scale":{{"dtype":"U8","shape":[64,4],"data_offsets":[{d},{d}]}}}}
    , .{ b_end, b_end, b_end, mw_end, mw_end, ms_end });
    while (hdr.items.len % 8 != 0) try hdr.append(t.allocator, ' ');

    var st_file = std.ArrayList(u8).empty;
    defer st_file.deinit(t.allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, hdr.items.len, .little);
    try st_file.appendSlice(t.allocator, &len_buf);
    try st_file.appendSlice(t.allocator, hdr.items);
    try st_file.appendSlice(t.allocator, payload.items);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_file.items });

    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();

    const qwen_gate = try t.allocator.alloc(f32, 128 * 16);
    defer t.allocator.free(qwen_gate);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, 0, 128, 16, qwen_gate);
    const qwen_up = try t.allocator.alloc(f32, 128 * 16);
    defer t.allocator.free(qwen_up);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .up, 0, 128, 16, qwen_up);

    const glm_gate = try t.allocator.alloc(f32, 128 * 32);
    defer t.allocator.free(glm_gate);
    try src.readExpertPublic(t.allocator, .glm5_next, 3, false, .gate, 0, 128, 32, glm_gate);
    try t.expectEqualSlices(f32, st.slice(f32, file.tensors.get("bf16.public").?), glm_gate);

    for (0..128) |r| {
        try t.expectEqualSlices(f32, glm_gate[r * 32 ..][0..16], qwen_gate[r * 16 ..][0..16]);
        try t.expectEqualSlices(f32, glm_gate[r * 32 + 16 ..][0..16], qwen_up[r * 16 ..][0..16]);
    }

    const mimo_gate = try t.allocator.alloc(f32, 128 * 64);
    defer t.allocator.free(mimo_gate);
    try src.readExpertPublic(t.allocator, .mimo_v2, 1, false, .gate, 0, 128, 64, mimo_gate);
    try t.expectEqualSlices(f32, st.slice(f32, file.tensors.get("mxfp4.public").?), mimo_gate);
}

test "source: DeepSeek-V4.1 FP4 experts (I8 e2m1 pairs, F8_E8M0 per 32) read as numpy dequantizes them" {
    const t = std.testing;
    const io = t.io;
    var file = try st.parse(t.allocator, st.dsv41_expert);
    defer file.deinit(t.allocator);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st.dsv41_expert });
    try t.expectEqual(Arch.deepseek_v41, try identifySourceDir(t.allocator, io, tmp.dir));
    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();
    const dim = 64;
    const inter = 32;
    for ([_]struct { role: ProjRole, name: []const u8, in_dim: usize, out_dim: usize }{
        .{ .role = .gate, .name = "w1", .in_dim = dim, .out_dim = inter },
        .{ .role = .up, .name = "w3", .in_dim = dim, .out_dim = inter },
        .{ .role = .down, .name = "w2", .in_dim = inter, .out_dim = dim },
    }) |c| {
        var key_buf: [96]u8 = undefined;
        const want = st.slice(f32, file.tensors.get(try std.fmt.bufPrint(&key_buf, "layers.3.ffn.experts.5.{s}.public", .{c.name})).?);
        const got = try t.allocator.alloc(f32, c.in_dim * c.out_dim);
        defer t.allocator.free(got);
        try src.readExpertPublic(t.allocator, .deepseek_v41, 3, false, c.role, 5, c.in_dim, c.out_dim, got);
        try t.expectEqualSlices(f32, want, got);
    }
    var scratch: [dim * inter]f32 = undefined;
    var big: [dim * inter * 2]f32 = undefined;
    try t.expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .deepseek_v41, 3, false, .gate, 6, dim, inter, &scratch));
    try t.expectError(error.BadShape, src.readExpertPublic(t.allocator, .deepseek_v41, 3, false, .gate, 5, dim, inter * 2, &big));
    try t.expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .deepseek_v41, 3, true, .gate, 5, dim, inter, &scratch));
}

test "source: a DeepSeek-V4.1 FP8 linear (E4M3 codes, one E8M0 scale per 32 x 32 block) and a BF16 one read as public [in, out]" {
    const t = std.testing;
    const io = t.io;
    const out = 64;
    const in = 96;
    // e4m3 1.0, 1.5, -2.0 and the smallest subnormal 2^-9, cycled; block (rb, cb) scaled by 2^(rb - cb).
    const pick = [_]u8{ 0x38, 0x3C, 0xC0, 0x01 };
    const value = [_]f32{ 1.0, 1.5, -2.0, 1.0 / 512.0 };
    var codes: [out * in]u8 = undefined;
    for (&codes, 0..) |*c, i| c.* = pick[i % 4];
    var scale_codes: [2 * 3]u8 = undefined;
    for (0..2) |rb| for (0..3) |cb| {
        scale_codes[rb * 3 + cb] = @intCast(127 + rb - cb);
    };
    var bf: [32 * 128]u16 = undefined;
    for (&bf, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(bfValue(i))) >> 16);
    const header = try std.fmt.allocPrint(t.allocator, "{{\"q.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"q.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[2,3],\"data_offsets\":[{d},{d}]}},\"b.weight\":{{\"dtype\":\"BF16\",\"shape\":[32,128],\"data_offsets\":[{d},{d}]}}}}", .{ out, in, out * in, out * in, out * in + 6, out * in + 6, out * in + 6 + bf.len * 2 });
    defer t.allocator.free(header);
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(t.allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header.len, .little);
    try raw.appendSlice(t.allocator, &len_buf);
    try raw.appendSlice(t.allocator, header);
    try raw.appendSlice(t.allocator, &codes);
    try raw.appendSlice(t.allocator, &scale_codes);
    try raw.appendSlice(t.allocator, std.mem.sliceAsBytes(&bf));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw.items });
    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();
    var got: [out * in]f32 = undefined;
    try src.readLinearPublic(t.allocator, "q", out, in, &got);
    for (0..out) |r| for (0..in) |c| {
        const e: i32 = @as(i32, @intCast(r / 32)) - @as(i32, @intCast(c / 32));
        try t.expectEqual(value[(r * in + c) % 4] * std.math.pow(f32, 2, @floatFromInt(e)), got[c * out + r]);
    };
    var got_b: [32 * 128]f32 = undefined;
    try src.readLinearPublic(t.allocator, "b", 32, 128, &got_b);
    for (0..32) |r| for (0..128) |c| try t.expectEqual(bfValue(r * 128 + c), got_b[c * 32 + r]);
    try t.expectError(error.BadShape, src.readLinearPublic(t.allocator, "q", in, out, &got));
    try t.expectError(error.MissingTensor, src.readLinearPublic(t.allocator, "nope", out, in, &got));
}

fn bfValue(i: usize) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
}

test "source: Step-5 bf16_split 3D routed experts identify and read as public [in, out]" {
    const t = std.testing;
    const io = t.io;
    try t.expectEqual(Arch.step5_vl, try identifyConfigJson(t.allocator, "{\"model_type\":\"step5_vl\"}"));
    try t.expectEqual(Arch.step5_vl, try identifyConfigJson(t.allocator, "{\"model_type\":\"step5\"}"));
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"model_type\":\"qwen4_moe\"}"));
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"model_type\":\"qwen4_moe_text\"}"));
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}"));
    try t.expectEqual(@as(u32, 6), Arch.step5_vl.defaultTrunkBits());
    try t.expectEqual(@as(u32, 128), Arch.step5_vl.defaultTrunkGroup());
    try t.expectEqualStrings("model.layers", Arch.step5_vl.expertPrefix(false));
    try t.expect(trunkSpecForTensor(.step5_vl, "model.layers.0.self_attn.q_proj.weight", "BF16", &.{ 128, 128 }, 6, 128) == .retain_source);

    const E = 2;
    const H = 64;
    const I = 32;
    var gate_bf: [E * I * H]u16 = undefined;
    var up_bf: [E * I * H]u16 = undefined;
    var down_bf: [E * H * I]u16 = undefined;
    for (&gate_bf, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(bfValue(i + 1))) >> 16);
    for (&up_bf, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(bfValue(i + 3))) >> 16);
    for (&down_bf, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(bfValue(i + 5))) >> 16);

    const g_bytes = gate_bf.len * 2;
    const u_bytes = up_bf.len * 2;
    const d_bytes = down_bf.len * 2;
    const header = try std.fmt.allocPrint(
        t.allocator,
        "{{\"model.layers.3.moe.gate_proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"model.layers.3.moe.up_proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}," ++
            "\"model.layers.3.moe.down_proj.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
        .{ E, I, H, g_bytes, E, I, H, g_bytes, g_bytes + u_bytes, E, H, I, g_bytes + u_bytes, g_bytes + u_bytes + d_bytes },
    );
    defer t.allocator.free(header);
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(t.allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header.len, .little);
    try raw.appendSlice(t.allocator, &len_buf);
    try raw.appendSlice(t.allocator, header);
    try raw.appendSlice(t.allocator, std.mem.sliceAsBytes(&gate_bf));
    try raw.appendSlice(t.allocator, std.mem.sliceAsBytes(&up_bf));
    try raw.appendSlice(t.allocator, std.mem.sliceAsBytes(&down_bf));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"step5_vl\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw.items });
    try t.expectEqual(Arch.step5_vl, try identifySourceDir(t.allocator, io, tmp.dir));
    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();

    var got_gu: [H * I]f32 = undefined;
    var got_dn: [I * H]f32 = undefined;
    for (0..E) |e| {
        try src.readExpertPublic(t.allocator, .step5_vl, 3, false, .gate, e, H, I, &got_gu);
        for (0..I) |r| for (0..H) |c| try t.expectEqual(bfValue((e * I + r) * H + c + 1), got_gu[c * I + r]);
        try src.readExpertPublic(t.allocator, .step5_vl, 3, false, .up, e, H, I, &got_gu);
        for (0..I) |r| for (0..H) |c| try t.expectEqual(bfValue((e * I + r) * H + c + 3), got_gu[c * I + r]);
        try src.readExpertPublic(t.allocator, .step5_vl, 3, false, .down, e, I, H, &got_dn);
        for (0..H) |r| for (0..I) |c| try t.expectEqual(bfValue((e * H + r) * I + c + 5), got_dn[c * H + r]);
    }
    try t.expectError(error.BadShape, src.readExpertPublic(t.allocator, .step5_vl, 3, false, .gate, E, H, I, &got_gu));
    try t.expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .step5_vl, 3, true, .gate, 0, H, I, &got_gu));
    try t.expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .step5_vl, 0, false, .gate, 0, H, I, &got_gu));
}

test "source: preadAllChunked stitches multi-chunk reads, handles >2 GiB sparse offsets, and rejects truncation" {
    const t = std.testing;
    const io = t.io;
    try t.expect(pread_chunk > 0 and pread_chunk <= std.math.maxInt(c_int));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var data: [1000]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    try tmp.dir.writeFile(io, .{ .sub_path = "chunked.bin", .data = &data });

    var f = try tmp.dir.openFile(io, "chunked.bin", .{});
    defer f.close(io);
    var got: [990]u8 = undefined;
    try preadAllChunked(f.handle, &got, 10, 7);
    try t.expectEqualSlices(u8, data[10..], &got);
    var long: [995]u8 = undefined;
    try t.expectError(error.TruncatedSafetensors, preadAllChunked(f.handle, &long, 10, 7));

    // Sparse file with bytes beyond 2 GiB verifies 64-bit off_t progression without allocating >2 GiB RAM.
    const high_off: u64 = (@as(u64, 2) << 30) + 123;
    const sentinel = "sushi-pread-beyond-2gib";
    var sf = try tmp.dir.createFile(io, "sparse.bin", .{ .read = true });
    defer sf.close(io);
    const put = std.c.pwrite(sf.handle, sentinel.ptr, sentinel.len, @intCast(high_off));
    try t.expectEqual(@as(isize, @intCast(sentinel.len)), put);
    var high_got: [sentinel.len]u8 = undefined;
    try preadAllChunked(sf.handle, &high_got, high_off, 5);
    try t.expectEqualSlices(u8, sentinel, &high_got);
}

test "source: inkling2 identifies from either spelling and classifies its trunk per the served pack" {
    const t = std.testing;
    try t.expectEqual(Arch.inkling2, try identifyConfigJson(t.allocator, "{\"model_type\":\"inkling2_loop\"}"));
    try t.expectEqual(Arch.inkling2, try identifyConfigJson(t.allocator, "{\"text_config\":{\"model_type\":\"inkling2_loop_text\"}}"));
    try t.expectEqualStrings("model.llm", Arch.inkling2.expertPrefix(false));
    try t.expectEqualStrings("model.llm", Arch.inkling2.expertPrefix(true));
    try t.expectEqual(@as(u32, 8), Arch.inkling2.defaultTrunkBits());
    try t.expectEqual(@as(u32, 64), Arch.inkling2.defaultTrunkGroup());

    // The affine rule's reach: embed, unembed and the split attention projections.
    const embed = trunkSpecForTensor(.inkling2, "model.llm.embed.weight", "BF16", &.{ 201024, 2304 }, 8, 64);
    try t.expectEqual(@as(u32, 64), embed.affine.group_size);
    try t.expect(!embed.affine.override_in_config);
    const wq = trunkSpecForTensor(.inkling2, "model.llm.layers.3.attn.wq_du.weight", "BF16", &.{ 3072, 2304 }, 8, 64);
    try t.expectEqual(@as(u32, 8), wq.affine.bits);
    try t.expectEqual(@as(u32, 64), wq.affine.group_size);
    const embed128 = trunkSpecForTensor(.inkling2, "model.llm.unembed.weight", "BF16", &.{ 201024, 2304 }, 8, 128);
    try t.expectEqual(@as(u32, 128), embed128.affine.group_size);
    try t.expect(!embed128.affine.override_in_config);
    const narrow = trunkSpecForTensor(.inkling2, "model.llm.layers.0.attn.wr_du.weight", "BF16", &.{ 384, 960 }, 8, 128);
    try t.expectEqual(@as(u32, 64), narrow.affine.group_size);
    try t.expect(narrow.affine.override_in_config);

    // Everything the engine reads raw stays as stored.
    const norm = trunkSpecForTensor(.inkling2, "model.llm.layers.0.attn_norm.weight", "BF16", &.{2304}, 8, 64);
    try t.expect(norm == .retain_source);
    const sconv = trunkSpecForTensor(.inkling2, "model.llm.layers.0.attn_sconv.weight", "BF16", &.{ 2304, 1, 4 }, 8, 64);
    try t.expect(sconv == .retain_source);
    const router = trunkSpecForTensor(.inkling2, "model.llm.layers.0.mlp.gate.weight", "BF16", &.{ 128, 2304 }, 8, 64);
    try t.expect(router == .retain_source);
    const sink = trunkSpecForTensor(.inkling2, "model.llm.layers.0.attn.attn_sink_proj.weight", "BF16", &.{ 24, 2304 }, 8, 64);
    try t.expect(sink == .retain_source);
    const visual = trunkSpecForTensor(.inkling2, "model.visual.blocks.0.attn.qkv.weight", "BF16", &.{ 4608, 2304 }, 8, 64);
    try t.expect(visual == .retain_source);
    const res_query = trunkSpecForTensor(.inkling2, "model.llm.attn_res.output_query", "F32", &.{2304}, 8, 64);
    try t.expect(res_query == .retain_source);
    const rel_proj = trunkSpecForTensor(.inkling2, "model.llm.layers.0.attn.rel_logits_proj.proj", "BF16", &.{ 16, 1024 }, 8, 64);
    try t.expect(rel_proj == .retain_source);
    const controller = trunkSpecForTensor(.inkling2, "model.llm.layers.6.controllers.attn.down_weight", "BF16", &.{ 2304, 4608 }, 8, 64);
    try t.expect(controller == .retain_source);
    const bias = trunkSpecForTensor(.inkling2, "model.llm.layers.0.mlp.gate.bias", "F32", &.{128}, 8, 64);
    try t.expect(bias == .retain_source);
}

test "source: the inkling2 reader unpacks NVFP4 (amax/outer_scale_denominator) and MXFP8 experts with gate and up on row parity" {
    const t = std.testing;
    const io = t.io;
    const hidden: usize = 64;
    const inter: usize = 32;
    const experts: usize = 2;

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const Tensor = struct { name: []const u8, dtype: []const u8, shape: []const usize, bytes: []u8 };
    var tensors = std.ArrayList(Tensor).empty;
    const add = struct {
        list: *std.ArrayList(Tensor),
        alloc: std.mem.Allocator,
        fn put(self: @This(), name: []const u8, dtype: []const u8, shape: []const usize) ![]u8 {
            var n: usize = 1;
            for (shape) |d| n *= d;
            // Shape dims count ELEMENTS; only the byte-wide dtypes below need no width.
            const elem: usize = if (std.mem.eql(u8, dtype, "F32")) 4 else 1;
            const buf = try self.alloc.alloc(u8, n * elem);
            @memset(buf, 0);
            try self.list.append(self.alloc, .{ .name = name, .dtype = dtype, .shape = shape, .bytes = buf });
            return buf;
        }
    }{ .list = &tensors, .alloc = a };
    const putF32 = struct {
        fn put(buf: []u8, idx: usize, v: f32) void {
            std.mem.writeInt(u32, buf[idx * 4 ..][0..4], @bitCast(v), .little);
        }
    }.put;

    // Layer 0, NVFP4: fused w13 stores gate rows even and up rows odd; the global is
    // amax[expert] / outer_scale_denominator per expert.
    const w13n = try add.put("model.llm.layers.0.mlp.experts.w13_weight", "U8", &.{ experts, 2 * inter, hidden / 2 });
    const s13n = try add.put("model.llm.layers.0.mlp.experts.w13_weight_scale", "F8_E4M3", &.{ experts, 2 * inter, hidden / 16 });
    const a13n = try add.put("model.llm.layers.0.mlp.experts.w13_weight_amax", "F32", &.{experts});
    const d13n = try add.put("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", "F32", &.{1});
    const w2n = try add.put("model.llm.layers.0.mlp.experts.w2_weight", "U8", &.{ experts, hidden, inter / 2 });
    const s2n = try add.put("model.llm.layers.0.mlp.experts.w2_weight_scale", "F8_E4M3", &.{ experts, hidden, inter / 16 });
    const a2n = try add.put("model.llm.layers.0.mlp.experts.w2_weight_amax", "F32", &.{experts});
    const d2n = try add.put("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator", "F32", &.{1});
    // Layer 1, MXFP8: E4M3 weights with UE8M0 scales per 32; no companions.
    const w13m = try add.put("model.llm.layers.1.mlp.experts.w13_weight", "F8_E4M3", &.{ experts, 2 * inter, hidden });
    const s13m = try add.put("model.llm.layers.1.mlp.experts.w13_weight_scale", "U8", &.{ experts, 2 * inter, hidden / 32 });
    const w2m = try add.put("model.llm.layers.1.mlp.experts.w2_weight", "F8_E4M3", &.{ experts, hidden, inter });
    const s2m = try add.put("model.llm.layers.1.mlp.experts.w2_weight_scale", "U8", &.{ experts, hidden, inter / 32 });
    // Layer 2: MXFP8 carrying a stray amax — the reference decoder refuses that too.
    const w13b = try add.put("model.llm.layers.2.mlp.experts.w13_weight", "F8_E4M3", &.{ experts, 2 * inter, hidden });
    const s13b = try add.put("model.llm.layers.2.mlp.experts.w13_weight_scale", "U8", &.{ experts, 2 * inter, hidden / 32 });
    const a13b = try add.put("model.llm.layers.2.mlp.experts.w13_weight_amax", "F32", &.{experts});

    // e0 gate row0 over an E4M3 1.0/2.0 scale grid, global 2.0/0.5 = 4.0.
    w13n[0] = 0x13;
    w13n[8] = 0x02;
    s13n[0] = 0x38;
    s13n[1] = 0x40;
    // e0 up row1 (stored odd): nibble 2 → 1.0.
    w13n[1 * (hidden / 2)] = 0x22;
    @memset(s13n[1 * (hidden / 16) ..][0..(hidden / 16)], 0x38);
    // e1 gate row0: global 1.0/0.5 = 2.0.
    w13n[(2 * inter) * (hidden / 2)] = 0x13;
    s13n[(2 * inter) * (hidden / 16)] = 0x38;
    putF32(a13n, 0, 2.0);
    putF32(a13n, 1, 1.0);
    putF32(d13n, 0, 0.5);
    // e0 down row0: global 4.0/2.0 = 2.0.
    w2n[0] = 0x31;
    s2n[0] = 0x38;
    putF32(a2n, 0, 4.0);
    putF32(d2n, 0, 2.0);
    // Layer 1 e0: gate c0 = 1.0, c32 = 2.0 × 2^3; up c0 = 0.5; down c0 = 2.0 × 2^-1.
    w13m[0] = 0x38;
    w13m[32] = 0x40;
    s13m[0] = 127;
    s13m[1] = 130;
    w13m[1 * hidden] = 0x30;
    s13m[2] = 127;
    w2m[0] = 0x40;
    s2m[0] = 126;
    w13b[0] = 0x38;
    s13b[0] = 127;
    putF32(a13b, 0, 1.0);

    var hdr = std.ArrayList(u8).empty;
    try hdr.appendSlice(a, "{");
    var at: u64 = 0;
    for (tensors.items, 0..) |tn, i| {
        if (i != 0) try hdr.append(a, ',');
        try hdr.print(a, "{f}:{{\"dtype\":\"{s}\",\"shape\":[", .{ std.json.fmt(tn.name, .{}), tn.dtype });
        for (tn.shape, 0..) |d, k| try hdr.print(a, "{s}{d}", .{ if (k == 0) "" else ",", d });
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ at, at + tn.bytes.len });
        at += tn.bytes.len;
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');

    var file_bytes = std.ArrayList(u8).empty;
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, hdr.items.len, .little);
    try file_bytes.appendSlice(a, &len_buf);
    try file_bytes.appendSlice(a, hdr.items);
    for (tensors.items) |tn| try file_bytes.appendSlice(a, tn.bytes);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"inkling2_loop\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file_bytes.items });
    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();

    const gate0 = try t.allocator.alloc(f32, hidden * inter);
    defer t.allocator.free(gate0);
    const up0 = try t.allocator.alloc(f32, hidden * inter);
    defer t.allocator.free(up0);
    const down0 = try t.allocator.alloc(f32, inter * hidden);
    defer t.allocator.free(down0);
    try src.readExpertPublic(t.allocator, .inkling2, 0, false, .gate, 0, hidden, inter, gate0);
    try src.readExpertPublic(t.allocator, .inkling2, 0, false, .up, 0, hidden, inter, up0);
    try src.readExpertPublic(t.allocator, .inkling2, 0, false, .down, 0, inter, hidden, down0);
    // dst[c * out + r]; NVFP4 value = (e2m1(nibble) x E4M3 block scale) x (amax / denominator).
    try t.expectEqual(@as(f32, 6.0), gate0[0]);
    try t.expectEqual(@as(f32, 2.0), gate0[inter]);
    try t.expectEqual(@as(f32, 8.0), gate0[16 * inter]);
    try t.expectEqual(@as(f32, 4.0), up0[0]);
    try t.expectEqual(@as(f32, 1.0), down0[0]);
    try t.expectEqual(@as(f32, 3.0), down0[hidden]);
    const gate1 = try t.allocator.alloc(f32, hidden * inter);
    defer t.allocator.free(gate1);
    try src.readExpertPublic(t.allocator, .inkling2, 0, false, .gate, 1, hidden, inter, gate1);
    try t.expectEqual(@as(f32, 3.0), gate1[0]);
    try t.expectEqual(@as(f32, 1.0), gate1[inter]);

    const gate_m = try t.allocator.alloc(f32, hidden * inter);
    defer t.allocator.free(gate_m);
    const up_m = try t.allocator.alloc(f32, hidden * inter);
    defer t.allocator.free(up_m);
    const down_m = try t.allocator.alloc(f32, inter * hidden);
    defer t.allocator.free(down_m);
    try src.readExpertPublic(t.allocator, .inkling2, 1, false, .gate, 0, hidden, inter, gate_m);
    try src.readExpertPublic(t.allocator, .inkling2, 1, false, .up, 0, hidden, inter, up_m);
    try src.readExpertPublic(t.allocator, .inkling2, 1, false, .down, 0, inter, hidden, down_m);
    // MXFP8 value = E4M3(weight) x 2^(scale - 127).
    try t.expectEqual(@as(f32, 1.0), gate_m[0]);
    try t.expectEqual(@as(f32, 16.0), gate_m[32 * inter]);
    try t.expectEqual(@as(f32, 0.5), up_m[0]);
    try t.expectEqual(@as(f32, 1.0), down_m[0]);

    try t.expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .inkling2, 7, false, .gate, 0, hidden, inter, gate0));
    try t.expectError(error.BadShape, src.readExpertPublic(t.allocator, .inkling2, 0, false, .gate, experts, hidden, inter, gate0));
    try t.expectError(error.BadShape, src.readExpertPublic(t.allocator, .inkling2, 1, false, .gate, 0, inter, hidden, gate0));
    try t.expectError(error.ExpertIndexUnsupported, src.readExpertPublic(t.allocator, .inkling2, 0, true, .gate, 0, hidden, inter, gate0));
    try t.expectError(error.UnexpectedQuantCompanion, src.readExpertPublic(t.allocator, .inkling2, 2, false, .gate, 0, hidden, inter, gate0));

    try t.expectEqual(@as(f32, 1.0), try ue8m0Scale(127));
    try t.expectEqual(@as(f32, 0x1p-127), try ue8m0Scale(0));
    try t.expectError(error.NonFiniteSourceWeight, ue8m0Scale(255));
}
