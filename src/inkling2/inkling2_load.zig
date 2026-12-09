//! Inkling-2-Mini's own load (the `load` slot of `arch.zig`): the shared loaders see only `model*.safetensors`
//! shards and expect the repo's trunk naming, so this pack's walk is the arch's. It reads the dense shards
//! (`dense-*.safetensors`) and keeps `model.llm.*` except the routed expert leaves — the banks (`exl3-layer-*`)
//! and the vision tower arrive with their own steps, and the unindexed `mtp.safetensors` sidecar is opened
//! here too (step 7), gated on the resolved `mtp_override`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const log = @import("../log.zig");
const trunk_mod = @import("../trunk.zig");
const expert_io = @import("../expert_io.zig");
const weights_where = @import("../weights_where.zig");
const inkling2_mtp = @import("inkling2_mtp.zig");
const expert_exl3 = @import("sushi_exl3").format;
const ModelConfig = model.ModelConfig;
const fp8_block = @import("../fp8_block.zig");

/// Dequantize the pack's block-FP8 trunk before any bind reads it: e4m3 codes plus the
/// `[out/128, in/128]` f32 scale grid, or the embedding's one-scale-per-row `[1,128]` grid.
/// The bound map then holds the bf16 matrix a BF16 pack would carry, so every `boundT` /
/// `boundF32` read sees real weights rather than raw 0..255 codes.
pub fn materializeFp8(allocator: std.mem.Allocator, map: *model_weights.Weights, s: mlx.mlx_stream) !void {
    var bases: std.ArrayList([]const u8) = .empty;
    defer bases.deinit(allocator);
    {
        var it = map.map.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            if (std.mem.endsWith(u8, key, ".weight_scale_inv"))
                try bases.append(allocator, key[0 .. key.len - ".weight_scale_inv".len]);
        }
    }
    for (bases.items) |base| {
        var wb: [320]u8 = undefined;
        var sb: [320]u8 = undefined;
        const wname = try std.fmt.bufPrint(&wb, "{s}.weight", .{base});
        const sname = try std.fmt.bufPrint(&sb, "{s}.weight_scale_inv", .{base});
        const q = map.map.get(wname) orelse continue;
        const scales = map.map.get(sname) orelse continue;
        if (mlx.mlx_array_dtype(q) != .uint8 or mlx.mlx_array_dtype(scales) != .float32) continue;
        const wsh = mlx.getShape(q);
        const ssh = mlx.getShape(scales);
        if (wsh.len != 2 or ssh.len != 2 or wsh[1] <= 0 or @rem(wsh[1], fp8_block.BLOCK) != 0 or ssh[0] <= 0) continue;
        const rows: u32 = @intCast(wsh[0]);
        const split: fp8_block.RowSplit = if (ssh[0] == rows)
            .{ .tp = rows, .parts = .{ 1, 0, 0 } } // [1,128] blocks: one scale row per weight row
        else if (ssh[0] == @divTrunc(rows + fp8_block.BLOCK - 1, fp8_block.BLOCK))
            fp8_block.RowSplit.dense(rows) // [128,128] blocks
        else
            continue;
        var out: [1]mlx.mlx_array = .{.{}};
        try fp8_block.dequantize(s, q, scales, split, &out);
        errdefer _ = mlx.mlx_array_free(out[0]);
        for ([_][]const u8{ sname, wname }) |n| {
            if (map.map.fetchRemove(n)) |kv| {
                _ = mlx.mlx_array_free(kv.value);
                allocator.free(kv.key);
            }
        }
        const owned = try allocator.dupe(u8, wname);
        errdefer allocator.free(owned);
        try map.map.put(owned, out[0]);
        out[0] = .{ .ctx = null };
    }
}

pub const Parts = struct { vision: bool, streamed: bool = false };

/// Does the load keep `key`? The routed experts ride their own banks (`mlp.experts.*`), which the MoE step reads;
/// the vision tower only when asked; everything else under `model.llm.` is the dense trunk. A streamed load of a
/// converted pack also leaves its pre-stacked `switch_mlp` banks to QuantStore rather than faulting them into RAM.
pub fn keeps(key: []const u8, parts: Parts) bool {
    if (std.mem.startsWith(u8, key, "model.llm.")) {
        if (std.mem.indexOf(u8, key, ".mlp.experts.") != null) return false;
        if (parts.streamed and std.mem.indexOf(u8, key, ".mlp.switch_mlp.") != null) return false;
        return true;
    }
    if (parts.vision and std.mem.startsWith(u8, key, "model.visual.")) return true;
    return false;
}

/// One routed-expert leaf of an `exl3-layer-*` shard: the expert index, the projection
/// (0 gate, 1 up, 2 down) and the part (0 trellis, 1 suh, 2 svh, 3 mcg — the pack's redundant
/// hash multiplier). `rest` is the key after `model.llm.layers.{n}.mlp.experts.`; any other
/// leaf is null and both the stacker and the bill refuse it.
const ExpertLeaf = struct { expert: u32, projection: u32, part: u32 };

fn expertLeaf(rest: []const u8) ?ExpertLeaf {
    const dot1 = std.mem.indexOf(u8, rest, ".") orelse return null;
    const expert = std.fmt.parseInt(u32, rest[0..dot1], 10) catch return null;
    const after = rest[dot1 + 1 ..];
    const dot2 = std.mem.indexOf(u8, after, ".") orelse return null;
    const part_name = after[dot2 + 1 ..];
    if (std.mem.indexOf(u8, part_name, ".") != null) return null;
    const proj_name = after[0..dot2];
    const projection: u32 = if (std.mem.eql(u8, proj_name, "gate_proj")) 0 else if (std.mem.eql(u8, proj_name, "up_proj")) 1 else if (std.mem.eql(u8, proj_name, "down_proj")) 2 else return null;
    const part: u32 = if (std.mem.eql(u8, part_name, "trellis")) 0 else if (std.mem.eql(u8, part_name, "suh")) 1 else if (std.mem.eql(u8, part_name, "svh")) 2 else if (std.mem.eql(u8, part_name, "mcg")) 3 else return null;
    return .{ .expert = expert, .projection = projection, .part = part };
}

/// The expert leaves the load KEEPS resident — stacked into `switch_mlp` and billed: every leaf
/// but the redundant `mcg` multiplier, which the stacker asserts against the fixed `MCG_MULT`
/// and drops. `stackLayerExperts` and `residentLoadBytes` gate every byte on this one predicate
/// over the one `expertLeaf` parse, so the map and the bill cannot drift apart.
fn keepsExpertLeaf(leaf: ExpertLeaf) bool {
    return leaf.part != 3;
}

/// The pack's weight shards, in name order: the EXL3 pack's `dense-*` trunk, the converted
/// pack's `model-trunk-*` plus its pre-stacked `layer-*` banks, and the encoder's staged
/// single-layer source (`trunk`/`experts`/`globals.safetensors`). The stacker's inputs
/// (`exl3-layer-*`) and the unindexed MTP sidecar are opened by name elsewhere.
fn weightShards(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !std.ArrayList([]const u8) {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var shards: std.ArrayList([]const u8) = .empty;
    errdefer weights_where.freeShardNames(allocator, &shards);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        const named = std.mem.startsWith(u8, entry.name, "dense-") or
            std.mem.startsWith(u8, entry.name, "model-trunk-") or
            std.mem.startsWith(u8, entry.name, "layer-") or
            std.mem.eql(u8, entry.name, "trunk.safetensors") or
            std.mem.eql(u8, entry.name, "experts.safetensors") or
            std.mem.eql(u8, entry.name, "globals.safetensors");
        if (!named) continue;
        try shards.ensureUnusedCapacity(allocator, 1);
        shards.appendAssumeCapacity(try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, shards.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    if (shards.items.len == 0) return error.NoWeightFiles;
    return shards;
}

/// One `exl3-layer-{nn}` shard stacked into its layer's nine `switch_mlp` banks: each expert's
/// bytes land directly in its slice of a preallocated stack (no per-expert temporaries over the
/// 11.7 GB, no 128-array concat), the trellis is presented as u16 (I16 bytes are bit-identical
/// two's complement — no numeric pass over the data) and the scales as f16. The redundant
/// per-module `mcg` multiplier is asserted against the repo's fixed `MCG_MULT` while walking and
/// dropped. The wrapped stacks go in under
/// `model.llm.layers.{n}.mlp.switch_mlp.{gate,up,down}_proj.{trellis,suh,svh}` — the exact
/// grammar `exl3/layout.zig`'s `Layout.add` parses (rank-4 `[E, IT, OT, n]` u16, rank-2
/// `[E, in]`/`[E, out]` f16, all nine parts → mask 511), which is also what `loadSwitchMlpBank`
/// iterates back out at bind time.
fn stackLayerExperts(
    allocator: std.mem.Allocator,
    reader: *expert_io.ParallelReader,
    loaded: *model_weights.Weights,
    config: *const ModelConfig,
    model_dir: []const u8,
    layer: u32,
) !void {
    const experts: u64 = config.num_experts;
    const n: u64 = config.expert_quant_rate.n;
    const proj_in = [_]u64{ config.hidden_size, config.hidden_size, config.moe_intermediate_size };
    const proj_out = [_]u64{ config.moe_intermediate_size, config.moe_intermediate_size, config.hidden_size };

    const path = try std.fmt.allocPrintSentinel(allocator, "{s}/exl3-layer-{d:0>2}.safetensors", .{ model_dir, layer }, 0);
    defer allocator.free(path);
    const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
    defer _ = std.c.close(fd);
    var header = try expert_io.SafetensorsHeader.read(allocator, fd);
    defer header.deinit();

    // The nine preallocated stacks — one anonymous region each, which the wrap adopts as the
    // array's own buffer (and evaluates) — start empty so the error paths can release them.
    var regions: [3][3]?*model_weights.MappedRegion = undefined;
    var stacks: [3][3]mlx.mlx_array = undefined;
    for (0..3) |p| {
        for (0..3) |q| {
            regions[p][q] = null;
            stacks[p][q] = .{ .ctx = null };
        }
    }
    errdefer {
        for (0..3) |p| {
            for (0..3) |q| {
                if (regions[p][q]) |region| model_weights.destroyRegion(region);
                if (stacks[p][q].ctx != null) _ = mlx.mlx_array_free(stacks[p][q]);
            }
        }
    }
    var shapes: [3][3][4]c_int = undefined;
    var filled: [3][3]u64 = undefined;
    for (0..3) |p| {
        for (0..3) |q| filled[p][q] = 0;
    }
    for (0..3) |p| {
        const in = proj_in[p];
        const out = proj_out[p];
        const it = in / 16;
        const ot = out / 16;
        regions[p][0] = try model_weights.ownedRegion(experts * it * ot * n * 2);
        regions[p][1] = try model_weights.ownedRegion(experts * in * 2);
        regions[p][2] = try model_weights.ownedRegion(experts * out * 2);
        shapes[p][0] = .{ @intCast(experts), @intCast(it), @intCast(ot), @intCast(n) };
        shapes[p][1] = .{ @intCast(experts), @intCast(in), 0, 0 };
        shapes[p][2] = .{ @intCast(experts), @intCast(out), 0, 0 };
    }

    var start_buf: [96]u8 = undefined;
    const start = try std.fmt.bufPrint(&start_buf, "model.llm.layers.{d}.mlp.experts.", .{layer});
    if (header.parsed.value != .object) return error.InvalidSafetensorsHeader;
    var tensors = header.parsed.value.object.iterator();
    while (tensors.next()) |entry| {
        const key = entry.key_ptr.*;
        if (std.mem.eql(u8, key, "__metadata__")) continue;
        if (!std.mem.startsWith(u8, key, start)) return error.UnexpectedExpertKey;
        const leaf = expertLeaf(key[start.len..]) orelse return error.UnexpectedExpertKey;
        if (leaf.expert >= experts) return error.ExpertOutOfRange;
        const meta = entry.value_ptr.*;
        if (meta != .object) return error.InvalidSafetensorsHeader;
        const offs_v = meta.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader;
        if (offs_v != .array or offs_v.array.items.len != 2) return error.InvalidSafetensorsHeader;
        const lo_v = offs_v.array.items[0];
        const hi_v = offs_v.array.items[1];
        if (lo_v != .integer or hi_v != .integer or lo_v.integer < 0 or hi_v.integer < lo_v.integer) return error.InvalidSafetensorsHeader;
        const file_off = header.data_start + @as(u64, @intCast(lo_v.integer));
        const bytes: u64 = @intCast(hi_v.integer - lo_v.integer);

        if (!keepsExpertLeaf(leaf)) {
            // The only dropped leaf is `mcg`: assert every scalar against the fixed multiplier —
            // loud and cheap — and leave it out of the map and the bill alike.
            std.debug.assert(leaf.part == 3);
            if (bytes != 4) return error.InvalidSafetensorsHeader;
            var mcg_buf: [4]u8 = undefined;
            try reader.fill(fd, &mcg_buf, file_off);
            const mult = std.mem.readInt(u32, &mcg_buf, .little);
            if (mult != expert_exl3.MCG_MULT) {
                log.err("[inkling2] layer {d} expert {d}: mcg {x} != fixed MCG_MULT {x}\n", .{ layer, leaf.expert, mult, expert_exl3.MCG_MULT });
                return error.Inkling2McgMismatch;
            }
            continue;
        }

        const in = proj_in[leaf.projection];
        const out = proj_out[leaf.projection];
        const dtype_v = meta.object.get("dtype") orelse return error.InvalidSafetensorsHeader;
        const expect_dtype: []const u8 = if (leaf.part == 0) "I16" else "F16";
        if (dtype_v != .string or !std.mem.eql(u8, dtype_v.string, expect_dtype)) return error.InvalidSafetensorsHeader;
        const shape_v = meta.object.get("shape") orelse return error.InvalidSafetensorsHeader;
        if (shape_v != .array) return error.InvalidSafetensorsHeader;
        const expect_dims: usize = if (leaf.part == 0) 3 else 1;
        if (shape_v.array.items.len != expect_dims) return error.InvalidSafetensorsHeader;
        const expect_bytes: u64 = switch (leaf.part) {
            0 => (in / 16) * (out / 16) * n * 2,
            1 => in * 2,
            else => out * 2,
        };
        if (bytes != expect_bytes) return error.InvalidSafetensorsHeader;
        const grid = [_]u64{ in / 16, out / 16, n };
        for (0..expect_dims) |d| {
            const want: u64 = if (leaf.part == 0) grid[d] else if (leaf.part == 1) in else out;
            const dim = shape_v.array.items[d];
            if (dim != .integer or dim.integer < 0 or @as(u64, @intCast(dim.integer)) != want) return error.InvalidSafetensorsHeader;
        }

        // The expert's bytes land straight in its slice of the stack.
        const region = regions[leaf.projection][leaf.part].?;
        const dst_off: usize = @intCast(leaf.expert * expect_bytes);
        try reader.fill(fd, region.ptr[dst_off..][0..@intCast(expect_bytes)], file_off);
        filled[leaf.projection][leaf.part] += 1;
    }
    for (0..3) |p| for (0..3) |part| {
        if (filled[p][part] != experts) {
            log.err("[inkling2] layer {d}: {d} of {d} expert leaves for bank part {d}.{d}\n", .{ layer, filled[p][part], experts, p, part });
            return error.MissingWeight;
        }
    };

    const proj_names = [_][]const u8{ "gate_proj", "up_proj", "down_proj" };
    const part_names = [_][]const u8{ "trellis", "suh", "svh" };
    var key_buf: [160]u8 = undefined;
    for (0..3) |p| for (0..3) |part| {
        const rank: usize = if (part == 0) 4 else 2;
        const arr = try model_weights.wrapOwned(&regions[p][part], shapes[p][part][0..rank], if (part == 0) .uint16 else .float16);
        stacks[p][part] = arr;
        const key = try std.fmt.bufPrint(&key_buf, "model.llm.layers.{d}.mlp.switch_mlp.{s}.{s}", .{ layer, proj_names[p], part_names[part] });
        const owned_key = try allocator.dupe(u8, key);
        var key_owned = true;
        defer if (key_owned) allocator.free(owned_key);
        const gop = try loaded.map.getOrPut(owned_key);
        if (gop.found_existing) return error.DuplicateTensor;
        gop.value_ptr.* = arr;
        key_owned = false;
        stacks[p][part] = .{ .ctx = null };
    };
}

/// The resident trunk, optionally stacked `switch_mlp` banks, and the vision tower when asked
/// for; streamed loads leave the routed banks to the SSD engine and the MTP head stays unread.
pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model_weights.Weights {
    const parts = Parts{ .vision = load_vision, .streamed = config.expert_streaming };
    var loaded = model_weights.Weights.init(allocator);
    errdefer loaded.deinit();
    var reader = expert_io.ParallelReader.init(allocator, expert_io.ParallelReader.default_chunk, expert_io.ParallelReader.default_workers);
    defer reader.deinit();
    var shards = try weightShards(io, allocator, model_dir);
    defer weights_where.freeShardNames(allocator, &shards);

    var copied: usize = 0;
    var mapped_bytes: u64 = 0;
    for (shards.items) |name| {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ model_dir, name }, 0);
        defer allocator.free(path);
        const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
        defer _ = std.c.close(fd);
        var header = try expert_io.SafetensorsHeader.read(allocator, fd);
        defer header.deinit();
        if (header.parsed.value != .object) return error.InvalidSafetensorsHeader;
        var tensors = header.parsed.value.object.iterator();
        while (tensors.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__") or !keeps(key, parts)) continue;
            const read = try model_weights.readSafetensorArray(&reader, fd, &header, entry.value_ptr.*);
            const value = read.array;
            var value_owned = true;
            defer if (value_owned) {
                _ = mlx.mlx_array_free(value);
            };
            if (read.bytes.len >= model.import_min_bytes and read.mapped == null) {
                log.err("[inkling2-mem] {s}: MLX refused the no-copy import of its {d} bytes\n", .{ key, read.bytes.len });
                return error.OwnedImportCopied;
            }
            if (read.mapped == null) copied += 1 else mapped_bytes += read.bytes.len;
            const owned = try allocator.dupe(u8, key);
            var key_owned = true;
            defer if (key_owned) allocator.free(owned);
            const gop = try loaded.map.getOrPut(owned);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = value;
            value_owned = false;
            key_owned = false;
        }
    }
    // The routed experts (step 6): resident loads stack each `exl3-layer-*` shard into its
    // layer's `switch_mlp` banks; streamed loads leave those shards for QuantStore.
    if (!config.expert_streaming) if (config.inkling2) |c| if (c.quant_format == .inkling2_mini_exl3_v1) {
        for (0..c.layers) |l| try stackLayerExperts(allocator, &reader, &loaded, config, model_dir, @intCast(l));
        log.info("[inkling2] stacked {d} expert layers into switch_mlp banks\n", .{c.layers});
    };
    // The MTP head (step 7): `mtp.safetensors` is unindexed (never in
    // `model.safetensors.index.json`), so the arch opens it itself — kept whenever the
    // resolved `mtp_override` does not say `--no-mtp`, which is also when the engine will
    // bind a head from these tensors. The bill's `mtp_on` gate is the same decision.
    var sidecar_tensors: usize = 0;
    if (config.inkling2) |c| if (c.mtp != null and config.overrides.mtp != false) {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp.safetensors", .{model_dir}, 0);
        defer allocator.free(path);
        const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
        defer _ = std.c.close(fd);
        var header = try expert_io.SafetensorsHeader.read(allocator, fd);
        defer header.deinit();
        if (header.parsed.value != .object) return error.InvalidSafetensorsHeader;
        var tensors = header.parsed.value.object.iterator();
        while (tensors.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            const read = try model_weights.readSafetensorArray(&reader, fd, &header, entry.value_ptr.*);
            const value = read.array;
            var value_owned = true;
            defer if (value_owned) {
                _ = mlx.mlx_array_free(value);
            };
            const owned = try allocator.dupe(u8, key);
            var key_owned = true;
            defer if (key_owned) allocator.free(owned);
            const gop = try loaded.map.getOrPut(owned);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = value;
            value_owned = false;
            key_owned = false;
            sidecar_tensors += 1;
        }
        log.info("[inkling2] MTP sidecar: {d} tensors from mtp.safetensors\n", .{sidecar_tensors});
    };
    log.info("[inkling2] loaded {d} resident tensors from {d} shards ({d} copied, {d} MB mapped)\n", .{ loaded.count(), shards.items.len, copied, mapped_bytes >> 20 });
    return loaded;
}

/// Bytes the resident load holds: the kept tensors as stored — the dense trunk's shards plus the
/// stacked expert banks' `exl3-layer-*` shards, gated on the same `keepsExpertLeaf` predicate the
/// stacker inserts under (the indexed scan would bill a different set: it walks `model*.safetensors`
/// only, which is why the arch hook outranks it).
pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    const parts = Parts{ .vision = load_vision };
    var shards = try weightShards(io, allocator, model_dir);
    defer weights_where.freeShardNames(allocator, &shards);
    var total: u64 = 0;
    for (shards.items) |name| {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ model_dir, name }, 0);
        defer allocator.free(path);
        const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
        defer _ = std.c.close(fd);
        var header = try expert_io.SafetensorsHeader.read(allocator, fd);
        defer header.deinit();
        if (header.parsed.value != .object) return error.InvalidSafetensorsHeader;
        // A converted pack's affine triples bill as the bf16 matrix their dequantization
        // materializes: the codes and the scale factors free at bind, so only the
        // materialized bytes stay resident.
        var triples = std.StringHashMap(void).init(allocator);
        defer triples.deinit();
        {
            var probe = header.parsed.value.object.iterator();
            while (probe.next()) |p| {
                const k = p.key_ptr.*;
                if (std.mem.endsWith(u8, k, ".scales")) _ = try triples.put(k[0 .. k.len - ".scales".len], {});
            }
        }
        var tensors = header.parsed.value.object.iterator();
        while (tensors.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__") or !keeps(key, parts)) continue;
            if (entry.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            if (std.mem.endsWith(u8, key, ".scales")) {
                if (triples.contains(key[0 .. key.len - ".scales".len])) continue;
            } else if (std.mem.endsWith(u8, key, ".biases")) {
                if (triples.contains(key[0 .. key.len - ".biases".len])) continue;
            } else if (std.mem.endsWith(u8, key, ".weight") and triples.contains(key[0 .. key.len - ".weight".len])) {
                const shape = (entry.value_ptr.object.get("shape") orelse return error.InvalidSafetensorsHeader).array.items;
                var elems: u64 = 1;
                for (shape) |d| {
                    if (d != .integer or d.integer < 0) return error.InvalidSafetensorsHeader;
                    elems *= @intCast(d.integer);
                }
                total += elems * 2;
                continue;
            }
            const offs = (entry.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader).array.items;
            const lo = offs[0].integer;
            const hi = offs[1].integer;
            if (hi < lo) return error.InvalidSafetensorsHeader;
            total += @intCast(hi - lo);
        }
    }
    // The stacked expert banks (step 6): the SAME leaves the stacker keeps — `exl3-layer-*`
    // headers, everything but the asserted-and-dropped `mcg` — so the cold-load bill and the
    // preflight see the ~11.7 GB in lockstep with what the load maps. The gate is the stacker's
    // own (`quant_format`): a BF16 source carries no such shards and bills none.
    if (config.inkling2) |c| if (c.quant_format == .inkling2_mini_exl3_v1) {
        var start_buf: [96]u8 = undefined;
        for (0..c.layers) |l| {
            const start = try std.fmt.bufPrint(&start_buf, "model.llm.layers.{d}.mlp.experts.", .{l});
            const path = try std.fmt.allocPrintSentinel(allocator, "{s}/exl3-layer-{d:0>2}.safetensors", .{ model_dir, l }, 0);
            defer allocator.free(path);
            const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
            defer _ = std.c.close(fd);
            var header = try expert_io.SafetensorsHeader.read(allocator, fd);
            defer header.deinit();
            if (header.parsed.value != .object) return error.InvalidSafetensorsHeader;
            var tensors = header.parsed.value.object.iterator();
            while (tensors.next()) |entry| {
                const key = entry.key_ptr.*;
                if (std.mem.eql(u8, key, "__metadata__")) continue;
                if (!std.mem.startsWith(u8, key, start)) return error.UnexpectedExpertKey;
                const leaf = expertLeaf(key[start.len..]) orelse return error.UnexpectedExpertKey;
                if (!keepsExpertLeaf(leaf)) continue; // mcg: asserted at load, never resident
                if (entry.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
                const offs = (entry.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader).array.items;
                if (offs.len != 2 or offs[0] != .integer or offs[1] != .integer) return error.InvalidSafetensorsHeader;
                const lo = offs[0].integer;
                const hi = offs[1].integer;
                if (hi < lo) return error.InvalidSafetensorsHeader;
                total += @intCast(hi - lo);
            }
        }
    };
    // The MTP sidecar (step 7): its bytes under the same `mtp_on` decision the map's
    // insert takes (`mtp_override == false` loads none and bills none), so the cold-load
    // bill and the resident map stay in lockstep — the indexed scan would never see an
    // unindexed file, which is exactly why this arch hook outranks it.
    if (mtp_on) if (config.inkling2) |c| if (c.mtp != null) {
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp.safetensors", .{model_dir}, 0);
        defer allocator.free(path);
        const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
        defer _ = std.c.close(fd);
        var header = try expert_io.SafetensorsHeader.read(allocator, fd);
        defer header.deinit();
        if (header.parsed.value != .object) return error.InvalidSafetensorsHeader;
        var tensors = header.parsed.value.object.iterator();
        while (tensors.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            const offs = (entry.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader).array.items;
            if (offs.len != 2 or offs[0] != .integer or offs[1] != .integer) return error.InvalidSafetensorsHeader;
            const lo = offs[0].integer;
            const hi = offs[1].integer;
            if (hi < lo) return error.InvalidSafetensorsHeader;
            total += @intCast(hi - lo);
        }
    };
    return total;
}

/// Whether the pack ships the head the arch drafts with: the unindexed `mtp.safetensors`
/// beside the dense shards (the shared readers never walk it; `model_load` asks this to
/// settle the MTP default before the load).
pub fn shipsHead(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8) bool {
    _ = allocator;
    var dir = std.Io.Dir.openDirAbsolute(io, model_dir, .{}) catch return false;
    defer dir.close(io);
    _ = dir.statFile(io, "mtp.safetensors", .{}) catch return false;
    return true;
}

/// The head's pre-request warm (the qwen4 pattern): two draft rounds — a short context
/// with no window mask and a long one that exercises the local layers' masked SDPA — JIT
/// every pipeline before the first request instead of inside it. Skipped when the load
/// bound no head (`--no-mtp`).
pub fn warmVerify(config: *const ModelConfig, xfm: *trunk_mod.Trunk, _: u32, _: trunk_mod.KVQuantConfig) !void {
    if (xfm.arch_state.inkling2.mtp == null) return;
    try inkling2_mtp.warm(xfm.allocator, config, xfm);
}

test "the keep filter reads the dense trunk and leaves the banks, the tower unless asked, and the head" {
    const on = Parts{ .vision = true };
    const off = Parts{ .vision = false };
    try std.testing.expect(keeps("model.llm.embed.weight", off));
    try std.testing.expect(keeps("model.llm.layers.5.attn.wq_du.weight", off));
    try std.testing.expect(keeps("model.llm.norm.weight", off));
    try std.testing.expect(keeps("model.llm.layers.0.mlp.gate.weight", off)); // the router is trunk-side: kept
    try std.testing.expect(!keeps("model.llm.layers.0.mlp.experts.7.gate_proj.trellis", on));
    try std.testing.expect(!keeps("model.llm.layers.0.mlp.experts.7.gate_proj.mcg", on));
    try std.testing.expect(!keeps("model.visual.backbone.blocks.0.weight", off));
    try std.testing.expect(keeps("model.visual.backbone.blocks.0.weight", on));
    try std.testing.expect(!keeps("mtp.layers.0.weight", on));
}
test "the FP8 trunk dequantizes before any bind reads it" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    // 256x256 codes with 128x128 tiles: 0x38 is +1, 0xb8 is -1 in E4M3FN.
    const rows: c_int = 256;
    const k: c_int = 256;
    var codes: [rows * k]u8 = undefined;
    var scales: [2 * 2]f32 = .{ 0.25, 0.5, 1.0, 2.0 };
    for (&codes, 0..) |*code, i| code.* = if (i % 3 == 0) 0xb8 else 0x38;
    var w = model_weights.Weights.init(a);
    defer w.deinit();
    try w.map.put(try a.dupe(u8, "model.llm.layers.0.attn.wq_du.weight"), mlx.mlx_array_new_data(&codes, &.{ rows, k }, 2, .uint8));
    try w.map.put(try a.dupe(u8, "model.llm.layers.0.attn.wq_du.weight_scale_inv"), mlx.mlx_array_new_data(&scales, &.{ 2, 2 }, 2, .float32));

    try materializeFp8(a, &w, s);
    const dense = w.get("model.llm.layers.0.attn.wq_du.weight").?;

    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(dense));
    try t.expect(w.get("model.llm.layers.0.attn.wq_du.weight_scale_inv") == null);
    try t.expectEqualSlices(c_int, &.{ rows, k }, mlx.getShape(dense));
    try mlx.check(mlx.mlx_array_eval(dense));
    const count: usize = @as(usize, @intCast(rows)) * @as(usize, @intCast(k));
    const out = mlx.mlx_array_data_bfloat16(dense).?[0..count];
    for (out, 0..) |word, i| {
        const kz: usize = @intCast(k);
        const scale_i = (i / (kz * 128)) * 2 + (i / 128) % 2;
        const want: f32 = (if (i % 3 == 0) @as(f32, -1) else 1) * scales[scale_i];
        try t.expectEqual(@as(u16, @truncate(@as(u32, @bitCast(want)) >> 16)), word);
    }
}
test "the FP8 embed's per-row scale grid dequantizes too" {
    try mlx.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const s = mlx.gpuStream();
    // [1,128] blocks: one f32 scale per weight row and 128-column tile.
    const rows: c_int = 4;
    const k: c_int = 128;
    var codes: [rows * k]u8 = @splat(0x38); // +1 in E4M3FN
    const scales = [_]f32{ 0.5, 1.0, 1.5, 2.0 };
    var w = model_weights.Weights.init(a);
    defer w.deinit();
    try w.map.put(try a.dupe(u8, "model.llm.embed.weight"), mlx.mlx_array_new_data(&codes, &.{ rows, k }, 2, .uint8));
    try w.map.put(try a.dupe(u8, "model.llm.embed.weight_scale_inv"), mlx.mlx_array_new_data(&scales, &.{ rows, 1 }, 2, .float32));

    try materializeFp8(a, &w, s);
    const dense = w.get("model.llm.embed.weight").?;
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(dense));
    try mlx.check(mlx.mlx_array_eval(dense));
    const out = mlx.mlx_array_data_bfloat16(dense).?[0 .. @as(usize, @intCast(rows)) * @as(usize, @intCast(k))];
    for (0..@as(usize, @intCast(rows))) |row| {
        const want: u16 = @truncate(@as(u32, @bitCast(scales[row])) >> 16);
        for (0..@as(usize, @intCast(k))) |col| try t.expectEqual(want, out[row * @as(usize, @intCast(k)) + col]);
    }
}

// ── DFlash2: the pack's `dflash2/` sidecar (src/inkling2/inkling2_dflash.zig) ──

const dflash_mod = @import("../dflash.zig");
const tokenizer_mod = @import("../text/tokenizer.zig");
const inkling2_dflash = @import("inkling2_dflash.zig");

pub fn loadDflash(io: std.Io, allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, dir: []const u8) !dflash_mod.DflashModel {
    return inkling2_dflash.loadAssistant(io, allocator, xfm, dir);
}

pub fn bindDflash(allocator: std.mem.Allocator, xfm: *trunk_mod.Trunk, d: *dflash_mod.DflashModel, kv: trunk_mod.KVQuantConfig, tok: *tokenizer_mod.Tokenizer) !bool {
    return inkling2_dflash.bindAssistant(allocator, xfm, d, kv, tok);
}

pub fn drafterChosen(io: std.Io, allocator: std.mem.Allocator, config: *ModelConfig, drafter_dir: []const u8, no_drafter: bool, mtp_on: bool) !void {
    return inkling2_dflash.drafterChosen(io, allocator, config, drafter_dir, no_drafter, mtp_on);
}

pub fn logDflashReady(block_size: u32) void {
    inkling2_dflash.logDflashReady(block_size);
}
