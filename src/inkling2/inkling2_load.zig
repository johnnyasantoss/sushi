//! Inkling-2-Mini's own load (the `load` slot of `arch.zig`): the shared loaders see only `model*.safetensors`
//! shards and expect the repo's trunk naming, so this pack's walk is the arch's. It reads the dense shards
//! (`dense-*.safetensors`) and keeps `model.llm.*` except the routed expert leaves — the banks (`exl3-layer-*`),
//! the vision tower and the unindexed `mtp.safetensors` arrive with their own steps.
const std = @import("std");
const mlx = @import("../mlx.zig");
const model = @import("../model.zig");
const log = @import("../log.zig");
const expert_io = @import("../expert_io.zig");
const weights_where = @import("../weights_where.zig");
const ModelConfig = model.ModelConfig;

pub const Parts = struct { vision: bool };

/// Does the load keep `key`? The routed experts ride their own banks (`mlp.experts.*`), which the MoE step reads;
/// the vision tower only when asked; everything else under `model.llm.` is the dense trunk.
pub fn keeps(key: []const u8, parts: Parts) bool {
    if (std.mem.startsWith(u8, key, "model.llm.")) return std.mem.indexOf(u8, key, ".mlp.experts.") == null;
    if (parts.vision and std.mem.startsWith(u8, key, "model.visual.")) return true;
    return false;
}

/// The pack's dense shards, in name order.
fn denseShards(io: std.Io, allocator: std.mem.Allocator, dir_path: []const u8) !std.ArrayList([]const u8) {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var shards: std.ArrayList([]const u8) = .empty;
    errdefer weights_where.freeShardNames(allocator, &shards);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!std.mem.startsWith(u8, entry.name, "dense-") or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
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

/// The resident trunk, and the vision tower when asked for; the routed experts and the MTP head stay unread.
pub fn weights(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool) !?model.Weights {
    _ = config;
    const parts = Parts{ .vision = load_vision };
    var loaded = model.Weights.init(allocator);
    errdefer loaded.deinit();
    var reader = expert_io.ParallelReader.init(allocator, expert_io.ParallelReader.default_chunk, expert_io.ParallelReader.default_workers);
    defer reader.deinit();
    var shards = try denseShards(io, allocator, model_dir);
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
            const read = try model.readSafetensorArray(&reader, fd, &header, entry.value_ptr.*);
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
    log.info("[inkling2] loaded {d} resident tensors from {d} shards ({d} copied, {d} MB mapped)\n", .{ loaded.count(), shards.items.len, copied, mapped_bytes >> 20 });
    return loaded;
}

/// Bytes the resident load holds: the kept tensors as stored. The indexed scan would bill the expert shards this
/// load never reads.
pub fn residentLoadBytes(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: *const ModelConfig, load_vision: bool, mtp_on: bool) !u64 {
    _ = .{ config, mtp_on }; // The MTP sidecar is unindexed; its step adds its own bytes.
    const parts = Parts{ .vision = load_vision };
    var shards = try denseShards(io, allocator, model_dir);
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
        var tensors = header.parsed.value.object.iterator();
        while (tensors.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__") or !keeps(entry.key_ptr.*, parts)) continue;
            if (entry.value_ptr.* != .object) return error.InvalidSafetensorsHeader;
            const offs = (entry.value_ptr.object.get("data_offsets") orelse return error.InvalidSafetensorsHeader).array.items;
            const lo = offs[0].integer;
            const hi = offs[1].integer;
            if (hi < lo) return error.InvalidSafetensorsHeader;
            total += @intCast(hi - lo);
        }
    }
    return total;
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
