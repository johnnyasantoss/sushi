//! Qwen3.8-27B's load-side DFlash2 wiring (no MTP head): stamp the drafter's request terms, bind the block
//! drafter to the dense trunk, bound the verify rows, and log the ready line. Mirrors qwen4_load.zig.
const std = @import("std");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const dflash_mod = @import("../dflash.zig");
const model_load = @import("../model_load.zig");
const tokenizer_mod = @import("../tokenizer.zig");
const trunk = @import("../trunk.zig");
const Trunk = trunk.Trunk;
const KVQuantConfig = trunk.KVQuantConfig;

pub fn drafterChosen(io: std.Io, allocator: std.mem.Allocator, config: *model_mod.ModelConfig, drafter_dir: []const u8, no_drafter: bool, mtp_on: bool) !void {
    _ = mtp_on;
    if (drafter_dir.len > 0) return model_load.stampDflashRequestTerms(io, allocator, config, drafter_dir);
    const why: []const u8 = if (no_drafter) "--no-drafter" else "DFlash2: bundled dflash2/ or --drafter <path>";
    log.info("[spec] Qwen3.8-27B decodes with plain ticks ({s})\n", .{why});
}

/// The widest verify whose rows are decode-tick identical (block drafts + t1), as on Flash-Next.
const DFLASH_MAX_ROWS: u32 = 9;

pub fn dflashRowBounds(min: ?u32, max: ?u32, config_block: u32) !?u32 {
    const hi = max orelse @min(config_block, DFLASH_MAX_ROWS);
    const lo = min orelse @min(dflash_mod.DRAFTER_DEPTH_MIN, hi);
    if (hi > @min(config_block, DFLASH_MAX_ROWS) or lo > hi or lo < dflash_mod.DRAFTER_DEPTH_MIN) {
        log.err("--drafter-min-depth/--drafter-max-depth: this drafter serves {d}..{d} rows per round on Qwen3.8-27B\n", .{ dflash_mod.DRAFTER_DEPTH_MIN, @min(config_block, DFLASH_MAX_ROWS) });
        return error.DrafterDepthUnsupported;
    }
    return hi;
}

pub fn bindDflash(_: std.mem.Allocator, xfm: *Trunk, d: *dflash_mod.DflashModel, _: KVQuantConfig, _: *tokenizer_mod.Tokenizer) !bool {
    d.sliding_serving = true;
    try d.bind(xfm);
    return true;
}

pub fn logDflashReady(block_size: u32) void {
    log.info("[spec] Qwen3.8-27B decodes with DFlash2 ({d}..{d} rows per round; --no-drafter selects plain ticks)\n", .{ dflash_mod.minRows(), block_size });
}

test "Qwen3.8-27B rows default to 2..block and are bounded by the drafter block and the verify path" {
    const testing = std.testing;
    try testing.expectEqual(@as(?u32, 8), try dflashRowBounds(null, null, 8));
    try testing.expectEqual(@as(?u32, 3), try dflashRowBounds(null, 3, 8));
    try testing.expectEqual(@as(?u32, 4), try dflashRowBounds(4, null, 8));
    try testing.expectError(error.DrafterDepthUnsupported, dflashRowBounds(null, 10, 16));
    try testing.expectError(error.DrafterDepthUnsupported, dflashRowBounds(5, 4, 8));
}
