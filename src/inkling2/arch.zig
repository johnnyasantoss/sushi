//! Inkling-2-Mini (`inkling2_loop`) as the registry sees it: its one public face. A looped trunk with
//! relative-position attention, short convolutions and attention-residual queries; 128 routed experts per
//! layer as EXL3 banks, a Markov-headed MTP drafter and a PE vision tower (later phases). Text-only bring-up.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const registry = @import("../arch/registry.zig");
const arch_config = @import("../arch/config.zig");
const admission = @import("../arch/admission.zig");
const inkling2_forward = @import("inkling2_forward.zig");
const inkling2_state = @import("inkling2_state.zig");
const inkling2_config = @import("inkling2_config.zig");
const inkling2_engine = @import("inkling2_engine.zig");
const Trunk = trunk.Trunk;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const OwnConfig = inkling2_config.Config;
pub const Model = *Trunk;
pub const State = inkling2_state.State;
pub const Ctx = inkling2_state.Ctx;

pub const packs = struct { // slot:packs
    pub const product = "Inkling-2-Mini";
    pub const aliases = [_]@import("../arch/packs.zig").Alias{};
};

pub const flags = @import("inkling2_flags.zig"); // slot:flags
pub const drafter = @import("inkling2_drafter.zig"); // slot:drafter
pub const load = @import("inkling2_load.zig"); // slot:load
pub const media = @import("inkling2_media.zig"); // slot:media
pub const prefix = @import("inkling2_prefix.zig"); // slot:prefix
pub const sched = @import("inkling2_sched.zig"); // slot:sched
pub const bill = @import("inkling2_bill.zig"); // slot:bill

pub const config_types = [_][]const u8{ "inkling2_loop", "inkling2_loop_text" };
pub const discovery_types = config_types;
pub const config_facts: arch_config.Facts = .{
    .thinks_by_default = true,
    .thinking_off_checkpoint = false,
    .renders_own_chat_template = true,
    .no_mtp_head = true,
    .mtp_unserved = true,
    .skips_mtp_weights_when_off = true,
    .state_beside_kv = true,
    .conv_window = true,
    .sliding_ring = true,
    .serves_video = false,
    .prefill_start_width = 2048,
    .expert_source = .none,
    .reads_own_source = true,
    .dflash_by_flag = false,
    .chip_capped_drafter_block = false,
    .sushi_quant_memory_bill = true,
};
pub const pack_layout: arch_config.PackLayout = .{ .head = .none };
pub const parseConfig = inkling2_config.parseFamily;

/// The pack ships a temperature only in `generation_config.json`; no documented truncation knobs to fill.
pub fn samplingDefaults(config: *Config) void {
    _ = config;
}

pub const chat = @import("inkling2_chat.zig"); // slot:chat
pub const kld = @import("inkling2_kld.zig");

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    _ = io; // The bring-up binds the shell trunk itself; no generic trunk can read this pack's naming.
    return inkling2_engine.initInkling2(allocator, config, weights, s);
}

pub fn deinit(xfm: Model) void {
    xfm.arch_state.inkling2.deinit(xfm.allocator);
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    return xfm.resetTrunk();
}

pub fn warmup(xfm: Model) !void {
    return xfm.warmupTrunk();
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    return inkling2_forward.forwardInkling2With(xfm, ctx, ids);
}

pub fn lmHeadForDraft(xfm: Model, x: mlx.mlx_array) !mlx.mlx_array {
    return xfm.lmHeadProject(x, false);
}

pub fn ownsModuleDecodeState(xfm: Model) bool {
    _ = xfm;
    return false;
}

pub fn expertStream(config: *const Config) admission.ExpertStreamTraits {
    _ = config;
    return .{};
}

test "a model stamped as inkling2 is dispatched to inkling2" {
    const tag = registry.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, std.meta.activeTag(registry.handleOf(&xfm)));
}

test "an inkling2 config states no MTP head during the bring-up" {
    const config = Config{ .model_type = "inkling2_loop" };
    try std.testing.expect(arch_config.fact(&config, "no_mtp_head"));
    try std.testing.expect(arch_config.fact(&config, "mtp_unserved"));
    try std.testing.expect(!arch_config.hyperConnected(&config));
}
