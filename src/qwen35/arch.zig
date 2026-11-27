//! Qwen3.8-27B (`qwen3_5`) as the registry sees it: its one public face. A dense hybrid GatedDeltaNet
//! trunk with standard norms and gated full attention; a converted pack rides single-expert EXL3 banks
//! (E=1, top-k=1). Text-only bring-up: no MTP head, no vision tower, no hyper-connections / PLE / QSA.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const admission = @import("../arch/admission.zig");
const registry = @import("../arch/registry.zig");
const arch_config = @import("../arch/config.zig");
const qwen35_forward = @import("qwen35_forward.zig");
const qwen35_state = @import("qwen35_state.zig");
const qwen35_config = @import("qwen35_config.zig");
const Trunk = trunk.Trunk;

pub const model_types = chat.model_types;
pub const Config = @import("../model.zig").ModelConfig;
pub const Model = *Trunk;
pub const State = qwen35_state.State;
pub const Ctx = qwen35_state.Ctx;

pub const packs = struct { // slot:packs
    pub const dflash_target = true;
    pub const product = "Qwen3.8-27B";
    pub const aliases = [_]@import("../arch/packs.zig").Alias{};
};

pub const flags = @import("qwen35_flags.zig"); // slot:flags
pub const drafter = @import("qwen35_drafter.zig"); // slot:drafter
pub const load = @import("qwen35_load.zig"); // slot:load
pub const media = @import("qwen35_media.zig"); // slot:media
pub const prefix = @import("qwen35_prefix.zig"); // slot:prefix
pub const sched = @import("qwen35_sched.zig"); // slot:sched
pub const bill = @import("qwen35_bill.zig"); // slot:bill

pub const config_types = [_][]const u8{ "qwen3_5", "qwen3_5_text" };
pub const discovery_types = config_types;
pub const config_facts: arch_config.Facts = .{
    .thinks_by_default = true,
    .thinking_off_checkpoint = true,
    .no_mtp_head = true,
    .mtp_unserved = true,
    .skips_mtp_weights_when_off = true,
    .state_beside_kv = true,
    .serves_video = false,
    .prefill_start_width = 2048,
    .expert_source = .language_model_banks,
    .dflash_by_flag = false,
    .chip_capped_drafter_block = false,
    .sushi_quant_memory_bill = true,
};
pub const pack_layout: arch_config.PackLayout = .{ .head = .none };
pub const parseConfig = qwen35_config.parseFamily;
pub const samplingDefaults = qwen35_config.samplingDefaults;

pub const chat = @import("qwen35_chat.zig"); // slot:chat
pub const kld = @import("qwen35_kld.zig");

pub fn init(io: std.Io, allocator: std.mem.Allocator, config: Config, weights: *trunk.Weights, s: mlx.mlx_stream) !Trunk {
    return Trunk.initTrunk(io, allocator, config, weights, s);
}

pub fn deinit(xfm: Model) void {
    xfm.deinitTrunk();
}

pub fn resetCache(xfm: Model) !void {
    return xfm.resetTrunk();
}

pub fn warmup(xfm: Model) !void {
    return xfm.warmupTrunk();
}

pub fn forward(xfm: Model, ctx: *trunk.ForwardCtx, ids: mlx.mlx_array) !mlx.mlx_array {
    return qwen35_forward.forwardQwen35With(xfm, ctx, ids);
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

test "a model stamped as qwen35 is dispatched to qwen35" {
    const tag = registry.ofModelType(model_types[0]) orelse return;
    var xfm: Trunk = undefined;
    xfm.arch = tag;
    try std.testing.expectEqual(tag, std.meta.activeTag(registry.handleOf(&xfm)));
}

test "a qwen35 config states no MTP head and no hyper-connections" {
    const config = Config{ .model_type = "qwen3_5" };
    try std.testing.expect(arch_config.fact(&config, "no_mtp_head"));
    try std.testing.expect(arch_config.fact(&config, "mtp_unserved"));
    try std.testing.expect(!arch_config.hyperConnected(&config));
}
