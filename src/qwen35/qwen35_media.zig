//! Qwen3.8-27B media: the bring-up serves no vision tower (text-only). `claims` is false for every config,
//! so no tower is built and the processor stays the fixed-square default; the dense Qwen3-VL tower is a later phase.
const std = @import("std");
const mlx = @import("../mlx.zig");
const chat = @import("../chat.zig");
const model = @import("../model.zig");
const vision_common = @import("../vision_common.zig");

pub const mode = .qwen35;

/// No tower in the bring-up; the union prong exists so the shared dispatch compiles, but `claims` never selects it.
pub const Tower = struct {
    pub fn deinit(_: *Tower) void {}
    pub fn forward(_: *Tower, _: mlx.mlx_array, _: u32, _: u32) !mlx.mlx_array {
        return error.MissingVisionWeights;
    }
};

pub fn claims(_: *const model.ModelConfig) bool {
    return false;
}

pub fn preproc(_: *const model.ModelConfig) chat.VisionPreproc {
    return .{};
}

pub fn initTower(_: std.mem.Allocator, _: model.ModelConfig, _: *model.Weights) !Tower {
    return error.MissingVisionWeights;
}

pub fn scratchBytes(_: *const model.ModelConfig, _: u64) u64 {
    return 0;
}

pub fn resize(_: chat.VisionPreproc, _: u32, _: u32, _: u32) vision_common.Resized {
    unreachable; // claims is false: no qwen35 processor mode is ever served
}
