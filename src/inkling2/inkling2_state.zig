//! What an Inkling-2-Mini model owns beyond the trunk. The bring-up keeps nothing of its own model-lifetime;
//! per-request short-convolution, loop-controller and attention-residual state arrives with the engine steps.
//! The forward context carries the layer-capture stream input.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/arch_state.zig");
const Trunk = trunk.Trunk;

pub const State = struct {
    /// The embedding's RMS norm, ref-copied out of the weight map at load (`inkling2_engine`). Per-request things
    /// (sconv caches, controllers, `attn_res` queries) arrive as arrays here with their steps.
    embed_norm: mlx.mlx_array = .{ .ctx = null },

    /// Frees what the load bound for the arch's own use; the trunk frees what it aliased from the map.
    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        _ = allocator;
        if (self.embed_norm.ctx != null) _ = mlx.mlx_array_free(self.embed_norm);
        self.embed_norm = .{ .ctx = null };
    }

    /// The bring-up keeps no per-request state; the slots' shared caches serve it.
    pub fn sharesReadonly(self: *const State) bool {
        _ = self;
        return true;
    }

    /// No drafter is wired yet (the MTP step adds the rollback path).
    pub fn specRollsBack(self: *const State) bool {
        _ = self;
        return false;
    }

    pub fn compile(t: *Trunk, set: arch_state.CompileSet) void {
        _ = t;
        _ = set;
    }

    /// The streamed expert engine + imatrix collector for a capture load; a resident serve has none.
    pub fn init(self: *State, args: arch_state.InitArgs) !?Trunk.ExpertStreamParts {
        _ = self;
        if (args.config.expert_streaming) return try Trunk.initExpertStream(args.allocator, args.config, args.s);
        return null;
    }
};

pub const Ctx = struct {
    /// The stream entering the captured layer, in place of the embedding (layer-at-a-time capture).
    stream_in: ?mlx.mlx_array = null,

    pub fn setLayerCapture(self: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
        _ = skip_ple; // inkling2 has no PLE
        self.stream_in = input;
    }
};

test "a fresh context captures no stream until setLayerCapture names one" {
    var ctx: Ctx = .{};
    try std.testing.expect(ctx.stream_in == null);
    const fake = mlx.mlx_array_new();
    ctx.setLayerCapture(fake, false);
    try std.testing.expect(ctx.stream_in.?.ctx == fake.ctx);
}
