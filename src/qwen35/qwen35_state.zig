//! What a dense Qwen3.8-27B model owns beyond the trunk: nothing model-lifetime of its own — the GDN
//! scratch is shared on the Trunk, and every per-request thing lives on the slot's `SSMCacheEntry`.
//! The forward context carries the layer-capture stream input.
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const gdn = @import("../gdn.zig");
const arch_state = @import("../arch/arch_state.zig");
const Trunk = trunk.Trunk;

pub const State = struct {
    /// GDN weights and the shared scratch are read-only across slots; per-request state is on the SSM entries.
    pub fn sharesReadonly(self: *const State) bool {
        _ = self;
        return true;
    }

    /// DFlash2 verify rolls back a rejected tail: the shared GDN captures per-position recurrent state
    /// (spec_capture_ssm) and the shell-owned KV truncates to the accepted prefix. No MTP head is involved.
    pub fn specRollsBack(self: *const State) bool {
        _ = self;
        return true;
    }

    pub fn compile(t: *Trunk, set: arch_state.CompileSet) void {
        _ = set;
        if (t.config.linear_num_key_heads > 0) gdn.compileGdnGate(t);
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
        _ = skip_ple; // dense qwen3_5 has no PLE
        self.stream_in = input;
    }
};

test "a fresh context captures no stream until setLayerCapture names one" {
    var ctx: Ctx = .{};
    try @import("std").testing.expect(ctx.stream_in == null);
    const fake = mlx.mlx_array_new();
    ctx.setLayerCapture(fake, true);
    try @import("std").testing.expect(ctx.stream_in.?.ctx == fake.ctx);
}
