//! Inkling-2-Mini forward, bring-up stub. The engine steps land the relative-position attention, the loop
//! core, the attention-residual mix and the routed experts; until then a forward is refused by name.
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;

pub fn forwardInkling2With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    _ = self;
    _ = ctx;
    _ = token_ids;
    return error.UnimplementedInkling2Forward;
}
