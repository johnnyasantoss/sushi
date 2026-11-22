//! Inkling-2-Mini forward. The bring-up runs embedding, its norm, the final norm and the capped head; the engine
//! steps land the relative-position attention (step 3), the loop core (4), the attention-residual mix (5) and the
//! routed experts (6) — until a layer exists its residual passes through untouched.
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const dflash = @import("../dflash.zig");
const Trunk = trunk.Trunk;
const ForwardCtx = trunk.ForwardCtx;

pub fn forwardInkling2With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    if (comptime !@hasField(@TypeOf(self.arch_state), "inkling2")) return error.UnimplementedInkling2Forward;
    const state = &self.arch_state.inkling2;
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    if (ctx.arch_ctx.inkling2.stream_in) |stream| {
        try mlx.check(mlx.mlx_array_set(&h, stream));
    } else {
        _ = mlx.mlx_array_free(h);
        h = try self.embedding(token_ids);
    }
    const emb_normed = try self.rmsNorm(h, state.embed_norm);
    _ = mlx.mlx_array_free(h);
    const final = try self.rmsNorm(emb_normed, self.final_norm);
    _ = mlx.mlx_array_free(emb_normed);
    errdefer _ = mlx.mlx_array_free(final);
    if (ctx.skip_lm_head) return final;
    const logits = try self.lmHeadProject(final, ctx.argmax_only);
    _ = mlx.mlx_array_free(final);
    const cap = if (self.config.inkling2) |c| c.softcap else 0.0;
    return dflash.applyLogitTransforms(logits, 1.0, cap, self.s);
}
