//! Inkling-2-Mini's serve path: the trunk shell the server drives, with the bring-up weights bound into it.
//! The trunk's aliasable fields take the weight map's handles — `model_load` keeps the map alive for the trunk's
//! lifetime and `deinitTrunk` frees only what a load builds (`lm_head_wt`), never what it binds — and the arch's
//! own extras (`embed_norm` now, the per-layer arrays with their steps) are ref-copied into `State`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const trunk = @import("../trunk.zig");
const Trunk = trunk.Trunk;
const Weights = trunk.Weights;

fn bound(weights: *const Weights, name: []const u8) !mlx.mlx_array {
    return weights.get(name) orelse {
        log.err("inkling2_loop: missing weight {s}\n", .{name});
        return error.MissingWeight;
    };
}

fn ownRef(a: mlx.mlx_array) !mlx.mlx_array {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_array_set(&o, a));
    return o;
}

/// The shell trunk + the bring-up bindings: embedding, its norm, the final norm, the head. The looped layer
/// stack binds with its steps (attention, the loop, `attn_res`, the experts).
pub fn initInkling2(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *Weights, s: mlx.mlx_stream) !Trunk {
    var shell = try trunk.initModuleShell(allocator, config, s);
    errdefer {
        shell.arch_state.inkling2.deinit(allocator);
        shell.deinitTrunk();
    }
    const emb = try bound(weights, "model.llm.embed.weight");
    const embed_norm = try bound(weights, "model.llm.embed_norm.weight");
    const norm = try bound(weights, "model.llm.norm.weight");
    const head = try bound(weights, "model.llm.unembed.weight");
    // The pack stores these dense bf16: the shell's null-ctx scale/bias placeholders already say so to
    // `embedding` and `lmHeadProject`, which then reads the head through the transposed view it holds.
    _ = mlx.mlx_array_free(shell.emb_w);
    _ = mlx.mlx_array_free(shell.final_norm);
    _ = mlx.mlx_array_free(shell.lm_head_w);
    shell.emb_w = emb;
    shell.final_norm = norm;
    shell.lm_head_w = head;
    shell.lm_head_wt = try trunk.transposeBf16Weight(head, s);
    shell.arch_state.inkling2.embed_norm = try ownRef(embed_norm);
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        for ([_]mlx.mlx_array{ emb, norm, head, shell.lm_head_wt, shell.arch_state.inkling2.embed_norm }) |a| {
            _ = mlx.mlx_vector_array_append_value(vec, a);
        }
        try mlx.check(mlx.mlx_eval(vec));
    }
    log.info("[inkling2] trunk bound: embed {d}x{d}, head {d}x{d}\n", .{
        @as(u64, @intCast(mlx.getShape(emb)[0])), @as(u64, @intCast(mlx.getShape(emb)[1])),
        @as(u64, @intCast(mlx.getShape(head)[0])), @as(u64, @intCast(mlx.getShape(head)[1])),
    });
    return shell;
}
