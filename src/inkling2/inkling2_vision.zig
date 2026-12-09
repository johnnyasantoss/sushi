//! Inkling-2-Mini's PE vision tower: the pack's 422 `model.visual.*` tensors (both dense shards,
//! kept by `inkling2_load.keeps`) and the reference graph of llamacpp's `tools/mtmd/models/inkling2v.cpp`
//! — patchify → bilinear-resized position embeddings → CLS concat → ln-first ViT blocks with axial
//! 2-D RoPE → CLS drop → 2×2 patch merge → proj_in → GELU → proj_out. The HF `modeling_inkling.py`
//! vision is a different tower; never follow it. Dispatched from `inkling2_media.zig`.
//!
//! Compute is f32 end to end (the reference runs the mmproj in f32 over bf16 weights); the bf16
//! pack matrices cast per op, so the cast stays transient under `eval_per_block`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const model_mod = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const inkling2_config = @import("inkling2_config.zig");

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const Vision = inkling2_config.Config.Vision;

/// Transient GPU bytes one encode needs on top of the resident tower, at `n_patches` patches.
/// Evaluated per block (`eval_per_block`), so the peak is one block: its f32 score sheet
/// (heads × (N+1)², the CLS row included) plus its row activations — and, outside a block,
/// one projector weight's f32 cast. Same bound shape as qwen_vision's, this tower's geometry.
pub fn encodeScratchBytes(config: *const ModelConfig, n_patches: u64) u64 {
    const heads: u64 = @max(config.qv_heads, 1);
    const rows = n_patches + 1;
    const scores = 4 * heads * rows * rows;
    const hidden: u64 = @max(config.qv_hidden, 1);
    const inter: u64 = @max(config.qv_intermediate, 1);
    const per_patch: u64 = 4 * (12 * hidden + 3 * inter);
    const proj_cast: u64 = 4 * @as(u64, @max(config.qv_out_hidden, 1)) * inter; // proj_out as f32
    return (96 << 20) + proj_cast + scores * 13 / 10 + n_patches * per_patch;
}

const VBlock = struct {
    ln1_w: mlx.mlx_array,
    ln1_b: mlx.mlx_array,
    ln2_w: mlx.mlx_array,
    ln2_b: mlx.mlx_array,
    ls1: mlx.mlx_array,
    ls2: mlx.mlx_array,
    q_w: mlx.mlx_array,
    q_b: mlx.mlx_array,
    k_w: mlx.mlx_array,
    k_b: mlx.mlx_array,
    v_w: mlx.mlx_array,
    v_b: mlx.mlx_array,
    o_w: mlx.mlx_array,
    o_b: mlx.mlx_array,
    fc_w: mlx.mlx_array,
    fc_b: mlx.mlx_array,
    cp_w: mlx.mlx_array,
    cp_b: mlx.mlx_array,
};

pub const Tower = struct {
    s: mlx.mlx_stream,
    allocator: std.mem.Allocator,
    v: Vision,
    /// Evaluate after every block and at the end, so one block's buffers are the encode's peak.
    eval_per_block: bool = true,

    patch_w: mlx.mlx_array, // [dim, 3·patch²] — the linear over HWC-flattened patches
    pos_embed: mlx.mlx_array, // [posemb_grid², dim], axis 0 = raster position
    class_emb: mlx.mlx_array, // [dim]
    cls_pos_emb: mlx.mlx_array, // [dim]
    ln_pre_w: mlx.mlx_array,
    ln_pre_b: mlx.mlx_array,
    blocks: []VBlock,
    proj_in_w: mlx.mlx_array, // [proj_dim, proj_dim]
    proj_out_w: mlx.mlx_array, // [text_dim, proj_dim]

    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights) !Tower {
        const v = blk: {
            if (config.inkling2) |ink| if (ink.vision) |v| break :blk v;
            log.err("inkling2_loop: the vision tower was asked for without vision_config\n", .{});
            return error.MissingVisionWeights;
        };

        var kbuf: [128]u8 = undefined;
        const must = struct {
            fn f(w: *const Weights, name: []const u8) !mlx.mlx_array {
                return w.get(name) orelse {
                    log.err("inkling2_loop: missing vision weight {s}\n", .{name});
                    return error.MissingVisionWeights;
                };
            }
        }.f;
        const embedKey = struct {
            fn f(buf: []u8, leaf_name: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "model.visual.backbone.embeddings.{s}", .{leaf_name});
            }
        }.f;
        const layerKey = struct {
            fn f(buf: []u8, i: usize, leaf_name: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "model.visual.backbone.layers.{d}.{s}", .{ i, leaf_name });
            }
        }.f;

        const patch_w = try must(weights, try embedKey(&kbuf, "patch_embedding.weight"));
        const pos_embed = try must(weights, try embedKey(&kbuf, "position_embedding"));
        const class_emb = try must(weights, try embedKey(&kbuf, "class_embedding"));
        const cls_pos_emb = try must(weights, try embedKey(&kbuf, "cls_position_embedding"));
        const ln_pre_w = try must(weights, "model.visual.backbone.ln_pre.weight");
        const ln_pre_b = try must(weights, "model.visual.backbone.ln_pre.bias");
        const proj_in_w = try must(weights, "model.visual.proj_in.weight");
        const proj_out_w = try must(weights, "model.visual.proj_out.weight");

        // A wrong pack must fail at the load, not produce garbage rows at serve.
        const psh = mlx.getShape(patch_w);
        if (psh.len != 2 or psh[0] != @as(c_int, @intCast(v.dim)) or psh[1] != @as(c_int, @intCast(3 * v.patch * v.patch)))
            return error.MissingVisionWeights;
        const g: u32 = v.posemb_grid;
        const gsh = mlx.getShape(pos_embed);
        if (gsh.len != 2 or gsh[0] != @as(c_int, @intCast(g * g)) or gsh[1] != @as(c_int, @intCast(v.dim)))
            return error.MissingVisionWeights;
        const osh = mlx.getShape(proj_out_w);
        if (osh.len != 2 or osh[0] != @as(c_int, @intCast(v.text_dim)) or osh[1] != @as(c_int, @intCast(v.proj_dim)))
            return error.MissingVisionWeights;

        const depth = v.layers;
        var blocks = try allocator.alloc(VBlock, depth);
        errdefer allocator.free(blocks);
        for (0..depth) |i| {
            blocks[i] = .{
                .ln1_w = try must(weights, try layerKey(&kbuf, i, "ln_1.weight")),
                .ln1_b = try must(weights, try layerKey(&kbuf, i, "ln_1.bias")),
                .ln2_w = try must(weights, try layerKey(&kbuf, i, "ln_2.weight")),
                .ln2_b = try must(weights, try layerKey(&kbuf, i, "ln_2.bias")),
                .ls1 = try must(weights, try layerKey(&kbuf, i, "ls_1.gamma")),
                .ls2 = try must(weights, try layerKey(&kbuf, i, "ls_2.gamma")),
                .q_w = try must(weights, try layerKey(&kbuf, i, "self_attn.q_proj.weight")),
                .q_b = try must(weights, try layerKey(&kbuf, i, "self_attn.q_proj.bias")),
                .k_w = try must(weights, try layerKey(&kbuf, i, "self_attn.k_proj.weight")),
                .k_b = try must(weights, try layerKey(&kbuf, i, "self_attn.k_proj.bias")),
                .v_w = try must(weights, try layerKey(&kbuf, i, "self_attn.v_proj.weight")),
                .v_b = try must(weights, try layerKey(&kbuf, i, "self_attn.v_proj.bias")),
                .o_w = try must(weights, try layerKey(&kbuf, i, "self_attn.out_proj.weight")),
                .o_b = try must(weights, try layerKey(&kbuf, i, "self_attn.out_proj.bias")),
                .fc_w = try must(weights, try layerKey(&kbuf, i, "mlp.c_fc.weight")),
                .fc_b = try must(weights, try layerKey(&kbuf, i, "mlp.c_fc.bias")),
                .cp_w = try must(weights, try layerKey(&kbuf, i, "mlp.c_proj.weight")),
                .cp_b = try must(weights, try layerKey(&kbuf, i, "mlp.c_proj.bias")),
            };
        }

        log.info("[vision] inkling2 PE tower: depth={d}, hidden={d}, heads={d}, grid={d}x{d}, merge={d}, out={d}\n", .{
            depth, v.dim, v.heads, g, g, v.merge, v.text_dim,
        });
        return .{
            .s = mlx.mlx_default_gpu_stream_new(),
            .allocator = allocator,
            .v = v,
            .patch_w = patch_w,
            .pos_embed = pos_embed,
            .class_emb = class_emb,
            .cls_pos_emb = cls_pos_emb,
            .ln_pre_w = ln_pre_w,
            .ln_pre_b = ln_pre_b,
            .blocks = blocks,
            .proj_in_w = proj_in_w,
            .proj_out_w = proj_out_w,
        };
    }

    pub fn deinit(self: *Tower) void {
        self.allocator.free(self.blocks);
        _ = mlx.mlx_stream_free(self.s);
    }

    /// y = x·Wᵀ (+ bias), activations f32 and the bf16 weight cast per op — the reference's
    /// f32×bf16 matmul with the cast transient (one weight at a time under eval_per_block).
    fn denseLinear(self: *Tower, x: mlx.mlx_array, w: mlx.mlx_array, b: ?mlx.mlx_array) !mlx.mlx_array {
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_astype(&wt, w, .float32, self.s));
        var wt_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt_t);
        try mlx.check(mlx.mlx_transpose(&wt_t, wt, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_matmul(&out, x, wt_t, self.s));
        if (b) |bv| {
            var b32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b32);
            try mlx.check(mlx.mlx_astype(&b32, bv, .float32, self.s));
            var biased = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(biased);
            try mlx.check(mlx.mlx_add(&biased, out, b32, self.s));
            _ = mlx.mlx_array_free(out);
            out = biased;
        }
        return out;
    }

    /// Plain LayerNorm (the reference's NORM_TYPE_NORMAL) with the pack's `layer_norm_eps`.
    fn norm(self: *Tower, x: mlx.mlx_array, w: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
        var w32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(w32);
        try mlx.check(mlx.mlx_astype(&w32, w, .float32, self.s));
        var b32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(b32);
        try mlx.check(mlx.mlx_astype(&b32, b, .float32, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_layer_norm(&out, x, w32, b32, self.v.eps, self.s));
        return out;
    }

    /// Residual stream × a per-layer `ls_*` gamma (learned-scale residual, ggml `ggml_mul`).
    fn scaleBy(self: *Tower, x: mlx.mlx_array, gamma: mlx.mlx_array) !mlx.mlx_array {
        var g32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(g32);
        try mlx.check(mlx.mlx_astype(&g32, gamma, .float32, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, x, g32, self.s));
        return out;
    }

    /// nn.GELU() exact: 0.5·x·(1+erf(x/√2)) — the reference sets FFN_GELU_ERF for the blocks
    /// AND the projector (mtmd-model.cpp:830), not the tanh approximation.
    fn geluExact(self: *Tower, x: mlx.mlx_array) !mlx.mlx_array {
        const inv_sqrt2 = mlx.mlx_array_new_float(0.7071067811865476);
        defer _ = mlx.mlx_array_free(inv_sqrt2);
        const c_one = mlx.mlx_array_new_float(1.0);
        defer _ = mlx.mlx_array_free(c_one);
        const c_half = mlx.mlx_array_new_float(0.5);
        defer _ = mlx.mlx_array_free(c_half);
        var t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_multiply(&t, x, inv_sqrt2, self.s));
        var e = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e);
        try mlx.check(mlx.mlx_erf(&e, t, self.s));
        var onep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(onep);
        try mlx.check(mlx.mlx_add(&onep, c_one, e, self.s));
        var xt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xt);
        try mlx.check(mlx.mlx_multiply(&xt, x, onep, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, xt, c_half, self.s));
        return out;
    }

    /// Processor rows → per-patch HWC [N, 3·patch²], the linear's input order
    /// (conversion/inkling2.py:423 reshapes the weight to (out, ps, ps, 3)). The still frame
    /// occupies temporal slot 0 of the `[C, tps, py, px]` feature (slot 1 duplicates it).
    fn patchify(self: *Tower, patches: mlx.mlx_array, n: c_int) !mlx.mlx_array {
        const v = self.v;
        const ps: c_int = @intCast(v.patch);
        const tps: c_int = @intCast(v.temporal);
        const sh = mlx.getShape(patches);
        if (sh.len != 2 or sh[0] != n) return error.InvalidVisionPatchLayout;
        const feat = sh[1];
        var chw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(chw);
        if (feat == 3 * ps * ps) {
            const shape = [_]c_int{ n, 3, ps, ps };
            try mlx.check(mlx.mlx_reshape(&chw, patches, &shape, 4, self.s));
        } else if (feat == 3 * tps * ps * ps) {
            const shape5 = [_]c_int{ n, 3, tps, ps, ps };
            var wide = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wide);
            try mlx.check(mlx.mlx_reshape(&wide, patches, &shape5, 5, self.s));
            const start = [_]c_int{ 0, 0, 0, 0, 0 };
            const stop = [_]c_int{ n, 3, 1, ps, ps };
            const strides = [_]c_int{ 1, 1, 1, 1, 1 };
            var slot = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(slot);
            try mlx.check(mlx.mlx_slice(&slot, wide, &start, 5, &stop, 5, &strides, 5, self.s));
            const shape4 = [_]c_int{ n, 3, ps, ps };
            try mlx.check(mlx.mlx_reshape(&chw, slot, &shape4, 4, self.s));
        } else return error.InvalidVisionPatchLayout;
        const perm = [_]c_int{ 0, 2, 3, 1 }; // (n, c, py, px) → (n, py, px, c)
        var hwc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hwc);
        try mlx.check(mlx.mlx_transpose_axes(&hwc, chw, &perm, 4, self.s));
        const flat = [_]c_int{ n, 3 * ps * ps };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, hwc, &flat, 2, self.s));
        return out;
    }

    /// Position embeddings resized to the actual grid and emitted in the processor's merge-block
    /// token order. Sampling is ggml's BILINEAR half-pixel rule ((i+0.5)·(G/D)−0.5, clamped —
    /// upscale.metal poffs=0.5), NOT qwen's linspace endpoints; when the grid is the shipped
    /// posemb_grid the weights collapse to identity.
    fn posEmbed(self: *Tower, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        const v = self.v;
        const G: u32 = v.posemb_grid;
        const merge = v.merge;
        const mh = grid_h / merge;
        const mw = grid_w / merge;
        const n: usize = grid_h * grid_w;

        const Axis = struct { floor: []i32, ceil: []i32, frac: []f64 };
        const mkAxis = struct {
            fn f(a: std.mem.Allocator, len: u32, g: u32) !Axis {
                const fl = try a.alloc(i32, len);
                const cl = try a.alloc(i32, len);
                const fr = try a.alloc(f64, len);
                const gg: f64 = @floatFromInt(g);
                const ll: f64 = @floatFromInt(len);
                for (0..len) |i| {
                    const fi: f64 = @floatFromInt(i);
                    const coord = (fi + 0.5) * (gg / ll) - 0.5;
                    const flo: i32 = @intFromFloat(@floor(coord));
                    const flo_c = std.math.clamp(flo, 0, @as(i32, @intCast(g - 1)));
                    fl[i] = flo_c;
                    cl[i] = @min(flo_c + 1, @as(i32, @intCast(g - 1)));
                    fr[i] = std.math.clamp(coord - @as(f64, @floatFromInt(flo_c)), 0.0, 1.0);
                }
                return .{ .floor = fl, .ceil = cl, .frac = fr };
            }
        }.f;

        const ha = try mkAxis(self.allocator, grid_h, G);
        defer {
            self.allocator.free(ha.floor);
            self.allocator.free(ha.ceil);
            self.allocator.free(ha.frac);
        }
        const wa = try mkAxis(self.allocator, grid_w, G);
        defer {
            self.allocator.free(wa.floor);
            self.allocator.free(wa.ceil);
            self.allocator.free(wa.frac);
        }

        var idx: [4][]i32 = undefined;
        var wgt: [4][]f32 = undefined;
        inline for (0..4) |c| {
            idx[c] = try self.allocator.alloc(i32, n);
            wgt[c] = try self.allocator.alloc(f32, n);
        }
        defer inline for (0..4) |c| {
            self.allocator.free(idx[c]);
            self.allocator.free(wgt[c]);
        };

        var token: usize = 0;
        var bh: usize = 0;
        while (bh < mh) : (bh += 1) {
            var bw: usize = 0;
            while (bw < mw) : (bw += 1) {
                var ir: usize = 0;
                while (ir < merge) : (ir += 1) {
                    var ic: usize = 0;
                    while (ic < merge) : (ic += 1) {
                        const row = bh * merge + ir;
                        const col = bw * merge + ic;
                        const hf = ha.floor[row];
                        const hc = ha.ceil[row];
                        const wf = wa.floor[col];
                        const wc = wa.ceil[col];
                        const dh = ha.frac[row];
                        const dw = wa.frac[col];
                        const gi: i32 = @intCast(G);
                        idx[0][token] = hf * gi + wf;
                        idx[1][token] = hf * gi + wc;
                        idx[2][token] = hc * gi + wf;
                        idx[3][token] = hc * gi + wc;
                        wgt[0][token] = @floatCast((1.0 - dh) * (1.0 - dw));
                        wgt[1][token] = @floatCast((1.0 - dh) * dw);
                        wgt[2][token] = @floatCast(dh * (1.0 - dw));
                        wgt[3][token] = @floatCast(dh * dw);
                        token += 1;
                    }
                }
            }
        }

        const idx_shape = [_]c_int{@intCast(n)};
        const wshape = [_]c_int{ @intCast(n), 1 };
        var acc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(acc);
        var first = true;
        inline for (0..4) |c| {
            const ix = mlx.mlx_array_new_data(idx[c].ptr, &idx_shape, 1, .int32);
            defer _ = mlx.mlx_array_free(ix);
            var gathered = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gathered);
            try mlx.check(mlx.mlx_take_axis(&gathered, self.pos_embed, ix, 0, self.s)); // [N, dim] bf16
            var g32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(g32);
            try mlx.check(mlx.mlx_astype(&g32, gathered, .float32, self.s));
            const wf = mlx.mlx_array_new_data(wgt[c].ptr, &wshape, 2, .float32);
            defer _ = mlx.mlx_array_free(wf);
            var weighted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(weighted);
            try mlx.check(mlx.mlx_multiply(&weighted, g32, wf, self.s));
            if (first) {
                // astype-copy so `acc` owns an array independent of `weighted`'s defer.
                try mlx.check(mlx.mlx_astype(&acc, weighted, .float32, self.s));
                first = false;
            } else {
                var sum = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sum);
                try mlx.check(mlx.mlx_add(&sum, acc, weighted, self.s));
                _ = mlx.mlx_array_free(acc);
                acc = sum;
            }
        }
        return acc;
    }

    /// Per-row 2-D axial RoPE cos/sin [rows, 1, head_dim]: the reference rotates dims [0, hd/2)
    /// by pos_w and [hd/2, hd) by pos_h — two ggml_rope calls with the partner at +hd/4 inside
    /// each half and theta 10000^(−2i/(hd/2)) (inkling2v.cpp:20-22, mtmd-graph.cpp:631). The CLS
    /// row sits at (0,0) and patches are 1-indexed (mtmd-subcontext.cpp:898-904), so CLS rotates
    /// by nothing. Rows follow the processor's merge-block token order.
    fn buildRope(self: *Tower, grid_h: u32, grid_w: u32) !struct { cos: mlx.mlx_array, sin: mlx.mlx_array } {
        const v = self.v;
        const hd: usize = v.headDim();
        const win = hd / 2; // the half each rope call rotates
        const nfreq = win / 2; // pairs inside a half
        const merge = v.merge;
        const mh = grid_h / merge;
        const mw = grid_w / merge;
        const n: usize = grid_h * grid_w;
        const rows: usize = n + 1;

        var inv = try self.allocator.alloc(f64, nfreq);
        defer self.allocator.free(inv);
        for (0..nfreq) |k| {
            const exp = -@as(f64, @floatFromInt(2 * k)) / @as(f64, @floatFromInt(win));
            inv[k] = std.math.pow(f64, 10000.0, exp);
        }

        var cos_buf = try self.allocator.alloc(f32, rows * hd);
        defer self.allocator.free(cos_buf);
        var sin_buf = try self.allocator.alloc(f32, rows * hd);
        defer self.allocator.free(sin_buf);
        @memset(cos_buf[0..hd], 1.0); // CLS at (0,0)
        @memset(sin_buf[0..hd], 0.0);

        var row: usize = 1;
        var bh: usize = 0;
        while (bh < mh) : (bh += 1) {
            var bw: usize = 0;
            while (bw < mw) : (bw += 1) {
                var ir: usize = 0;
                while (ir < merge) : (ir += 1) {
                    var ic: usize = 0;
                    while (ic < merge) : (ic += 1) {
                        const y: f64 = @floatFromInt(bh * merge + ir + 1); // 1-indexed
                        const x: f64 = @floatFromInt(bw * merge + ic + 1);
                        const o = row * hd;
                        for (0..nfreq) |k| {
                            const aw = x * inv[k];
                            const ah = y * inv[k];
                            const cw: f32 = @floatCast(@cos(aw));
                            const sw: f32 = @floatCast(@sin(aw));
                            const ch: f32 = @floatCast(@cos(ah));
                            const sh: f32 = @floatCast(@sin(ah));
                            // First half of the window rotates by pos_w, second by pos_h; the
                            // partner dim carries +sin and the dim it rotates carries −sin, so
                            // x·cos + swap(x)·sin is ggml's per-pair rope.
                            cos_buf[o + k] = cw;
                            cos_buf[o + nfreq + k] = cw;
                            cos_buf[o + win + k] = ch;
                            cos_buf[o + win + nfreq + k] = ch;
                            sin_buf[o + k] = -sw;
                            sin_buf[o + nfreq + k] = sw;
                            sin_buf[o + win + k] = -sh;
                            sin_buf[o + win + nfreq + k] = sh;
                        }
                        row += 1;
                    }
                }
            }
        }

        const shape = [_]c_int{ @intCast(rows), 1, @intCast(hd) };
        const cos_f = mlx.mlx_array_new_data(cos_buf.ptr, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(cos_f);
        const sin_f = mlx.mlx_array_new_data(sin_buf.ptr, &shape, 3, .float32);
        defer _ = mlx.mlx_array_free(sin_f);
        var cos = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cos);
        try mlx.check(mlx.mlx_astype(&cos, cos_f, .float32, self.s));
        var sin = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sin);
        try mlx.check(mlx.mlx_astype(&sin, sin_f, .float32, self.s));
        return .{ .cos = cos, .sin = sin };
    }

    /// out = x·cos + swap(x)·sin, swap partnering dim i with i+hd/4 inside each half-window.
    fn applyRope(self: *Tower, x: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
        const v = self.v;
        const hd: c_int = @intCast(v.headDim());
        const q: c_int = @divExact(hd, 4);
        const half: c_int = @divExact(hd, 2);
        const strides = [_]c_int{ 1, 1, 1 };
        const cuts = [_]c_int{ q, 0, half + q, half };
        const swap = blk: {
            var owned: [4]mlx.mlx_array = undefined;
            inline for (0..4) |c| {
                const start = [_]c_int{ 0, 0, cuts[c] };
                const stop = [_]c_int{ rows, @intCast(v.heads), cuts[c] + q };
                owned[c] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&owned[c], x, &start, 3, &stop, 3, &strides, 3, self.s));
            }
            defer {
                for (owned) |o| _ = mlx.mlx_array_free(o);
            }
            const vec = mlx.mlx_vector_array_new_data(&owned, 4);
            defer _ = mlx.mlx_vector_array_free(vec);
            var out = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&out, vec, -1, self.s));
            break :blk out;
        };
        defer _ = mlx.mlx_array_free(swap);
        var xcos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xcos);
        try mlx.check(mlx.mlx_multiply(&xcos, x, cos, self.s));
        var rsin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rsin);
        try mlx.check(mlx.mlx_multiply(&rsin, swap, sin, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, xcos, rsin, self.s));
        return out;
    }

    /// Full bidirectional self-attention (the reference masks nothing): f32 scores over every row,
    /// softmax, context, out-proj. q and k arrive rope'd; scale is the reference's 1/√head_dim
    /// (mtmd-graph.cpp:34).
    fn attention(self: *Tower, normed: mlx.mlx_array, blk: VBlock, cos: mlx.mlx_array, sin: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
        const v = self.v;
        const heads: c_int = @intCast(v.heads);
        const hd: c_int = @intCast(v.headDim());
        const hidden: c_int = @intCast(v.dim);

        const q = try self.denseLinear(normed, blk.q_w, blk.q_b);
        defer _ = mlx.mlx_array_free(q);
        const k = try self.denseLinear(normed, blk.k_w, blk.k_b);
        defer _ = mlx.mlx_array_free(k);
        const val = try self.denseLinear(normed, blk.v_w, blk.v_b);
        defer _ = mlx.mlx_array_free(val);

        var parts: [3]mlx.mlx_array = undefined;
        const srcs = [_]mlx.mlx_array{ q, k, val };
        inline for (0..3) |j| {
            const rshape = [_]c_int{ rows, heads, hd };
            parts[j] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&parts[j], srcs[j], &rshape, 3, self.s));
        }
        defer {
            for (parts) |p| _ = mlx.mlx_array_free(p);
        }

        const q_rope = try self.applyRope(parts[0], cos, sin, rows);
        defer _ = mlx.mlx_array_free(q_rope);
        const k_rope = try self.applyRope(parts[1], cos, sin, rows);
        defer _ = mlx.mlx_array_free(k_rope);

        const to_heads = [_]c_int{ 1, 0, 2 };
        var qh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qh);
        try mlx.check(mlx.mlx_transpose_axes(&qh, q_rope, &to_heads, 3, self.s));
        var kh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kh);
        try mlx.check(mlx.mlx_transpose_axes(&kh, k_rope, &to_heads, 3, self.s));
        var vh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vh);
        try mlx.check(mlx.mlx_transpose_axes(&vh, parts[2], &to_heads, 3, self.s));

        const k_perm = [_]c_int{ 0, 2, 1 };
        var kt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kt);
        try mlx.check(mlx.mlx_transpose_axes(&kt, kh, &k_perm, 3, self.s));
        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_matmul(&scores, qh, kt, self.s));
        const scale = mlx.mlx_array_new_float(1.0 / @sqrt(@as(f32, @floatFromInt(v.headDim()))));
        defer _ = mlx.mlx_array_free(scale);
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, scores, scale, self.s));
        var probs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(probs);
        try mlx.check(mlx.mlx_softmax_axis(&probs, scaled, -1, true, self.s));
        var ctx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ctx);
        try mlx.check(mlx.mlx_matmul(&ctx, probs, vh, self.s)); // [heads, rows, hd] f32

        const back = [_]c_int{ 1, 0, 2 };
        var ctt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ctt);
        try mlx.check(mlx.mlx_transpose_axes(&ctt, ctx, &back, 3, self.s));
        const fshape = [_]c_int{ rows, hidden };
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, ctt, &fshape, 2, self.s));
        return self.denseLinear(flat, blk.o_w, blk.o_b);
    }

    /// One block: ln_1 → attention → ×ls_1 → residual → ln_2 → GELU MLP → ×ls_2 → residual.
    fn block(self: *Tower, x: mlx.mlx_array, blk: VBlock, cos: mlx.mlx_array, sin: mlx.mlx_array, rows: c_int) !mlx.mlx_array {
        const n1 = try self.norm(x, blk.ln1_w, blk.ln1_b);
        defer _ = mlx.mlx_array_free(n1);
        const att = try self.attention(n1, blk, cos, sin, rows);
        defer _ = mlx.mlx_array_free(att);
        const s1 = try self.scaleBy(att, blk.ls1);
        defer _ = mlx.mlx_array_free(s1);
        var h1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1);
        try mlx.check(mlx.mlx_add(&h1, x, s1, self.s));

        const n2 = try self.norm(h1, blk.ln2_w, blk.ln2_b);
        defer _ = mlx.mlx_array_free(n2);
        const fc = try self.denseLinear(n2, blk.fc_w, blk.fc_b);
        defer _ = mlx.mlx_array_free(fc);
        const act = try self.geluExact(fc);
        defer _ = mlx.mlx_array_free(act);
        const cp = try self.denseLinear(act, blk.cp_w, blk.cp_b);
        defer _ = mlx.mlx_array_free(cp);
        const s2 = try self.scaleBy(cp, blk.ls2);
        defer _ = mlx.mlx_array_free(s2);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, h1, s2, self.s));
        return out;
    }

    /// Encode one image. `patches` is the processor's pixel_values [N, feat] in merge-block token
    /// order (feature [C, tps, py, px], or [C, py, px] for a direct call); returns
    /// [1, N/merge², text_dim] — one row per merged2×2 cell, in merged-raster (= prompt) order.
    pub fn forward(self: *Tower, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        const v = self.v;
        const merge: c_int = @intCast(v.merge);
        const merge2 = merge * merge;
        const n: c_int = @intCast(grid_h * grid_w);
        if (n <= 0 or @rem(n, merge2) != 0) return error.InvalidVisionGrid;
        const hidden: c_int = @intCast(v.dim);
        const rows: c_int = n + 1;

        var src = patches;
        var src_owned = false;
        if (mlx.mlx_array_dtype(src) != .float32) {
            src = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&src, patches, .float32, self.s));
            src_owned = true;
        }
        defer {
            if (src_owned) _ = mlx.mlx_array_free(src);
        }

        const p = try self.patchify(src, n);
        defer _ = mlx.mlx_array_free(p);

        var x = try self.denseLinear(p, self.patch_w, null);
        errdefer _ = mlx.mlx_array_free(x);
        {
            // The reference resizes the position table to the actual grid in-graph
            // (resize_position_embeddings, BILINEAR); this emits it in token order.
            const pos = try self.posEmbed(grid_h, grid_w);
            defer _ = mlx.mlx_array_free(pos);
            // No defer on `added`: it becomes `x`, whose errdefer trail owns it from here.
            var added = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&added, x, pos, self.s));
            _ = mlx.mlx_array_free(x);
            x = added;
        }

        // CLS = class + cls_position embeddings, ahead of the patch rows (inkling2v.cpp:16-17).
        {
            var c1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c1);
            try mlx.check(mlx.mlx_astype(&c1, self.class_emb, .float32, self.s));
            var c2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c2);
            try mlx.check(mlx.mlx_astype(&c2, self.cls_pos_emb, .float32, self.s));
            var sum = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sum);
            try mlx.check(mlx.mlx_add(&sum, c1, c2, self.s));
            const cshape = [_]c_int{ 1, hidden };
            var cls = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cls);
            try mlx.check(mlx.mlx_reshape(&cls, sum, &cshape, 2, self.s));
            const pair = [_]mlx.mlx_array{ cls, x };
            const vec = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var seq = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_concatenate_axis(&seq, vec, 0, self.s));
            _ = mlx.mlx_array_free(x);
            x = seq;
        }

        // ln_pre over the concatenated sequence (build_vit's pre-layernorm, inkling2v.cpp:23 →
        // mtmd-graph.cpp:135-139): the pack has no post-ln.
        {
            const pre = try self.norm(x, self.ln_pre_w, self.ln_pre_b);
            _ = mlx.mlx_array_free(x);
            x = pre;
        }

        const rope = try self.buildRope(grid_h, grid_w);
        defer _ = mlx.mlx_array_free(rope.cos);
        defer _ = mlx.mlx_array_free(rope.sin);

        for (self.blocks) |blk| {
            const nx = try self.block(x, blk, rope.cos, rope.sin, rows);
            _ = mlx.mlx_array_free(x);
            x = nx;
            if (self.eval_per_block) try mlx.check(mlx.mlx_array_eval(x));
        }

        // Drop the CLS row.
        {
            const start = [_]c_int{ 1, 0 };
            const stop = [_]c_int{ rows, hidden };
            const strides = [_]c_int{ 1, 1 };
            // No defer on `patches_only`: it becomes `x`, whose errdefer trail owns it.
            var patches_only = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&patches_only, x, &start, 2, &stop, 2, &strides, 2, self.s));
            _ = mlx.mlx_array_free(x);
            x = patches_only;
        }

        // Patch merge: consecutive merge² rows ARE one 2×2 block in the processor's merge-block
        // order, so the plain reshape is the reference's patch_merge_permute — same feature
        // layout (sub-patch, then channel) and same merged-raster row order.
        const n_merged = @divExact(n, merge2);
        {
            const mshape = [_]c_int{ n_merged, hidden * merge2 };
            var merged = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&merged, x, &mshape, 2, self.s));
            _ = mlx.mlx_array_free(x);
            x = merged;
        }

        // Projector: proj_in → exact GELU → proj_out (projector_bias=false → no biases).
        {
            const mid = try self.denseLinear(x, self.proj_in_w, null);
            _ = mlx.mlx_array_free(x);
            x = mid;
        }
        {
            const act = try self.geluExact(x);
            _ = mlx.mlx_array_free(x);
            x = act;
        }
        {
            const mid = try self.denseLinear(x, self.proj_out_w, null);
            _ = mlx.mlx_array_free(x);
            x = mid;
        }
        const out_hidden: c_int = @intCast(v.text_dim);
        const oshape = [_]c_int{ 1, n_merged, out_hidden };
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, x, &oshape, 3, self.s));
        _ = mlx.mlx_array_free(x);
        x = .{ .ctx = null };
        if (self.eval_per_block) try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }
};
