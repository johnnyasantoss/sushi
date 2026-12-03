//! Inkling-2-Mini's own config parse: the loop core, relative-position log scaling, short-convolution windows,
//! attention-residual blocks, routed experts with softcaps, and the optional MTP (Markov drafter) and PE-vision
//! sections. This file stays free of `model.zig`: `ModelConfig` stores a `Config` (`arch/config.zig` OwnConfig),
//! so an import here would cycle.
const std = @import("std");
const log = @import("../log.zig");
const fixtures = @import("inkling2_fixtures.zig");
const testing = std.testing;

pub const max_layers = 64;
pub const max_targets = 8;
pub const max_expanded = 128;

fn refuse(comptime fmt: []const u8, args: anytype) error{UnsupportedInkling2Config} {
    log.err("inkling2_loop: " ++ fmt ++ "\n", args);
    return error.UnsupportedInkling2Config;
}

fn field(obj: std.json.ObjectMap, key: []const u8) ?std.json.Value {
    const v = obj.get(key) orelse return null;
    return if (v == .null) null else v;
}

fn uint(comptime T: type, obj: std.json.ObjectMap, key: []const u8) !T {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .integer) return refuse("{s} is not an integer", .{key});
    return std.math.cast(T, v.integer) orelse refuse("{s} is out of range", .{key});
}

fn num(obj: std.json.ObjectMap, key: []const u8) !f64 {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => refuse("{s} is not a number", .{key}),
    };
}

fn boolean(obj: std.json.ObjectMap, key: []const u8) !bool {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .bool) return refuse("{s} is not a boolean", .{key});
    return v.bool;
}

fn str(obj: std.json.ObjectMap, key: []const u8) ![]const u8 {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .string) return refuse("{s} is not a string", .{key});
    return v.string;
}

fn intList(obj: std.json.ObjectMap, key: []const u8) ![]const std.json.Value {
    const v = field(obj, key) orelse return refuse("missing {s}", .{key});
    if (v != .array) return refuse("{s} is not a list", .{key});
    return v.array.items;
}

fn layerMask(obj: std.json.ObjectMap, key: []const u8, layers: u32) !u64 {
    if (layers > max_layers) return refuse("{d} layers exceeds the {d}-bit mask", .{ layers, max_layers });
    var mask: u64 = 0;
    for (try intList(obj, key)) |v| {
        if (v != .integer or v.integer < 0 or v.integer >= layers) return refuse("{s} names a layer outside the {d} backbone layers", .{ key, layers });
        mask |= @as(u64, 1) << @intCast(v.integer);
    }
    return mask;
}

pub const Config = struct {
    pub const Loop = struct {
        core_start: u32,
        core_end: u32,
        passes: u32,
        gate_rank: u32,
    };

    /// The MTP drafter head type the checkpoint declares; only the RNN-hidden form is served.
    pub const MarkovHead = enum { rnn_hidden };

    /// The pack's EXL3 quantization stamp; a BF16 source declares nothing.
    pub const QuantFormat = enum { none, inkling2_mini_exl3_v1 };

    pub const Mtp = struct {
        layers: u32,
        dim: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        inter: u32,
        window: u32,
        block: u32,
        markov_rank: u32,
        rope_theta: f32,
        markov_head: MarkovHead,
        local_mask: u64,
        targets: [max_targets]u32 = @splat(0),
        n_targets: u32 = 0,

        pub fn isLocal(self: Mtp, layer: usize) bool {
            return self.local_mask & (@as(u64, 1) << @intCast(layer)) != 0;
        }
    };

    pub const Vision = struct {
        dim: u32,
        layers: u32,
        heads: u32,
        inter: u32,
        proj_dim: u32,
        patch: u32,
        temporal: u32,
        merge: u32,
        posemb_grid: u32,
        text_dim: u32,
        eps: f32,
        bias: bool,

        pub fn headDim(self: Vision) u32 {
            return self.dim / self.heads;
        }
    };

    layers: u32,
    dim: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    d_rel: u32,
    rel_extent: u32,
    log_floor: u32,
    log_alpha: f32,
    q_clip: f32,
    rel_clip: f32,
    value_norm_no_gamma: bool,
    sconv_kernel: u32,
    window: u32,
    res_block: u32,
    res_norm: bool,
    softcap: f32,
    unpadded_vocab: u32,
    max_pos: u32,
    local_mask: u64,
    experts: u32,
    top_k: u32,
    expert_inter: u32,
    gate_softcap: f32,
    up_softcap: f32,
    route_scale: f32,
    route_bias: bool,
    quant_bits: u32 = 0,
    quant_format: QuantFormat = .none,
    /// The convert step's trunk stamp (`quantization {mode:"affine", bits, group_size}`):
    /// the loader dequantizes the `(weight, scales, biases)` triples with it before any
    /// bind. 0 = the pack stores plain weights (the EXL3 pack, a BF16 source).
    trunk_bits: u32 = 0,
    trunk_group: u32 = 0,
    loop: Loop,
    mtp: ?Mtp = null,
    vision: ?Vision = null,

    /// Layers whose attention is bounded to the sliding window; the rest attend over the full prefix.
    pub fn isLocal(self: *const Config, layer: usize) bool {
        return self.local_mask & (@as(u64, 1) << @intCast(layer)) != 0;
    }

    pub fn isFull(self: *const Config, layer: usize) bool {
        return !self.isLocal(layer);
    }

    /// Loop layers run once per pass: 0..core_start keep its index, the core repeats, and the tail
    /// shifts up by the extra passes. `step` is an index into the expanded sequence. The core is
    /// half-open [core_start, core_end) exactly as the reference reads it (llama-hparams.h:
    /// "[loop_core_start, loop_core_end) run loop_n_pass times"; the pack carries controllers for
    /// core_end - core_start layers and 2*(core_end - core_start) cross-pass query rows).
    pub fn realLayer(self: *const Config, step: usize) usize {
        const s: usize = self.loop.core_start;
        const e: usize = self.loop.core_end;
        const core_len = e - s;
        if (step < s) return step;
        if (step < s + core_len * self.loop.passes) return s + (step - s) % core_len;
        return step - core_len * (self.loop.passes - 1);
    }

    pub fn coreLen(self: *const Config) u32 {
        return self.loop.core_end - self.loop.core_start;
    }

    pub fn expandedDepth(self: *const Config) u32 {
        const suffix = self.layers - self.loop.core_end;
        return self.loop.core_start + self.coreLen() * self.loop.passes + suffix;
    }

    pub fn passOf(self: *const Config, step: usize) u32 {
        const s: usize = self.loop.core_start;
        if (step < s) return 0;
        const core_len = self.coreLen();
        if (step >= s + core_len * self.loop.passes) return 0;
        return @intCast((step - s) / core_len + 1);
    }
};

fn parseLoop(obj: std.json.ObjectMap, layers: u32) !Config.Loop {
    const loop_obj = field(obj, "loop_config") orelse return refuse("missing loop_config", .{});
    if (loop_obj != .object) return refuse("loop_config is not an object", .{});
    const l = loop_obj.object;
    if (try boolean(l, "is_varloop")) return refuse("is_varloop is not served", .{});
    const loop: Config.Loop = .{
        .core_start = try uint(u32, l, "core_start"),
        .core_end = try uint(u32, l, "core_end"),
        .passes = try uint(u32, l, "num_passes"),
        .gate_rank = try uint(u32, l, "gate_rank"),
    };
    // `core_end > layers` only: the encoder's staged single-layer source carries the
    // degenerate 1..1 core (encoder/layer_stage `patchedSourceConfig`), which parses at
    // `core_end == layers`; a core past the stack is still refused.
    if (loop.core_start == 0 or loop.core_end < loop.core_start or loop.core_end > layers or loop.passes == 0 or loop.gate_rank == 0)
        return refuse("loop core {d}..{d} x {d} passes, rank {d} over {d} layers", .{ loop.core_start, loop.core_end, loop.passes, loop.gate_rank, layers });
    return loop;
}

fn parseMtp(obj: std.json.ObjectMap, c: *const Config) !?Config.Mtp {
    const m_obj = field(obj, "mtp_config") orelse return null;
    if (m_obj != .object) return refuse("mtp_config is not an object", .{});
    const m = m_obj.object;
    if (try boolean(m, "q_bias") or try boolean(m, "o_bias")) return refuse("MTP attention biases are not served", .{});
    const head_type = try str(m, "markov_head_type");
    if (!std.mem.eql(u8, head_type, @tagName(Config.MarkovHead.rnn_hidden))) return refuse("markov head type {s}", .{head_type});
    var mtp: Config.Mtp = .{
        .layers = try uint(u32, m, "num_hidden_layers"),
        .dim = try uint(u32, m, "hidden_size"),
        .heads = try uint(u32, m, "num_attention_heads"),
        .kv_heads = try uint(u32, m, "num_key_value_heads"),
        .head_dim = try uint(u32, m, "head_dim"),
        .inter = try uint(u32, m, "intermediate_size"),
        .window = try uint(u32, m, "sliding_window_size"),
        .block = try uint(u32, m, "block_size"),
        .markov_rank = try uint(u32, m, "markov_rank"),
        .rope_theta = @floatCast(try num(m, "rope_theta")),
        .markov_head = .rnn_hidden,
        .local_mask = try layerMask(m, "local_layer_ids", try uint(u32, m, "num_hidden_layers")),
    };
    if (mtp.layers == 0 or mtp.heads == 0 or mtp.heads % mtp.kv_heads != 0 or mtp.block == 0 or mtp.markov_rank == 0)
        return refuse("MTP geometry ({d} layers, {d}x{d} heads, block {d}, rank {d})", .{ mtp.layers, mtp.heads, mtp.kv_heads, mtp.block, mtp.markov_rank });
    const targets = try intList(m, "target_layer_ids");
    if (targets.len == 0 or targets.len > max_targets) return refuse("{d} MTP target layers", .{targets.len});
    const depth = c.expandedDepth();
    if (depth > max_expanded) return refuse("{d} expanded depth exceeds the {d} cache rows", .{ depth, max_expanded });
    for (targets, 0..) |v, i| {
        // `depth` visits are indexed 0..depth-1; the pack's last target names the state AFTER the
        // final visit (one past the end), so `depth` itself is accepted.
        if (v != .integer or v.integer < 0 or v.integer > depth) return refuse("target_layer_ids[{d}] is not a loop-expanded layer", .{i});
        mtp.targets[i] = @intCast(v.integer);
    }
    mtp.n_targets = @intCast(targets.len);
    return mtp;
}

fn parseVision(obj: std.json.ObjectMap) !?Config.Vision {
    const v_obj = field(obj, "vision_config") orelse return null;
    if (v_obj != .object) return refuse("vision_config is not an object", .{});
    const v = v_obj.object;
    const dim = try uint(u32, v, "hidden_size");
    const heads = try uint(u32, v, "num_attention_heads");
    const ratio = try num(v, "mlp_ratio");
    if (dim == 0 or heads == 0 or dim % heads != 0 or ratio != @floor(ratio) or ratio <= 0)
        return refuse("vision geometry (hidden {d}, {d} heads, mlp ratio {d})", .{ dim, heads, ratio });
    return .{
        .dim = dim,
        .layers = try uint(u32, v, "num_hidden_layers"),
        .heads = heads,
        .inter = @intFromFloat(ratio * @as(f64, @floatFromInt(dim))),
        .proj_dim = try uint(u32, v, "projection_hidden_dim"),
        .patch = try uint(u32, v, "native_patch_size"),
        .temporal = try uint(u32, v, "temporal_patch_size"),
        .merge = try uint(u32, v, "adapter_merge_size"),
        .posemb_grid = try uint(u32, v, "posemb_grid_size"),
        .text_dim = try uint(u32, v, "text_hidden_size"),
        .eps = @floatCast(try num(v, "layer_norm_eps")),
        .bias = try boolean(v, "projector_bias"),
    };
}

/// `text` is `text_config`, `root` the file's top level.
pub fn parse(text: std.json.ObjectMap, root: std.json.ObjectMap) !Config {
    const layers = try uint(u32, text, "num_hidden_layers");
    const dim = try uint(u32, text, "hidden_size");
    const heads = try uint(u32, text, "num_attention_heads");
    const kv_heads = try uint(u32, text, "num_key_value_heads");
    const head_dim = try uint(u32, text, "head_dim");
    if (heads == 0 or kv_heads == 0 or heads % kv_heads != 0)
        return refuse("{d} query heads over {d} kv heads", .{ heads, kv_heads });
    if (try boolean(text, "q_bias") or try boolean(text, "o_bias"))
        return refuse("attention biases are not served", .{});
    const swa_dim = if (field(text, "swa_head_dim") != null) try uint(u32, text, "swa_head_dim") else head_dim;
    const swa_heads = if (field(text, "swa_num_attention_heads") != null) try uint(u32, text, "swa_num_attention_heads") else heads;
    const swa_kv = if (field(text, "swa_num_key_value_heads") != null) try uint(u32, text, "swa_num_key_value_heads") else kv_heads;
    if (swa_dim != head_dim or swa_heads != heads or swa_kv != kv_heads)
        return refuse("local attention shape {d}/{d}/{d} differs from the global {d}/{d}/{d}", .{ swa_heads, swa_kv, swa_dim, heads, kv_heads, head_dim });
    const shared = if (field(text, "n_shared_experts") != null) try uint(u32, text, "n_shared_experts") else 0;
    if (shared != 0) return refuse("{d} shared experts are not served", .{shared});

    var c: Config = .{
        .layers = layers,
        .dim = dim,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .d_rel = try uint(u32, text, "d_rel"),
        .rel_extent = try uint(u32, text, "rel_extent"),
        .log_floor = try uint(u32, text, "log_scaling_n_floor"),
        .log_alpha = @floatCast(try num(text, "log_scaling_alpha")),
        .q_clip = @floatCast(try num(text, "qk_l2_clip_threshold")),
        .rel_clip = @floatCast(try num(text, "rel_l2_clip_threshold")),
        .value_norm_no_gamma = try boolean(text, "use_value_norm_no_gamma"),
        .sconv_kernel = try uint(u32, text, "sconv_kernel_size"),
        .window = try uint(u32, text, "sliding_window_size"),
        .res_block = try uint(u32, text, "n_layers_per_attn_res_block"),
        .res_norm = try boolean(text, "attn_res_normalize_values"),
        .softcap = @floatCast(try num(text, "final_logit_softcapping")),
        .unpadded_vocab = try uint(u32, text, "unpadded_vocab_size"),
        .max_pos = try uint(u32, text, "model_max_length"),
        .local_mask = try layerMask(text, "local_layer_ids", layers),
        .experts = try uint(u32, text, "n_routed_experts"),
        .top_k = try uint(u32, text, "num_experts_per_tok"),
        .expert_inter = try uint(u32, text, "intermediate_size"),
        .gate_softcap = @floatCast(try num(text, "mlp_gate_softcap")),
        .up_softcap = @floatCast(try num(text, "mlp_up_softcap")),
        .route_scale = @floatCast(try num(text, "route_scale")),
        .route_bias = try boolean(text, "use_gate_bias"),
        .loop = try parseLoop(text, layers),
    };
    if (c.experts == 0 or c.top_k == 0 or c.top_k > c.experts or c.expert_inter == 0)
        return refuse("MoE geometry ({d} experts, top-k {d}, inter {d})", .{ c.experts, c.top_k, c.expert_inter });
    if (c.sconv_kernel == 0 or c.window == 0 or c.res_block == 0 or c.log_floor == 0 or c.log_alpha <= 0)
        return refuse("kernel {d}, window {d}, block {d}, log floor {d}, alpha {d}", .{ c.sconv_kernel, c.window, c.res_block, c.log_floor, c.log_alpha });
    if (c.d_rel == 0 or c.d_rel % 2 != 0 or c.rel_extent == 0 or c.unpadded_vocab == 0)
        return refuse("rel channels {d}, extent {d}, vocab {d}", .{ c.d_rel, c.rel_extent, c.unpadded_vocab });

    if (root.get("quantization_config")) |q_val| {
        if (q_val == .object) {
            const q = q_val.object;
            const method = try str(q, "quant_method");
            if (!std.mem.eql(u8, method, "exl3")) return refuse("quant method {s}", .{method});
            // `bits` (the 4bpw pack) or `bits_per_weight` (a mixed-rate conversion's fractional
            // nominal, 2.4931 over its k2/k3 histogram): read either and round to the nearest
            // whole bit. quant_bits here is a billing gate and a label, not a decode width — the
            // EXL3 rate rides expert_quant_rate and each trellis' own shape.
            const width = if (field(q, "bits") != null)
                try num(q, "bits")
            else if (field(q, "bits_per_weight") != null)
                try num(q, "bits_per_weight")
            else
                return refuse("missing bits or bits_per_weight", .{});
            if (width < 0.5 or width > 8) return refuse("exl3 {d} bits", .{width});
            c.quant_bits = @intFromFloat(@round(width));
            const format = try str(q, "format");
            if (!std.mem.eql(u8, format, "inkling2-mini-exl3-v1")) return refuse("exl3 format {s}", .{format});
            c.quant_format = .inkling2_mini_exl3_v1;
        }
    }
    // The convert step's trunk stamp: `quantization {mode:"affine", bits, group_size}`
    // over the `(weight, scales, biases)` triples the trunk shards carry; the loader
    // dequantizes them with it. Absent (the EXL3 pack, a BF16 source) the defaults stay 0.
    if (root.get("quantization")) |aq| {
        if (aq == .object) {
            const mode = aq.object.get("mode");
            if (mode) |m| if (m == .string and std.mem.eql(u8, m.string, "affine")) {
                const bits = aq.object.get("bits") orelse return refuse("affine quantization without bits", .{});
                const group = aq.object.get("group_size") orelse return refuse("affine quantization without group_size", .{});
                if (bits != .integer or bits.integer <= 0 or bits.integer > 8) return refuse("trunk affine bits", .{});
                if (group != .integer or group.integer <= 0) return refuse("trunk affine group_size", .{});
                c.trunk_bits = @intCast(bits.integer);
                c.trunk_group = @intCast(group.integer);
            };
        }
    }
    c.mtp = try parseMtp(root, &c);
    c.vision = try parseVision(root);
    return c;
}

/// The Inkling part of the parse, onto the shared `ModelConfig` (taken as `anytype`: this file stays free of `model.zig`).
pub fn parseFamily(config: anytype, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    const c = try parse(cfg_obj, root);
    config.model_type = "inkling2_loop";
    config.weight_prefix = "model.llm";
    config.hidden_act = .silu;
    // HF RMSNorm stores plain gamma; revisit only if a source checkpoint proves zero-centered norms.
    config.norm_has_offset = false;
    config.has_final_norm = true;
    config.has_pre_ff_norm = true;
    config.has_qk_norm = false;
    config.scale_embeddings = false;
    config.num_experts = c.experts;
    config.num_experts_per_tok = c.top_k;
    config.moe_intermediate_size = c.expert_inter;
    config.first_k_dense_replace = 0;
    // Routed experts (step 6): sigmoid scores with the gate bias on SELECTION only, renormalized
    // over the picked experts and scaled by `route_scale` — the fused `.sigmoid_bias` router's
    // contract. The banks ride their own `exl3-layer-*` shards this arch stacks into `switch_mlp`
    // itself, so the layout and codebook are stamped here rather than probed from a directory the
    // shared reader does not walk. Rate n=64, window w16, no codebook table and pack-major tiles
    // are already these fields' defaults; `num_experts`/`num_experts_per_tok`/
    // `moe_intermediate_size`/`first_k_dense_replace` above make `isMoe()` true and carry the
    // geometry the binder's `GroupLayout` probe reads.
    config.expert_layout = .exl3_k4;
    config.expert_quant_codebook = .mcg;
    config.moe_sigmoid_router = true;
    config.moe_route_norm = true;
    config.router_scaling_factor = c.route_scale;
    config.has_sliding_window = true;
    config.sliding_window = c.window;
    config.max_position_embeddings = c.max_pos;
    config.has_explicit_layer_types = true;
    // The cache, the ring and every mask index the LOOP-EXPANDED visits: 48 steps over 24 bound layers.
    const depth = c.expandedDepth();
    config.num_hidden_layers = depth;
    for (0..depth) |v| config.layer_is_global[v] = c.isFull(c.realLayer(v));
    config.quant_bits = c.quant_bits;
    // `mtp_layers` is what the shared machinery (billing, the head's depth caps) keys a
    // served head on; the tower claims only when the pack ships `vision_config`.
    config.mtp_layers = if (c.mtp) |m| m.layers else 0;
    config.has_vision = c.vision != null;
    if (c.vision) |v| {
        // The pad the template renders for one image part (`<|unused_200054|>` =
        // processor_config.image_token): the pack's config.json carries no key for it.
        config.image_token_id = 200054;
        // The shared ViT geometry the encode bills and fit checks read
        // (request_media.visionEncodeBill, server.towerFitFault key off
        // qv_heads/qv_patch/qv_out_hidden), stamped from vision_config like dsv41/glm5/qwen do.
        config.qv_depth = v.layers;
        config.qv_hidden = v.dim;
        config.qv_heads = v.heads;
        config.qv_head_dim = v.headDim();
        config.qv_intermediate = v.inter;
        config.qv_out_hidden = v.text_dim;
        config.qv_patch = v.patch;
        config.qv_temporal_patch = v.temporal;
        config.qv_merge = v.merge;
    }
    config.inkling2 = c;
}

test "the pack config parses to the geometry the engine will serve" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), fixtures.config, .{});
    const c = try parse(parsed.value.object.get("text_config").?.object, parsed.value.object);
    try testing.expectEqual(@as(u32, 24), c.layers);
    try testing.expectEqual(@as(u32, 2304), c.dim);
    try testing.expectEqual(@as(u32, 24), c.heads);
    try testing.expectEqual(@as(u32, 8), c.kv_heads);
    try testing.expectEqual(@as(u32, 128), c.head_dim);
    try testing.expectEqual(@as(u32, 16), c.d_rel);
    try testing.expectEqual(@as(u32, 1024), c.rel_extent);
    try testing.expectEqual(@as(u32, 8192), c.log_floor);
    try testing.expectEqual(@as(u32, 4), c.sconv_kernel);
    try testing.expectEqual(@as(u32, 1024), c.window);
    try testing.expectEqual(@as(u32, 6), c.res_block);
    try testing.expectEqual(@as(u32, 200058), c.unpadded_vocab);
    try testing.expectEqual(@as(u32, 128), c.experts);
    try testing.expectEqual(@as(u32, 8), c.top_k);
    try testing.expectEqual(@as(u32, 1152), c.expert_inter);
    try testing.expect(c.route_bias);
    try testing.expect(c.value_norm_no_gamma);
    try testing.expect(c.res_norm);
    try testing.expectEqual(@as(u32, 4), c.quant_bits);
    try testing.expectEqual(Config.QuantFormat.inkling2_mini_exl3_v1, c.quant_format);
    try testing.expectEqual(@as(u32, 6), c.loop.core_start);
    try testing.expectEqual(@as(u32, 18), c.loop.core_end);
    try testing.expectEqual(@as(u32, 3), c.loop.passes);
    try testing.expectEqual(@as(u32, 64), c.loop.gate_rank);
    try testing.expectEqual(@as(u32, 48), c.expandedDepth());
    for ([_]usize{ 5, 11, 17, 23 }) |full| try testing.expect(c.isFull(full));
    for ([_]usize{ 0, 1, 4, 6, 22 }) |local| try testing.expect(c.isLocal(local));
    // Loop expansion: prefix keeps its index, the core (half-open [6,18)) repeats 3x, the tail
    // (18..23) shifts up by the two extra passes — 48 visits over 24 physical layers.
    try testing.expectEqual(@as(usize, 5), c.realLayer(5));
    try testing.expectEqual(@as(usize, 6), c.realLayer(6));
    try testing.expectEqual(@as(usize, 11), c.realLayer(23));
    try testing.expectEqual(@as(u32, 2), c.passOf(23));
    try testing.expectEqual(@as(u32, 3), c.passOf(41));
    try testing.expectEqual(@as(usize, 17), c.realLayer(41));
    try testing.expectEqual(@as(usize, 18), c.realLayer(42));
    try testing.expectEqual(@as(usize, 23), c.realLayer(47));
}

test "the pack config names an MTP drafter and a PE vision tower" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), fixtures.config, .{});
    const c = try parse(parsed.value.object.get("text_config").?.object, parsed.value.object);
    const m = c.mtp.?;
    try testing.expectEqual(@as(u32, 3), m.layers);
    try testing.expectEqual(@as(u32, 8), m.block);
    try testing.expectEqual(@as(u32, 256), m.markov_rank);
    try testing.expectEqual(@as(u32, 4), m.n_targets);
    try testing.expectEqualSlices(u32, &.{ 5, 23, 41, 48 }, m.targets[0..m.n_targets]);
    try testing.expect(m.isLocal(0) and m.isLocal(2) and !m.isLocal(1));
    const v = c.vision.?;
    try testing.expectEqual(@as(u32, 1024), v.dim);
    try testing.expectEqual(@as(u32, 23), v.layers);
    try testing.expectEqual(@as(u32, 64), v.headDim());
    try testing.expectEqual(@as(u32, 4096), v.inter);
    try testing.expectEqual(@as(u32, 4096), v.proj_dim);
    try testing.expectEqual(@as(u32, 20), v.patch);
    try testing.expectEqual(@as(u32, 32), v.posemb_grid);
    try testing.expect(!v.bias);
}

test "a varloop model and a stray quant format are refused by name" {
    const varloop = std.mem.replaceOwned(u8, testing.allocator, fixtures.config, "\"is_varloop\": false", "\"is_varloop\": true") catch unreachable;
    defer testing.allocator.free(varloop);
    try testing.expectError(error.UnsupportedInkling2Config, parseJsonConfig(varloop));

    const format = std.mem.replaceOwned(u8, testing.allocator, fixtures.config, "inkling2-mini-exl3-v1", "some-other-v1") catch unreachable;
    defer testing.allocator.free(format);
    try testing.expectError(error.UnsupportedInkling2Config, parseJsonConfig(format));
}

test "a bits_per_weight-only stamp parses rounded, and a missing or out-of-range width is refused" {
    // The mixed-rate conversion (grant-ai/Inkling-2-Mini-EXL3) stamps only
    // `bits_per_weight: 2.4931`; the width folds to the nearest whole bit and the
    // format stamp still opens the EXL3 bank stacking gate.
    const bpw = std.mem.replaceOwned(u8, testing.allocator, fixtures.config, "\"bits\": 4.0", "\"bits_per_weight\": 2.4931") catch unreachable;
    defer testing.allocator.free(bpw);
    const c = try parseJsonConfig(bpw);
    try testing.expectEqual(@as(u32, 2), c.quant_bits);
    try testing.expectEqual(Config.QuantFormat.inkling2_mini_exl3_v1, c.quant_format);

    // Neither width key present is still a malformed stamp.
    const absent = std.mem.replaceOwned(u8, testing.allocator, fixtures.config, "\"bits\": 4.0", "\"nominal_bits\": 4.0") catch unreachable;
    defer testing.allocator.free(absent);
    try testing.expectError(error.UnsupportedInkling2Config, parseJsonConfig(absent));

    // A width outside the served band refuses, fraction or not.
    const wide = std.mem.replaceOwned(u8, testing.allocator, fixtures.config, "\"bits\": 4.0", "\"bits_per_weight\": 9.5") catch unreachable;
    defer testing.allocator.free(wide);
    try testing.expectError(error.UnsupportedInkling2Config, parseJsonConfig(wide));
}

fn parseJsonConfig(text: []const u8) !Config {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena.allocator(), text, .{});
    return parse(parsed.value.object.get("text_config").?.object, parsed.value.object);
}
