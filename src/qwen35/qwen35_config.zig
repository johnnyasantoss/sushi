//! The dense Qwen3.8-27B part of the config parse: standard norms, gated full attention, GDN dims from the
//! generic fields, no hyper-connections / PLE / QSA / n-gram. The BF16 source is dense (no `num_experts`);
//! a converted pack declares `num_experts: 1` so every layer routes through its single EXL3 bank.
const std = @import("std");
const model_mod = @import("../model.zig");
const ModelConfig = model_mod.ModelConfig;
const fixtures = @import("qwen35_fixtures.zig");
const testing = std.testing;

pub fn parseFamily(config: *ModelConfig, root: std.json.ObjectMap, cfg_obj: std.json.ObjectMap) !void {
    _ = root;
    config.model_type = "qwen3_5";
    config.weight_prefix = "language_model.model";
    config.has_qk_norm = true;
    config.hidden_act = .silu;
    config.has_sliding_window = false;
    config.scale_embeddings = false;
    // Standard RMSNorm (1 + w) and a final norm: the generic trunk defaults, stated so no qwen4 fold leaks in.
    config.norm_has_offset = true;
    config.has_final_norm = true;
    config.has_pre_ff_norm = true;
    // None of the three Flash-Next blocks around the qwen3_5 trunk.
    config.hc_count = 0;
    config.ple_layer_idx = -1;
    config.indexer_n_heads = 0;
    config.indexer_budget = 0;
    config.ngram_size = 0;
    // Phase 1 is text-only: the tower ships retained bf16 in a pack but is not served yet.
    config.has_vision = false;
    config.qwen_vision = false;

    config.kda_sigmoid_out_gate = false;
    if (cfg_obj.get("output_gate_type")) |v| {
        if (v == .string) config.kda_sigmoid_out_gate = std.mem.eql(u8, v.string, "sigmoid");
    }
    if (cfg_obj.get("rope_parameters")) |rp_val| {
        if (rp_val == .object) {
            const rp = rp_val.object;
            if (rp.get("rope_type")) |rt| {
                if (rt == .string and !std.mem.eql(u8, rt.string, "default")) return error.UnsupportedQwen35Rope;
            }
            if (rp.get("mrope_section")) |v| {
                if (v == .array and v.array.items.len == 3) {
                    for (v.array.items, 0..) |item, i| {
                        if (item != .integer or item.integer < 0) return error.InvalidQwen35ConfigField;
                        config.mrope_section[i] = @intCast(item.integer);
                    }
                }
            }
            if (rp.get("mrope_interleaved")) |v| {
                if (v == .bool) config.mrope_interleaved = v.bool;
            }
        }
    }
    try validateQwen35Config(config);
}

/// Range-check every bound the qwen3_5 forward divides by or indexes with.
pub fn validateQwen35Config(config: *const ModelConfig) !void {
    if (config.hidden_size == 0 or config.head_dim == 0 or config.num_attention_heads == 0 or
        config.num_key_value_heads == 0 or config.num_attention_heads % config.num_key_value_heads != 0 or
        config.full_attention_interval == 0)
    {
        return error.InvalidQwen35Geometry;
    }
    if (config.linear_num_key_heads == 0 or config.linear_num_value_heads == 0 or
        config.linear_key_head_dim == 0 or config.linear_value_head_dim == 0 or
        config.linear_num_value_heads % config.linear_num_key_heads != 0)
    {
        return error.InvalidQwen35Geometry;
    }
    if (config.num_experts > 0) {
        if (config.num_experts_per_tok == 0 or config.num_experts_per_tok > config.num_experts or
            config.moe_intermediate_size == 0)
        {
            return error.InvalidQwen35Geometry;
        }
    }
}

/// Qwen's own recommendation for the family.
pub fn samplingDefaults(config: *ModelConfig) void {
    if (config.gen_top_k == null) config.gen_top_k = 20;
    if (config.gen_top_p == null) config.gen_top_p = 0.95;
}

test "the dense source config parses to the qwen3_5 trunk rules" {
    var config = try model_mod.parseConfigFromJson(testing.allocator, fixtures.shipped);
    defer config.deinit(testing.allocator);
    try testing.expectEqualStrings("qwen3_5", config.model_type);
    try testing.expectEqualStrings("language_model.model", config.weight_prefix);
    try testing.expectEqual(@as(u32, 5120), config.hidden_size);
    try testing.expectEqual(@as(u32, 64), config.num_hidden_layers);
    try testing.expectEqual(@as(u32, 24), config.num_attention_heads);
    try testing.expectEqual(@as(u32, 4), config.num_key_value_heads);
    try testing.expectEqual(@as(u32, 256), config.head_dim);
    try testing.expectEqual(@as(u32, 4), config.full_attention_interval);
    try testing.expectEqual(@as(u32, 16), config.linear_num_key_heads);
    try testing.expectEqual(@as(u32, 48), config.linear_num_value_heads);
    try testing.expectEqual(@as(u32, 4), config.linear_conv_kernel_dim);
    try testing.expect(config.attn_output_gate);
    try testing.expect(!config.kda_sigmoid_out_gate); // swish
    try testing.expect(config.norm_has_offset);
    try testing.expect(config.has_final_norm);
    try testing.expect(config.has_qk_norm);
    try testing.expectEqual(@as(u32, 0), config.hc_count);
    try testing.expectEqual(@as(i32, -1), config.ple_layer_idx);
    try testing.expectEqual(@as(u32, 0), config.indexer_budget);
    try testing.expect(!config.has_vision);
    try testing.expect(!config.isMoe());
    try testing.expectEqual([3]u32{ 11, 11, 10 }, config.mrope_section);
    try testing.expectApproxEqAbs(@as(f32, 0.25), config.partial_rotary_factor, 1e-9);
}

test "a converted E=1 pack config routes every layer through its single expert" {
    var config = try model_mod.parseConfigFromJson(testing.allocator, fixtures.pack_e1);
    defer config.deinit(testing.allocator);
    try testing.expect(config.isMoe());
    try testing.expectEqual(@as(u32, 1), config.num_experts);
    try testing.expectEqual(@as(u32, 1), config.num_experts_per_tok);
    try testing.expectEqual(@as(u32, 17408), config.moe_intermediate_size);
    try testing.expectEqual(@as(u32, 0), config.first_k_dense_replace);
}

test "a YaRN rope the bring-up does not serve is refused by name" {
    const yarn = std.mem.replaceOwned(u8, testing.allocator, fixtures.shipped, "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"") catch unreachable;
    defer testing.allocator.free(yarn);
    try testing.expectError(error.UnsupportedQwen35Rope, model_mod.parseConfigFromJson(testing.allocator, yarn));
}

test "a geometry the forward cannot serve is refused" {
    var config = ModelConfig{ .model_type = "qwen3_5", .hidden_size = 5120, .head_dim = 256, .num_attention_heads = 24, .num_key_value_heads = 4, .full_attention_interval = 4, .linear_num_key_heads = 16, .linear_num_value_heads = 48 };
    try validateQwen35Config(&config);
    config.num_key_value_heads = 5; // 24 % 5 != 0
    try testing.expectError(error.InvalidQwen35Geometry, validateQwen35Config(&config));
}
