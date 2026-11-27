//! Qwen3.8-27B on the offline tools: the names its source checkpoint gives the imatrix, and the GDN gate
//! compile once a model is loaded. A hidden-capture row is the hidden size (one residual stream).
const model = @import("../model.zig");
const imatrix = @import("../imatrix.zig");
const trunk_mod = @import("../trunk.zig");
const gdn = @import("../gdn.zig");

pub const imatrix_naming = imatrix.Naming{ .layer_prefix = "model.language_model.layers." };

pub fn afterLoad(xfm: *trunk_mod.Trunk, config: model.ModelConfig, kv: trunk_mod.KVQuantConfig) !void {
    _ = config;
    _ = kv;
    if (xfm.config.linear_num_key_heads > 0) gdn.compileGdnGate(xfm);
}

test "the imatrix names the source's language_model layers" {
    try @import("std").testing.expectEqualStrings("model.language_model.layers.", imatrix_naming.layer_prefix);
}
