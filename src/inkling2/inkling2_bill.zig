//! Inkling-2-Mini bill slot: the bring-up takes every generic bill term (a resident EXL3 pack with an
//! affine trunk, no streamed experts, no mapped tables); step 7 adds the MTP head's own KV — the three
//! draft layers cache K/V per committed token at the head's dense BF16 scheme (the arch declares no
//! head-KV quant), priced once per request when MTP is on.
const model_mod = @import("../model.zig");
const bills_policy = @import("../bills_policy.zig");

/// Per-token bytes of the MTP head's own KV: `mtp.layers` draft layers × kv_heads × head_dim ×
/// (K + V) × 2 bytes, at the head's loaded scheme (dense — 16 bits — whatever `--kv-quant`
/// does to the trunk: the head's cache never quantizes). The shared helper is what every
/// other head bills through, so the identity at 16 bits keeps the two paths in step.
pub fn headKvPerToken(config: *const model_mod.ModelConfig) ?u64 {
    const c = config.inkling2 orelse return 0;
    const m = c.mtp orelse return 0;
    const per_layer: u64 = @as(u64, m.kv_heads) * @as(u64, m.head_dim) * 2 * 2;
    return bills_policy.kvBytesPerTokenAtBits(per_layer * @as(u64, m.layers), 16);
}
