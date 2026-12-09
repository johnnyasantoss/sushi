//! Inkling-2-Mini's drafter: the in-checkpoint DSpark Markov head (`mtp.safetensors`)
//! behind `arch/drafter.zig` — the qwen4 in-checkpoint-head pattern (`Head = *Trunk`, the
//! module head on `arch_state.inkling2.mtp`) with a fully per-request `Cache` (context KV,
//! recurrence state, memoized block), so `moduleOwned` stays false and nothing installs
//! beyond the `live` pointer `activate` sets for `draftSelect`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const mtp_mod = @import("../mtp.zig");
const spec_types = @import("../spec_types.zig");
const inkling2_mtp = @import("inkling2_mtp.zig");

const Trunk = trunk_mod.Trunk;
const KVCache = trunk_mod.KVCache;

/// The drafters this arch runs: its own MTP block drafter when the pack ships
/// `mtp.safetensors`, and DFlash2 — the EXL3 pack ships no head weights, so its
/// `dflash2/` sidecar is the drafter in practice.
pub const kinds = [_]spec_types.Kind{ .mtp, .dflash2 };
pub const head_kind: spec_types.Kind = .mtp;
/// The generic DFlash2 round (the qwen4/mimo path): no native round of its own.
pub const nextDflash = @import("../dflash_round.zig").nextDflash;

/// The head and its history live on the Trunk's `arch_state` (module weights) plus the
/// per-request `Cache`; the Trunk itself is what `headOf` hands out.
pub const Head = *Trunk;

/// This arch's head for a loaded model: the in-checkpoint head, when MTP is on and the
/// load bound one (the sidecar arrived and `mtp_override` kept it).
pub fn headOf(xfm: *Trunk, mtp_enabled: bool, _: ?*anyopaque) ?Head {
    return if (mtp_enabled and xfm.arch_state.inkling2.mtp != null) xfm else null;
}

/// The in-checkpoint head plus this request's own half of it. `st` is a pointer the way
/// qwen4's Cache holds its state: the shared dispatcher (arch/drafter.zig) reads these
/// through `*const Cache`, and a pointee stays mutable under a const view — no constCast.
pub const Cache = struct {
    t: *Trunk,
    st: *inkling2_mtp.Req,
    allocator: std.mem.Allocator,

    /// Installs this request's state on the head — the `live` back-pointer the shared
    /// `draftSelect` (no cache parameter) reads this step's markov bias through.
    pub fn activate(self: *const Cache) void {
        if (self.t.arch_state.inkling2.mtp) |*h| h.live = self.st;
    }

    /// The head's committed row count: the origin the round's offsets are read against.
    pub fn step(self: *const Cache) usize {
        return self.st.kv.step;
    }

    /// The KVCache the prefix cache snapshots; the memoized block and the recurrence state
    /// are re-derived at every chain start, so the cache is all the persistence there is.
    pub fn kv(self: *const Cache) ?*KVCache {
        return &self.st.kv;
    }

    /// The head's context KV at the request's reserved rows: an unbound cache cannot grow,
    /// so the hold binds it before the first write and the buffers grow to the reservation.
    pub fn reserve(self: *const Cache, hold: trunk_mod.Hold, s: mlx.mlx_stream) !void {
        self.st.kv.reserve(@intCast(hold.reserve));
        self.st.kv.bound(@intCast(hold.end));
        try self.st.kv.growToReservation(s);
    }

    /// No module-owned half to hand the snapshot: everything non-KV rebuilds from the
    /// committed rows (f_rnn and the block at chain start, the recurrence from zeros).
    pub fn head(_: *const Cache) ?*Trunk {
        return null;
    }

    pub fn truncate(self: *const Cache, len: usize, s: mlx.mlx_stream) !void {
        try self.st.truncate(len, s);
    }

    /// No `reseedAfterForcedCommit`: after a forced commit the head's rows end short of the
    /// trunk's but stay contiguous, so the next append continues without a gap — the prong
    /// omits the declaration and the shared wrapper reports false.
    pub fn deinit(self: *Cache) void {
        if (self.t.arch_state.inkling2.mtp) |*h| {
            if (h.live == self.st) h.live = null;
        }
        self.st.deinit();
        self.allocator.destroy(self.st);
    }

    /// The committed context rows ride the prefix cache's eval batch.
    pub fn appendEvalArrays(self: *const Cache, vec: mlx.mlx_vector_array) void {
        self.st.appendEvalArrays(vec);
    }
};

pub fn makeCache(t: Head, allocator: std.mem.Allocator) !Cache {
    const m = t.arch_state.inkling2.mtp orelse return error.NoInkling2MtpHead;
    const st = try allocator.create(inkling2_mtp.Req);
    errdefer allocator.destroy(st);
    st.* = try inkling2_mtp.Req.init(allocator, m.cfg.layers);
    errdefer st.deinit();
    return .{ .t = t, .st = st, .allocator = allocator };
}

/// One draft step: history rows append as context, the chain start rebuilds the block
/// (`host_ids != null`), every call runs one markov step and returns the combined logits
/// (or the lm_head's input under `.mixed`).
pub fn forward(t: Head, target: *Trunk, cache: *Cache, id_arr: mlx.mlx_array, hidden: mlx.mlx_array, rope_offset: c_int, want: mtp_mod.StepWant, mrope_ctx: ?mtp_mod.MropeContext, host_ids: ?[]const u32) !mtp_mod.StepOut {
    _ = mrope_ctx; // inkling2's draft head reads plain positions; no M-RoPE on this arch
    cache.activate();
    const m = &(t.arch_state.inkling2.mtp orelse return error.NoInkling2MtpHead);
    return inkling2_mtp.step(m, cache.st, target, id_arr, hidden, rope_offset, want, host_ids);
}

/// Committed history without logits: every row becomes context K/V at its position.
pub fn appendHistory(t: Head, _: *Trunk, cache: *Cache, _: []const u32, hidden: mlx.mlx_array, rope_offset: c_int, mrope_ctx: ?mtp_mod.MropeContext, _: std.mem.Allocator) !void {
    _ = mrope_ctx;
    cache.activate();
    const m = &(t.arch_state.inkling2.mtp orelse return error.NoInkling2MtpHead);
    try inkling2_mtp.appendHistory(m, cache.st, hidden, rope_offset);
}

/// `x` is the vector the target lm_head consumes (this head's `.mixed` rerank_x: the draft
/// block row); the proposal is its argmax over `base + markov bias` with suppression — no
/// coarse copy exists on this head, so the full readout is the only path.
pub fn draftSelect(t: Head, target: *Trunk, x: mlx.mlx_array, suppress_mask: ?mlx.mlx_array) !mlx.mlx_array {
    const m = &(t.arch_state.inkling2.mtp orelse return error.NoInkling2MtpHead);
    return inkling2_mtp.draftSelect(m, target, x, suppress_mask);
}

/// No coarse (low-bit) lm_head copy is built for this head: a sampled draft draws from the
/// full markov-corrected readout, so there is no shortlist to propose from (the shared
/// default — null — is exactly this answer, restated because the contract lists the op).
pub fn draftShortlist(_: Head, _: *Trunk, _: mlx.mlx_array, _: ?mlx.mlx_array) !?mtp_mod.Shortlist {
    return null;
}
