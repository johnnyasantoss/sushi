//! What an Inkling-2-Mini model owns beyond the trunk: the embedding norm, every per-layer
//! attention array, the loop's controllers, its two cross-pass query tables and the
//! `attn_res` block queries. Per-request short-convolution state arrives with the engine steps.
//! The forward context carries the layer-capture stream input.
const std = @import("std");
const mlx = @import("../mlx.zig");
const trunk = @import("../trunk.zig");
const arch_state = @import("../arch/arch_state.zig");
const inkling2_attention = @import("inkling2_attention.zig");
const inkling2_mtp = @import("inkling2_mtp.zig");
const Trunk = trunk.Trunk;

pub const State = struct {
    /// One message-controller module (reference `loop_down`/`loop_gain`/`loop_forget`): the
    /// joined-stream down projection and its two output projections, bound as the owned f32
    /// copies the row-major forward reads (`[in,out]`).
    pub const CtrlModule = struct {
        down: mlx.mlx_array = .{ .ctx = null }, // [4608, 64]
        gain: mlx.mlx_array = .{ .ctx = null }, // [64, 2304]
        forget: mlx.mlx_array = .{ .ctx = null }, // [64, 2304]
    };

    /// The loop's four controllers (modules attn/q, k, v, mlp) on a core layer; every other
    /// layer keeps null handles and the forward reads them only on a pass2+ core visit.
    pub const Controllers = struct {
        attn: CtrlModule = .{},
        k: CtrlModule = .{},
        v: CtrlModule = .{},
        mlp: CtrlModule = .{},
    };

    /// The `attn_res` block queries (step 5), stored nested so the load eval vector's
    /// field inline-for skips them and the explicit append picks them up — the same
    /// treatment the loop controllers get.
    pub const BlockQueries = struct {
        /// `model.llm.attn_res.attn_queries.{layer-1}`: (1, dim) on a local layer,
        /// (3, dim) on a full one; real layer 0 gets no query (null handle).
        attn_query: mlx.mlx_array = .{ .ctx = null },
        /// `model.llm.attn_res.mlp_queries.{layer}`: (1, dim) on every real layer —
        /// step 6's FFN mix reads it.
        mlp_query: mlx.mlx_array = .{ .ctx = null },
    };

    /// One bound attention layer, per REAL layer (24): every array f32, projections transposed to
    /// [in,out] for the row-major forward. The full layers carry `q/k/v_input_norm` and null
    /// `attn_norm`; the local layers invert that.
    pub const Layer = struct {
        wq_du: mlx.mlx_array = .{ .ctx = null }, // [2304, 3072]
        wk_dv: mlx.mlx_array = .{ .ctx = null }, // [2304, 1024]
        wv_dv: mlx.mlx_array = .{ .ctx = null }, // [2304, 1024]
        wo_ud: mlx.mlx_array = .{ .ctx = null }, // [3072, 2304]
        gate_attn: mlx.mlx_array = .{ .ctx = null }, // [2304, 3072]
        wr_du: mlx.mlx_array = .{ .ctx = null }, // [2304, 384]
        sink_proj: mlx.mlx_array = .{ .ctx = null }, // [2304, 24]
        q_scale: mlx.mlx_array = .{ .ctx = null }, // [24, 128]
        rel_scale: mlx.mlx_array = .{ .ctx = null }, // [24, 16]
        rel_proj: mlx.mlx_array = .{ .ctx = null }, // [16, 1024], as stored (right operand)
        attn_norm: mlx.mlx_array = .{ .ctx = null }, // [2304] on a local layer
        q_input_norm: mlx.mlx_array = .{ .ctx = null }, // [2304] on a full layer
        k_input_norm: mlx.mlx_array = .{ .ctx = null },
        v_input_norm: mlx.mlx_array = .{ .ctx = null },
        k_conv: inkling2_attention.ConvSpec = .{}, // taps [4, 1024]
        v_conv: inkling2_attention.ConvSpec = .{}, // taps [4, 1024]
        k_weight_proj: ?mlx.mlx_array = null, // [2304, 32] dynamic taps, full layers only
        v_weight_proj: ?mlx.mlx_array = null,
        attn_sconv: inkling2_attention.ConvSpec = .{}, // taps [4, 2304]
        mlp_sconv: inkling2_attention.ConvSpec = .{}, // taps [4, 2304], the MoE step's
        mlp_norm: mlx.mlx_array = .{ .ctx = null }, // [2304], the MoE step's
        /// The loop controllers (step 4): bound on the core's real layers only.
        ctrl: Controllers = .{},
        /// The `attn_res` block queries (step 5): `attn_queries.{layer-1}` / `mlp_queries.{layer}`.
        attn_res: BlockQueries = .{},
    };

    /// The embedding's RMS norm, ref-copied out of the weight map at load (`inkling2_engine`). Per-request things
    /// (sconv caches) arrive with their steps; the `attn_res` block queries are load-time bindings.
    embed_norm: mlx.mlx_array = .{ .ctx = null },

    /// The bound layers, per REAL layer index — a visit reads `layers[realLayer(visit)]`. Mutable so
    /// `deinit` can release every array and blank the entry.
    layers: []Layer = &[_]Layer{},
    /// The routed experts (step 6A), one `MoeMlpWeights` bank per REAL layer: the pack's dense
    /// router and its F32 selection bias plus resident EXL3 `switch_mlp` banks. Streamed loads
    /// keep only the router here; the shared engine supplies expert slabs. `shell.moe_layers`
    /// stays null — the trunk's eval and deinit never see these.
    moe: ?[]trunk.MoeMlpWeights = null,
    /// The lazy router work the MoE bind created (transpose + f32 widen), evaluated with the
    /// shell's own at load and freed exactly once in `deinit`.
    moe_owned: ?[]mlx.mlx_array = null,
    /// The value norm ships no gamma: RMSNorm over head 128 with an all-ones weight.
    ones_v: mlx.mlx_array = .{ .ctx = null },
    /// The fresh per-visit convolution window: 50 visits × (K−1) rows × the four channels
    /// (k, v, attn-post, ffn-post) a request's slots slice when a chunk starts at zero.
    hist_zeros: mlx.mlx_array = .{ .ctx = null },
    /// The loop's cross-pass message queries (reference `loop_res_query` /
    /// `loop_kv_res_query`): 2*(core_end − core_start) rows each, row pair
    /// `2*(ip − core_start)` for core layer `ip` (attn, mlp and k, v).
    middle_cycle_cross_pass_queries: mlx.mlx_array = .{ .ctx = null }, // (24, 2304) f32
    middle_cycle_cross_pass_kv_queries: mlx.mlx_array = .{ .ctx = null }, // (24, 2304) f32
    /// The `attn_res` output query (step 5, reference inkling2.cpp:489): the final mix's
    /// (1, dim) F32 query at `model.llm.attn_res.output_query`.
    output_query: mlx.mlx_array = .{ .ctx = null },
    /// The MTP / Markov-RNN head (step 7), bound from `mtp.safetensors` at load when the
    /// sidecar was loaded (the resolved `mtp_override` kept it); null = no head to draft
    /// from. The per-request half lives in the drafter's `Cache`.
    mtp: ?inkling2_mtp.Mtp = null,

    /// Frees what the load bound for the arch's own use; the trunk frees what it aliased from the map.
    pub fn deinit(self: *State, allocator: std.mem.Allocator) void {
        for (self.layers) |*l| {
            if (l.wq_du.ctx != null) _ = mlx.mlx_array_free(l.wq_du);
            if (l.wk_dv.ctx != null) _ = mlx.mlx_array_free(l.wk_dv);
            if (l.wv_dv.ctx != null) _ = mlx.mlx_array_free(l.wv_dv);
            if (l.wo_ud.ctx != null) _ = mlx.mlx_array_free(l.wo_ud);
            if (l.gate_attn.ctx != null) _ = mlx.mlx_array_free(l.gate_attn);
            if (l.wr_du.ctx != null) _ = mlx.mlx_array_free(l.wr_du);
            if (l.sink_proj.ctx != null) _ = mlx.mlx_array_free(l.sink_proj);
            if (l.q_scale.ctx != null) _ = mlx.mlx_array_free(l.q_scale);
            if (l.rel_scale.ctx != null) _ = mlx.mlx_array_free(l.rel_scale);
            if (l.rel_proj.ctx != null) _ = mlx.mlx_array_free(l.rel_proj);
            if (l.attn_norm.ctx != null) _ = mlx.mlx_array_free(l.attn_norm);
            if (l.q_input_norm.ctx != null) _ = mlx.mlx_array_free(l.q_input_norm);
            if (l.k_input_norm.ctx != null) _ = mlx.mlx_array_free(l.k_input_norm);
            if (l.v_input_norm.ctx != null) _ = mlx.mlx_array_free(l.v_input_norm);
            if (l.mlp_norm.ctx != null) _ = mlx.mlx_array_free(l.mlp_norm);
            if (l.k_conv.taps.ctx != null) _ = mlx.mlx_array_free(l.k_conv.taps);
            if (l.v_conv.taps.ctx != null) _ = mlx.mlx_array_free(l.v_conv.taps);
            if (l.attn_sconv.taps.ctx != null) _ = mlx.mlx_array_free(l.attn_sconv.taps);
            if (l.mlp_sconv.taps.ctx != null) _ = mlx.mlx_array_free(l.mlp_sconv.taps);
            if (l.k_weight_proj) |a| _ = mlx.mlx_array_free(a);
            if (l.v_weight_proj) |a| _ = mlx.mlx_array_free(a);
            // the loop controllers (core layers only; null handles elsewhere)
            inline for (.{ "attn", "k", "v", "mlp" }) |mn| {
                const cm = @field(l.ctrl, mn);
                if (cm.down.ctx != null) _ = mlx.mlx_array_free(cm.down);
                if (cm.gain.ctx != null) _ = mlx.mlx_array_free(cm.gain);
                if (cm.forget.ctx != null) _ = mlx.mlx_array_free(cm.forget);
            }
            // the attn_res block queries (step 5; layer 0 has no attn query)
            if (l.attn_res.attn_query.ctx != null) _ = mlx.mlx_array_free(l.attn_res.attn_query);
            if (l.attn_res.mlp_query.ctx != null) _ = mlx.mlx_array_free(l.attn_res.mlp_query);
            l.* = .{};
        }
        allocator.free(self.layers);
        self.layers = &[_]Layer{};
        // The MoE banks hold weight-map aliases only; the one thing State owns is the widened
        // router copies, freed here exactly once (the map frees its own arrays at teardown).
        if (self.moe_owned) |arrs| {
            for (arrs) |a| _ = mlx.mlx_array_free(a);
            allocator.free(arrs);
            self.moe_owned = null;
        }
        if (self.moe) |banks| {
            allocator.free(banks);
            self.moe = null;
        }
        if (self.ones_v.ctx != null) _ = mlx.mlx_array_free(self.ones_v);
        self.ones_v = .{ .ctx = null };
        if (self.hist_zeros.ctx != null) _ = mlx.mlx_array_free(self.hist_zeros);
        self.hist_zeros = .{ .ctx = null };
        if (self.embed_norm.ctx != null) _ = mlx.mlx_array_free(self.embed_norm);
        self.embed_norm = .{ .ctx = null };
        if (self.middle_cycle_cross_pass_queries.ctx != null) _ = mlx.mlx_array_free(self.middle_cycle_cross_pass_queries);
        self.middle_cycle_cross_pass_queries = .{ .ctx = null };
        if (self.middle_cycle_cross_pass_kv_queries.ctx != null) _ = mlx.mlx_array_free(self.middle_cycle_cross_pass_kv_queries);
        self.middle_cycle_cross_pass_kv_queries = .{ .ctx = null };
        if (self.output_query.ctx != null) _ = mlx.mlx_array_free(self.output_query);
        self.output_query = .{ .ctx = null };
        if (self.mtp) |*m| {
            m.deinit(allocator);
            self.mtp = null;
        }
    }

    /// The bring-up keeps no per-request state; the slots' shared caches serve it.
    pub fn sharesReadonly(self: *const State) bool {
        _ = self;
        return true;
    }

    /// A rejected tail rewinds: the shell truncates its KV, and the verify forward's
    /// per-visit window capture (`spec_conv_input` under `capture_ssm_seq`) is exactly
    /// what `ssmRollbackFromCapture`'s conv arm restores `conv_state` from — the
    /// conv-only case `ssmHasSpecCapture` names this arch for. Without a true here the
    /// module spec wiring keeps `specInitWiring`'s `use_dflash` false and no DFlash2
    /// round ever arms (`[spec-wiring] dflash=0`, decode stays `path=serial`).
    pub fn specRollsBack(self: *const State) bool {
        _ = self;
        return true;
    }

    pub fn compile(t: *Trunk, set: arch_state.CompileSet) void {
        _ = t;
        _ = set;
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
    /// A spec verify: its rows run as sequential rows=1 decode ticks
    /// (`splitVerifyRows` in the forward), so every gate row — and the windows/KV
    /// the next round reads — keeps the serial decode tick's arithmetic. One wide
    /// forward's GEMM shapes round differently than the serial tick and flip greedy
    /// argmaxes at near-ties.
    verify_rows: bool = false,

    pub fn setLayerCapture(self: *Ctx, input: ?mlx.mlx_array, skip_ple: bool) void {
        _ = skip_ple; // inkling2 has no PLE
        self.stream_in = input;
    }

    /// Marks the forward a speculative verify block (`on`) or not.
    pub fn setVerifyRows(self: *Ctx, on: bool) void {
        self.verify_rows = on;
    }
};

test "a fresh context captures no stream until setLayerCapture names one" {
    var ctx: Ctx = .{};
    try std.testing.expect(ctx.stream_in == null);
    const fake = mlx.mlx_array_new();
    ctx.setLayerCapture(fake, false);
    try std.testing.expect(ctx.stream_in.?.ctx == fake.ctx);
}

test "inkling2 state: its module spec wiring arms a loaded DFlash2 sidecar" {
    const sched_policy = @import("../sched_policy.zig");
    // The arch's wiring class is module (`sharesReadonly`), so `specRollsBack` is the
    // switch `specInitWiring` reads; false here kept every DFlash2 request serial
    // (`[spec-wiring] dflash=0`, `path=serial`, zero draft attempts).
    var s: State = undefined;
    try std.testing.expect(s.sharesReadonly());
    try std.testing.expect(s.specRollsBack());
    const wiring = sched_policy.specInitWiring(true, s.specRollsBack(), false, false, true, true);
    try std.testing.expect(wiring.use_dflash);
    try std.testing.expect(!wiring.use_mtp);
}
