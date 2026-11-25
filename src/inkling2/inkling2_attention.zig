//! Inkling-2-Mini's attention-side math: the causal short convolution over the per-visit history window,
//! the L2 clips on q and on the relative-position projection, the log-scaling factor, and the relative-
//! position attention read over a KV view's tail rows. The engine binds weights and folds heads; this file
//! composes MLX ops only. Every rule here mirrors the reference export: the lag taps arrive row-per-lag
//! (row l multiplies the input l lags back), the sink column keeps logit 0 so its exp(0) sits in the
//! softmax denominator, and the bias table is read at the clamped relative distance.
const std = @import("std");
const mlx = @import("../mlx.zig");
const util = @import("../mlx_util.zig");
const trunk = @import("../trunk.zig");

/// One bound short convolution: lag taps as [K,C] f32 (row l = lag l) plus the static-case norm
/// denominator the reference folds into the output (1/sqrt(K+1) with no dynamic field).
pub const ConvSpec = struct {
    taps: mlx.mlx_array = .{ .ctx = null },
    static_scale: f32 = 1,
};

fn toF32(s: mlx.mlx_stream, a: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, .float32, s));
    return out;
}

fn mul(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_multiply(&out, a, b, s));
    return out;
}

fn add(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_add(&out, a, b, s));
    return out;
}

fn reshape(s: mlx.mlx_stream, a: mlx.mlx_array, shape: []const c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, a, shape.ptr, shape.len, s));
    return out;
}

fn expand(s: mlx.mlx_stream, a: mlx.mlx_array, axis: c_int) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_expand_dims(&out, a, axis, s));
    return out;
}

fn sliceRows(s: mlx.mlx_stream, a: mlx.mlx_array, from: c_int, to: c_int) !mlx.mlx_array {
    const cols = if (mlx.getShape(a).len == 1) @as(c_int, 0) else mlx.getShape(a)[1];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    if (cols == 0) {
        try mlx.check(mlx.mlx_slice(&out, a, &.{from}, 1, &.{to}, 1, &.{1}, 1, s));
    } else {
        try mlx.check(mlx.mlx_slice(&out, a, &.{ from, 0 }, 2, &.{ to, cols }, 2, &.{ 1, 1 }, 2, s));
    }
    return out;
}

/// One causal short-convolution chunk. `hist` is the K−1 input rows before the chunk, [K−1,C] f32:
/// read here, then left holding the next chunk's history as a slice of this call's padded buffer
/// (MLX slices keep their parent's buffer alive, so the slice owns storage without an extra copy).
/// `dyn`, when set, is the full layers' per-(token, kv-head, lag) tap field for the k/v convolutions.
pub fn convolve(
    s: mlx.mlx_stream,
    spec: *const ConvSpec,
    hist: *mlx.mlx_array,
    chunk: mlx.mlx_array,
    dyn: ?mlx.mlx_array,
    kv_heads: c_int,
    head_dim: c_int,
) !mlx.mlx_array {
    const taps_shape = mlx.getShape(spec.taps);
    const kernel: c_int = taps_shape[0];
    const channels: c_int = taps_shape[1];
    const rows: c_int = @intCast(mlx.getShape(chunk)[0]);
    std.debug.assert(mlx.getShape(hist.*).len == 2 and mlx.getShape(hist.*)[0] == kernel - 1); // the engine passes exactly the kernel-1 history rows
    const total_rows = kernel - 1 + rows;

    const chunk_f32 = try toF32(s, chunk);
    defer _ = mlx.mlx_array_free(chunk_f32);
    const xpad = try util.concatAxis0(s, &.{ hist.*, chunk_f32 });
    defer _ = mlx.mlx_array_free(xpad);

    // The next chunk's window: the last kernel-1 rows of the stream, which are the chunk's tail.
    const new_hist = try sliceRows(s, xpad, total_rows - (kernel - 1), total_rows);
    _ = mlx.mlx_array_free(hist.*);
    hist.* = new_hist;

    var static: mlx.mlx_array = undefined;
    var static_owned = false;
    defer {
        if (static_owned) _ = mlx.mlx_array_free(static);
    }
    for (0..@intCast(kernel)) |l| {
        const li: c_int = @intCast(l);
        const win = try sliceRows(s, xpad, kernel - 1 - li, kernel - 1 - li + rows);
        defer _ = mlx.mlx_array_free(win);
        const tap = try sliceRows(s, spec.taps, li, li + 1); // (1,C): broadcast across the chunk
        defer _ = mlx.mlx_array_free(tap);
        const term = try mul(s, win, tap);
        if (static_owned) {
            const acc = try add(s, static, term);
            _ = mlx.mlx_array_free(static);
            static = acc;
            _ = mlx.mlx_array_free(term);
        } else {
            static = term;
            static_owned = true;
        }
    }

    var total = try add(s, chunk_f32, static);
    // A replace below frees the old handle only after the sum is built; the deferred free runs on the final one.
    defer _ = mlx.mlx_array_free(total);

    if (dyn) |d| {
        var dyntot: mlx.mlx_array = undefined;
        var dyntot_owned = false;
        defer {
            if (dyntot_owned) _ = mlx.mlx_array_free(dyntot);
        }
        const kv3: [3]c_int = .{ rows, kv_heads, head_dim };
        const flat: [2]c_int = .{ rows, channels };
        for (0..@intCast(kernel)) |l| {
            const li: c_int = @intCast(l);
            const win = try sliceRows(s, xpad, kernel - 1 - li, kernel - 1 - li + rows);
            defer _ = mlx.mlx_array_free(win);
            const win3 = try reshape(s, win, &kv3);
            defer _ = mlx.mlx_array_free(win3);
            // The lag's dynamic tap column: dyn[s][head][lag] broadcast over the head dim.
            const tap = try sliceCol(s, d, li);
            defer _ = mlx.mlx_array_free(tap);
            const term = try mul(s, win3, tap);
            if (dyntot_owned) {
                const acc = try add(s, dyntot, term);
                _ = mlx.mlx_array_free(dyntot);
                dyntot = acc;
                _ = mlx.mlx_array_free(term);
            } else {
                dyntot = term;
                dyntot_owned = true;
            }
        }
        const dyn2 = try reshape(s, dyntot, &flat);
        defer _ = mlx.mlx_array_free(dyn2);
        const merged = try add(s, total, dyn2);
        _ = mlx.mlx_array_free(total);
        total = merged;
    }

    // static_scale carries 1/sqrt(K+1), the denominator with one convolution summed with the chunk.
    // A dynamic field adds a second K-tap sum, so the denominator grows by K — derive it rather than
    // shipping a second constant through ConvSpec.
    const scale_val: f32 = if (dyn == null) spec.static_scale else 1.0 / @sqrt(1.0 / (spec.static_scale * spec.static_scale) + @as(f32, @floatFromInt(kernel)));
    const scale_arr = try util.f32Scalar(scale_val);
    defer _ = mlx.mlx_array_free(scale_arr);
    return mul(s, total, scale_arr);
}

fn sliceCol(s: mlx.mlx_stream, d: mlx.mlx_array, col: c_int) !mlx.mlx_array {
    const sh = mlx.getShape(d);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, d, &.{ 0, 0, col }, 3, &.{ sh[0], sh[1], col + 1 }, 3, &.{ 1, 1, 1 }, 3, s));
    return out;
}

/// The reference's L2 clip: multiply by the optional per-head scale, measure the scaled row's norm
/// plus eps, clamp the ratio threshold/norm into [0,1], and rescale. `scale` of rank 2 broadcasts
/// over the sequence axis once its head axis is widened — (heads,d) reads (heads,1,d) against
/// (heads,S,d).
pub fn clipL2(s: mlx.mlx_stream, x: mlx.mlx_array, scale: ?mlx.mlx_array, threshold: f32, eps: f32) !mlx.mlx_array {
    var scaled = x;
    var scaled_owned = false;
    defer {
        if (scaled_owned) _ = mlx.mlx_array_free(scaled);
    }
    if (scale) |sc| {
        const sc_shape = mlx.getShape(sc);
        var use = sc;
        var use_owned = false;
        defer {
            if (use_owned) _ = mlx.mlx_array_free(use);
        }
        if (sc_shape.len == 2) {
            use = try reshape(s, sc, &[_]c_int{ sc_shape[0], 1, sc_shape[1] });
            use_owned = true;
        }
        scaled = try mul(s, x, use);
        scaled_owned = true;
    }
    const eps_arr = try util.f32Scalar(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const thr_arr = try util.f32Scalar(threshold);
    defer _ = mlx.mlx_array_free(thr_arr);
    const one_arr = try util.f32Scalar(1.0);
    defer _ = mlx.mlx_array_free(one_arr);

    const sq = try mul(s, scaled, scaled);
    defer _ = mlx.mlx_array_free(sq);
    var norm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(norm);
    try mlx.check(mlx.mlx_sum_axis(&norm, sq, -1, true, s));
    var root = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(root);
    try mlx.check(mlx.mlx_sqrt(&root, norm, s));
    const denom = try add(s, root, eps_arr);
    defer _ = mlx.mlx_array_free(denom);
    const ratio = try div(s, thr_arr, denom);
    defer _ = mlx.mlx_array_free(ratio);
    var factor = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(factor);
    try mlx.check(mlx.mlx_minimum(&factor, ratio, one_arr, s));
    return mul(s, scaled, factor);
}

fn div(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_divide(&out, a, b, s));
    return out;
}

/// The log-scaling factor at absolute positions `offset..offset+rows`: tau = 1 + alpha·ln(max((pos+1)/floor,1)),
/// shaped (1,rows,1) so it broadcasts over the heads' (heads,S,d) operand.
pub fn logScaleTau(s: mlx.mlx_stream, x: mlx.mlx_array, offset: i64, rows: c_int, floor_val: f32, alpha: f32) !mlx.mlx_array {
    const one_arr = try util.f32Scalar(1.0);
    defer _ = mlx.mlx_array_free(one_arr);
    const floor_arr = try util.f32Scalar(floor_val);
    defer _ = mlx.mlx_array_free(floor_arr);
    const alpha_arr = try util.f32Scalar(alpha);
    defer _ = mlx.mlx_array_free(alpha_arr);

    var pos = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos);
    try mlx.check(mlx.mlx_arange(&pos, @floatFromInt(offset), @floatFromInt(offset + @as(i64, @intCast(rows))), 1, .float32, s));
    const shifted = try add(s, pos, one_arr);
    defer _ = mlx.mlx_array_free(shifted);
    const arg0 = try div(s, shifted, floor_arr);
    defer _ = mlx.mlx_array_free(arg0);
    var arg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(arg);
    try mlx.check(mlx.mlx_maximum(&arg, arg0, one_arr, s));
    var lg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lg);
    try mlx.check(mlx.mlx_log(&lg, arg, s));
    const scaled_log = try mul(s, alpha_arr, lg);
    defer _ = mlx.mlx_array_free(scaled_log);
    const tau = try add(s, scaled_log, one_arr);
    defer _ = mlx.mlx_array_free(tau);
    const tau3 = try reshape(s, tau, &[_]c_int{ 1, rows, 1 });
    defer _ = mlx.mlx_array_free(tau3);
    return mul(s, x, tau3);
}

/// Relative-position attention over the view's tail rows (the last n tokens, oldest first). The
/// batch axis is dropped, K and V gain a zero row at the END — the extra column n: logit 0, value 0,
/// the attention-sink identity. The bias comes from the table read at the clamped distance
/// d(r,i) = r + n − S − i (the reference's q_pos − kv_pos; the view holds the last n tokens and the
/// query row r sits at token offset + r with n = offset + S). The table carries extent+1 columns:
/// the last is the out-of-range slot the reference zero-pads (already carrying the sink logit the
/// engine folded in). Logits are qk/sqrt(head_dim) + bias — the reference's flash/soft_max applies
/// the scale to qk ONLY and adds the kq_b bias (and the zero-logit sink) unscaled; an earlier
/// version of this comment claimed `(qk + bias)/sqrt(head_dim)` "because the reference scales
/// after the bias add", which misled a line-by-line audit into passing the wrong form — the
/// garbage-output bug of 2026-11-24. Verify ORDER against a running reference, never against
/// comments. Column n
/// is always kept; real columns are kept when causal (i <= r + n − S) AND, on a local visit, inside
/// the band d < window (i >= r + n − S − window + 1).
pub fn relAttention(
    s: mlx.mlx_stream,
    view: trunk.DenseKVView,
    q: mlx.mlx_array, // (H,3S,D) f32
    table: mlx.mlx_array, // (H,3S,extent+1) f32, B−t on q-row alignment
    end_abs: usize,
    rows: c_int, // S
    local: bool,
    window: c_int,
    extent: c_int,
) !mlx.mlx_array {
    _ = end_abs; // distances and the causal edge are relative to the tail view; the absolute position
    // only enters through tau, which the caller applies to q and r before this read.
    const q_shape = mlx.getShape(q);
    const heads: c_int = q_shape[0];
    const rows3: c_int = q_shape[1];
    const head_dim: c_int = q_shape[2];
    const kv_shape = mlx.getShape(view.k); // [1,H,n,D]
    const n: c_int = kv_shape[2];
    std.debug.assert(kv_shape[1] == heads);

    const f32ext = [_]c_int{ heads, 1, head_dim };
    const k_base = try toF32(s, view.k);
    defer _ = mlx.mlx_array_free(k_base);
    const v_base = try toF32(s, view.v);
    defer _ = mlx.mlx_array_free(v_base);
    const shape3 = [_]c_int{ heads, n, head_dim };
    const k32 = try reshape(s, k_base, &shape3);
    defer _ = mlx.mlx_array_free(k32);
    const v32 = try reshape(s, v_base, &shape3);
    defer _ = mlx.mlx_array_free(v32);

    var k_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_zero);
    try mlx.check(mlx.mlx_zeros(&k_zero, &f32ext, 3, .float32, s));
    var v_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_zero);
    try mlx.check(mlx.mlx_zeros(&v_zero, &f32ext, 3, .float32, s));

    // the sink row goes LAST: column n is the zero-logit/zero-value extra column the mask and the
    // bias table address as i == n.
    const k_vec = mlx.mlx_vector_array_new_data(&.{ k32, k_zero }, 2);
    defer _ = mlx.mlx_vector_array_free(k_vec);
    var k_ext = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_ext);
    try mlx.check(mlx.mlx_concatenate_axis(&k_ext, k_vec, 1, s));
    const v_vec = mlx.mlx_vector_array_new_data(&.{ v32, v_zero }, 2);
    defer _ = mlx.mlx_vector_array_free(v_vec);
    var v_ext = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_ext);
    try mlx.check(mlx.mlx_concatenate_axis(&v_ext, v_vec, 1, s));

    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, k_ext, &[_]c_int{ 0, 2, 1 }, 3, s));
    var scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scores);
    try mlx.check(mlx.mlx_matmul(&scores, q, kt, s)); // (H,3S,n+1) f32

    // Integer row/column index arithmetic builds the clamped distance once for every head.
    var rows_x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rows_x);
    try mlx.check(mlx.mlx_arange(&rows_x, 0, @floatFromInt(rows3), 1, .int32, s));
    const three = mlx.mlx_array_new_int(3);
    defer _ = mlx.mlx_array_free(three);
    var qrow = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qrow);
    try mlx.check(mlx.mlx_floor_divide(&qrow, rows_x, three, s)); // r = x//3, (3S,)
    const qrow_e = try expand(s, qrow, 1); // (3S,1)
    defer _ = mlx.mlx_array_free(qrow_e);
    var cols = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cols);
    try mlx.check(mlx.mlx_arange(&cols, 0, @floatFromInt(n + 1), 1, .int32, s)); // (n+1,)
    const cols_e = try expand(s, cols, 0); // (1,n+1)
    defer _ = mlx.mlx_array_free(cols_e);

    const ns_row = mlx.mlx_array_new_int(n - rows);
    defer _ = mlx.mlx_array_free(ns_row);
    const d0 = try add(s, qrow_e, ns_row);
    defer _ = mlx.mlx_array_free(d0);
    const drel = try sub(s, d0, cols_e); // d(r,i) = r + n − S − i, (3S,n+1)
    defer _ = mlx.mlx_array_free(drel);
    const zero_i = mlx.mlx_array_new_int(0);
    defer _ = mlx.mlx_array_free(zero_i);
    const ext_max = mlx.mlx_array_new_int(extent); // inclusive: slot `extent` is the padded OOB slot
    defer _ = mlx.mlx_array_free(ext_max);
    const clamped = try maxMin(s, drel, zero_i, ext_max);
    defer _ = mlx.mlx_array_free(clamped);
    const lead1 = try expand(s, clamped, 0); // (1,3S,n+1)
    defer _ = mlx.mlx_array_free(lead1);
    var idx_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx_h);
    const wide = [_]c_int{ heads, rows3, n + 1 };
    try mlx.check(mlx.mlx_broadcast_to(&idx_h, lead1, &wide, 3, s));
    var bias = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias);
    try mlx.check(mlx.mlx_take_along_axis(&bias, table, idx_h, 2, s)); // (H,3S,n+1)

    const n_scalar = mlx.mlx_array_new_int(n);
    defer _ = mlx.mlx_array_free(n_scalar);
    var extcol = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(extcol);
    try mlx.check(mlx.mlx_equal(&extcol, cols, n_scalar, s)); // (n+1,) bool
    const ext_e = try expand(s, extcol, 0); // (1,n+1)
    defer _ = mlx.mlx_array_free(ext_e);
    const zero_f = try util.f32Scalar(0.0);
    defer _ = mlx.mlx_array_free(zero_f);
    var bias0 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bias0);
    try mlx.check(mlx.mlx_where(&bias0, ext_e, zero_f, bias, s)); // the sink column reads logit 0
    // The reference scales only the qk product — its soft_max/flash kernel computes
    // scale*qk + kq_b + mask with scale = 1/sqrt(head_dim). Dividing the sum instead
    // dilutes the relative-position bias by sqrt(head_dim) and pins the attention.
    const inv_sqrt_d = try util.f32Scalar(1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))));
    defer _ = mlx.mlx_array_free(inv_sqrt_d);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    {
        const scaled_qk = try mul(s, scores, inv_sqrt_d);
        defer _ = mlx.mlx_array_free(scaled_qk);
        try mlx.check(mlx.mlx_add(&sc, scaled_qk, bias0, s));
    }

    const ns = mlx.mlx_array_new_int(n - rows);
    defer _ = mlx.mlx_array_free(ns);
    const causal_edge = try add(s, qrow_e, ns); // i <= n − S + r
    defer _ = mlx.mlx_array_free(causal_edge);
    var causal = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(causal);
    try mlx.check(mlx.mlx_less_equal(&causal, cols_e, causal_edge, s));

    var keep = causal;
    var keep_owned = false;
    defer {
        if (keep_owned) _ = mlx.mlx_array_free(keep);
    }
    if (local) {
        // keep d < window: i >= r + n − S − window + 1
        const nw = mlx.mlx_array_new_int(n - rows - window + 1);
        defer _ = mlx.mlx_array_free(nw);
        const band_edge = try add(s, qrow_e, nw);
        defer _ = mlx.mlx_array_free(band_edge);
        var band = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(band);
        try mlx.check(mlx.mlx_greater_equal(&band, cols_e, band_edge, s));
        const inner = try boolAnd(s, causal, band);
        defer _ = mlx.mlx_array_free(inner);
        keep = try boolOr(s, inner, ext_e);
        keep_owned = true;
    } else {
        keep = try boolOr(s, causal, ext_e);
        keep_owned = true;
    }
    // Both branches replaced `keep`, so `causal` is spent; blank the handle so the errdefer
    // above (and any later error return) cannot free it a second time.
    _ = mlx.mlx_array_free(causal);
    causal = .{ .ctx = null };

    const neg_inf = try util.f32Scalar(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    var masked = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(masked);
    try mlx.check(mlx.mlx_where(&masked, keep, sc, neg_inf, s));

    const fold = @divTrunc(rows3, rows); // q rows per query token (the head fold groups 3)
    const by24 = [_]c_int{ heads * fold, rows, n + 1 };
    const grouped = try reshape(s, masked, &by24);
    defer _ = mlx.mlx_array_free(grouped);
    var probs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probs);
    try mlx.check(mlx.mlx_softmax_axis(&probs, grouped, 2, true, s));
    const back = [_]c_int{ heads, rows3, n + 1 };
    const probs3 = try reshape(s, probs, &back);
    defer _ = mlx.mlx_array_free(probs3);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_matmul(&out, probs3, v_ext, s)); // (H,3S,D)
    return out;
}

fn sub(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_subtract(&out, a, b, s));
    return out;
}

fn maxMin(s: mlx.mlx_stream, a: mlx.mlx_array, lo: mlx.mlx_array, hi: mlx.mlx_array) !mlx.mlx_array {
    var mx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_maximum(&mx, a, lo, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_minimum(&out, mx, hi, s));
    return out;
}

fn boolAnd(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_logical_and(&out, a, b, s));
    return out;
}

fn boolOr(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_logical_or(&out, a, b, s));
    return out;
}

const testing = std.testing;

fn arrFrom(s: mlx.mlx_stream, data: []const f32, shape: []const c_int) !mlx.mlx_array {
    _ = s;
    const a = mlx.mlx_array_new_data(@ptrCast(data), shape.ptr, @intCast(shape.len), .float32);
    if (a.ctx == null) return error.MlxError;
    return a;
}

fn evalData(a: mlx.mlx_array) ![*]const f32 {
    try mlx.check(mlx.mlx_array_eval(a));
    return mlx.mlx_array_data_float32(a) orelse error.MlxArrayDataNull;
}

test "convolve matches the lag-sum reference on static and dynamic taps and advances the window" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const C: c_int = 4;
    const K: c_int = 4;
    const S: c_int = 5;
    const hist_h = [12]f32{ 0.11, 0.22, -0.33, 0.44, -0.55, 0.66, 0.77, -0.88, 0.91, -1.02, 1.13, -1.24 };
    const chunk_h = [20]f32{
        1.5,  -2.25, 0.125, -0.375, 2.0,  1.0,   -1.0,  0.5,
        -1.5, 0.25,  3.0,   -3.0,   0.75, -0.75, 0.125, 0.25,
        4.0,  -4.0,  0.5,   -0.25,
    };
    const taps_h = [16]f32{
        0.5,  -0.25, 0.125, 0.0,  -0.75,  0.375,  0.0,  0.125,
        0.25, 0.5,   -0.5,  0.25, -0.125, 0.0625, 0.25, -0.5,
    };
    // xpad = hist rows then chunk rows: out[t] = sum_l taps[l][c] * xpad[t+3-l][c].
    var xpad: [32]f32 = @splat(0);
    for (hist_h, 0..) |v, i| xpad[i] = v;
    for (chunk_h, 0..) |v, i| xpad[12 + i] = v;
    const scale = 1 / @sqrt(@as(f32, 5));
    var want: [20]f32 = @splat(0);
    for (0..@intCast(S)) |t| {
        for (0..@intCast(C)) |c| {
            var acc: f32 = chunk_h[t * 4 + c];
            for (0..@intCast(K)) |l| {
                const row = t + 3 - l;
                acc += taps_h[l * 4 + c] * xpad[row * 4 + c];
            }
            want[t * 4 + c] = acc * scale;
        }
    }

    const hist = try arrFrom(s, &hist_h, &.{ K - 1, C });
    defer _ = mlx.mlx_array_free(hist);
    const chunk = try arrFrom(s, &chunk_h, &.{ S, C });
    defer _ = mlx.mlx_array_free(chunk);
    const taps = try arrFrom(s, &taps_h, &.{ K, C });
    defer _ = mlx.mlx_array_free(taps);
    const spec: ConvSpec = .{ .taps = taps, .static_scale = scale };
    // The engine passes a fresh view per call; convolve frees it and leaves the next window in
    // its place — the test's copy of the history, not the deferred-freed `hist` itself.
    var window = try arrFrom(s, &hist_h, &.{ K - 1, C });
    const out = try convolve(s, &spec, &window, chunk, null, 2, 2);
    defer _ = mlx.mlx_array_free(out);
    const d = try evalData(out);
    for (want, 0..) |wv, i| {
        try testing.expectApproxEqAbs(wv, d[i], 1e-5);
    }
    const hd = try evalData(window);
    for (0..@intCast(K - 1)) |r| {
        for (0..@intCast(C)) |c| {
            try testing.expectEqual(chunk_h[(@as(usize, @intCast(S - (K - 1) + r))) * 4 + c], hd[r * 4 + c]);
        }
    }
}

test "clipL2 scales then clamps by the row norm, both when clipping and when not" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // rows (heads=2, S=1, d=3): one scaled row crosses the threshold, one rides under it.
    const x_h = [6]f32{ 3, 4, 0, 0.5, 1, 0 };
    const sc_h = [6]f32{ 2, 1, 0.5, 2, 1, 0.5 };
    const thr: f32 = 5.5;
    const eps: f32 = 1e-6;
    const x = try arrFrom(s, &x_h, &.{ 2, 1, 3 });
    defer _ = mlx.mlx_array_free(x);
    const sc = try arrFrom(s, &sc_h, &.{ 2, 3 });
    defer _ = mlx.mlx_array_free(sc);

    var want: [6]f32 = @splat(0);
    for (0..2) |h| {
        var sq: f32 = 0;
        for (0..3) |d| {
            const v = x_h[h * 3 + d] * sc_h[h * 3 + d];
            sq += v * v;
        }
        const f = @min(thr / (@sqrt(sq) + eps), @as(f32, 1));
        for (0..3) |d| want[h * 3 + d] = x_h[h * 3 + d] * sc_h[h * 3 + d] * f;
    }
    // head 0 scales to norm 7.07 → clipped at 5.5; head 1 scales to 1.88 → factor 1.
    const got = try clipL2(s, x, sc, thr, eps);
    defer _ = mlx.mlx_array_free(got);
    const d = try evalData(got);
    for (want, 0..) |wv, i| try testing.expectApproxEqAbs(wv, d[i], 1e-5);

    var want2: [6]f32 = @splat(0);
    for (0..2) |h| {
        var sq: f32 = 0;
        for (0..3) |q| sq += x_h[h * 3 + q] * x_h[h * 3 + q];
        const f = @min(thr / (@sqrt(sq) + eps), @as(f32, 1));
        for (0..3) |q| want2[h * 3 + q] = x_h[h * 3 + q] * f;
    }
    const noscale = try clipL2(s, x, null, thr, eps);
    defer _ = mlx.mlx_array_free(noscale);
    const d2 = try evalData(noscale);
    for (want2, 0..) |wv, i| try testing.expectApproxEqAbs(wv, d2[i], 1e-5);
}

test "logScaleTau holds at 1 below the floor and grows by alpha times the log beyond it" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const floor: f32 = 8;
    const alpha: f32 = 0.1;
    const rows: c_int = 5;
    var want: [5]f32 = @splat(1);
    for (0..@intCast(rows)) |i| {
        const pos: f32 = @floatFromInt(6 + i); // offset 6: positions 6..10
        want[i] = 1 + alpha * @log(@max((pos + 1) / floor, @as(f32, 1)));
    }
    const ones_h = [_]f32{ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }; // (2,5,1) = 10
    const x = try arrFrom(s, &ones_h, &.{ 2, rows, 1 }); // (heads,S,d) ones
    defer _ = mlx.mlx_array_free(x);
    const got = try logScaleTau(s, x, 6, rows, floor, alpha);
    defer _ = mlx.mlx_array_free(got);
    const d = try evalData(got);
    std.debug.print("\n[tau-test] want={any} got0..9={any}\n", .{ want, d[0..10] });
    for (0..2) |h| for (0..@intCast(rows)) |r| {
        try testing.expectApproxEqAbs(want[r], d[h * @as(usize, @intCast(rows)) + r], 1e-6);
    };
}

test "convolve adds the dynamic tap field over the kv layout and derives the wider denominator" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const C: c_int = 4;
    const K: c_int = 4;
    const S: c_int = 5;
    const kv: c_int = 2;
    const hd: c_int = 2;
    const hist_h = [12]f32{ 0.1, 0.2, 0.3, 0.4, -0.5, -0.6, 0.7, 0.8, -0.9, 1.0, 1.1, -1.2 };
    const chunk_h = [20]f32{ 1.5, -2.25, 0.125, -0.375, 2.0, 1.0, -1.0, 0.5, -1.5, 0.25, 3.0, -3.0, 0.75, -0.75, 0.125, 0.25, 4.0, -4.0, 0.5, -0.25 };
    const taps_h = [16]f32{ 0.5, -0.25, 0.125, 0.0, -0.75, 0.375, 0.0, 0.125, 0.25, 0.5, -0.5, 0.25, -0.125, 0.0625, 0.25, -0.5 };
    var dyn_h: [40]f32 = undefined;
    for (0..40) |i| dyn_h[i] = @as(f32, @floatFromInt(i)) * 0.037 - 0.7;
    var xpad: [32]f32 = @splat(0);
    for (hist_h, 0..) |v, i| xpad[i] = v;
    for (chunk_h, 0..) |v, i| xpad[12 + i] = v;
    const den = @sqrt(@as(f32, 9)); // (dyn?2:1)*K+1 with K=4
    var want: [20]f32 = @splat(0);
    for (0..@intCast(S)) |t| {
        for (0..@intCast(C)) |cc| {
            var acc: f32 = chunk_h[t * 4 + cc];
            const h2 = cc / 2;
            for (0..@intCast(K)) |l| {
                acc += taps_h[l * 4 + cc] * xpad[(t + 3 - l) * 4 + cc];
                acc += dyn_h[(t * 2 + h2) * 4 + l] * xpad[(t + 3 - l) * 4 + cc];
            }
            want[t * 4 + cc] = acc / den;
        }
    }
    const hist = try arrFrom(s, &hist_h, &.{ K - 1, C });
    defer _ = mlx.mlx_array_free(hist);
    const chunk = try arrFrom(s, &chunk_h, &.{ S, C });
    defer _ = mlx.mlx_array_free(chunk);
    const taps = try arrFrom(s, &taps_h, &.{ K, C });
    defer _ = mlx.mlx_array_free(taps);
    const dyn = try arrFrom(s, &dyn_h, &.{ S, kv, 4 });
    defer _ = mlx.mlx_array_free(dyn);
    const spec: ConvSpec = .{ .taps = taps, .static_scale = 1 / @sqrt(@as(f32, 5)) };
    var window = try arrFrom(s, &hist_h, &.{ K - 1, C });
    const out = try convolve(s, &spec, &window, chunk, dyn, kv, hd);
    defer _ = mlx.mlx_array_free(out);
    const d = try evalData(out);
    for (want, 0..) |wv, i| try testing.expectApproxEqAbs(wv, d[i], 1e-4);
}

test "relAttention folds the clamped table into softmax with a zero-logit sink column and band mask" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const H: c_int = 2; // kv heads; query heads 6 = H*3
    const S: c_int = 2; // rows
    const D: c_int = 3; // head dim
    const rows3: c_int = H * 3 * S; // 12 composed rows, row x: t = x/3, g = x%3
    const n: c_int = 5; // cache tail rows in the view
    const ext: c_int = 6; // table extent
    const win: c_int = 4; // band
    var qh: [H * 12 * D]f32 = undefined;
    var th: [H * 12 * (ext + 1)]f32 = undefined; // extent+1: the padded out-of-range slot rides along
    var kh: [n * D]f32 = undefined;
    var vh: [n * D]f32 = undefined;
    for (0..@intCast(H * 12 * D)) |i| qh[i] = @as(f32, @floatFromInt(i)) * 0.11 - 0.9;
    for (0..@intCast(n * D)) |i| {
        kh[i] = @as(f32, @floatFromInt(i)) * 0.13;
        vh[i] = @as(f32, @floatFromInt(i)) * 0.17 - 0.4;
    }
    for (0..@intCast(H * 12 * (ext + 1))) |i| {
        const x = @mod(i, @as(usize, @intCast(rows3)));
        const t = @divTrunc(x, 3);
        const g = @mod(x, 3);
        th[i] = @as(f32, @floatFromInt(i)) * 0.031 - 0.8 + @as(f32, @floatFromInt(t)) * 0.5 + @as(f32, @floatFromInt(g)) * 0.2;
    }
    const q = try arrFrom(s, &qh, &.{ H, rows3, D });
    defer _ = mlx.mlx_array_free(q);
    const table = try arrFrom(s, &th, &.{ H, rows3, ext + 1 });
    defer _ = mlx.mlx_array_free(table);
    var kvk = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(kvk);
    const sh = [_]c_int{ 1, H, n, D };
    var kh3: [H * n * D]f32 = undefined; // replicate the shared k/v rows across the kv heads
    var vh3: [H * n * D]f32 = undefined;
    for (0..@intCast(H)) |h| {
        for (0..@intCast(n * D)) |i| {
            kh3[h * n * D + i] = kh[i];
            vh3[h * n * D + i] = vh[i];
        }
    }
    const kb = try arrFrom(s, &kh3, &.{ H, n, D });
    defer _ = mlx.mlx_array_free(kb);
    const vb = try arrFrom(s, &vh3, &.{ H, n, D });
    defer _ = mlx.mlx_array_free(vb);
    try mlx.check(mlx.mlx_reshape(&kvk, kb, &sh, 4, s));
    var vview = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vview);
    try mlx.check(mlx.mlx_reshape(&vview, vb, &sh, 4, s));
    var view: trunk.DenseKVView = .{ .k = kvk, .v = vview, .owned = false };
    defer view.deinit();

    // Naive f32 reference on the same host numbers: scores over the tail view + sink column,
    // bias = table[h][x][clamp(t+n−S−i, 0, ext)] (the padded slot ext rides the table) for real
    // columns, 0 at the column n; only the qk product is scaled by 1/sqrt(D) — the reference
    // soft_max/flash kernel computes scale*qk + kq_b + mask, so the bias enters unscaled (the
    // (qk + bias)*scale form dilutes the bias by sqrt(D) and pins the attention); keep = causal
    // (i <= t+n−S) AND band (i >= t+n−S−win+1, i.e. d < win) OR the sink column; softmax −max
    // stable; fold onto the view's V rows (the sink column's value row is zero).
    const want = struct {
        fn value(qref: []const f32, tref: []const f32, kref: []const f32, vref: []const f32, xext: usize, xrows3: usize) [H * 12 * D]f32 {
            var out: [H * 12 * D]f32 = undefined;
            const isd = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
            for (0..@intCast(H)) |h| {
                for (0..@intCast(xrows3)) |x| {
                    const t = @divTrunc(x, 3);
                    var scores: [n + 1]f32 = undefined;
                    for (0..@intCast(n)) |i| {
                        const r: i64 = @as(i64, @intCast(t)) + n - S - @as(i64, @intCast(i)); // may be negative: a future cell
                        const idx: usize = @intCast(@min(@max(r, 0), @as(i64, @intCast(xext - 1))));
                        var sc: f32 = 0;
                        for (0..@intCast(D)) |d| sc += qref[(h * xrows3 + x) * D + d] * kref[i * D + d];
                        scores[i] = sc * isd + tref[(h * xrows3 + x) * xext + idx];
                    }
                    scores[n] = 0; // the sink column: qk 0, bias forced to 0
                    var keep: [n + 1]bool = undefined;
                    for (0..@intCast(n)) |i| {
                        const ii: i64 = @intCast(i);
                        const tt: i64 = @intCast(t);
                        keep[i] = (ii <= tt + n - S) and (ii >= tt + n - S - win + 1);
                    }
                    keep[n] = true;
                    var mx: f32 = -std.math.inf(f32);
                    for (0..@intCast(n + 1)) |i| {
                        if (keep[i] and scores[i] > mx) mx = scores[i];
                    }
                    var sum: f32 = 0;
                    var ex: [n + 1]f32 = undefined;
                    for (0..@intCast(n + 1)) |i| {
                        ex[i] = if (keep[i]) @exp(scores[i] - mx) else 0;
                        sum += ex[i];
                    }
                    for (0..@intCast(D)) |d| {
                        var acc: f32 = 0;
                        for (0..@intCast(n)) |i| acc += ex[i] / sum * vref[i * D + d];
                        out[(h * xrows3 + x) * D + d] = acc;
                    }
                }
            }
            return out;
        }
    }.value(&qh, &th, &kh, &vh, ext + 1, @intCast(rows3));

    const got = try relAttention(s, view, q, table, 0, S, true, win, ext);
    defer _ = mlx.mlx_array_free(got);
    const d = try evalData(got);
    for (want, 0..) |wv, i| try testing.expectApproxEqAbs(wv, d[i], 1e-4);
}
