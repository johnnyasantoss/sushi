//! Inkling-2-Mini media: the PE tower's claims, its pad-to-40 processor and the encode scratch the
//! fit checks bill. The reference pads bottom-right to a multiple of patch·merge and never
//! resizes an in-cap image — "the reference does not resize" (llamacpp mtmd-image.cpp:2159) — so
//! this processor pads (it never upscales) and only shrinks an image past the engine's pixel cap.
//! Images only: the pack's template rejects audio and ships no video token.
const std = @import("std");
const chat = @import("../chat.zig");
const log = @import("../log.zig");
const model = @import("../model.zig");
const model_weights = @import("../model_weights.zig");
const vision_common = @import("../vision_common.zig");
const inkling2_vision = @import("inkling2_vision.zig");

pub const mode = .inkling2;
pub const Tower = inkling2_vision.Tower;
pub const scratchBytes = inkling2_vision.encodeScratchBytes;

pub fn claims(config: *const model.ModelConfig) bool {
    if (config.inkling2) |ink| return ink.vision != null;
    return false;
}

pub fn preproc(config: *const model.ModelConfig) chat.VisionPreproc {
    if (config.inkling2) |ink| if (ink.vision) |v| return .{
        .mode = .inkling2,
        .patch = v.patch,
        .tps = v.temporal,
        .merge = v.merge,
    };
    return .{};
}

pub fn initTower(allocator: std.mem.Allocator, config: model.ModelConfig, weights: *model_weights.Weights) !Tower {
    const tower = try Tower.init(allocator, config, weights);
    const v = config.inkling2.?.vision.?;
    log.info("Vision encoder: Inkling2 PE ViT (depth={d}, hidden={d}, heads={d}, merge={d}, out_hidden={d})\n", .{
        v.layers, v.dim, v.heads, v.merge, v.text_dim,
    });
    return tower;
}

/// Pad bottom-right to a multiple of patch·merge (no upscale, the reference's rule), or — an
/// image whose padded area passes the engine's pixel cap — the reference's ratio-preserving
/// shrink: round-align first, then floor to the factor until the area fits
/// (llamacpp `calc_size_preserved_ratio`, mtmd-image.cpp:123).
pub fn resize(vp: chat.VisionPreproc, factor: u32, src_h: u32, src_w: u32) vision_common.Resized {
    const bounds = vision_common.effectivePixelBounds(vp.min_pixels, vp.max_pixels);
    const w: u64 = alignUp(src_w, factor);
    const h: u64 = alignUp(src_h, factor);
    if (w > 0 and h > 0 and w * h <= bounds.max) return .{ .h = @intCast(h), .w = @intCast(w) };

    var sw: u64 = @max(factor, roundBy(src_w, factor));
    var sh: u64 = @max(factor, roundBy(src_h, factor));
    if (sw * sh > bounds.max) {
        const area = @as(f64, @floatFromInt(@as(u64, src_w) * src_h));
        const beta = @sqrt(area / @as(f64, @floatFromInt(bounds.max)));
        sw = @max(factor, floorBy(src_w, factor, beta));
        sh = @max(factor, floorBy(src_h, factor, beta));
    }
    return .{ .h = @intCast(sh), .w = @intCast(sw) };
}

fn alignUp(x: u32, factor: u32) u64 {
    const fx: u64 = factor;
    return ((@as(u64, x) + fx - 1) / fx) * fx;
}

fn roundBy(x: u32, factor: u32) u64 {
    const q = @as(f64, @floatFromInt(x)) / @as(f64, @floatFromInt(factor));
    return @as(u64, @intFromFloat(@round(q))) * factor; // std::round, half away from zero
}

fn floorBy(x: u32, factor: u32, beta: f64) u64 {
    const q = @as(f64, @floatFromInt(x)) / beta / @as(f64, @floatFromInt(factor));
    return @as(u64, @intFromFloat(@floor(q))) * factor;
}

/// The normalized CHW plane of an in-cap image: the image top-left, padded bottom-right. The
/// reference pads with a raw −1 pixel and then normalizes (x−127.5)/127.5 over the whole canvas
/// (mtmd-image.cpp:2168 + mtmd-impl.h:949), so the padded area lands at −128.5/127.5 — negative
/// (a real pixel's floor is exactly −1), telling padded patches from black ones. An over-cap
/// image arrives already shrunk by `resize` and is resampled whole, no pad.
pub fn normalizeChw(
    allocator: std.mem.Allocator,
    vp: chat.VisionPreproc,
    dst: []f32,
    rgb: []const u8,
    src_h: u32,
    src_w: u32,
    dst_h: u32,
    dst_w: u32,
    frames: u32,
) !void {
    _ = vp;
    _ = frames;
    if (dst_h < src_h or dst_w < src_w) {
        // Shrink path: the reference resizes the canvas with its default BICUBIC
        // (mtmd-model.h:89; inkling2v never overrides it), then normalizes — which this does.
        return vision_common.resizeRgbBicubicNormalizedChw(allocator, dst, rgb, src_h, src_w, dst_h, dst_w);
    }
    const plane: usize = @as(usize, dst_h) * dst_w;
    if (dst.len != 3 * plane or rgb.len != 3 * @as(usize, src_h) * src_w) return error.InvalidImageBuffer;
    const pad: f32 = -128.5 / 127.5;
    @memset(dst, pad);
    const src_plane: usize = @as(usize, src_h) * src_w;
    for (0..3) |c| {
        const cc: usize = c;
        for (0..src_plane) |p| {
            dst[cc * plane + p / src_w * dst_w + p % src_w] = @as(f32, rgb[p * 3 + cc]) / 127.5 - 1.0;
        }
    }
}
