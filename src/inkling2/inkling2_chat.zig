//! Inkling-2-Mini's chat face: the effort words its template takes (`arch/chat.zig` reads it).
const eff = @import("../effort.zig");

pub const model_types = [_][]const u8{ "inkling2_loop", "inkling2_loop_text" };

pub const fixtures = @import("inkling2_fixtures.zig");

/// The template maps its own words onto a 0..1 thinking scale: none (off), minimal, low, medium, high (its default),
/// xhigh and max. Every row sends a word the `effort_map` knows; the off row sends `none` (scale 0.0).
pub const effort: eff.Offer = .{ .table = eff.makeSpec("inkling2_loop", "Inkling-2-Mini", &.{ .off, .minimal, .low, .medium, .high, .xhigh, .max }, &.{}, true, .{ .default = .high, .rows = .{
    .{ .offered = true, .sends = .{ .word = .off } },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = true, .sends = .{ .word = .medium } },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = true, .sends = .{ .word = .max } },
} }) };
