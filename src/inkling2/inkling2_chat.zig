//! Inkling-2-Mini's chat face: the effort words its template takes (`arch/chat.zig` reads it).
const eff = @import("../effort.zig");
const arch_chat = @import("../arch/chat.zig");

pub const model_types = [_][]const u8{ "inkling2_loop", "inkling2_loop_text" };

pub const fixtures = @import("inkling2_fixtures.zig");

// The checkpoint's template sorts tool-call arguments with `dictsort`, which the engine cannot parse; the fixture
// is the same template on the engine's vocabulary (`keys() | sort` renders the same bytes), pinned to the encoder.
pub const pin: arch_chat.Pin = .{ .template = @embedFile("../fixtures/inkling2_chat_template.jinja"), .image_placeholder = "<|unused_200054|>" };

/// The template reads `reasoning_effort` on sushi's ladder dialect, so the served words are low (0.2), medium (0.7),
/// high (0.9) and xhigh (0.99); max folds to xhigh. The default request renders high → 0.9, byte-identical to the
/// references' absent-effort render (the0.99 path put the rows=1 serve on a fork-prone route — see
/// docs/inkling2-arch.md "Effort-dependent quality"). The template's own `none` and `minimal` spellings are not
/// reachable in this dialect, and it never reads `enable_thinking`: thinking off is not served.
pub const effort: eff.Offer = .{ .table = eff.makeSpec("inkling2_loop", "Inkling-2-Mini", &.{ .low, .medium, .high, .xhigh }, &.{}, false, .{ .default = .high, .rows = .{
    .{ .offered = false },
    .{ .offered = true, .sends = .{ .word = .low } },
    .{ .offered = true, .sends = .{ .word = .medium } },
    .{ .offered = true, .sends = .{ .word = .high } },
    .{ .offered = true, .sends = .{ .word = .xhigh } },
    .{ .offered = false, .sends = .{ .word = .xhigh }, .fold_to = .xhigh },
} }) };
