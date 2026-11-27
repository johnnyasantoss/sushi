//! Qwen3.8-27B's drafter: DFlash2 block drafting, no MTP head. The bundled `dflash2/` sidecar (or `--drafter`)
//! supplies the assistant; the generic block round drafts a whole block and the dense trunk verifies it.
const spec_types = @import("../spec_types.zig");

/// DFlash2 only — the dense 27B ships no MTP head, so there is no `Head` prong (arch/drafter.zig).
pub const kinds = [_]spec_types.Kind{ .dflash2 };

/// The generic block-drafter round; arch/drafter.zig requires nextDflash whenever kinds lists dflash2.
pub const nextDflash = @import("../dflash_round.zig").nextDflash;

/// A dense E=1 verify row costs the same MLP bytes whatever the row count, so verify the whole block
/// (the generic arm) rather than picking rows per round as the MoE Flash-Next does.
pub const dflash_adaptive_rows = false;
