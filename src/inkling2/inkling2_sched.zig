//! Inkling-2-Mini scheduler slot: the shared defaults for batching, restore and write-through
//! (the bring-up takes them all), plus the step-7 answer on grouped MTP rounds.
const scheduler = @import("../scheduler.zig");

const Slot = scheduler.Slot;

/// Can this slot's MTP round join the grouped verify? No: the Markov head builds ONE memoized
/// draft block per round from its own context KV — a serial chain, not batched head rows
/// (`batches_head_rows` / `buildBatchedChains` are not declared), so a grouped tick would
/// have nothing to merge. The refusal keeps the slot on the plain solo MTP tick.
pub fn mtpGroupable(_: *const Slot) bool {
    return false;
}
