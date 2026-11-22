//! Inkling-2-Mini on the offline tools: the names its source checkpoint gives the imatrix.
const imatrix = @import("../imatrix.zig");

/// The BF16 source checkpoint namespaces its trunk under `model.llm.`.
pub const imatrix_naming = imatrix.Naming{ .layer_prefix = "model.llm.layers." };
