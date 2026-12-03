//! The test files of `src/inkling2/`, read by `src/tests.zig` and `src/tests_host.zig` through the registry.
//! One `@import("<file>.zig"),` a line: build.zig reads `host_tests` as text.

/// The test files the MLX root `src/tests.zig` runs for this arch.
pub const tests = .{
    @import("inkling2_config.zig"),
    @import("inkling2_attention.zig"),
    @import("inkling2_state.zig"),
    @import("inkling2_forward.zig"),
    @import("inkling2_load.zig"),
    @import("inkling2_dflash.zig"),
    @import("inkling2_kld.zig"),
    @import("arch.zig"),
};

/// The MLX-free test files `src/tests_host.zig` runs for this arch.
pub const host_tests = .{
    @import("inkling2_chat.zig"),
};
