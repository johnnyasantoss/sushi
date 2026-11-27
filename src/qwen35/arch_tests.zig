//! The test files of `src/qwen35/`, read by `src/tests.zig` and `src/tests_host.zig` through the registry.
//! One `@import("<file>.zig"),` a line: build.zig reads `host_tests` as text.

/// The test files the MLX root `src/tests.zig` runs for this arch.
pub const tests = .{
    @import("qwen35_config.zig"),
    @import("qwen35_state.zig"),
    @import("qwen35_forward.zig"),
    @import("qwen35_fixture_test.zig"),
    @import("qwen35_load.zig"),
    @import("qwen35_kld.zig"),
    @import("arch.zig"),
};

/// The MLX-free test files `src/tests_host.zig` runs for this arch.
pub const host_tests = .{
    @import("qwen35_chat.zig"),
};
