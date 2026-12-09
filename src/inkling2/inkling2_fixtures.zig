//! Inkling-2-Mini fixtures: the EXL3 pack's `config.json` and its chat template, reached through the chat face
//! (`arch/chat.zig` `Fixtures`). The BF16 source config arrives with the converter step.

/// The pristine `config.json` of grant-ai/Inkling-2-Mini-EXL3-4bpw (`model_type: inkling2_loop`).
pub const config = @embedFile("../fixtures/model-configs/inkling2_loop.json");

/// `chat_template.jinja`, byte-for-byte as the pack ships it.
pub const template = @embedFile("../fixtures/inkling2_chat_template.jinja");
