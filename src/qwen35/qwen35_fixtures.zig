//! Qwen3.8-27B's committed config and chat template, MLX-free, for its own tests and the shared ones
//! (`arch/chat.zig` `Fixtures`, the config pins), reached through its chat face.

/// The pristine `config.json` of Qwen/Qwen3.8-27B (BF16 source, `model_type: qwen3_5`).
pub const config = @embedFile("../fixtures/model-configs/qwen3_5.json");

/// The stock chat template the source ships.
pub const template = @embedFile("../fixtures/qwen38_27b_chat_template.jinja");

/// The source text config as it ships: dense (no MoE keys), plain rope, a 262144 window.
pub const shipped =
    \\{
    \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
    \\  "model_type": "qwen3_5",
    \\  "text_config": {
    \\    "model_type": "qwen3_5_text",
    \\    "hidden_size": 5120, "num_hidden_layers": 64, "full_attention_interval": 4,
    \\    "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
    \\    "intermediate_size": 17408, "attn_output_gate": true, "output_gate_type": "swish",
    \\    "linear_num_key_heads": 16, "linear_num_value_heads": 48,
    \\    "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    \\    "vocab_size": 248320, "eos_token_id": 248044, "max_position_embeddings": 262144,
    \\    "rms_norm_eps": 1e-6,
    \\    "rope_parameters": {
    \\      "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
    \\      "mrope_section": [11, 11, 10], "mrope_interleaved": true
    \\    }
    \\  }
    \\}
;

/// A converted pack's text config: every dense MLP rides one EXL3 expert (E=1, top-k=1).
pub const pack_e1 =
    \\{
    \\  "architectures": ["Qwen3_5ForConditionalGeneration"],
    \\  "model_type": "qwen3_5",
    \\  "text_config": {
    \\    "model_type": "qwen3_5_text",
    \\    "hidden_size": 5120, "num_hidden_layers": 64, "full_attention_interval": 4,
    \\    "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
    \\    "intermediate_size": 17408, "attn_output_gate": true, "output_gate_type": "swish",
    \\    "num_experts": 1, "num_experts_per_tok": 1, "moe_intermediate_size": 17408,
    \\    "first_k_dense_replace": 0, "mtp_num_hidden_layers": 0,
    \\    "linear_num_key_heads": 16, "linear_num_value_heads": 48,
    \\    "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
    \\    "vocab_size": 248320, "eos_token_id": 248044, "max_position_embeddings": 262144,
    \\    "rms_norm_eps": 1e-6,
    \\    "rope_parameters": {
    \\      "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
    \\      "mrope_section": [11, 11, 10], "mrope_interleaved": true
    \\    }
    \\  }
    \\}
;
