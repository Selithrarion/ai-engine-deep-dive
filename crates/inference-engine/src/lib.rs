use ndarray::{Array1, Array2};
use std::sync::Arc;

pub mod dequantize;
pub mod gguf_parser;
pub mod kv_cache;
pub mod layers;
pub mod model_loader;
pub mod tokenizer;
// pub mod llama_ref;
pub mod candle_ref_k_quants;
pub mod candle_ref_utils;
pub mod math;
pub mod onnx_parser;
pub mod vision_layers;
pub mod onnx_graph_loader;

pub struct ModelConfig {
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub context_length: usize,
    pub rms_epsilon: f32,
    pub kv_dim: usize,
    pub num_experts_per_tok: usize,
}

pub struct TinyLlama {
    pub token_embeddings: Arc<Array2<f32>>,
    pub blocks: Vec<layers::TransformerBlock>,
    pub output_norm: Arc<Array1<f32>>,
    pub output_layer: layers::Linear,
    pub config: ModelConfig,
}
