use ndarray::{s, Array1, Array2, Array3};
use std::collections::HashMap;
use std::sync::Arc;
use thiserror::Error;
use crate::{dequantize, gguf_parser, onnx_parser, ModelConfig, TinyLlama};
use crate::gguf_parser::GgmlType;
use crate::layers::{Linear, MoeLayer, TransformerBlock, FFN};
use crate::onnx_parser::WeightsMap;
enum Tensor {
    D1(Arc<Array1<f32>>),
    D2(Arc<Array2<f32>>),
    D3(Arc<Array3<f32>>),
}

#[derive(Error, Debug)]
pub enum LoaderError {
    #[error("tensor '{0}' not found")]
    TensorNotFound(String),
    #[error("metadata key '{0}' not found")]
    MetadataNotFound(String),
    #[error("metadata key '{0}' has wrong type, expected {1}")]
    MetadataWrongType(String, String),
    #[error("tensor '{0}' has wrong dimension, expected {1}d, found {2}d")]
    TensorWrongDim(String, usize, usize),
    #[error("failed to create array for tensor '{0}': {1}")]
    ArrayCreation(String, ndarray::ShapeError),
    #[error("onnx parsing error: {0}")]
    Onnx(#[from] onnx_parser::OnnxError),
    #[error("unsupported onnx ops found: {0:?}")]
    UnsupportedOps(Vec<String>),
}

fn get_metadata_value<'a, T>(
	metadata: &'a HashMap<String, gguf_parser::GgufValue>,
	key: &str,
	type_name: &str,
	extractor: impl Fn(&'a gguf_parser::GgufValue) -> Option<T>,
) -> Result<T, LoaderError> {
    let value = metadata.get(key).ok_or_else(|| LoaderError::MetadataNotFound(key.to_string()))?;
    extractor(value).ok_or_else(|| LoaderError::MetadataWrongType(key.to_string(), type_name.to_string()))
}

pub fn build_llama_model(gguf_file: &gguf_parser::GgufFile<'_>) -> Result<TinyLlama, LoaderError> {
    let mut tensors: HashMap<String, Tensor> = HashMap::new();

    println!("--- loading and dequantizing tensors ---");
    for (name, tensor_info) in &gguf_file.tensor_info_map {
        let data = gguf_file.tensors.get(name)
            .unwrap_or_else(|| panic!("Data for tensor '{}' not found in gguf_file.tensors", name));

        println!("[LOADER] Processing tensor: '{}', Type: {:?}, Shape: {:?}", name, GgmlType::from_u32(tensor_info.ggml_type), tensor_info.dimensions);

        let num_elements = tensor_info.dimensions.iter().product::<u64>() as usize;
        let dequantized_data =
            dequantize::dequantize_tensor(&data, tensor_info.ggml_type, num_elements);

        if tensor_info.dimensions.len() == 3 {
            let shape = (
                tensor_info.dimensions[0] as usize,
                tensor_info.dimensions[1] as usize,
                tensor_info.dimensions[2] as usize,
            );
            let array = Array3::from_shape_vec(shape, dequantized_data).map_err(|e| LoaderError::ArrayCreation(name.clone(), e))?;
            tensors.insert(name.clone(), Tensor::D3(Arc::new(array)));
        } else if tensor_info.dimensions.len() == 2 {
            let shape = (
                tensor_info.dimensions[0] as usize,
                tensor_info.dimensions[1] as usize,
            );
            let array = Array2::from_shape_vec(shape, dequantized_data).map_err(|e| LoaderError::ArrayCreation(name.clone(), e))?;

            let needs_transpose = name.ends_with(".weight")
                && !name.starts_with("token_embd")
                && !name.contains("_norm.weight");

            let final_array = if needs_transpose {
                println!("[LOADER] Transposing tensor '{}' from {:?} to {:?}", name, array.dim(), array.t().dim());
                array.t().into_owned()
            } else {
                array
            };

            tensors.insert(name.clone(), Tensor::D2(Arc::new(final_array)));
        } else if tensor_info.dimensions.len() == 1 {
            let array = Array1::from_vec(dequantized_data);
            tensors.insert(name.clone(), Tensor::D1(Arc::new(array)));
        }
    }

    let get_u32 = |key| -> u32 {
        get_metadata_value(&gguf_file.metadata, key, "U32", |v| v.as_u32()).unwrap()
    };
    let get_f32 = |key| -> f32 {
        get_metadata_value(&gguf_file.metadata, key, "F32", |v| v.as_f32()).unwrap()
    };

    let num_heads = get_u32("llama.attention.head_count") as usize;
    let num_kv_heads = get_u32("llama.attention.head_count_kv") as usize;
    let embed_dim = get_u32("llama.embedding_length") as usize;
    let context_length = get_u32("llama.context_length") as usize;
    let block_count = get_u32("llama.block_count") as usize;
    let rope_theta = get_f32("llama.rope.freq_base");
    let rms_epsilon = get_f32("llama.attention.layer_norm_rms_epsilon");

    let expert_count = gguf_file.metadata
        .get("llama.expert_count")
        .and_then(|v| v.as_u32()).map(|v| v as usize).unwrap_or(0);

    let num_experts_per_tok = gguf_file.metadata
        .get("llama.expert_used_count")
        .and_then(|v| v.as_u32()).map(|v| v as usize).unwrap_or(0);

    let config = ModelConfig {
        num_heads,
        num_kv_heads,
        head_dim: embed_dim / num_heads,
        rope_theta,
        context_length,
        rms_epsilon,
        kv_dim: embed_dim / num_heads * num_kv_heads,
        num_experts_per_tok,
    };
    
    let get_d3 = |name: &str| -> Result<Arc<Array3<f32>>, LoaderError> {
        match tensors.get(name) {
            Some(Tensor::D3(arr)) => Ok(arr.clone()),
            Some(_) => Err(LoaderError::TensorWrongDim(name.to_string(), 3, 2)), // simplified
            None => Err(LoaderError::TensorNotFound(name.to_string())),
        }
    };
    let get_d2 = |name: &str| -> Result<Arc<Array2<f32>>, LoaderError> {
        match tensors.get(name) {
            Some(Tensor::D2(arr)) => Ok(arr.clone()),
            Some(_) => Err(LoaderError::TensorWrongDim(name.to_string(), 2, 1)), // simplified
            None => Err(LoaderError::TensorNotFound(name.to_string())),
        }
    };
    let get_d1 = |name: &str| -> Result<Arc<Array1<f32>>, LoaderError> {
        match tensors.get(name) {
            Some(Tensor::D1(arr)) => Ok(arr.clone()),
            Some(_) => Err(LoaderError::TensorWrongDim(name.to_string(), 1, 2)), // simplified
            None => Err(LoaderError::TensorNotFound(name.to_string())),
        }
    };

    let mut blocks = Vec::with_capacity(block_count);
    for i in 0..block_count {
        let moe_layer = if expert_count > 0 {
            let ffn_gate_exps = get_d3(&format!("blk.{}.ffn_gate_exps.weight", i))?;
            let ffn_down_exps = get_d3(&format!("blk.{}.ffn_down_exps.weight", i))?;
            let ffn_up_exps = get_d3(&format!("blk.{}.ffn_up_exps.weight", i))?;

            let mut experts = Vec::with_capacity(expert_count);
            for expert_idx in 0..expert_count {
                let expert_ffn = FFN {
                    gate: Linear::new(Arc::new(ffn_gate_exps.slice(s![expert_idx, .., ..]).to_owned()), None),
                    down: Linear::new(Arc::new(ffn_down_exps.slice(s![expert_idx, .., ..]).to_owned()), None),
                    up: Linear::new(Arc::new(ffn_up_exps.slice(s![expert_idx, .., ..]).to_owned()), None),
                };
                experts.push(expert_ffn);
            }

            MoeLayer {
                router: Linear::new(get_d2(&format!("blk.{}.ffn_gate_inp.weight", i))?, None),
                experts,
            }
        } else {
            let ffn = FFN {
                gate: Linear::new(get_d2(&format!("blk.{}.ffn_gate.weight", i))?, None),
                down: Linear::new(get_d2(&format!("blk.{}.ffn_down.weight", i))?, None),
                up: Linear::new(get_d2(&format!("blk.{}.ffn_up.weight", i))?, None),
            };
            MoeLayer { router: Linear::new(Arc::new(Array2::zeros((0,0))), None), experts: vec![ffn] }
        };

        let block = TransformerBlock {
            attn_norm: get_d1(&format!("blk.{}.attn_norm.weight", i))?,
            ffn_norm: get_d1(&format!("blk.{}.ffn_norm.weight", i))?,
            attn_q: Linear::new(get_d2(&format!("blk.{}.attn_q.weight", i))?, None),
            attn_k: Linear::new(get_d2(&format!("blk.{}.attn_k.weight", i))?, None),
            attn_v: Linear::new(get_d2(&format!("blk.{}.attn_v.weight", i))?, None),
            attn_output: Linear::new(get_d2(&format!("blk.{}.attn_output.weight", i))?, None),
            moe: moe_layer,
        };
        blocks.push(block);
    }

    let output_weight = if let Some(tensor) = tensors.get("output.weight") {
        match tensor {
            Tensor::D2(arr) => arr.clone(),
            _ => return Err(LoaderError::TensorWrongDim("output.weight".to_string(), 2, 1)),
        }
    } else {
        let token_embd = get_d2("token_embd.weight")?;
        Arc::new(token_embd.t().into_owned())
    };

    let model = TinyLlama {
        token_embeddings: get_d2("token_embd.weight")?,
        output_norm: get_d1("output_norm.weight")?,
        output_layer: Linear::new(output_weight, None),
        blocks,
        config,
    };

    println!(
        "Successfully built TinyLlama model with config: num_heads={}, head_dim={}, rope_theta={}",
        model.config.num_heads, model.config.head_dim, model.config.rope_theta
    );

    Ok(model)
}

// just trying to get weights to support current arch similar to gguf
pub fn build_model_from_onnx(
    weights: &WeightsMap,
) -> Result<TinyLlama, LoaderError> {
    let get_weight = |name: &str| {
        weights.get(name).ok_or_else(|| LoaderError::TensorNotFound(name.to_string()))
    };

    let get_weight_2d = |name: &str| -> Result<Arc<Array2<f32>>, LoaderError> {
        let (shape, data) = get_weight(name)?;
        if shape.len() != 2 {
            return Err(LoaderError::TensorWrongDim(name.to_string(), 2, shape.len()));
        }
        let arr = Array2::from_shape_vec((shape[0], shape[1]), data.to_vec())
            .map_err(|e| LoaderError::ArrayCreation(name.to_string(), e))?;
        Ok(Arc::new(arr))
    };

    let get_weight_1d = |name: &str| -> Result<Arc<Array1<f32>>, LoaderError> {
        let (shape, data) = get_weight(name)?;
        if shape.len() != 1 {
            return Err(LoaderError::TensorWrongDim(name.to_string(), 1, shape.len()));
        }
        Ok(Arc::new(Array1::from_vec(data.to_vec())))
    };

    // let (emb_shape, _) = get_weight("model.embed_tokens.weight")?;
    // let embed_dim = emb_shape[1];

    let (cos_cache_shape, _) = get_weight("cos_cache")?;
    let context_length = cos_cache_shape[0];
    let head_dim = cos_cache_shape[1];

    let (q_proj_shape, _) = get_weight("model.layers.0.attn.q_proj.MatMul.weight")?;
    let num_heads = q_proj_shape[1] / head_dim;

    let (k_proj_shape, _) = get_weight("model.layers.0.attn.k_proj.MatMul.weight")?;
    let num_kv_heads = k_proj_shape[1] / head_dim;

    let num_layers = (0..)
        .take_while(|i| weights.contains_key(&format!("model.layers.{}.attn.q_proj.MatMul.weight", i)))
        .count();

    let config = ModelConfig {
        num_heads,
        num_kv_heads,
        head_dim,
        rope_theta: 10000.0,  // TODO: parse
        context_length,
        rms_epsilon: 1e-5,  // TODO: parse
        kv_dim: num_kv_heads * head_dim,
        num_experts_per_tok: 0,
    };

    let mut blocks = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let prefix = format!("model.layers.{}", i);

        let block = TransformerBlock {
            attn_norm: get_weight_1d(&format!("{}.input_layernorm.weight", prefix))?,
            ffn_norm: get_weight_1d(&format!("{}.post_attention_layernorm.weight", prefix))?,
            attn_q: Linear::new(get_weight_2d(&format!("{}.attn.q_proj.MatMul.weight", prefix))?, None),
            attn_k: Linear::new(get_weight_2d(&format!("{}.attn.k_proj.MatMul.weight", prefix))?, None),
            attn_v: Linear::new(get_weight_2d(&format!("{}.attn.v_proj.MatMul.weight", prefix))?, None),
            attn_output: Linear::new(get_weight_2d(&format!("{}.attn.o_proj.MatMul.weight", prefix))?, None),
            moe: MoeLayer {
                router: Linear::new(Arc::new(Array2::zeros((0,0))), None),
                experts: vec![FFN {
                    gate: Linear::new(get_weight_2d(&format!("{}.mlp.gate_proj.MatMul.weight", prefix))?, None),
                    down: Linear::new(get_weight_2d(&format!("{}.mlp.down_proj.MatMul.weight", prefix))?, None),
                    up: Linear::new(get_weight_2d(&format!("{}.mlp.up_proj.MatMul.weight", prefix))?, None),
                }],
            },
        };
        blocks.push(block);
    }

    let model = TinyLlama {
        token_embeddings: get_weight_2d("model.embed_tokens.weight")?,
        output_norm: get_weight_1d("model.norm.weight")?, // TODO: recheck
        output_layer: Linear::new(get_weight_2d("lm_head.MatMul.weight")?, None),
        blocks,
        config,
    };

    println!(
        "successfully built tinylama model from onnx with config: num_heads={}, head_dim={}, rope_theta={}",
        model.config.num_heads, model.config.head_dim, model.config.rope_theta
    );

    Ok(model)
}

