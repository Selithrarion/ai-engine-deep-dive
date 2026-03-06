use std::error::Error;
use ndarray::{Array2, Array3, Array4, Axis};
use std::io::{self, Error as IoError, ErrorKind, Write};
use std::collections::HashMap;
use inference_engine::vision_layers::IntermediateTensor;

use inference_engine::kv_cache::KVCache;
use inference_engine::math::{self, RotaryCache};
use inference_engine::tokenizer::Tokenizer;
use inference_engine::{gguf_parser, model_loader, onnx_parser, onnx_graph_loader, TinyLlama};

// todo: dequant-on-the-fly
// TODO: finish moe (stuff with tokenizer)

const TASK: &str = "llava"; // "llava", "vit", "mnist", "gguf"

const VISION_ENCODER_PATH: &str = "llava-onevision-qwen2-0.5b-ov-hf_vision_encoder_fp16.onnx";
const TEXT_EMBEDDER_PATH: &str = "llava-onevision-qwen2-0.5b-ov-hf_embed_tokens_fp16.onnx";
const DECODER_PATH: &str = "llava-onevision-qwen2-0.5b-ov-hf_decoder_model_merged_fp16.onnx";


// const MODEL_PATH: &str = "Tiny-Moe.Q2_K.gguf";
// const MODEL_PATH: &str = "tinyllama-15M-stories-Q3_K_M.gguf";
// const MODEL_PATH: &str = "vit_base_patch16_224.augreg2_in21k_ft_in1k-ONNX___model_fp32.onnx";
const MODEL_PATH: &str = "vit_base_patch16_224.augreg2_in21k_ft_in1k-ONNX___model_fp32.onnx";

fn run_inference(
    model: &TinyLlama,
    tokenizer: &Tokenizer,
    rotary_cache: &RotaryCache,
    prompt: &str,
    max_new_tokens: usize,
) -> Result<(), Box<dyn Error>> {
    println!("\n--- running forward pass ---");
    print!("prompt: '{}'", prompt);

    let mut all_token_ids = tokenizer.encode(prompt, true)?;

    let mut kv_cache = KVCache::new(model.blocks.len(), model.config.context_length, model.config.kv_dim);
    let mut current_pos = 0;

    for token_count in 0..max_new_tokens {
        let context_len = if token_count == 0 { all_token_ids.len() } else { 1 };
        let start_pos = if token_count == 0 { 0 } else { all_token_ids.len() - 1 };
        let context_indices: Vec<usize> = all_token_ids[start_pos..].iter().map(|&id| id as usize).collect();

        let mut x: Array2<f32> = model.token_embeddings.select(Axis(0), &context_indices).to_owned();

        kv_cache.pos = current_pos;

        for (i, block) in model.blocks.iter().enumerate() {
            x = block.forward(&x, &model.config, i, &mut kv_cache, rotary_cache);
        }

        x = math::rmsnorm(&x, &model.output_norm, model.config.rms_epsilon);
        let last_token_logits = x.row(x.dim().0 - 1);
        let final_logits_matrix = model.output_layer.forward(&last_token_logits.insert_axis(Axis(0)));
        let final_logits = final_logits_matrix.row(0).to_owned();

        let next_token_id = final_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap()).map(|(i, _)| i as u32).unwrap();
        if next_token_id == tokenizer.eos_token_id {
            println!("\n[EOS] model decided to stop generating tokens");
            break;
        }

        let next_token_str = tokenizer.decode(&[next_token_id]);
        print!("{}", next_token_str);
        io::stdout().flush()?;

        all_token_ids.push(next_token_id);
        current_pos += context_len;
    }
    println!();

    Ok(())
}

#[allow(dead_code)]
fn verify_with_reference(
    // model_path: &str,
    // prompt: &str,
    // tokenizer: &Tokenizer,
    // our_id: u32,
    // our_logits: &Array1<f32>,
) -> Result<(), Box<dyn Error>> {
    // println!("\n--- llama.cpp inference ---");
    // let (ref_id, ref_logits) = llama_ref::run_reference_inference(model_path, prompt)?;
    // let ref_token = tokenizer.decode(&[ref_id]);
    // println!("[LLAMA.CPP] greedy sampling predicts next token ID: {} -> '{}'", ref_id, ref_token);
    //
    // if our_id == ref_id {
    //     println!("SUCCESS: predicted token IDs match");
    // } else {
    //     let our_token = tokenizer.decode(&[our_id]);
    //     println!("FAILURE: predicted token IDs DO NOT match");
    //     println!("our impl: {} ('{}'), reference: {} ('{}')", our_id, our_token, ref_id, ref_token);
    // }
    // let diff_sum = our_logits.iter().zip(ref_logits.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>();
    // println!("differences in logits: {}", diff_sum);
    Ok(())
}

fn load_image_as_tensor(path: &str, size: (u32, u32), channels: u32, normalize_imagenet: bool) -> Result<Array4<f32>, Box<dyn Error>> {
    let img = image::open(path)?;

    let img_resized = img.resize_exact(size.0, size.1, image::imageops::FilterType::Nearest);

    let (height, width) = (img_resized.height(), img_resized.width());

    let data = match channels {
        1 => img_resized.to_luma32f().into_raw(),
        3 => img_resized.to_rgb32f().into_raw(),
        _ => return Err("unsupported number of channels: must be 1 or 3".into()),
    };

    let tensor_hwc = Array3::from_shape_vec((height as usize, width as usize, channels as usize), data)?;
    let mut tensor_chw = tensor_hwc.permuted_axes([2, 0, 1]);

    if normalize_imagenet && channels == 3 {
        let mean = [0.485f32, 0.456, 0.406];
        let std = [0.229f32, 0.224, 0.225];

        for c in 0..3 {
            tensor_chw.slice_mut(ndarray::s![c, .., ..]).mapv_inplace(|v| {
                (v - mean[c]) / std[c]
            });
        }
    }

    let tensor_d4_contiguous = tensor_chw.insert_axis(Axis(0)).into_owned();
    println!("NCHW: shape={:?}, min={:.3}, max={:.3}, mean={:.3}",
             tensor_d4_contiguous.shape(),
             tensor_d4_contiguous.iter().cloned().fold(f32::INFINITY, f32::min),
             tensor_d4_contiguous.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
             tensor_d4_contiguous.mean().unwrap_or(f32::NAN));

    Ok(tensor_d4_contiguous)
}

fn run_vision_task() -> Result<(), Box<dyn Error>> {
    let start_time = std::time::Instant::now();

    let model_proto = onnx_parser::load_onnx(MODEL_PATH).expect("failed to load onnx file");
    let vision_model =
        onnx_graph_loader::build_graph_from_onnx(&model_proto).expect("failed to build vision model");
    println!(
        "successfully built vision model with {} nodes",
        vision_model.nodes.len()
    );

    let (image_path, image_name, size, channels, normalize) = if MODEL_PATH.contains("vit") {
        ("cat_224x224.png", "cat_224x224.png", (224, 224), 3, true)
    } else {
        ("mnist_3_28x28.png", "mnist_3_28x28.png", (28, 28), 1, false)
    };

    let image_tensor = load_image_as_tensor(image_path, size, channels, normalize)?;

    println!("running inference on {}...", image_name);
    let output_tensor = vision_model.forward(image_tensor);

    if let IntermediateTensor::D2(output_logits) = output_tensor {
        let logits_row = output_logits.row(0);
        let prediction_id = logits_row.iter().enumerate().max_by(|(_, a), (_, b)| a.partial_cmp(b).expect("found nan in logits")).map(|(i, _)| i).expect("failed to find max logit");

        if MODEL_PATH.contains("vit") {
            let labels_json = std::fs::read_to_string("imagenet-1k-id2label.json").expect("failed to read imagenet-1k-id2label.json");
            let labels: HashMap<String, String> = serde_json::from_str(&labels_json).expect("failed to parse labels json");
            let class_name = labels.get(&prediction_id.to_string()).map_or("unknown class", |s| s.as_str());
            println!("model prediction: {} -> {}", prediction_id, class_name);
        } else {
            println!("model prediction: {}", prediction_id);
        }
    } else {
        eprintln!("error: model output was not a 2d tensor as expected");
    }

    println!("\n--- total inference time: {:?} ---", start_time.elapsed());
    Ok(())
}

fn run_llava_task() -> Result<(), Box<dyn Error>> {
    println!("--- loading llava components ---");
    let vision_proto = onnx_parser::load_onnx(VISION_ENCODER_PATH)?;
    let vision_encoder = onnx_graph_loader::build_graph_from_onnx(&vision_proto)?;
    println!("loaded vision encoder with {} nodes", vision_encoder.nodes.len());

    let embed_proto = onnx_parser::load_onnx(TEXT_EMBEDDER_PATH)?;
    onnx_parser::print_initializers(embed_proto.graph.as_ref().expect("graph not found"));
    let text_embeddings_tensor_proto = onnx_parser::get_initializer(&embed_proto, "weight")
        .expect("could not find 'weight' in embed_tokens.onnx");

    let decoder_proto = onnx_parser::load_onnx(DECODER_PATH)?;
    let decoder_model = onnx_graph_loader::build_graph_from_onnx(&decoder_proto)?;
    println!("loaded decoder model with {} nodes", decoder_model.nodes.len());

    let image_tensor = load_image_as_tensor("cat_224x224.png", (384, 384), 3, true)?;
    let image_features = vision_encoder.forward_generic(IntermediateTensor::D4(image_tensor)).into_d3();
    println!("image features shape: {:?}", image_features.shape());

    // stealing the output from the `get_token_ids.py`
    const IMAGE_TOKEN_ID: u32 = 151646;
    let prompt_tokens: Vec<u32> = vec![151644, 198, 151646, 198, 151645, 198, 12555, 374, 304, 419, 2168, 30];
    println!("prompt tokens: {:?}", prompt_tokens);

    let image_token_pos = prompt_tokens
        .iter()
        .position(|&id| id == IMAGE_TOKEN_ID)
        .expect("<image> token not found in prompt");

    let text_embed_data = onnx_parser::tensor_to_f32(text_embeddings_tensor_proto)?.into_owned();
    let text_embed_shape = onnx_parser::tensor_shape(text_embeddings_tensor_proto);
    let text_embeddings = Array2::from_shape_vec(
        (text_embed_shape[0], text_embed_shape[1]),
        text_embed_data,
    )?;
    println!("text embeddings matrix shape: {:?}", text_embeddings.shape());

    let tokens_before: Vec<_> = prompt_tokens[..image_token_pos].iter().map(|&id| id as usize).collect();
    let tokens_after: Vec<_> = prompt_tokens[image_token_pos + 1..].iter().map(|&id| id as usize).collect();

    let embeds_before = text_embeddings.select(Axis(0), &tokens_before);
    let embeds_after = text_embeddings.select(Axis(0), &tokens_after);
    
    let combined_features = ndarray::concatenate(
        Axis(0),
        &[
            embeds_before.view(),
            image_features.slice(ndarray::s![0, .., ..]),
            embeds_after.view(),
        ],
    )?;
    let combined_batched = combined_features.insert_axis(Axis(0));
    println!("combined features shape: {:?}", combined_batched.shape());

    let output = decoder_model.forward_generic(IntermediateTensor::D3(combined_batched));
    println!("decoder output shape: {}", output.shape_as_string());

    Ok(())
}

fn run_gguf_task() -> Result<(), Box<dyn Error>> {
    println!("loading gguf model from: {}", MODEL_PATH);
    let gguf_file = gguf_parser::load_gguf(MODEL_PATH)?;
    let model = model_loader::build_llama_model(&gguf_file)?;
    let tokenizer = Tokenizer::from_gguf(&gguf_file)?;

    println!("--- pre-calculating rotary embeddings ---");
    let rotary_cache = RotaryCache::new(
        model.config.context_length,
        model.config.head_dim,
        model.config.rope_theta,
    );

    let start_time = std::time::Instant::now();
    run_inference(&model, &tokenizer, &rotary_cache, "the cat sat on the", 20)?;
    println!("\n--- total inference time: {:?} ---", start_time.elapsed());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    match TASK {
        "llava" => run_llava_task(),
        "vit" | "mnist" => run_vision_task(),
        "gguf" => run_gguf_task(),
        _ => {
            Err(Box::new(IoError::new(
                ErrorKind::NotFound,
                format!("unknown task: {}", TASK),
            )))
        }
    }
}
