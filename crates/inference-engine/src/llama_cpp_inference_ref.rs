#![allow(unsafe_op_in_unsafe_fn)]
#![allow(dead_code)]

use anyhow::{Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::{LlamaModelParams};
use llama_cpp_2::model::AddBos;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_sys_2 as llama_sys;

use std::num::NonZeroU32;

// funny callback, changes final prediction for some reason
unsafe extern "C" fn evaluation_callback(
    tensor: *mut llama_sys::ggml_tensor,
    ask: bool,
    _user_data: *mut std::ffi::c_void,
) -> bool {
	/*
	// b"attn_norm-0\0"  // -> `norm_x`
	// b"Qcur-0\0"       // -> `q`
	// b"Kcur-0\0"       // -> `k_new`
	// b"Vcur-0\0"       // -> `v_new`
	// b"attn_out-0\0"   // -> `attn_proj_out`
	// b"ffn_norm-0\0"   // -> `norm_h` second rmsnorm
	// b"ffn_gate-0\0"   // -> `ffn_gate`
	// b"ffn_up-0\0"     // -> `ffn_up`
	// b"ffn_swiglu-0\0" // -> `ffn_out`
	// b"ffn_out-0\0"    // -> `ffn_proj_out`
	// b"l_out-0\0"      // -> bef `h` addition
	*/
	const TARGET_TENSOR_NAME: &[u8] = b"Qcur-0\0";

	let name_ptr = (*tensor).name.as_ptr();
	let c_str = std::ffi::CStr::from_ptr(name_ptr);
	let target_cstr = std::ffi::CStr::from_bytes_with_nul(TARGET_TENSOR_NAME).unwrap();

	if c_str == target_cstr {
		let name_str = c_str.to_str().unwrap_or("INVALID_UTF8_NAME");
		if ask {
			println!("[CALLBACK] PLAN: Registering interest in '{}'", name_str);
			return true;
		} else {
			let n_elements = llama_sys::ggml_nelements(tensor) as usize;
			let data_ptr = llama_sys::ggml_get_data(tensor) as *const f32;
			if !data_ptr.is_null() {
				let data_slice = std::slice::from_raw_parts(data_ptr, n_elements);
				println!(
					"[llama_ref] EXEC: Found target tensor '{}'\n  - Type: {:?}\n  - Elements: {}\n  - Dims: [{}, {}, {}, {}]\n  - Data (first 8): {:?}",
					name_str,
					(*tensor).type_,
					n_elements,
					(*tensor).ne[0], (*tensor).ne[1], (*tensor).ne[2], (*tensor).ne[3],
					&data_slice[..8.min(n_elements)]
				);
			}
		}
	}
	false
}

pub fn run_reference_inference(
	model_path: &str,
	prompt: &str,
) -> Result<(u32, Vec<f32>)> {
	let backend = LlamaBackend::init()?;

	let model_params = {
		#[cfg(any(feature = "cuda", feature = "vulkan"))]
		{ LlamaModelParams::default().with_n_gpu_layers(1000) }
		#[cfg(not(any(feature = "cuda", feature = "vulkan")))]
		LlamaModelParams::default()
	};

	let model = LlamaModel::load_from_file(&backend, model_path, &model_params)
		.with_context(|| "unable to load model")?;
	
	let ctx_params = LlamaContextParams::default()
		.with_n_ctx(Some(NonZeroU32::new(2048).unwrap()));
		// .with_cb_eval(Some(evaluation_callback))
		// .with_cb_eval_user_data(std::ptr::null_mut());
	
	let mut ctx = model
		.new_context(&backend, ctx_params)
		.with_context(|| "unable to create the llama_context")?;

	let tokens_list = model
		.str_to_token(&prompt, AddBos::Always)
		.with_context(|| format!("failed to tokenize {prompt}"))?;

	let mut batch = LlamaBatch::new(512, 1);

	let last_index: i32 = (tokens_list.len() - 1) as i32;
	for (i, token) in (0_i32..).zip(tokens_list.into_iter()) {
		let compute_logits = i == last_index;
		batch.add(token, i, &[0], compute_logits)?;
	}

    if batch.n_tokens() == 0 {
        anyhow::bail!("batch is empty");
    }
    println!("[llama_ref] decoding batch with {} tokens", batch.n_tokens());

	ctx.decode(&mut batch)
		.with_context(|| "llama_decode() failed")?;

    let logits = ctx.get_logits_ith(batch.n_tokens() - 1).to_vec();
	let next_token_id = logits
		.iter()
		.enumerate()
		.max_by(|(_, a), (_, b)| a.total_cmp(b))
		.map(|(i, _)| i)
		.unwrap_or(0);

	Ok((next_token_id as u32, logits))
}