use cubecl::{
    prelude::*,
    wgpu::{WgpuRuntime, WgpuDevice},
    Runtime,
};
use engine_kernels::attention::*;
use engine_kernels::flash_attention::*;
use std::time::Instant;
use engine_kernels::softmax_naive::softmax_naive_kernel;

fn compute_block_k(head_dim: u32, max_shared_bytes: u32) -> u32 {
    let bytes_per_element = size_of::<f32>() as u32;
    let arrays = 2;
    let max_block_k = max_shared_bytes / (arrays * head_dim * bytes_per_element);

    let mut block_k = 1;
    while block_k * 2 <= max_block_k {
        block_k *= 2;
    }

    block_k
}

fn main() {
    pollster::block_on(async {
        let device = WgpuDevice::default();
        let client = WgpuRuntime::client(&device);

        for &seq_len in &[256_u32, 2048, 4096] {
            let head_dim: u32 = 64;
            let n = (seq_len * head_dim) as usize;
            let n_scores = (seq_len * seq_len) as usize;

            println!("\n── seq_len = {} ──", seq_len);

            let q_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.001).sin()).collect();
            let k_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.002).cos()).collect();
            let v_data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.003).sin()).collect();

            let q_handle = client.create_from_slice(f32::as_bytes(&q_data));
            let k_handle = client.create_from_slice(f32::as_bytes(&k_data));
            let v_handle = client.create_from_slice(f32::as_bytes(&v_data));

            let scores_handle = client.empty(n_scores * size_of::<f32>());
            let probs_handle = client.empty(n_scores * size_of::<f32>());
            let output_naive_handle = client.empty(n * size_of::<f32>());

            let scores_dim = CubeDim::new_2d(16, 16);
            let scores_count = CubeCount::new_2d(
                (seq_len + 15) / 16,
                (seq_len + 15) / 16,
            );

            let output_dim = CubeDim::new_2d(16, 16);
            let output_count = CubeCount::new_2d(
                (seq_len + 15) / 16,
                (head_dim + 15) / 16,
            );

            let softmax_dim = CubeDim::new_1d(256);
            let softmax_count = CubeCount::new_1d((seq_len + 255) / 256);

            unsafe {
                let _ = attention_scores_kernel::launch::<f32, WgpuRuntime>(
                    &client,
                    scores_count.clone(),
                    scores_dim,
                    ArrayArg::from_raw_parts::<f32>(&q_handle, n, 1),
                    ArrayArg::from_raw_parts::<f32>(&k_handle, n, 1),
                    ArrayArg::from_raw_parts::<f32>(&scores_handle, n_scores, 1),
                    seq_len,
                    head_dim,
                );
                let _ = softmax_naive_kernel::launch::<f32, WgpuRuntime>(
                    &client,
                    softmax_count.clone(),
                    softmax_dim,
                    ArrayArg::from_raw_parts::<f32>(&scores_handle, n_scores, 1),
                    ArrayArg::from_raw_parts::<f32>(&probs_handle, n_scores, 1),
                    seq_len,
                );
                let _ = attention_output_kernel::launch::<f32, WgpuRuntime>(
                    &client,
                    output_count.clone(),
                    output_dim,
                    ArrayArg::from_raw_parts::<f32>(&probs_handle, n_scores, 1),
                    ArrayArg::from_raw_parts::<f32>(&v_handle, n, 1),
                    ArrayArg::from_raw_parts::<f32>(&output_naive_handle, n, 1),
                    seq_len,
                    head_dim,
                );
            }
            let _ = client.sync().await;

            let n_runs = 5;
            let start = Instant::now();
            for _ in 0..n_runs {
                unsafe {
                    let _ = attention_scores_kernel::launch::<f32, WgpuRuntime>(
                        &client,
                        scores_count.clone(),
                        scores_dim,
                        ArrayArg::from_raw_parts::<f32>(&q_handle, n, 1),
                        ArrayArg::from_raw_parts::<f32>(&k_handle, n, 1),
                        ArrayArg::from_raw_parts::<f32>(&scores_handle, n_scores, 1),
                        seq_len,
                        head_dim,
                    );
                    let _ = softmax_naive_kernel::launch::<f32, WgpuRuntime>(
                        &client,
                        softmax_count.clone(),
                        softmax_dim,
                        ArrayArg::from_raw_parts::<f32>(&scores_handle, n_scores, 1),
                        ArrayArg::from_raw_parts::<f32>(&probs_handle, n_scores, 1),
                        seq_len,
                    );
                    let _ = attention_output_kernel::launch::<f32, WgpuRuntime>(
                        &client,
                        output_count.clone(),
                        output_dim,
                        ArrayArg::from_raw_parts::<f32>(&probs_handle, n_scores, 1),
                        ArrayArg::from_raw_parts::<f32>(&v_handle, n, 1),
                        ArrayArg::from_raw_parts::<f32>(&output_naive_handle, n, 1),
                        seq_len,
                        head_dim,
                    );
                }
            }
            let _ = client.sync().await;
            let naive_ms = start.elapsed().as_secs_f64() * 1000.0 / n_runs as f64;

            //
            // flash
            //
            let output_flash_handle = client.empty(n * size_of::<f32>());
            let properties = client.properties();
            let max_shared = properties.hardware.max_shared_memory_size;
            println!("max sh memory: {} bytes", max_shared);
            let block_size = compute_block_k(head_dim, max_shared as u32);

            // let features = &client.properties().features;
            // println!("{:#?}", features);

            let threads_per_workgroup: u32 = 256;
            let num_workgroups = seq_len.div_ceil(threads_per_workgroup);

            let flash_dim = CubeDim::new_1d(threads_per_workgroup);
            let flash_count = CubeCount::new_1d(num_workgroups);

            unsafe {
                flash_attention_kernel::launch::<f32, WgpuRuntime>(
                    &client,
                    flash_count.clone(),
                    flash_dim,
                    ArrayArg::from_raw_parts::<f32>(&q_handle, n, 1),
                    ArrayArg::from_raw_parts::<f32>(&k_handle, n, 1),
                    ArrayArg::from_raw_parts::<f32>(&v_handle, n, 1),
                    ArrayArg::from_raw_parts::<f32>(&output_flash_handle, n, 1),
                    seq_len,
                    head_dim,
                    block_size,
                ).expect("err");
            }
            let _ = client.sync().await;

            let start = Instant::now();
            for _ in 0..n_runs {
                unsafe {
                    flash_attention_kernel::launch::<f32, WgpuRuntime>(
                        &client,
                        flash_count.clone(),
                        flash_dim,
                        ArrayArg::from_raw_parts::<f32>(&q_handle, n, 1),
                        ArrayArg::from_raw_parts::<f32>(&k_handle, n, 1),
                        ArrayArg::from_raw_parts::<f32>(&v_handle, n, 1),
                        ArrayArg::from_raw_parts::<f32>(&output_flash_handle, n, 1),
                        seq_len,
                        head_dim,
                        block_size,
                    ).expect("err");
                }
            }
            let _ = client.sync().await;
            let flash_ms = start.elapsed().as_secs_f64() * 1000.0 / n_runs as f64;

            let naive_bytes = client.read_one(output_naive_handle);
            let naive_result = f32::from_bytes(&naive_bytes);

            let flash_bytes = client.read_one(output_flash_handle);
            let flash_result = f32::from_bytes(&flash_bytes);

            let mut max_diff: f32 = 0.0;
            for i in 0..n {
                let diff = (naive_result[i] - flash_result[i]).abs();
                max_diff = max_diff.max(diff);
            }

            let naive_mem_mb = (n_scores * size_of::<f32>() * 2 + n * size_of::<f32>()) as f64 / 1_000_000.0;
            let flash_mem_mb = (n * size_of::<f32>()) as f64 / 1_000_000.0;

            println!(
                "  Naive:  {:>8.2} ms | memory: {:>8.1} MB",
                naive_ms, naive_mem_mb
            );
            println!(
                "  Flash:  {:>8.2} ms | memory: {:>8.1} MB",
                flash_ms, flash_mem_mb
            );
            println!(
                "  Speedup: {:.2}x | Memory saved: {:.0}%",
                naive_ms / flash_ms,
                (1.0 - flash_mem_mb / naive_mem_mb) * 100.0
            );
            println!(
                "  Max diff: {:.2e} {}",
                max_diff,
                if max_diff < 1e-3 {
                    "(GOOD)"
                } else {
                    "(BAD ❌)"
                }
            );
        }
    });
}