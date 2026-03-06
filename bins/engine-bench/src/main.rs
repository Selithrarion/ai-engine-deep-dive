use cubecl::{
    Runtime,
    prelude::*,
    wgpu::{WgpuDevice, WgpuRuntime},
};
use engine_kernels::sigmoid::sigmoid_kernel;
use inference_engine::math::sigmoid as sigmoid_cpu;
use std::time::Instant;

use burn::backend::Wgpu;
use burn::tensor::{Tensor, TensorData};

type MyBackend = Wgpu;

fn main() {
    pollster::block_on(async {
    let device = WgpuDevice::default();
    let client = WgpuRuntime::client(&device);

    const N_ELEMENTS: usize = 10_000_000;
    const N_RUNS: usize = 10;
    const ROWS: usize = 1000;
    const COLS: usize = N_ELEMENTS / ROWS;
    const VECTORIZATION: LineSize = 4;

    let cpu_data: Vec<f32> = (0..N_ELEMENTS).map(|i| (i as f32 % 10.0) - 5.0).collect();
    let expected: Vec<f32> = cpu_data.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();

    println!("\n── CPU (ndarray) ──");
    {
        let start_cpu = Instant::now();
        for _ in 0..N_RUNS {
            let mut arr = ndarray::Array2::from_shape_vec((ROWS, COLS), cpu_data.clone())
                .expect("shape error");
            sigmoid_cpu(&mut arr);
        }
        let duration_cpu = start_cpu.elapsed();
        println!(
            "  Average: {:.2} ms ({} runs × {} elements)",
            duration_cpu.as_secs_f64() * 1000.0 / N_RUNS as f64,
            N_RUNS,
            N_ELEMENTS
        );
    }

    let cpu_time = {
        let mut arr =
            ndarray::Array2::from_shape_vec((ROWS, COLS), cpu_data.clone()).expect("shape error");

        sigmoid_cpu(&mut arr);

        let start = Instant::now();
        for _ in 0..N_RUNS {
            sigmoid_cpu(&mut arr);
        }
        let dur = start.elapsed();
        println!(
            "  (no-clone) Average: {:.2} ms",
            dur.as_secs_f64() * 1000.0 / N_RUNS as f64
        );
        dur
    };

    println!("\n── GPU (Pure CubeCL kernel) ──");
    let cubecl_time;
    let cubecl_result;
    {
        let input_handle = client.create_from_slice(f32::as_bytes(&cpu_data));
        let output_handle = client.empty(N_ELEMENTS * size_of::<f32>());

        let cube_dim = CubeDim::new_1d(256);
        let num_items = (N_ELEMENTS as u32) / (VECTORIZATION as u32);
        let cube_count = CubeCount::new_1d((num_items + 255) / 256);

        unsafe {
            let _ = sigmoid_kernel::launch::<f32, WgpuRuntime>(
                &client,
                cube_count.clone(),
                cube_dim.clone(),
                ArrayArg::from_raw_parts::<f32>(&input_handle, N_ELEMENTS, VECTORIZATION),
                ArrayArg::from_raw_parts::<f32>(&output_handle, N_ELEMENTS, VECTORIZATION),
            );
        }
        let _ = client.sync().await;

        let start = Instant::now();
        for _ in 0..N_RUNS {
            unsafe {
                let _ = sigmoid_kernel::launch::<f32, WgpuRuntime>(
                    &client,
                    cube_count.clone(),
                    cube_dim.clone(),
                    ArrayArg::from_raw_parts::<f32>(&input_handle, N_ELEMENTS, VECTORIZATION),
                    ArrayArg::from_raw_parts::<f32>(&output_handle, N_ELEMENTS, VECTORIZATION),
                );
            }
        }
        let _ = client.sync().await;
        cubecl_time = start.elapsed();

        println!(
            "  Average: {:.2} ms",
            cubecl_time.as_secs_f64() * 1000.0 / N_RUNS as f64
        );

        let output_bytes = client.read_one(output_handle);
        cubecl_result = f32::from_bytes(&output_bytes).to_vec();
    }

    println!("\n── GPU (Burn native activation::sigmoid) ──");
    let burn_time;
    let burn_result;
    {
        let tensor_data = TensorData::new(cpu_data.clone(), [ROWS, COLS]);
        let burn_tensor: Tensor<MyBackend, 2> = Tensor::from_data(tensor_data, &device);

        let _ = burn::tensor::activation::sigmoid(burn_tensor.clone());
        let _ = client.sync().await;

        let start = Instant::now();
        for _ in 0..N_RUNS {
            let _ = burn::tensor::activation::sigmoid(burn_tensor.clone());
        }
        let _ = client.sync().await;
        burn_time = start.elapsed();

        println!(
            "  Average: {:.2} ms",
            burn_time.as_secs_f64() * 1000.0 / N_RUNS as f64
        );

        let result_tensor = burn::tensor::activation::sigmoid(burn_tensor);
        burn_result = result_tensor
            .into_data()
            .to_vec::<f32>()
            .expect("failed to read burn result");
    }

    println!("\n── Correctness Check (first 8 elements) ──");
    println!(
        "  {:>8} {:>10} {:>10} {:>10}",
        "input", "expected", "cubecl", "burn"
    );
    let mut max_err_cubecl: f32 = 0.0;
    let mut max_err_burn: f32 = 0.0;

    for i in 0..8 {
        println!(
            "  {:>8.3} {:>10.6} {:>10.6} {:>10.6}",
            cpu_data[i], expected[i], cubecl_result[i], burn_result[i]
        );
    }

    for i in 0..N_ELEMENTS {
        let err_c = (expected[i] - cubecl_result[i]).abs();
        let err_b = (expected[i] - burn_result[i]).abs();
        if err_c > max_err_cubecl {
            max_err_cubecl = err_c;
        }
        if err_b > max_err_burn {
            max_err_burn = err_b;
        }
    }

    let tolerance = 1e-5;
    let cubecl_ok = max_err_cubecl < tolerance;
    let burn_ok = max_err_burn < tolerance;

    println!(
        "\n  CubeCL max error: {:.2e} {}",
        max_err_cubecl,
        if cubecl_ok { "✅" } else { "❌" }
    );
    println!(
        "  Burn   max error: {:.2e} {}",
        max_err_burn,
        if burn_ok { "✅" } else { "❌" }
    );

    let cpu_ms = cpu_time.as_secs_f64() * 1000.0 / N_RUNS as f64;
    let cubecl_ms = cubecl_time.as_secs_f64() * 1000.0 / N_RUNS as f64;
    let burn_ms = burn_time.as_secs_f64() * 1000.0 / N_RUNS as f64;

    println!("CPU (ndarray):      {:>8.2} ms", cpu_ms);
    println!("GPU (CubeCL):       {:>8.2} ms", cubecl_ms);
    println!("GPU (Burn native):  {:>8.2} ms", burn_ms);
    println!(
        "CubeCL vs CPU:      {:>8.2}x speedup",
        cpu_ms / cubecl_ms
    );
    println!("Burn vs CPU:        {:>8.2}x speedup", cpu_ms / burn_ms);
    println!(
        "CubeCL vs Burn:     {:>8.2}x",
        burn_ms / cubecl_ms
    );
    });
}
