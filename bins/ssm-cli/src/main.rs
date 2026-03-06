use cubecl::{
    prelude::*,
    wgpu::{WgpuRuntime, WgpuDevice},
    Runtime,
};
use engine_kernels::ssm::ssm_scan_kernel;
use std::time::Instant;

fn ssm_scan_cpu(disc_a: &[f32], disc_b: &[f32], c: &[f32]) -> Vec<f32> {
    let mut h = 0.0;
    let mut y = Vec::with_capacity(disc_a.len());

    for i in 0..disc_a.len() {
        // h_t = A_t * h_{t-1} + B_t * x_t
        h = disc_a[i] * h + disc_b[i];

        // y_t = C_t * h_t
        y.push(c[i] * h);
    }
    y
}

fn main() {
    pollster::block_on(async {
        println!("--- SSM scan (mamba) benchmark ---");

        let device = WgpuDevice::default();
        let client = WgpuRuntime::client(&device);

        let seq_len = 1024;

        let disc_a_data: Vec<f32> = (0..seq_len).map(|_| 0.95).collect();
        let disc_b_data: Vec<f32> = (0..seq_len).map(|i| (i as f32 * 0.1).sin()).collect();
        let c_data: Vec<f32> = (0..seq_len).map(|_| 1.0).collect();
        let dummy_input: Vec<f32> = vec![0.0; seq_len as usize];

        let start_cpu = Instant::now();
        let cpu_result = ssm_scan_cpu(&disc_a_data, &disc_b_data, &c_data);
        let cpu_duration = start_cpu.elapsed();
        println!("cpu time: {:.2?}", cpu_duration);

        let input_handle = client.create_from_slice(f32::as_bytes(&dummy_input));
        let disc_a_handle = client.create_from_slice(f32::as_bytes(&disc_a_data));
        let disc_b_handle = client.create_from_slice(f32::as_bytes(&disc_b_data));
        let c_handle = client.create_from_slice(f32::as_bytes(&c_data));

        let scan_a_handle = client.empty(seq_len as usize * size_of::<f32>());
        let scan_bx_handle = client.empty(seq_len as usize * size_of::<f32>());
        let output_handle = client.empty(seq_len as usize * size_of::<f32>());

        let cube_dim = CubeDim::new_1d(seq_len);
        let cube_count = CubeCount::new_1d(1);

        unsafe {
            ssm_scan_kernel::launch::<f32, WgpuRuntime>(
                &client,
                cube_count,
                cube_dim,
                ArrayArg::from_raw_parts::<f32>(&input_handle, seq_len as usize, 1),
                ArrayArg::from_raw_parts::<f32>(&disc_a_handle, seq_len as usize, 1),
                ArrayArg::from_raw_parts::<f32>(&disc_b_handle, seq_len as usize, 1),
                ArrayArg::from_raw_parts::<f32>(&c_handle, seq_len as usize, 1),
                ArrayArg::from_raw_parts::<f32>(&scan_a_handle, seq_len as usize, 1),
                ArrayArg::from_raw_parts::<f32>(&scan_bx_handle, seq_len as usize, 1),
                ArrayArg::from_raw_parts::<f32>(&output_handle, seq_len as usize, 1),
                seq_len,
            ).expect("err");
        }

        client.sync().await.expect("err");

        let gpu_bytes = client.read_one(output_handle);
        let gpu_result = f32::from_bytes(&gpu_bytes);

        let mut max_diff = 0.0;
        for i in 0..seq_len as usize {
            let diff = (cpu_result[i] - gpu_result[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if i < 10 {
                println!("i={}: CPU={:.4}, GPU={:.4}", i, cpu_result[i], gpu_result[i]);
            }
        }

        println!("\nmax difference: {:.6}", max_diff);
        if max_diff < 1e-3 {
            println!("GPU result matches CPU!");
        } else {
            println!("result mismatch");
        }
    });
}