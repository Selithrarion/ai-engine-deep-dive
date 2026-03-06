// #![allow(dead_code)]
// use cubecl_hip_sys::{hipLaunchKernel, hipStreamSynchronize, hipStream_t, dim3};
// use std::ffi::c_void;
// use std::os::raw::c_int;
//
// unsafe extern "C" {
//     pub fn vec_add(a: *const f32, b: *const f32, c: *mut f32, n: i32);
//     fn hip_matmul(
//         host_a: *const f32,
//         host_b: *const f32,
//         host_c: *mut f32,
//         m: c_int,
//         n: c_int,
//         k: c_int,
//     );
// }
//
// pub fn launch_vec_add(a_gpu: *const c_void, b_gpu: *const c_void, c_gpu: *mut c_void, n: usize) {
//     let block_size = 256;
//     let grid_size = (n + block_size - 1) / block_size;
//
//     let stream: hipStream_t = std::ptr::null_mut();
//
//     unsafe {
//         hipLaunchKernel(
//             vec_add as *const c_void,
//             dim3 { x: grid_size as u32, y: 1, z: 1 },
//             dim3 { x: block_size as u32, y: 1, z: 1 },
//             std::ptr::null_mut(),
//             stream,
//             [a_gpu, b_gpu, c_gpu, &n as *const _ as *mut c_void].as_mut_ptr(),
//         );
//         hipStreamSynchronize(stream);
//     }
// }
//
// pub fn gpu_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
//     let mut c = vec![0.0f32; m * n];
//
//     unsafe {
//         hip_matmul(
//             a.as_ptr(),
//             b.as_ptr(),
//             c.as_mut_ptr(),
//             m as c_int,
//             n as c_int,
//             k as c_int,
//         );
//     }
//
//     c
// }