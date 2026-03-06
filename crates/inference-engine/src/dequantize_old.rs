use crate::gguf_parser::{GgmlType};
use std::mem::size_of;
use half::f16;

const QK_K: usize = 256;
const K_SCALE_SIZE: usize = 12;

const QK4_NL: usize = 32;
const Q3_K_HMASK_SIZE: usize = QK_K / 8; // 32
const Q3_K_QS_SIZE: usize = QK_K / 4; // 64
const BLOCK_Q3_K_SIZE: usize = Q3_K_HMASK_SIZE + Q3_K_QS_SIZE + K_SCALE_SIZE + 2; // 32 + 64 + 12 + 2 = 110

const K_MASK1: u32 = 0b00000011_00000011_00000011_00000011;
const K_MASK2: u32 = 0b00001111_00001111_00001111_00001111;

pub fn dequantize_tensor(data: &[u8], ggml_type: u32, num_elements: usize) -> Vec<f32> {
    let ggml_type = GgmlType::from_u32(ggml_type)
        .expect(&format!("Attempted to dequantize an unknown ggml_type: {}", ggml_type));

    match ggml_type {
        GgmlType::F32 => dequantize_f32(data),
        GgmlType::F16 => dequantize_f16(data),
        GgmlType::Q8_0 => dequantize_q8_0(data, num_elements),
        GgmlType::Q4K => dequantize_q4k(data, num_elements),
        GgmlType::Q5_0 => dequantize_q5_0(data, num_elements),
        GgmlType::Q5_1 => dequantize_q5_1(data, num_elements),
        GgmlType::Q3K => dequantize_q3k(data, num_elements),
        GgmlType::IQ4_NL => dequantize_iq4_nl(data, num_elements),
        _ => todo!(),
        // GgmlType::Q6K => dequantize_q6_k(data, num_elements),
    }
}

fn dequantize_f32(data: &[u8]) -> Vec<f32> {
    bytemuck::cast_slice(data).to_vec()
}

fn dequantize_f16(data: &[u8]) -> Vec<f32> {
    let f16_slice: &[f16] = bytemuck::cast_slice(data);
    f16_slice.iter().map(|&x| x.to_f32()).collect()
}

#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockQ8_0 {
    d: u16,
    qs: [i8; 32],
}

const BLOCK_Q8_0_SIZE: usize = std::mem::size_of::<BlockQ8_0>(); // 2 + 32 = 34

fn dequantize_q8_0(data: &[u8], num_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 32;
    let num_blocks = num_elements / BLOCK_SIZE;

    let mut result = Vec::with_capacity(num_elements);

    let expected_len = num_blocks * BLOCK_Q8_0_SIZE;
    if data.len() < expected_len {
        panic!("dequantize_q8_0: Input data too short. Expected {}, got {}", expected_len, data.len());
    }

    for chunk in data[..expected_len].chunks_exact(BLOCK_Q8_0_SIZE) {
        let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let scale = f16::from_bits(d_bits).to_f32();
        for i in 0..BLOCK_SIZE {
            let weight_quantized = chunk[2 + i] as i8;
            result.push(weight_quantized as f32 * scale);
        }
    }
    result
}

#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockQ6K {
    ql: [u8; QK_K / 2],
    qh: [u8; QK_K / 4],
    scales: [i8; QK_K / 16],
    d: u16,
}

const BLOCK_Q6_K_SIZE: usize = size_of::<BlockQ6K>(); // 128 + 64 + 16 + 2 = 210

fn dequantize_q6_k(data: &[u8], num_elements: usize) -> Vec<f32> {
}

#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockQ4K {
    d: u16,
    dmin: u16,
    scales: [u8; 12],
    qs: [u8; QK_K / 2],
}
const BLOCK_Q4_K_SIZE: usize = size_of::<BlockQ4K>(); // 2 + 2 + 12 + 128 = 144

fn dequantize_q4k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / QK_K;
    let expected_len = num_blocks * BLOCK_Q4_K_SIZE;
    if data.len() < expected_len {
        panic!(
            "dequantize_q4k: Input data too short. Expected at least {} bytes, got {}. Possible offset error.",
            expected_len,
            data.len()
        );
    }

    let mut result = Vec::with_capacity(num_elements);

    for (block_idx, chunk) in data[..expected_len].chunks_exact(BLOCK_Q4_K_SIZE).enumerate() {
        let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let dmin_bits = u16::from_le_bytes([chunk[2], chunk[3]]);

        let d = f16::from_bits(d_bits).to_f32();
        let dmin = f16::from_bits(dmin_bits).to_f32();

        let scales_bytes = &chunk[4..16];
        let qs_bytes = &chunk[16..144];

         let mut scales = [0u8; 16];
         scales[0] = scales_bytes[0] & 0b0011_1111;
         scales[1] = scales_bytes[1] & 0b0011_1111;
         scales[2] = scales_bytes[2] & 0b0011_1111;
         scales[3] = scales_bytes[3] & 0b0011_1111;
         scales[4] = scales_bytes[4] & 0b0011_1111;
         scales[5] = scales_bytes[5] & 0b0011_1111;
         scales[6] = (scales_bytes[0] >> 6) | ((scales_bytes[6] & 0b0000_1111) << 2);
         scales[7] = (scales_bytes[1] >> 6) | ((scales_bytes[6] & 0b1111_0000) >> 2);
         scales[8] = (scales_bytes[2] >> 6) | ((scales_bytes[7] & 0b0000_1111) << 2);
         scales[9] = (scales_bytes[3] >> 6) | ((scales_bytes[7] & 0b1111_0000) >> 2);
         scales[10] = (scales_bytes[4] >> 6) | ((scales_bytes[8] & 0b0000_1111) << 2);
         scales[11] = (scales_bytes[5] >> 6) | ((scales_bytes[8] & 0b1111_0000) >> 2);
         scales[12] = scales_bytes[9] & 0b0011_1111;
         scales[13] = scales_bytes[10] & 0b0011_1111;
         scales[14] = (scales_bytes[9] >> 6) | ((scales_bytes[11] & 0b0000_1111) << 2);
         scales[15] = (scales_bytes[10] >> 6) | ((scales_bytes[11] & 0b1111_0000) >> 2);

         let mut scales_idx = 0;
         for group_idx in (0..QK_K).step_by(64) {
             let sc1 = scales[scales_idx] as f32;
             let m1 = scales[scales_idx + 1] as f32;
             let d1 = d * sc1;
             let m1_final = dmin * m1;

             let sc2 = scales[scales_idx + 2] as f32;
             let m2 = scales[scales_idx + 3] as f32;
             let d2 = d * sc2;
             let m2_final = dmin * m2;

             let qs_group = &qs_bytes[group_idx / 2 .. group_idx / 2 + 32];

             for &q_byte in qs_group.iter() {
                 let q = (q_byte & 0x0F) as f32;
                 result.push(d1 * q - m1_final);
             }

             for &q_byte in qs_group.iter() {
                 let q = (q_byte >> 4) as f32;
                 result.push(d2 * q - m2_final);
             }

             scales_idx += 4;
         }
     }
     result
 }

#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockQ5_0 {
    d: u16,
    qh: u32,
    qs: [u8; 16],
}
const BLOCK_Q5_0_SIZE: usize = size_of::<BlockQ5_0>(); // 2 + 4 + 16 = 22

fn dequantize_q5_0(data: &[u8], num_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 32;
    let num_blocks = num_elements / BLOCK_SIZE;
    let mut result = vec![0.0f32; num_elements];

    let expected_len = num_blocks * BLOCK_Q5_0_SIZE;
    if data.len() < expected_len {
        panic!("dequantize_q5_0: Input data too short. Expected {}, got {}", expected_len, data.len());
    }

    for (block_idx, chunk) in data[..expected_len].chunks_exact(BLOCK_Q5_0_SIZE).enumerate() {
        let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let scale = f16::from_bits(d_bits).to_f32();
        let qh = u32::from_le_bytes([chunk[2], chunk[3], chunk[4], chunk[5]]);
        let qs = &chunk[6..22];

        let base = block_idx * BLOCK_SIZE;

        for j in 0..(BLOCK_SIZE / 2) {
            let qs_byte = qs[j];

            let xh_0 = ((qh >> j) << 4) & 0b0001_0000;
            let xh_1 = ((qh >> (j + 12)) << 4) & 0b0001_0000;

            let x0 = ((qs_byte & 0b0000_1111) | (xh_0 as u8)) as i32 - 16;
            let x1 = ((qs_byte >> 4) | (xh_1 as u8)) as i32 - 16;

            result[base + j] = x0 as f32 * scale;
            result[base + j + 16] = x1 as f32 * scale;
        }
    }
    result
}
#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockQ5_1 {
    d: u16,
    m: u16,
    qh: u32,
    qs: [u8; 16],
}
const BLOCK_Q5_1_SIZE: usize = size_of::<BlockQ5_1>(); // 2 + 2 + 4 + 16 = 24
fn dequantize_q5_1(data: &[u8], num_elements: usize) -> Vec<f32> {
    const BLOCK_SIZE: usize = 32;
    let num_blocks = num_elements / BLOCK_SIZE;
    let mut result = vec![0.0f32; num_elements];

    let expected_len = num_blocks * BLOCK_Q5_1_SIZE;
    if data.len() < expected_len {
        panic!("dequantize_q5_1: Input data too short. Expected {}, got {}", expected_len, data.len());
    }

    for (block_idx, chunk) in  data[..expected_len].chunks_exact(BLOCK_Q5_1_SIZE).enumerate() {
        let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let m_bits = u16::from_le_bytes([chunk[2], chunk[3]]);
        let scale = f16::from_bits(d_bits).to_f32();
        let min = f16::from_bits(m_bits).to_f32();
        let qh = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let qs = &chunk[8..24];

        let base = block_idx * BLOCK_SIZE;

        for j in 0..(BLOCK_SIZE / 2) {
            let qs_byte = qs[j];

            let xh_0 = ((qh >> j) << 4) & 0b0001_0000;
            let xh_1 = ((qh >> (j + 12)) << 4) & 0b0001_0000;

            let x0 = (qs_byte & 0b0000_1111) | (xh_0 as u8);
            let x1 = (qs_byte >> 4) | (xh_1 as u8);

            result[base + j] = x0 as f32 * scale + min;
            result[base + j + 16] = x1 as f32 * scale + min;
        }
    }
    result
}
#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockQ3K {
    hmask: [u8; Q3_K_HMASK_SIZE],
    qs: [u8; Q3_K_QS_SIZE],
    scales: [u8; K_SCALE_SIZE],
    d: u16,
}
const _: () = assert!(size_of::<BlockQ3K>() == BLOCK_Q3_K_SIZE);
fn dequantize_q3k(data: &[u8], num_elements: usize) -> Vec<f32> {
    let num_blocks = num_elements / QK_K;
    let mut output = Vec::with_capacity(num_blocks * QK_K);

    let expected_len = num_blocks * BLOCK_Q3_K_SIZE;
    if data.len() < expected_len {
        panic!("dequantize_q3k: Input data too short. Expected {}, got {}", expected_len, data.len());
    }

    for chunk in data[..expected_len].chunks_exact(BLOCK_Q3_K_SIZE) {
        let hmask = &chunk[0..Q3_K_HMASK_SIZE];
        let qs = &chunk[Q3_K_HMASK_SIZE .. Q3_K_HMASK_SIZE + Q3_K_QS_SIZE];
        let scales_bytes = &chunk[Q3_K_HMASK_SIZE + Q3_K_QS_SIZE .. Q3_K_HMASK_SIZE + Q3_K_QS_SIZE + K_SCALE_SIZE];
        let d_bits = u16::from_le_bytes([chunk[BLOCK_Q3_K_SIZE - 2], chunk[BLOCK_Q3_K_SIZE - 1]]);

        let d_all = f16::from_bits(d_bits).to_f32();

        let mut aux = [0u32; 4];
        aux[0] = u32::from_le_bytes([scales_bytes[0], scales_bytes[1], scales_bytes[2], scales_bytes[3]]);
        aux[1] = u32::from_le_bytes([scales_bytes[4], scales_bytes[5], scales_bytes[6], scales_bytes[7]]);
        aux[2] = u32::from_le_bytes([scales_bytes[8], scales_bytes[9], scales_bytes[10], scales_bytes[11]]);

        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & K_MASK2) | (((tmp >> 4) & K_MASK1) << 4);
        aux[3] = ((aux[1] >> 4) & K_MASK2) | (((tmp >> 6) & K_MASK1) << 4);
        aux[0] = (aux[0] & K_MASK2) | ((tmp & K_MASK1) << 4);
        aux[1] = (aux[1] & K_MASK2) | (((tmp >> 2) & K_MASK1) << 4);

        let scales: [i8; 16] = unsafe { std::mem::transmute(aux) };

        let mut scales_idx = 0;
        let mut q_offset = 0;

        for _ in 0..2 {
            let mut hmask_m = 1u8;
            let mut shift = 0;

            for _ in 0..4 {
                let dl_0 = d_all * (scales[scales_idx] as f32 - 32.0);
                scales_idx += 1;
                let dl_1 = d_all * (scales[scales_idx] as f32 - 32.0);
                scales_idx += 1;

                for l in 0..16 {
                    let q_val = (qs[q_offset + l] >> shift) & 0b00000011;
                    let h_val = if (hmask[l] & hmask_m) != 0 { 0 } else { 4 };
                    output.push(dl_0 * ((q_val as i8 - h_val) as f32));
                }

                for l in 0..16 {
                    let q_val = (qs[q_offset + l + 16] >> shift) & 0b00000011;
                    let h_val = if (hmask[l + 16] & hmask_m) != 0 { 0 } else { 4 };
                    output.push(dl_1 * ((q_val as i8 - h_val) as f32));
                }

                shift += 2;
                hmask_m <<= 1;
            }
            q_offset += 32;
        }
    }
    output
}
#[repr(C, packed)]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct BlockIQ4NL {
    d: u16,
    qs: [u8; QK4_NL / 2],
}
const BLOCK_IQ4_NL_SIZE: usize = size_of::<BlockIQ4NL>(); // 2 + 16 = 18
fn dequantize_iq4_nl(data: &[u8], num_elements: usize) -> Vec<f32> {
    // const KVALUES_IQ4NL: [f32; 16] = [
    //     -1.000000, -0.769231, -0.538462, -0.307692, -0.076923, 0.153846, 0.384615, 0.615385,
    //     0.846154,  1.076923,  1.307692,  1.538462,  1.769231,  2.000000,  2.230769,  2.461538,
    // ];
    const KVALUES_IQ4NL: [f32; 16] = [
        -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
        1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
    ];

    let num_blocks = num_elements / QK4_NL;
    let mut result = vec![0.0f32; num_elements];

    let expected_len = num_blocks * BLOCK_IQ4_NL_SIZE;
    if data.len() < expected_len {
        panic!("dequantize_iq4_nl: too short");
    }

    for (block_idx, chunk) in data[..expected_len].chunks_exact(BLOCK_IQ4_NL_SIZE).enumerate() {
        let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        let scale = f16::from_bits(d_bits).to_f32();
        let qs = &chunk[2..18];

        for i in 0..16 {
            let low_nibble = qs[i] & 0b0000_1111;
            let high_nibble = qs[i] >> 4;
            result[block_idx * QK4_NL + i] = KVALUES_IQ4NL[low_nibble as usize] * scale;
            result[block_idx * QK4_NL + i + 16] = KVALUES_IQ4NL[high_nibble as usize] * scale;
        }
    }
    result
}