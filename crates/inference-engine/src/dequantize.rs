use crate::candle_ref_k_quants::{BlockQ4K, GgmlType as KsGgmlType, BlockQ3K, BlockQ5_0, BlockQ5_1, BlockQ8_0, BlockQ6K, BlockQ2K};
use crate::gguf_parser::GgmlType;
use half::f16;

pub fn dequantize_tensor(data: &[u8], ggml_type: u32, num_elements: usize) -> Vec<f32> {
    let ggml_type = GgmlType::from_u32(ggml_type).expect(&format!(
        "Attempted to dequantize an unknown ggml_type: {}",
        ggml_type
    ));

    let mut dequantized_data = vec![0.0f32; num_elements];

    match ggml_type {
        GgmlType::F32 => {
            let f32_slice: &[f32] = bytemuck::cast_slice(data);
            dequantized_data.copy_from_slice(f32_slice);
        }
        GgmlType::F16 => {
            let f16_slice: &[f16] = bytemuck::cast_slice(data);
            for (i, &val) in f16_slice.iter().enumerate() {
                dequantized_data[i] = val.to_f32();
            }
        }
        GgmlType::Q8_0 => {
            let blocks: &[BlockQ8_0] = bytemuck::cast_slice(data);
            BlockQ8_0::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::Q2K => {
            let blocks: &[BlockQ2K] = bytemuck::cast_slice(data);
            BlockQ2K::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::Q4K => {
            let blocks: &[BlockQ4K] = bytemuck::cast_slice(data);
            BlockQ4K::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::Q5_0 => {
            let blocks: &[BlockQ5_0] = bytemuck::cast_slice(data);
            BlockQ5_0::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::Q5_1 => {
            let blocks: &[BlockQ5_1] = bytemuck::cast_slice(data);
            BlockQ5_1::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::Q6K => {
            let blocks: &[BlockQ6K] = bytemuck::cast_slice(data);
            BlockQ6K::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::Q3K => {
            let blocks: &[BlockQ3K] = bytemuck::cast_slice(data);
            BlockQ3K::to_float(blocks, &mut dequantized_data);
        }
        GgmlType::IQ4_NL => {
            const QK4_NL: usize = 32;
            const KVALUES_IQ4NL: [f32; 16] = [
                -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
                1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
            ];
            let num_blocks = num_elements / QK4_NL;
            for block_idx in 0..num_blocks {
                let chunk_start = block_idx * 18;
                let chunk = &data[chunk_start .. chunk_start + 18];
                let d_bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                let scale = f16::from_bits(d_bits).to_f32();
                let qs = &chunk[2..18];

                for i in 0..16 {
                    let low_nibble = qs[i] & 0x0F;
                    let high_nibble = qs[i] >> 4;
                    dequantized_data[block_idx * QK4_NL + i] = KVALUES_IQ4NL[low_nibble as usize] * scale;
                    dequantized_data[block_idx * QK4_NL + i + 16] = KVALUES_IQ4NL[high_nibble as usize] * scale;
                }
            }
        }
        _ => todo!("{:?} is not yet implemented.", ggml_type),
    }

    dequantized_data
}