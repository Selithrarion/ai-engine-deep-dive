use ndarray::{Array2, s};
use half::f16;

pub struct KVCache {
    pub k_cache: Vec<Array2<f16>>,
    pub v_cache: Vec<Array2<f16>>,
    pub pos: usize,
}

impl KVCache {
    pub fn new(num_layers: usize, max_seq_len: usize, kv_dim: usize) -> Self {
        let k_cache = (0..num_layers)
            .map(|_| Array2::from_elem((max_seq_len, kv_dim), f16::ZERO))
            .collect();
        let v_cache = (0..num_layers)
            .map(|_| Array2::from_elem((max_seq_len, kv_dim), f16::ZERO))
            .collect();
        Self {
            k_cache,
            v_cache,
            pos: 0,
        }
    }

    pub fn update(&mut self, k_new: &Array2<f32>, v_new: &Array2<f32>, layer_idx: usize) {
        let new_seq_len = k_new.dim().0;
        let start = self.pos;
        let end = self.pos + new_seq_len;
        let k_quantized = k_new.mapv(f16::from_f32);
        let v_quantized = v_new.mapv(f16::from_f32);
        self.k_cache[layer_idx].slice_mut(s![start..end, ..]).assign(&k_quantized);
        self.v_cache[layer_idx].slice_mut(s![start..end, ..]).assign(&v_quantized);
    }

    #[allow(dead_code)]
    pub fn advance(&mut self, new_tokens: usize) {
        self.pos += new_tokens;
    }
}