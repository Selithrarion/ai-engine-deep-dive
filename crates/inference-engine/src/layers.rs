use crate::{kv_cache::KVCache, math, math::RotaryCache, ModelConfig};
use ndarray::{s, Array1, Array2, ArrayBase, Axis, Ix2};
use std::sync::Arc;

#[derive(Debug)]
pub struct Linear {
    pub weight: Arc<Array2<f32>>, // [in_features, out_features]
    pub bias: Option<Arc<Array1<f32>>>,
}

impl Linear {
    pub fn new(weight: Arc<Array2<f32>>, bias: Option<Arc<Array1<f32>>>) -> Self {
        Self { weight, bias }
    }

    pub fn forward<S>(&self, x: &ArrayBase<S, Ix2>) -> Array2<f32>
    where
        S: ndarray::Data<Elem = f32>,
    {
        assert_eq!(
            x.dim().1,
            self.weight.dim().0,
            "Linear layer shape mismatch: input cols {} != weight rows {}",
            x.dim().1,
            self.weight.dim().0
        );
        let mut result = x.dot(&*self.weight);
        if let Some(bias) = &self.bias {
            result += &**bias;
        }
        result
    }
}

#[derive(Debug)]
pub struct FFN {
    pub gate: Linear,
    pub down: Linear,
    pub up: Linear,
}

impl FFN {
    pub fn forward(&self, x: &Array2<f32>) -> Array2<f32> {
        let ffn_out = math::swiglu(x, &self.up.weight, &self.gate.weight);
        self.down.forward(&ffn_out)
    }
}

#[derive(Debug)]
pub struct MoeLayer {
    pub router: Linear,
    pub experts: Vec<FFN>,
}

impl MoeLayer {
    // TODO: naive
    pub fn forward(&self, x: &Array2<f32>, config: &ModelConfig) -> Array2<f32> {
        let (seq_len, embed_dim) = x.dim();

        let router_logits = self.router.forward(x);
        let expert_weights = math::softmax(&router_logits);
        let mut final_output = Array2::zeros((seq_len, embed_dim));

        for i in 0..seq_len {
            let token_expert_weights = expert_weights.row(i);

            let mut indexed_weights: Vec<(usize, &f32)> =
                token_expert_weights.iter().enumerate().collect();
            indexed_weights
                .sort_unstable_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));

            let top_k_experts = &indexed_weights[..config.num_experts_per_tok];
            let top_k_sum = top_k_experts.iter().map(|(_, w)| **w).sum::<f32>();

            let token_input = x.row(i).insert_axis(Axis(0)); // [1, embed_dim]
            let mut weighted_outputs = Array2::zeros((1, embed_dim));

            for (expert_idx, weight) in top_k_experts {
                let expert_output = self.experts[*expert_idx].forward(&token_input.to_owned());
                weighted_outputs.scaled_add(**weight / top_k_sum, &expert_output);
            }

            final_output.row_mut(i).assign(&weighted_outputs.row(0));
        }

        final_output
    }
}

#[derive(Debug)]
pub struct TransformerBlock {
    pub attn_norm: Arc<Array1<f32>>,
    pub ffn_norm: Arc<Array1<f32>>,
    pub attn_q: Linear,
    pub attn_k: Linear,
    pub attn_v: Linear,
    pub attn_output: Linear,
    pub moe: MoeLayer,
}

impl TransformerBlock {
    pub fn forward(
        &self,
        x: &Array2<f32>,
        config: &ModelConfig,
        layer_idx: usize,
        kv_cache: &mut KVCache,
        rotary_cache: &RotaryCache,
    ) -> Array2<f32> {
        let (current_seq_len, _) = x.dim();

        let norm_x = math::rmsnorm(x, &self.attn_norm, config.rms_epsilon);

        let q = self.attn_q.forward(&norm_x);
        let k_new = self.attn_k.forward(&norm_x);
        let v_new = self.attn_v.forward(&norm_x);

        kv_cache.update(&k_new, &v_new, layer_idx);

        let k_total_len = kv_cache.pos + current_seq_len;

        let k = kv_cache.k_cache[layer_idx]
            .slice(s![..k_total_len, ..])
            .mapv(|x| x.to_f32());
        let v = kv_cache.v_cache[layer_idx]
            .slice(s![..k_total_len, ..])
            .mapv(|x| x.to_f32());

        let (q_seq_len, embed_dim) = q.dim();

        let num_heads = config.num_heads;
        let num_kv_heads = config.num_kv_heads;
        let head_dim = config.head_dim;
        let n_rep = num_heads / num_kv_heads;

        let q_heads = q
            .to_shape((q_seq_len, num_heads, head_dim))
            .unwrap()
            .permuted_axes([1, 0, 2]);
        let k_heads = k
            .to_shape((k_total_len, num_kv_heads, head_dim))
            .unwrap()
            .permuted_axes([1, 0, 2]);
        let v_heads = v
            .to_shape((k_total_len, num_kv_heads, head_dim))
            .unwrap()
            .permuted_axes([1, 0, 2]);

        let mut q_rope = q_heads.to_owned();
        for h in 0..num_heads {
            let mut q_head = q_rope.slice_mut(s![h, .., ..]);
            math::apply_rope_inplace(&mut q_head, kv_cache.pos, rotary_cache);
        }

        let mut k_rope = k_heads.to_owned();
        for h in 0..num_kv_heads {
            let mut k_head = k_rope.slice_mut(s![h, .., ..]);
            math::apply_rope_inplace(&mut k_head, 0, rotary_cache);
        }

        let mut attention_heads = Vec::with_capacity(num_heads);

        let mask = if q_seq_len > 1 {
            let mut mask_mat = Array2::zeros((q_seq_len, k_total_len));
            for r in 0..q_seq_len {
                for c in (kv_cache.pos + r + 1)..k_total_len {
                    mask_mat[[r, c]] = f32::NEG_INFINITY;
                }
            }
            Some(mask_mat)
        } else {
            None
        };

        // TODO: build static graph similar to training engine?
        // TODO: make parrallel
        for h in 0..num_heads {
            let kv_h = h / n_rep;

            let q_h = q_rope.slice(s![h, .., ..]);
            let k_h = k_rope.slice(s![kv_h, .., ..]);
            let v_h = v_heads.slice(s![kv_h, .., ..]);

            attention_heads.push(math::attention(
                &q_h,
                &k_h,
                &v_h,
                mask.as_ref(),
            ));
        }

        let attention_out = ndarray::stack(
            Axis(0),
            &attention_heads.iter().map(|a| a.view()).collect::<Vec<_>>(),
        )
        .unwrap();

        let permuted = attention_out.permuted_axes([1, 0, 2]).to_owned();
        let concatenated_heads = permuted.to_shape((q_seq_len, embed_dim)).unwrap();

        let attn_proj_out = self.attn_output.forward(&concatenated_heads);

        let h = x + &attn_proj_out;

        let norm_h = math::rmsnorm(&h, &self.ffn_norm, config.rms_epsilon);

        let ffn_proj_out = if config.num_experts_per_tok > 0 {
            self.moe.forward(&norm_h, config)
        } else {
            self.moe.experts[0].forward(&norm_h)
        };

        // if layer_idx == 0 {
        //     println!("\n=== BLOCK 0 DEBUG ===");
        //     println!("Input `x` (first 5):      {:?}", x.slice(s![0, ..5]));
        //     println!("`norm_x` (first 5):       {:?}", norm_x.slice(s![0, ..5]));
        //     println!("`Q` (first 5):            {:?}", q.slice(s![0, ..5]));
        //     println!("`K_new` (first 5):        {:?}", k_new.slice(s![0, ..5]));
        //     println!("`attn_proj_out` (first 5):{:?}", attn_proj_out.slice(s![0, ..5]));
        //     println!("`ffn_proj_out` sum:       {}", ffn_proj_out.sum());
        // }

        h + ffn_proj_out
    }
}
