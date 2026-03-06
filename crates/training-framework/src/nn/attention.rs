use super::{Linear};
use engine_core::tensor::{InitKind, Module, TensorContext, TensorLike};

pub struct Attention<C: TensorContext> {
    q_proj: Linear<C>,
    k_proj: Linear<C>,
    v_proj: Linear<C>,
    out_proj: Linear<C>,
    // TODO: multi-head attention?
}

impl<C: TensorContext> Attention<C> {
    pub fn new(
        embed_dim: usize,
        ctx: &C,
    ) -> Self {
        Self {
            q_proj: Linear::new(embed_dim, embed_dim, InitKind::Kaiming, ctx),
            k_proj: Linear::new(embed_dim, embed_dim, InitKind::Kaiming, ctx),
            v_proj: Linear::new(embed_dim, embed_dim, InitKind::Kaiming, ctx),
            out_proj: Linear::new(embed_dim, embed_dim, InitKind::Kaiming, ctx),
        }
    }
}

impl<C: TensorContext> Module<C> for Attention<C> {
    fn forward(&self, x: &C::Tensor, ctx: &C) -> C::Tensor {
        let original_shape = x.shape();
        let batch_size = original_shape[0];
        let seq_len = original_shape[1];
        let embed_dim = original_shape[2];

        let x_reshaped = x.view(vec![batch_size * seq_len, embed_dim], ctx);

        let q_flat = self.q_proj.forward(&x_reshaped, ctx);
        let k_flat = self.k_proj.forward(&x_reshaped, ctx);
        let v_flat = self.v_proj.forward(&x_reshaped, ctx);

        let q = q_flat.view(original_shape.clone(), ctx);
        let k = k_flat.view(original_shape.clone(), ctx);
        let v = v_flat.view(original_shape.clone(), ctx);

        let d_k = q.shape().last().copied().expect("Q should have a shape");
        let scale = 1.0 / (d_k as f32).sqrt();

        let mut scores = q.dot(&k.permute(vec![0, 2, 1], ctx), ctx).mul_scalar(scale, ctx);

        let mask = ndarray::Array2::<f32>::from_shape_fn((seq_len, seq_len), |(i, j)| {
            if j > i { f32::NEG_INFINITY } else { 0.0 }
        });
        let mask_tensor = ctx.from_ndarray(mask.into_dyn());
        scores = scores.add_ctx(&mask_tensor, ctx);

        let weights = scores.softmax(ctx);
        let attention_output = weights.dot(&v, ctx);

        let attention_output_flat = attention_output.view(vec![batch_size * seq_len, embed_dim], ctx);
        let proj_output_flat = self.out_proj.forward(&attention_output_flat, ctx);
        proj_output_flat.view(original_shape.clone(), ctx)
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        [
            self.q_proj.parameters(),
            self.k_proj.parameters(),
            self.v_proj.parameters(),
            self.out_proj.parameters(),
        ]
        .concat()
    }
}
