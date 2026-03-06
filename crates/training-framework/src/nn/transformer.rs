use std::ops::Add;
use engine_core::tensor::{InitKind, Module, TensorContext, TensorLike};
use super::{Attention, Embedding, Linear, RMSNorm};

pub struct TinyTransformer<C: TensorContext> {
    token_embedding: Embedding<C>,
    pos_embedding: Embedding<C>,
    norm: RMSNorm<C>,
    attention: Attention<C>,
    output_head: Linear<C>,
}

impl<C: TensorContext> TinyTransformer<C> {
    pub fn new(
        vocab_size: usize,
        seq_len: usize,
        embed_dim: usize,
        ctx: &C,
    ) -> Self {
        Self {
            token_embedding: Embedding::new(vocab_size, embed_dim, ctx),
            pos_embedding: Embedding::new(seq_len, embed_dim, ctx),
            norm: RMSNorm::new(embed_dim, ctx),
            attention: Attention::new(embed_dim, ctx),
            output_head: Linear::new(embed_dim, vocab_size, InitKind::Xavier, ctx),
        }
    }
}

impl<C: TensorContext> Module<C> for TinyTransformer<C> {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        let pos_ids = ctx.range(0, inputs.shape()[1] as i32);

        let tok_embeds = self.token_embedding.forward(inputs, ctx);
        let pos_embeds = self.pos_embedding.forward(&pos_ids, ctx).unsqueeze(0, ctx);
        let mut x = tok_embeds.add_ctx(&pos_embeds, ctx);

        x = self.norm.forward(&x, ctx);
        x = self.attention.forward(&x, ctx);

        let (batch_size, seq_len, embed_dim) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let x_flat = x.view(vec![batch_size * seq_len, embed_dim], ctx);
        let output_flat = self.output_head.forward(&x_flat, ctx);

        output_flat.view(vec![batch_size, seq_len, self.output_head.weights.shape()[1]], ctx)
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        [
            self.token_embedding.parameters(),
            self.pos_embedding.parameters(),
            self.norm.parameters(),
            self.attention.parameters(),
            self.output_head.parameters(),
        ]
        .concat()
    }
}