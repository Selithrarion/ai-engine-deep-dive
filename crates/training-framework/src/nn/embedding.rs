use engine_core::tensor::{InitKind, Module, TensorContext, TensorLike};

pub struct Embedding<C: TensorContext> {
    pub weights: C::Tensor,
}

impl<C: TensorContext> Embedding<C> {
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        ctx: &C,
    ) -> Self {
        let weights = ctx.new_weight(vec![num_embeddings, embedding_dim], InitKind::Xavier, "weights");
        Self {
            weights,
        }
    }
}

impl<C: TensorContext> Module<C> for Embedding<C> {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        inputs.embedding(&self.weights, ctx)
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        vec![self.weights.clone()]
    }
}