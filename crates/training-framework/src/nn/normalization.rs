use engine_core::tensor::{InitKind, Module, TensorContext, TensorLike};

pub struct LayerNorm<C: TensorContext> {
    weight: C::Tensor,
    bias: C::Tensor,
    epsilon: f32,
}

impl<C: TensorContext> LayerNorm<C> {
    pub fn new(normalized_shape_dim: usize, ctx: &C) -> Self {
        Self {
            weight: ctx.new_weight(vec![normalized_shape_dim], InitKind::Ones, "weight"),
            bias: ctx.new_weight(vec![normalized_shape_dim], InitKind::Zeros, "bias"),
            epsilon: 1e-5,
        }
    }
}

impl<C: TensorContext> Module<C> for LayerNorm<C> {
       fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        inputs.layer_norm(&self.weight, &self.bias, self.epsilon, ctx)
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}

pub struct RMSNorm<C: TensorContext> {
    weight: C::Tensor,
    epsilon: f32,
}

impl<C: TensorContext> RMSNorm<C> {
    pub fn new(normalized_shape_dim: usize, ctx: &C) -> Self {
        Self {
            weight: ctx.new_weight(vec![normalized_shape_dim], InitKind::Ones, "weight"),
            epsilon: 1e-5,
        }
    }
}

impl<C: TensorContext> Module<C> for RMSNorm<C> {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        inputs.rms_norm(&self.weight, self.epsilon, ctx)
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        vec![self.weight.clone()]
    }
}