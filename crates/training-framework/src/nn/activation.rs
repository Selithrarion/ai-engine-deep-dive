use engine_core::tensor::{Module, TensorContext, TensorLike};

pub struct ReLU;
impl<C: TensorContext> Module<C> for ReLU {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        inputs.relu(ctx)
    }
}

pub struct Tanh;
impl<C: TensorContext> Module<C> for Tanh {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        inputs.tanh(ctx)
    }
}