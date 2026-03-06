use engine_core::tensor::{InitKind, Module, TensorContext, TensorLike};

#[derive()]
pub struct Linear<C: TensorContext> {
    pub weights: C::Tensor,
    pub bias: Option<C::Tensor>,
}

impl<C: TensorContext> Linear<C> {
    pub fn new(
        in_features: usize,
        out_features: usize,
        init: InitKind,
        ctx: &C,
    ) -> Self {
        let weights = ctx.new_weight(vec![in_features, out_features], init, "weights");
        Self {
            weights,
            bias: None,
        }
    }
}

impl<C: TensorContext> Module<C> for Linear<C> {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        if let Some(bias) = &self.bias {
            inputs.dot(&self.weights, ctx).add_ctx(bias, ctx)
        } else {
            inputs.dot(&self.weights, ctx)
        }
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        let mut params = vec![self.weights.clone()];
        if let Some(bias) = &self.bias {
            params.push(bias.clone());
        }
        params
    }
}