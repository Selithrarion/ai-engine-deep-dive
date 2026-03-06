use engine_core::tensor::{Module, TensorContext};

pub struct Sequential<C: TensorContext> {
    layers: Vec<Box<dyn Module<C>>>,
}

impl<C: TensorContext> Sequential<C> {
    pub fn new(layers: Vec<Box<dyn Module<C>>>) -> Self {
        Self { layers }
    }
}

impl<C: TensorContext> Module<C> for Sequential<C> {
    fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor {
        self.layers.iter().fold(inputs.clone(), |acc, layer| layer.forward(&acc, ctx))
    }

    fn parameters(&self) -> Vec<C::Tensor> {
        self.layers.iter().flat_map(|l| l.parameters()).collect()
    }
}