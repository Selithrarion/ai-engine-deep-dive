use crate::autograd::TensorValue;
use crate::autograd::ops::apply_op;
use crate::autograd::ops::CrossEntropyOp;
use engine_core::tensor::{TensorLike};
use std::rc::Rc;

pub fn mse_loss(predictions: &TensorValue, targets: &TensorValue) -> TensorValue {
	let error = predictions - targets;
	(&error * &error).mean()
}

pub fn cross_entropy_loss(predictions: &TensorValue, targets: &TensorValue) -> TensorValue {
    apply_op(Rc::new(CrossEntropyOp), vec![predictions, targets], &predictions.device())
}