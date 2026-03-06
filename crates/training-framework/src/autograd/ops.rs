use std::ops::AddAssign;
use super::{un_broadcast_grad, OpContext, TensorValue};
use ndarray::{array, ArrayD, Axis, Ix2};
use std::rc::Rc;
use engine_core::tensor::TensorLike;

pub trait Operation: std::fmt::Debug {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32>;
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>>;
}

pub fn apply_op(op: Rc<dyn Operation>, inputs: Vec<&TensorValue>, device: &engine_core::tensor::Device) -> TensorValue {
    let mut ctx = OpContext::default();
    let out_data = op.forward(&mut ctx, &inputs);
    let out = TensorValue::new(out_data, device);
    out.data.borrow_mut()._prev = inputs.into_iter().cloned().collect();
	out.data.borrow_mut()._ctx = Some((ctx, op));
    out
}

#[derive(Debug)] pub struct AddOp;
impl Operation for AddOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let a = &inputs[0].data.borrow().data;
		let b = &inputs[1].data.borrow().data;
		ctx.saved_shapes.push(a.shape().to_vec());
		ctx.saved_shapes.push(b.shape().to_vec());
		a + b
	}

	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let a_shape = &ctx.saved_shapes[0];
		let b_shape = &ctx.saved_shapes[1];
		vec![un_broadcast_grad(grad_output.clone(), a_shape), un_broadcast_grad(grad_output.clone(), b_shape)]
	}
}

#[derive(Debug)] pub struct MulOp;
impl Operation for MulOp {
    fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
        let a = &inputs[0].data.borrow().data;
        let b = &inputs[1].data.borrow().data;
        ctx.saved_tensors.push(inputs[0].clone());
        ctx.saved_tensors.push(inputs[1].clone());
        a * b
    }

    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let a = &ctx.saved_tensors[0].data.borrow().data;
        let b = &ctx.saved_tensors[1].data.borrow().data;
		let a_grad = un_broadcast_grad(b * grad_output, a.shape());
		let b_grad = un_broadcast_grad(a * grad_output, b.shape());
		vec![a_grad, b_grad]
    }
}

#[derive(Debug)] pub struct NegOp;
impl Operation for NegOp {
    fn forward(&self, _ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
        -&inputs[0].data.borrow().data
    }
    fn backward(&self, _ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        vec![-grad_output.clone()]
    }
}

#[derive(Debug)] pub struct ReLUOp;
impl Operation for ReLUOp {
    fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
        let input = inputs[0];
        ctx.saved_tensors.push(input.clone());
        input.data.borrow().data.mapv(|x| x.max(0.0))
    }
    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let input_data = &ctx.saved_tensors[0].data.borrow().data;
        let relu_grad = input_data.mapv(|x| if x > 0.0 { 1.0 } else { 0.0 });
        vec![relu_grad * grad_output]
    }
}

#[derive(Debug)] pub struct DotOp;
impl Operation for DotOp {
    fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
        let a = inputs[0];
        let b = inputs[1];
        ctx.saved_tensors.push(a.clone());
        ctx.saved_tensors.push(b.clone());

        let a_data = a.data.borrow();
        let b_data = b.data.borrow();

        if a_data.data.ndim() == 2 && b_data.data.ndim() == 2 {
            let a_2d = a_data.data.as_standard_layout().into_dimensionality::<Ix2>().unwrap();
            let b_2d = b_data.data.as_standard_layout().into_dimensionality::<Ix2>().unwrap();
            a_2d.dot(&b_2d).into_dyn()
        } else if a_data.data.ndim() == 3 && b_data.data.ndim() == 3 {
            let batch_size = a_data.data.shape()[0];
            assert_eq!(batch_size, b_data.data.shape()[0], "Batch dimensions must match for BMM");

            let mut results = Vec::new();
            for i in 0..batch_size {
                let a_slice = a_data.data.index_axis(Axis(0), i).into_dimensionality::<Ix2>().unwrap();
                let b_slice = b_data.data.index_axis(Axis(0), i).into_dimensionality::<Ix2>().unwrap();
                results.push(a_slice.dot(&b_slice));
            }
            ndarray::stack(Axis(0), &results.iter().map(|a| a.view()).collect::<Vec<_>>()).unwrap().into_dyn()
        } else {
            panic!("DotOp only supports 2D x 2D or 3D x 3D multiplication. Got {}D and {}D", a_data.data.ndim(), b_data.data.ndim());
        }
    }
    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let a_borrow = ctx.saved_tensors[0].data.borrow();
        let b_borrow = ctx.saved_tensors[1].data.borrow();
        let a_data = &a_borrow.data;
        let b_data = &b_borrow.data;

        if a_data.ndim() == 2 && b_data.ndim() == 2 {
            let a = a_data.as_standard_layout().into_dimensionality::<Ix2>().unwrap();
            let b = b_data.as_standard_layout().into_dimensionality::<Ix2>().unwrap();
            let grad_2d = grad_output.as_standard_layout().into_dimensionality::<Ix2>().unwrap();
            vec![grad_2d.dot(&b.t()).into_dyn(), a.t().dot(&grad_2d).into_dyn()]
        } else if a_data.ndim() == 3 && b_data.ndim() == 3 {
            let batch_size = a_data.shape()[0];
            let mut a_grads = Vec::new();
            let mut b_grads = Vec::new();
            for i in 0..batch_size {
                let a_slice = a_data.index_axis(Axis(0), i).into_dimensionality::<Ix2>().unwrap();
                let b_slice = b_data.index_axis(Axis(0), i).into_dimensionality::<Ix2>().unwrap();
                let grad_slice = grad_output.index_axis(Axis(0), i).into_dimensionality::<Ix2>().unwrap();
                a_grads.push(grad_slice.dot(&b_slice.t()));
                b_grads.push(a_slice.t().dot(&grad_slice));
            }
            vec![
                ndarray::stack(Axis(0), &a_grads.iter().map(|a| a.view()).collect::<Vec<_>>()).unwrap().into_dyn(),
                ndarray::stack(Axis(0), &b_grads.iter().map(|a| a.view()).collect::<Vec<_>>()).unwrap().into_dyn(),
            ]
        } else {
            unimplemented!("Backward for mixed-dimension dot product not implemented");
        }
    }
}

#[derive(Debug)] pub struct SumOp { pub axis: Option<Axis>, pub keep_dims: bool }
impl Operation for SumOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let a = &inputs[0].data.borrow().data;
		ctx.saved_shapes.push(a.shape().to_vec());
		match self.axis {
			Some(axis) => {
				let sum = a.sum_axis(axis);
				if self.keep_dims { sum.insert_axis(axis) } else { sum }
			},
			None => array!(a.sum()).into_dyn(),
		}
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let original_shape = &ctx.saved_shapes[0];
		let grad_to_broadcast = if self.axis.is_some() && !self.keep_dims {
			grad_output.clone().insert_axis(self.axis.unwrap())
		} else {
			grad_output.clone()
		};

		vec![grad_to_broadcast.broadcast(original_shape.as_slice()).unwrap().to_owned()]
	}
}

#[derive(Debug)] pub struct MeanOp { pub axis: Option<Axis>, pub keep_dims: bool }
impl Operation for MeanOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let a = &inputs[0].data.borrow().data;
		ctx.saved_shapes.push(a.shape().to_vec());

		let n = match self.axis {
			Some(axis) => a.shape()[axis.index()] as f32,
			None => a.len() as f32,
		};
		ctx.saved_tensors.push(TensorValue::new(array!(n).into_dyn(), &inputs[0].device()));

		match self.axis {
			Some(axis) => {
				let mean = a.mean_axis(axis).unwrap();
				if self.keep_dims { mean.insert_axis(axis) } else { mean }
			},
			None => array!(a.mean().unwrap()).into_dyn(),
		}
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let original_shape = &ctx.saved_shapes[0];
		let n = *ctx.saved_tensors[0].data.borrow().data.first().unwrap();

		let grad_div_n = grad_output / n;
		let grad_to_broadcast = if self.axis.is_some() && !self.keep_dims {
			grad_div_n.insert_axis(self.axis.unwrap())
		} else {
			grad_div_n
		};

		vec![grad_to_broadcast.broadcast(original_shape.as_slice()).unwrap().to_owned()]
	}
}

#[derive(Debug)]
pub struct PowOp(pub i32);
impl Operation for PowOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let a = inputs[0];
		ctx.saved_tensors.push(a.clone());
		a.data.borrow().data.mapv(|x| x.powi(self.0))
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let a = &ctx.saved_tensors[0].data.borrow().data;
		let power = self.0 as f32;
		let grad = power * a.mapv(|x| x.powi(self.0 - 1)) * grad_output;
		vec![grad]
	}
}

#[derive(Debug)] pub struct TanhOp;
impl Operation for TanhOp {
    fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
        let output = inputs[0].data.borrow().data.mapv(|x| x.tanh());
        ctx.saved_tensors.push(TensorValue::new(output.clone(), &inputs[0].device()));
        output
    }
    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let tanh_x = &ctx.saved_tensors[0].data.borrow().data;
        let local_grad = 1.0 - (tanh_x * tanh_x);
        vec![local_grad * grad_output]
    }
}

#[derive(Debug)]
pub struct SqrtOp;
impl Operation for SqrtOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let output = inputs[0].data.borrow().data.mapv(|x| x.sqrt());
		ctx.saved_tensors.push(TensorValue::new(output.clone(), &inputs[0].device()));
		output
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let output = &ctx.saved_tensors[0].data.borrow().data;
		vec![grad_output / (output * 2.0)]
	}
}

#[derive(Debug)]
pub struct CrossEntropyOp;
impl Operation for CrossEntropyOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let logits = &inputs[0].data.borrow().data;
		let targets = &inputs[1].data.borrow().data;
		let feature_axis = Axis(logits.ndim() - 1);

		// LogSoftmax
		let max_logits = logits.fold_axis(feature_axis, f32::NEG_INFINITY, |&acc, &x| f32::max(acc, x)).insert_axis(feature_axis);
		let log_sum_exp = (logits - &max_logits).mapv(|v| v.exp()).sum_axis(feature_axis).insert_axis(feature_axis).mapv(|v| v.ln());
		let log_probs = logits - max_logits - log_sum_exp;

		// NLLLoss
		let target_indices: Vec<usize> = targets.iter().map(|&x| x as usize).collect();
		let mut total_loss = 0.0;
		for (i, &target_idx) in target_indices.iter().enumerate() {
			total_loss -= log_probs.index_axis(Axis(0), i)[target_idx];
		}

		ctx.saved_tensors.push(TensorValue::new(log_probs, &inputs[0].device()));
		ctx.saved_tensors.push(inputs[1].clone()); // targets

		array!(total_loss / target_indices.len() as f32).into_dyn()
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let log_probs = &ctx.saved_tensors[0].data.borrow().data;
		let targets = &ctx.saved_tensors[1].data.borrow().data;
		let batch_size = targets.len() as f32;

		let mut grad_logits = log_probs.mapv(|v| v.exp());
		let target_indices: Vec<usize> = targets.iter().map(|&x| x as usize).collect();
		for (i, &target_idx) in target_indices.iter().enumerate() {
			grad_logits.index_axis_mut(Axis(0), i)[target_idx] -= 1.0;
		}

		let final_grad = grad_logits * (grad_output.sum() / batch_size);
		vec![final_grad, ArrayD::zeros(targets.shape())]
	}
}

#[derive(Debug)]
pub struct EmbeddingOp;
impl Operation for EmbeddingOp {
    fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
        let indices_tensor = &inputs[0].data.borrow().data;
        let weights_tensor = &inputs[1].data.borrow().data;

        ctx.saved_tensors.push(inputs[0].clone());
        ctx.saved_shapes.push(weights_tensor.shape().to_vec());

        let indices: Vec<usize> = indices_tensor.iter().map(|&x| x as usize).collect();
        let selected = weights_tensor.select(Axis(0), &indices);

        let mut output_shape = indices_tensor.shape().to_vec();
        output_shape.push(weights_tensor.shape().last().copied().unwrap());
        selected.to_shape(output_shape).unwrap().to_owned()
    }

    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
        let indices_tensor = &ctx.saved_tensors[0].data.borrow().data;
        let weights_shape = &ctx.saved_shapes[0];

        let mut weights_grad: ArrayD<f32> = ArrayD::zeros(weights_shape.as_slice());

        for (grad_slice, &token_id) in grad_output.rows().into_iter().zip(indices_tensor.iter()) {
            let idx = token_id as usize;
            weights_grad.index_axis_mut(Axis(0), idx).add_assign(&grad_slice);
        }

        vec![ArrayD::zeros(indices_tensor.shape()), weights_grad]
    }
}

#[derive(Debug)]
pub struct RMSNormOp { pub epsilon: f32 }
impl Operation for RMSNormOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		let weight = &inputs[1].data.borrow().data;

		let mean_x2 = x.mapv(|v| v.powi(2)).mean().unwrap();
		let inv_rms = 1.0 / (mean_x2 + self.epsilon).sqrt();

		ctx.saved_tensors.push(inputs[0].clone()); // x
		ctx.saved_tensors.push(inputs[1].clone()); // weight
		ctx.saved_tensors.push(TensorValue::new(array!(inv_rms).into_dyn(), &inputs[0].device())); // inv_rms

		x * inv_rms * weight
	}
    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let x = &ctx.saved_tensors[0].data.borrow().data;
		let weight = &ctx.saved_tensors[1].data.borrow().data;
		let inv_rms_tensor_data_borrow = ctx.saved_tensors[2].data.borrow();
		let inv_rms = inv_rms_tensor_data_borrow
			.data
			.first()
			.expect("inv_rms tensor should contain a scalar value");

		// dL/d_weight = sum(dL/dy * dy/d_weight) = sum(grad_output * (x * inv_rms))
		let grad_weight = (grad_output * (x * *inv_rms)).sum_axis(Axis(0));
	    
		// dL/dx = dL/dy * dy/dx
		let grad_output_mul_weight = grad_output * weight;
		let term1 = &grad_output_mul_weight * *inv_rms;

		let term2_numerator = (&grad_output_mul_weight * x)
			.mean()
			.expect("mean of a non-empty tensor should not be none");
		let term2 = x * (term2_numerator * inv_rms.powi(3));

		let grad_x = term1 - term2;

		vec![grad_x, un_broadcast_grad(grad_weight.into_dyn(), weight.shape())]
	}
}

#[derive(Debug)]
pub struct LayerNormOp { pub epsilon: f32 }
impl Operation for LayerNormOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		let weight = &inputs[1].data.borrow().data;
		let bias = &inputs[2].data.borrow().data;

		let feature_axis = Axis(x.ndim() - 1);
		let n = x.shape()[feature_axis.index()] as f32;

		let mu = x.mean_axis(feature_axis).unwrap().insert_axis(feature_axis);
		let x_centered = x - &mu;
		let var = x_centered.mapv(|v| v.powi(2)).mean_axis(feature_axis).unwrap().insert_axis(feature_axis);
		let inv_std = var.mapv(|v| 1.0 / (v + self.epsilon).sqrt());

		let x_normalized = &x_centered * &inv_std;
		let y = &x_normalized * weight + bias;

		ctx.saved_tensors.push(TensorValue::new(x_normalized, &inputs[0].device()));
		ctx.saved_tensors.push(inputs[1].clone()); // weight
		ctx.saved_tensors.push(TensorValue::new(inv_std, &inputs[0].device()));
		ctx.saved_tensors.push(TensorValue::new(array!(n).into_dyn(), &inputs[0].device()));

		y
	}
    fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let x_norm = &ctx.saved_tensors[0].data.borrow().data;
		let weight = &ctx.saved_tensors[1].data.borrow().data;
		let inv_std_borrow = ctx.saved_tensors[2].data.borrow();
		let inv_std = &inv_std_borrow.data;
		let n = ctx.saved_tensors[3].data.borrow().data.first().copied().unwrap();

		let feature_axis = Axis(grad_output.ndim() - 1);

		// dL/d_bias = sum(dL/dy)
		let grad_bias = grad_output.sum_axis(feature_axis);

		// dL/d_weight = sum(dL/dy * x_norm)
		let grad_weight = (grad_output * x_norm).sum_axis(feature_axis);

		// dL/dx
		let d_x_norm = grad_output * weight;
		let term1 = d_x_norm.sum_axis(feature_axis).insert_axis(feature_axis);
		let term2 = (d_x_norm.clone() * x_norm).sum_axis(feature_axis).insert_axis(feature_axis);

		let grad_x = (1.0/n) * inv_std * (n * d_x_norm - term1 - x_norm * term2);

		vec![
			grad_x,
			un_broadcast_grad(grad_weight.into_dyn(), weight.shape()),
			un_broadcast_grad(grad_bias.into_dyn(), weight.shape())
		]
    }
}

#[derive(Debug)]
pub struct SoftmaxOp;
impl Operation for SoftmaxOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		let feature_axis = Axis(x.ndim() - 1);

		let max = x.fold_axis(feature_axis, f32::NEG_INFINITY, |&acc, &x| f32::max(acc, x));
		let max = max.insert_axis(feature_axis);
		let exps = (x - max).mapv(|v| v.exp());
		let sum_exps = exps.sum_axis(feature_axis).insert_axis(feature_axis);
		let y = &exps / &sum_exps;

		ctx.saved_tensors.push(TensorValue::new(y.clone(), &inputs[0].device()));
		y
	}

	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let y = &ctx.saved_tensors[0].data.borrow().data;
		let feature_axis = Axis(y.ndim() - 1);

		let sum_term = (grad_output * y).sum_axis(feature_axis).insert_axis(feature_axis);
		let grad_x = y * (grad_output - sum_term);
		vec![grad_x]
	}
}

#[derive(Debug)]
pub struct TransposeOp { pub permutation: Vec<usize> }
impl Operation for TransposeOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		ctx.saved_shapes.push(x.shape().to_vec());
		x.clone().permuted_axes(self.permutation.as_slice())
	}

	fn backward(&self, _ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let mut inverse_permutation = vec![0; self.permutation.len()];
		for (i, &p) in self.permutation.iter().enumerate() {
			inverse_permutation[p] = i;
		}
		vec![grad_output.clone().permuted_axes(inverse_permutation.as_slice())]
	}
}

#[derive(Debug)]
pub struct ViewOp { pub shape: Vec<usize> }
impl Operation for ViewOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		ctx.saved_shapes.push(x.shape().to_vec());
		x.to_shape(self.shape.as_slice()).unwrap().to_owned()
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let original_shape = &ctx.saved_shapes[0];
		vec![grad_output.to_shape(original_shape.as_slice()).unwrap().to_owned()]
	}
}

#[derive(Debug)]
pub struct SliceOp { pub slices: Vec<std::ops::Range<usize>> }
impl Operation for SliceOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		ctx.saved_shapes.push(x.shape().to_vec());
		let s: Vec<_> = self.slices.iter().map(|r| ndarray::Slice::from(r.clone())).collect();
		x.slice_each_axis(|a| s[a.axis.index()]).to_owned()
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let original_shape = &ctx.saved_shapes[0];
		let mut grad_x = ArrayD::zeros(original_shape.as_slice());
		let s: Vec<_> = self.slices.iter().map(|r| ndarray::Slice::from(r.clone())).collect();
		let mut view = grad_x.slice_each_axis_mut(|a| s[a.axis.index()]);
		view.assign(grad_output);
		vec![grad_x]
	}
}

#[derive(Debug)]
pub struct ConcatOp { pub axis: Axis }
impl Operation for ConcatOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let borrows: Vec<_> = inputs.iter().map(|t| t.data.borrow()).collect();
		let views: Vec<_> = borrows.iter().map(|b| {
			ctx.saved_shapes.push(b.data.shape().to_vec());
			b.data.view()
		}).collect();
		ndarray::concatenate(self.axis, &views).unwrap()
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let mut grads = Vec::new();
		let mut offset = 0;
		for shape in &ctx.saved_shapes {
			let len = shape[self.axis.index()];
			let s: Vec<_> = shape.iter().enumerate().map(|(i, &dim)| {
				if i == self.axis.index() {
					ndarray::Slice::from(offset..offset+len)
				} else {
					ndarray::Slice::from(0..dim)
				}
			}).collect();
			grads.push(grad_output.slice_each_axis(|a| s[a.axis.index()]).to_owned());
			offset += len;
		}
		grads
	}
}

#[derive(Debug)]
pub struct UnsqueezeOp { pub axis: usize }
impl Operation for UnsqueezeOp {
	fn forward(&self, ctx: &mut OpContext, inputs: &[&TensorValue]) -> ArrayD<f32> {
		let x = &inputs[0].data.borrow().data;
		ctx.saved_shapes.push(x.shape().to_vec());
		x.clone().insert_axis(Axis(self.axis))
	}
	fn backward(&self, ctx: &OpContext, grad_output: &ArrayD<f32>) -> Vec<ArrayD<f32>> {
		let original_shape = &ctx.saved_shapes[0];
		vec![grad_output.to_shape(original_shape.as_slice()).unwrap().to_owned()]
	}
}