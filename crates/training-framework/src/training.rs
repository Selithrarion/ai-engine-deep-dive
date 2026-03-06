use crate::autograd::{AutogradContext, TensorValue};
use crate::loss::mse_loss;
use crate::optimizers::Optimizer;
use ndarray::{array, Array, Ix2};
use ndarray_rand::rand::prelude::SliceRandom;
use ndarray_rand::rand::rng;
use engine_core::tensor::{Device, Module, TensorLike};

pub struct TrainingConfig {
	pub epochs: usize,
	pub batch_size: usize,
	pub l2_alpha: f32,
	pub learning_rate: f32,
}

pub fn run_training_session(
	session_name: &str,
	model: &dyn Module<AutogradContext>,
	optimizer: &mut dyn Optimizer,
	training_data: &[(Vec<f32>, Vec<f32>)],
	config: &TrainingConfig,
) {
	println!("\n--- session_name: {} ---", session_name);

	let autograd_ctx = AutogradContext { device: Device::Cpu };

	let xs: Vec<TensorValue> = training_data
		.iter()
		.map(|(inp, _)| TensorValue::new(Array::from_shape_vec(Ix2(1, inp.len()), inp.clone()).unwrap().into_dyn(), &autograd_ctx.device))
		.collect();
	let ys: Vec<TensorValue> = training_data
		.iter()
		.map(|(_, outp)| TensorValue::new(Array::from_shape_vec(Ix2(1, outp.len()), outp.clone()).unwrap().into_dyn(), &autograd_ctx.device))
		.collect();
	
	let mut indices: Vec<usize> = (0..training_data.len()).collect();

	for epoch in 0..config.epochs {
		indices.shuffle(&mut rng());

		let mut epoch_loss = 0.0;

		for batch_indices in indices.chunks(config.batch_size) {
			optimizer.zero_grad();

			let batch_predictions: Vec<TensorValue> = batch_indices.iter().map(|&i| model.forward(&xs[i], &autograd_ctx)).collect();
			let batch_losses: Vec<TensorValue> = batch_predictions.iter().zip(batch_indices.iter()).map(|(p, &i)| {
				mse_loss(p, &ys[i])
			}).collect();

			let data_loss = batch_losses.into_iter().reduce(|acc, val| acc.add_ctx(&val, &autograd_ctx)).expect("batch_losses err");
			let mut batch_loss = &data_loss * &TensorValue::new(array!(1.0 / batch_indices.len() as f32).into_dyn(), &autograd_ctx.device);

			epoch_loss += batch_loss.data.borrow().data.first().expect("Loss should be a scalar");

			let l2_loss = optimizer.parameters().into_iter().map(|p| (&p * &p).sum()).reduce(|a, b| a.add_ctx(&b, &autograd_ctx)).expect("Parameters should not be empty");
			let alpha_tensor = TensorValue::new(array!(config.l2_alpha).into_dyn(), &autograd_ctx.device);
			batch_loss = batch_loss.add_ctx(&(&l2_loss * &alpha_tensor), &autograd_ctx);
			batch_loss.backward();
			
			optimizer.step();
		}

		if epoch % 10 == 0 {
			println!("epoch {}: loss: {}", epoch, epoch_loss / (training_data.len() as f32 / config.batch_size as f32));
		}
	}

	println!("\n--- after ({}) ---", session_name);
	for (i, (inputs, target)) in training_data.iter().enumerate() {
		let prediction_tv = model.forward(&xs[i], &autograd_ctx);
		let prediction_data = prediction_tv.data.borrow();
		println!("prediction for {:?}: [{:.4}] (target: {:?})", inputs, prediction_data.data.get([0, 0]).unwrap_or(&0.0), target);
	}
}