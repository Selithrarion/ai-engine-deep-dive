use std::ops::{Add, Mul, Neg, Sub};

use ndarray::ArrayD;

pub trait Module<C: TensorContext> {
	fn forward(&self, inputs: &C::Tensor, ctx: &C) -> C::Tensor;

	fn parameters(&self) -> Vec<C::Tensor> {
		Vec::new()
	}
}

pub enum InitKind {
	Kaiming,
	Xavier,
	Ones,
	Zeros,
	// moe
	// fixup
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuDevice {
    Wgpu,
    // Cuda,
    // Rocm,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Device {
    #[default]
    Cpu,
    Gpu(GpuDevice),
}

// using dependency inversion to support both simple and tracing versions
pub trait TensorLike:
	Clone
	+ Add<Self, Output = Self>
	+ Sub<Self, Output = Self>
	+ Mul<Self, Output = Self>
	+ Neg<Output = Self>
{
	fn add_ctx(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn sub_ctx(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn mul_ctx(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn neg_ctx(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;

	fn dot(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn relu(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn tanh(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn powi(&self, power: i32, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn sum(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn mean(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn device(&self) -> Device;
	fn embedding(&self, weights: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn rms_norm(&self, weight: &Self, epsilon: f32, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn layer_norm(&self, weight: &Self, bias: &Self, epsilon: f32, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn sqrt(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn softmax(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn shape(&self) -> Vec<usize>;
	fn transpose(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn permute(&self, permutation: Vec<usize>, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn slice(&self, slices: Vec<std::ops::Range<usize>>, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn view(&self, shape: Vec<usize>, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn unsqueeze(&self, axis: usize, ctx: &impl TensorContext<Tensor = Self>) -> Self;
	fn mul_scalar(&self, scalar: f32, ctx: &impl TensorContext<Tensor = Self>) -> Self;
}

pub trait TensorContext {
	type Tensor: TensorLike;
	fn new_weight(&self, shape: Vec<usize>, init: InitKind, name: &str) -> Self::Tensor;
	fn range(&self, start: i32, end: i32) -> Self::Tensor;
	fn from_ndarray(&self, arr: ArrayD<f32>) -> Self::Tensor;
	fn new_input(&self, name: &str, shape: Vec<usize>) -> Self::Tensor;
}