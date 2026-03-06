#![allow(dead_code)]
use std::ops::{Add, Div, Mul, Sub};
use std::sync::Arc;
// use crate::gpu;

#[derive(Debug, Clone)]
pub struct Tensor {
	data: Arc<Vec<f32>>,
	offset: usize,
	shape: Vec<usize>,
	strides: Vec<usize>,
}

pub type Array1 = Tensor;
pub type Array2 = Tensor;
pub type Array3 = Tensor;
pub type Matrix = Tensor;

pub type Ix1 = usize;
pub type Ix2 = (usize, usize);
pub type Ix3 = (usize, usize, usize);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Axis(pub usize);

impl Tensor {
	pub fn zeros(shape: &[usize]) -> Self {
		let size: usize = shape.iter().product();
		let strides = Self::calculate_strides(shape);
		Self {
			data: Arc::new(vec![0.0; size]),
			offset: 0,
			shape: shape.to_vec(),
			strides,
		}
	}

	pub fn ones(shape: &[usize]) -> Self {
		let size: usize = shape.iter().product();
		let strides = Self::calculate_strides(shape);
		Self {
			data: Arc::new(vec![1.0; size]),
			offset: 0,
			shape: shape.to_vec(),
			strides,
		}
	}

	pub fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> Self {
		let size: usize = shape.iter().product();
		assert_eq!(size, data.len(), "Data size does not match shape");
		let strides = Self::calculate_strides(shape);
		Self {
			data: Arc::new(data),
			offset: 0,
			shape: shape.to_vec(),
			strides,
		}
	}

	fn calculate_strides(shape: &[usize]) -> Vec<usize> {
		let mut strides = vec![1; shape.len()];
		for i in (0..shape.len() - 1).rev() {
			strides[i] = strides[i + 1] * shape[i + 1];
		}
		strides
	}

	#[inline]
	pub fn get(&self, indices: &[usize]) -> f32 {
		debug_assert_eq!(
			indices.len(),
			self.shape.len(),
			"Expected {} indices, got {}",
			self.shape.len(),
			indices.len()
		);
		let flat: usize = indices
			.iter()
			.zip(self.strides.iter())
			.map(|(&idx, &stride)| idx * stride)
			.sum::<usize>() + self.offset;
		self.data[flat]
	}

	#[inline]
	pub fn set(&mut self, indices: &[usize], val: f32) {
		debug_assert_eq!(
			indices.len(),
			self.shape.len(),
			"Expected {} indices, got {}",
			self.shape.len(),
			indices.len()
		);
		let flat: usize = indices
			.iter()
			.zip(self.strides.iter())
			.map(|(&idx, &stride)| idx * stride)
			.sum::<usize>() + self.offset;
		Arc::make_mut(&mut self.data)[flat] = val;
	}

	#[inline]
	pub fn at(&self, r: usize, c: usize) -> f32 {
		self.get(&[r, c])
	}

	#[inline]
	pub fn at_mut(&mut self, r: usize, c: usize) -> &mut f32 {
		assert_eq!(self.shape.len(), 2, "at_mut(r,c) is only for 2D tensors");
		let idx = r * self.strides[0] + c * self.strides[1] + self.offset;
		&mut Arc::make_mut(&mut self.data)[idx]
	}

	pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
		assert_eq!(a.shape.len(), 2, "LHS of matmul must be a 2D tensor");
		assert_eq!(b.shape.len(), 2, "RHS of matmul must be a 2D tensor");
		let (a_rows, a_cols) = (a.shape[0], a.shape[1]);
		let (b_rows, b_cols) = (b.shape[0], b.shape[1]);

		assert_eq!(a_cols, b_rows, "Matrix dimensions are not compatible for multiplication");
		let mut res = Tensor::zeros(&[a_rows, b_cols]);
		let res_data = Arc::make_mut(&mut res.data);

		for i in 0..a_rows {
			for k in 0..a_cols {
				let a_val = a.at(i, k);
				for j in 0..b_cols {
					res_data[i * b_cols + j] += a_val * b.at(k, j);
				}
			}
		}
		res
	}

	// pub fn matmul_gpu(a: &Tensor, b: &Tensor) -> Tensor {
	// 	assert_eq!(a.shape.len(), 2);
	// 	assert_eq!(b.shape.len(), 2);
	// 	let (m, k) = (a.shape[0], a.shape[1]);
	// 	let (k2, n) = (b.shape[0], b.shape[1]);
	// 	assert_eq!(k, k2);
	//
	// 	let a_data = if a.is_contiguous() {
	// 		a.data[a.offset..a.offset + m * k].to_vec()
	// 	} else {
	// 		a.iter().copied().collect()
	// 	};
	//
	// 	let b_data = if b.is_contiguous() {
	// 		b.data[b.offset..b.offset + k * n].to_vec()
	// 	} else {
	// 		b.iter().copied().collect()
	// 	};
	//
	// 	let result_data = gpu::gpu_matmul(&a_data, &b_data, m, n, k);
	// 	Tensor::from_shape_vec(&[m, n], result_data)
	// }

	pub fn bmm(a: &Tensor, b: &Tensor) -> Tensor {
		assert_eq!(a.shape.len(), 3, "A must be 3D for BMM");
		assert_eq!(b.shape.len(), 3, "B must be 3D for BMM");

		let batch_a = a.shape[0];
		let m = a.shape[1];
		let k = a.shape[2];

		let batch_b = b.shape[0];
		let k_b = b.shape[1];
		let n = b.shape[2];

		assert_eq!(batch_a, batch_b, "Batch size mismatch");
		assert_eq!(k, k_b, "Contracting dimension mismatch");

		let mut res = Tensor::zeros(&[batch_a, m, n]);
		let res_data = Arc::make_mut(&mut res.data);

		for b_idx in 0..batch_a {
			for i in 0..m {
				for l in 0..k {
					let a_val = a.data[a.offset +
						b_idx * a.strides[0] + i * a.strides[1] + l * a.strides[2]
						];

					for j in 0..n {
						let b_val = b.data[b.offset +
							b_idx * b.strides[0] + l * b.strides[1] + j * b.strides[2]
							];

						let res_idx = b_idx * res.strides[0] + i * res.strides[1] + j * res.strides[2];
						res_data[res_idx] += a_val * b_val;
					}
				}
			}
		}
		res
	}

	pub fn t(&self) -> Matrix {
		assert_eq!(self.shape.len(), 2, "Transpose is only defined for 2D tensors");
		let mut new_shape = self.shape.clone();
		new_shape.reverse();
		let mut new_strides = self.strides.clone();
		new_strides.reverse();

		Tensor {
			data: Arc::clone(&self.data),
			offset: self.offset,
			shape: new_shape,
			strides: new_strides,
		}
	}

	pub fn dot(&self, other: &Matrix) -> Matrix {
		match self.shape.len() {
			2 => {
				assert_eq!(other.shape.len(), 2, "RHS for 2D dot product must also be 2D");
				Tensor::matmul(self, other)
			}
			3 => {
				assert_eq!(other.shape.len(), 3, "RHS for 3D dot product must also be 3D");
				Tensor::bmm(self, other)
			}
			_ => panic!("dot product is only implemented for 2D and 3D tensors"),
		}
	}

	pub fn to_shape(&self, new_shape: &[usize]) -> Tensor {
		let old_size: usize = self.shape.iter().product();
		let new_size: usize = new_shape.iter().product();
		assert_eq!(old_size, new_size, "Total number of elements must remain the same for reshape");

		if self.is_contiguous() {
			let new_strides = Self::calculate_strides(new_shape);
			return Tensor {
				data: Arc::clone(&self.data),
				offset: self.offset,
				shape: new_shape.to_vec(),
				strides: new_strides,
			};
		}

		let new_data: Vec<f32> = self.iter().copied().collect();
		Tensor::from_shape_vec(new_shape, new_data)
	}

	pub fn is_contiguous(&self) -> bool {
		let natural_strides = Self::calculate_strides(&self.shape);
		self.strides == natural_strides
	}

	pub fn slice(&self, ranges: &[std::ops::Range<usize>]) -> Tensor {
		assert_eq!(ranges.len(), self.shape.len(), "Must provide a range for each dimension");

		let mut new_shape = Vec::with_capacity(self.shape.len());
		let mut new_offset = self.offset;

		for (i, range) in ranges.iter().enumerate() {
			assert!(range.start <= range.end && range.end <= self.shape[i], "Slice range invalid for dimension {}", i);
			new_shape.push(range.end - range.start);
			new_offset += range.start * self.strides[i];
		}

		Tensor {
			data: Arc::clone(&self.data),
			offset: new_offset,
			shape: new_shape,
			strides: self.strides.clone(),
		}
	}

	pub fn stack(tensors: &[&Tensor], axis: usize) -> Tensor {
		if tensors.is_empty() {
			panic!("Cannot stack an empty slice of tensors.");
		}
		let first_shape = &tensors[0].shape;
		assert!(tensors.iter().all(|t| &t.shape == first_shape), "All tensors in stack must have the same shape.");
		assert!(axis <= first_shape.len(), "Axis is out of bounds for stacking.");

		let mut new_shape = first_shape.clone();
		new_shape.insert(axis, tensors.len());

		let result = Tensor::zeros(&new_shape);

		for (i, tensor) in tensors.iter().enumerate() {
			let mut target_slice = result.select(axis, i);
			// TODO: add contiguous check
			let target_data = Arc::make_mut(&mut target_slice.data);
			let source_data = &tensor.data[tensor.offset..tensor.offset + tensor.shape.iter().product::<usize>()];
			let target_offset = target_slice.offset;
			target_data[target_offset..target_offset + source_data.len()].copy_from_slice(source_data);
		}

		result
	}

	pub fn select(&self, axis: usize, index: usize) -> Tensor {
		assert!(axis < self.shape.len(), "Axis out of bounds");
		assert!(index < self.shape[axis], "Index out of bounds for axis {}", axis);

		let new_offset = self.offset + index * self.strides[axis];

		let mut new_shape = self.shape.clone();
		new_shape.remove(axis);

		let mut new_strides = self.strides.clone();
		new_strides.remove(axis);

		Tensor {
			data: Arc::clone(&self.data),
			offset: new_offset,
			shape: new_shape,
			strides: new_strides,
		}
	}

	pub fn row(&self, r: usize) -> Tensor {
		assert_eq!(self.shape.len(), 2, "row() is only for 2D tensors");
		self.select(0, r)
	}

	pub fn sum_axis(&self, axis: Axis) -> Tensor {
		let axis_index = axis.0;
		assert!(axis_index < self.shape.len(), "Axis out of bounds");

		let mut new_shape = self.shape.clone();
		new_shape.remove(axis_index);
		if new_shape.is_empty() {
			new_shape.push(1);
		}

		let mut result = Tensor::zeros(&new_shape);

		for (indices, value) in self.indexed_iter() {
			let mut new_indices = indices.to_vec();
			new_indices.remove(axis_index);
			if new_indices.is_empty() {
				new_indices.push(0);
			}

			let current_val = result.get(&new_indices);
			result.set(&new_indices, current_val + value);
		}

		result
	}

	pub fn mean_axis(&self, axis: Axis) -> Tensor {
		let axis_index = axis.0;
		assert!(axis_index < self.shape.len(), "Axis out of bounds");
		let n = self.shape[axis_index] as f32;
		let summed = self.sum_axis(axis);
		summed.mapv(|v| v / n)
	}

	pub fn mapv<F>(&self, f: F) -> Tensor
	where
		F: Fn(f32) -> f32,
	{
		let new_data: Vec<f32> = self.iter().map(|&v| f(v)).collect();
		Tensor::from_shape_vec(&self.shape, new_data)
	}

	pub fn insert_axis(&self, axis: Axis) -> Tensor {
		let axis_index = axis.0;
		assert!(axis_index <= self.shape.len(), "Axis out of bounds for insert_axis");

		// TODO: contiguous check
		let mut new_shape = self.shape.clone();
		new_shape.insert(axis_index, 1);

		let mut new_strides = self.strides.clone();
		let inserted_stride = if axis_index < self.strides.len() {
			self.strides[axis_index] * self.shape[axis_index]
		} else {
			1
		};
		new_strides.insert(axis_index, inserted_stride);

		Tensor {
			data: Arc::clone(&self.data),
			offset: self.offset,
			shape: new_shape,
			strides: new_strides,
		}
	}

	pub fn into_owned(&self) -> Tensor {
		if self.is_contiguous() && self.offset == 0 {
			return self.clone();
		}
		let new_data: Vec<f32> = self.iter().copied().collect();
		Tensor::from_shape_vec(&self.shape, new_data)
	}

	pub fn dim(&self) -> &[usize] {
		&self.shape
	}

	pub fn shape(&self) -> &[usize] {
		&self.shape
	}

	pub fn add_row_vec(&self, vec: &Vec<f32>) -> Matrix {
		assert_eq!(self.shape.len(), 2, "add_row_vec is only for 2D tensors");
		assert_eq!(self.shape[1], vec.len());
		let mut res = self.clone();
		for r in 0..self.shape[0] {
			for c in 0..self.shape[1] {
				*res.at_mut(r, c) += vec[c];
			}
		}
		res
	}

	pub fn det2x2(&self) -> f32 {
		assert_eq!(self.shape(), &[2, 2], "det2x2 is only for 2x2 matrices");
		self.at(0, 0) * self.at(1, 1) - self.at(0, 1) * self.at(1, 0)
	}

	pub fn det3x3(&self) -> f32 {
		assert_eq!(self.shape(), &[3, 3], "det3x3 is only for 3x3 matrices");
		let a = self.at(0, 0);
		let b = self.at(0, 1);
		let c = self.at(0, 2);
		let d = self.at(1, 0);
		let e = self.at(1, 1);
		let f = self.at(1, 2);
		let g = self.at(2, 0);
		let h = self.at(2, 1);
		let i = self.at(2, 2);

		a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
	}

	pub fn det(&self) -> f32 {
		match self.shape() {
			[2, 2] => self.det2x2(),
			[3, 3] => self.det3x3(),
			_ => panic!("Determinant is only implemented for 2x2 and 3x3 matrices"),
		}
	}

	pub fn trace(&self) -> f32 {
		assert_eq!(self.shape.len(), 2);
		assert_eq!(self.shape[0], self.shape[1]);
		let n = self.shape[0];
		let diag_stride = self.strides[0] + self.strides[1];
		let mut sum = 0.0;
		let mut idx = self.offset;
		for _ in 0..n {
			sum += self.data[idx];
			idx += diag_stride;
		}
		sum
	}

	pub fn eigenvalues_2x2(&self) -> (f32, f32) {
		assert_eq!(self.shape(), &[2, 2]);
		let t = self.trace();
		let d = self.det2x2();

		let discriminant = t * t - 4.0 * d;

		if discriminant < 0.0 {
			panic!("Complex eigenvalues (discriminant < 0)");
		}

		let sqrt_d = discriminant.sqrt();
		((t + sqrt_d) / 2.0, (t - sqrt_d) / 2.0)
	}

	pub fn eye(n: usize) -> Self {
		let mut m = Tensor::zeros(&[n, n]);
		for i in 0..n {
			m.set(&[i, i], 1.0);
		}
		m
	}

	pub fn norm(&self) -> f32 {
		self.iter().map(|&v| v * v).sum::<f32>().sqrt()
	}

	pub fn sum(&self) -> f32 {
		self.iter().sum()
	}

	pub fn max(&self) -> f32 {
		self.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
	}

	pub fn argmax(&self) -> usize {
		self.iter()
			.enumerate()
			.max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
			.map(|(idx, _)| idx)
			.unwrap()
	}

	pub fn softmax(&self) -> Tensor {
		assert_eq!(self.shape.len(), 1, "softmax implemented for 1D");
		let max_val = self.max();
		let exps: Vec<f32> = self.iter().map(|&v| (v - max_val).exp()).collect();
		let sum: f32 = exps.iter().sum();
		Tensor::from_shape_vec(&self.shape, exps.iter().map(|&e| e / sum).collect())
	}
}


pub struct TensorIterator<'a> {
	tensor: &'a Tensor,
	current_indices: Vec<usize>,
	finished: bool,
}

impl<'a> Iterator for TensorIterator<'a> {
	type Item = &'a f32;

	fn next(&mut self) -> Option<Self::Item> {
		if self.finished {
			return None;
		}

		let flat_index: usize = self.current_indices.iter()
			.zip(self.tensor.strides.iter())
			.map(|(&idx, &stride)| idx * stride)
			.sum::<usize>() + self.tensor.offset;

		let value = unsafe { self.tensor.data.get_unchecked(flat_index) };

		for i in (0..self.tensor.shape.len()).rev() {
			if self.current_indices[i] < self.tensor.shape[i] - 1 {
				self.current_indices[i] += 1;
				return Some(value);
			}
			self.current_indices[i] = 0;
		}

		self.finished = true;
		Some(value)
	}
}

pub struct IndexedTensorIterator<'a> {
	tensor: &'a Tensor,
	current_indices: Vec<usize>,
	shape: &'a [usize],
	finished: bool,
}

impl<'a> Iterator for IndexedTensorIterator<'a> {
	type Item = (Vec<usize>, f32);

	fn next(&mut self) -> Option<Self::Item> {
		if self.finished {
			return None;
		}

		let flat_index: usize = self.current_indices.iter()
			.zip(self.tensor.strides.iter())
			.map(|(&idx, &stride)| idx * stride)
			.sum::<usize>() + self.tensor.offset;
		let value = unsafe { self.tensor.data.get_unchecked(flat_index) };
		let indices = self.current_indices.clone();

		for i in (0..self.shape.len()).rev() {
			if self.current_indices[i] < self.shape[i] - 1 {
				self.current_indices[i] += 1;
				return Some((indices, *value));
			}
			self.current_indices[i] = 0;
		}

		self.finished = true;
		Some((indices, *value))
	}
}


impl Tensor {
	pub fn iter(&'_ self) -> TensorIterator<'_> {
		TensorIterator {
			tensor: self,
			current_indices: vec![0; self.shape.len()],
			finished: self.shape.iter().product::<usize>() == 0,
		}
	}
}

impl<'a> Tensor {
	pub fn indexed_iter(&'a self) -> IndexedTensorIterator<'a> {
		IndexedTensorIterator {
			tensor: self,
			current_indices: vec![0; self.shape.len()],
			shape: &self.shape,
			finished: self.shape.iter().product::<usize>() == 0,
		}
	}
}

fn broadcast_op<F>(a: &Tensor, b: &Tensor, op: F) -> Tensor
where
	F: Fn(f32, f32) -> f32,
{
	let (a_shape, b_shape) = (a.shape(), b.shape());
	let max_dims = a_shape.len().max(b_shape.len());

	let mut out_shape = vec![0; max_dims];
	for i in 0..max_dims {
		let a_dim = if i < a_shape.len() { a_shape[a_shape.len() - 1 - i] } else { 1 };
		let b_dim = if i < b_shape.len() { b_shape[b_shape.len() - 1 - i] } else { 1 };
		if a_dim != b_dim && a_dim != 1 && b_dim != 1 {
			panic!("shapes {:?} and {:?} are not broadcastable", a_shape, b_shape);
		}
		out_shape[max_dims - 1 - i] = a_dim.max(b_dim);
	}

	let mut result = Tensor::zeros(&out_shape);
	let mut a_indices = vec![0; a_shape.len()];
	let mut b_indices = vec![0; b_shape.len()];

	for (i, (out_indices, _)) in result.indexed_iter().enumerate() {
		let a_offset = max_dims - a_shape.len();
		for j in 0..a_shape.len() {
			a_indices[j] = if a_shape[j] == 1 { 0 } else { out_indices[j + a_offset] };
		}

		let b_offset = max_dims - b_shape.len();
		for j in 0..b_shape.len() {
			b_indices[j] = if b_shape[j] == 1 { 0 } else { out_indices[j + b_offset] };
		}

		let a_val = a.get(&a_indices);
		let b_val = b.get(&b_indices);

		Arc::make_mut(&mut result.data)[i] = op(a_val, b_val);
	}

	result
}

impl Add for &Tensor {
	type Output = Tensor;

	fn add(self, rhs: Self) -> Self::Output {
		broadcast_op(self, rhs, |a, b| a + b)
	}
}

impl Add<f32> for &Tensor {
	type Output = Tensor;
	fn add(self, rhs: f32) -> Self::Output {
		self.mapv(|v| v + rhs)
	}
}

impl Add<&Tensor> for f32 {
	type Output = Tensor;
	fn add(self, rhs: &Tensor) -> Self::Output {
		rhs.mapv(|v| v + self)
	}
}

impl Sub for &Tensor {
	type Output = Tensor;
	fn sub(self, rhs: Self) -> Self::Output {
		broadcast_op(self, rhs, |a, b| a - b)
	}
}

impl Sub<f32> for &Tensor {
	type Output = Tensor;
	fn sub(self, rhs: f32) -> Self::Output {
		self.mapv(|v| v - rhs)
	}
}

impl Sub<&Tensor> for f32 {
	type Output = Tensor;
	fn sub(self, rhs: &Tensor) -> Self::Output {
		rhs.mapv(|v| self - v)
	}
}

impl Mul for &Tensor {
	type Output = Tensor;
	fn mul(self, rhs: Self) -> Self::Output {
		broadcast_op(self, rhs, |a, b| a * b)
	}
}

impl Mul<f32> for &Tensor {
	type Output = Tensor;

	fn mul(self, rhs: f32) -> Self::Output {
		self.mapv(|v| v * rhs)
	}
}

impl Mul<&Tensor> for f32 {
	type Output = Tensor;

	fn mul(self, rhs: &Tensor) -> Self::Output {
		rhs.mapv(|v| v * self)
	}
}


impl Div for &Tensor {
	type Output = Tensor;
	fn div(self, rhs: Self) -> Self::Output {
		broadcast_op(self, rhs, |a, b| a / b)
	}
}

impl Div<f32> for &Tensor {
	type Output = Tensor;
	fn div(self, rhs: f32) -> Self::Output {
		self.mapv(|v| v / rhs)
	}
}

impl Div<&Tensor> for f32 {
	type Output = Tensor;
	fn div(self, rhs: &Tensor) -> Self::Output {
		rhs.mapv(|v| self / v)
	}
}