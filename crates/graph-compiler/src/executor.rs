// todo: support strides to avoid Copy
// todo: codegen dot shape is wrong

use std::collections::HashMap;
use crate::codegen::{CompiledPlan, Instruction};
use ndarray::ArrayD;
use std::mem::size_of;

pub struct Executor {
	arena: Vec<f32>,
}

impl Executor {
	pub fn new(plan: &CompiledPlan, weights: &HashMap<String, &ArrayD<f32>>) -> Self {
		let required_len = plan.memory_size / size_of::<f32>();
		let mut arena = vec![0.0; required_len];

		for (name, &offset) in &plan.weight_map {
			let weight_data = weights.get(name).expect(&format!("weight '{}' not provided", name));
			let start = offset / size_of::<f32>();
			let end = start + weight_data.len();
			arena[start..end].copy_from_slice(weight_data.as_slice().expect("weight data should be contiguous"));
		}

		for (offset, data) in &plan.constants {
			let start = offset / size_of::<f32>();
			let end = start + data.len();
			arena[start..end].copy_from_slice(data);
		}

		Self { arena }
	}

	pub fn run<'a>(
		&'a mut self,
		plan: &CompiledPlan,
		inputs: &[(&str, &ArrayD<f32>)],
	) -> Vec<&'a [f32]> {
		for (name, data) in inputs {
			if let Some(&offset) = plan.input_map.get(*name) {
				let start = offset / size_of::<f32>();
				let end = start + data.len();
				if end > self.arena.len() {
					panic!("input data for '{}' exceeds arena bounds. needed {}, have {}", name, end, self.arena.len());
				}
				self.arena[start..end].copy_from_slice(data.as_slice().unwrap());
			} else {
				println!("warning: input '{}' provided but not found in the compiled plan", name);
			}
		}

		for instruction in &plan.instructions {
			match instruction {
				Instruction::Add { src1_offset, src2_offset, dst_offset, num_elements } => {
					let s1_start = src1_offset / size_of::<f32>();
					let s2_start = src2_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();

					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						let src1_ptr = arena_ptr.add(s1_start);
						let src2_ptr = arena_ptr.add(s2_start);
						let dst_ptr = arena_ptr.add(d_start);

						let src1 = std::slice::from_raw_parts(src1_ptr, *num_elements);
						let src2 = std::slice::from_raw_parts(src2_ptr, *num_elements);
						let dst = std::slice::from_raw_parts_mut(dst_ptr, *num_elements);

						for i in 0..*num_elements {
							dst[i] = src1[i] + src2[i];
						}
					}
				}
				Instruction::Mul { src1_offset, src2_offset, dst_offset, num_elements } => {
					let s1_start = src1_offset / size_of::<f32>();
					let s2_start = src2_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();

					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						let src1_ptr = arena_ptr.add(s1_start);
						let src2_ptr = arena_ptr.add(s2_start);
						let dst_ptr = arena_ptr.add(d_start);

						let src1 = std::slice::from_raw_parts(src1_ptr, *num_elements);
						let src2 = std::slice::from_raw_parts(src2_ptr, *num_elements);
						let dst = std::slice::from_raw_parts_mut(dst_ptr, *num_elements);

						for i in 0..*num_elements {
							dst[i] = src1[i] * src2[i];
						}
					}
				}
				Instruction::Dot { src1_offset, src2_offset, dst_offset, m, k, n, b } => {
					let s1_start = src1_offset / size_of::<f32>();
					let s2_start = src2_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();

					// todo: transpose b on compilation for contigious memory to use vec_dot_f32
					for bi in 0..*b { // batch
						for i in 0..*m { // rows of a
							for j in 0..*n { // cols of b
								let mut sum = 0.0;
								for l in 0..*k {
									// a[bi, i, l] * b[bi, l, j]
									let a_idx = s1_start + bi * m * k + i * k + l;
									let b_idx = s2_start + bi * k * n + l * n + j;
									sum += self.arena[a_idx] * self.arena[b_idx];
								}
								let c_idx = d_start + bi * m * n + i * n + j;
								self.arena[c_idx] = sum;
							}
						}
					}
				}
				Instruction::ReLU {
					src_offset,
					dst_offset,
					num_elements,
				} => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					
					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						for i in 0..*num_elements {
							let val = *arena_ptr.add(s_start + i);
							*arena_ptr.add(d_start + i) = val.max(0.0);
						}
					}
				}
				Instruction::Sqrt {
					src_offset,
					dst_offset,
					num_elements,
				} => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						for i in 0..*num_elements {
							let val = *arena_ptr.add(s_start + i);
							*arena_ptr.add(d_start + i) = val.sqrt();
						}
					}
				}
				Instruction::Neg {
					src_offset,
					dst_offset,
					num_elements,
				} => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						for i in 0..*num_elements {
							let val = *arena_ptr.add(s_start + i);
							*arena_ptr.add(d_start + i) = -val;
						}
					}
				}
				Instruction::Tanh {
					src_offset,
					dst_offset,
					num_elements,
				} => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						for i in 0..*num_elements {
							let val = *arena_ptr.add(s_start + i);
							*arena_ptr.add(d_start + i) = val.tanh();
						}
					}
				}
				Instruction::Exp {
					src_offset,
					dst_offset,
					num_elements,
				} => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					unsafe {
						let arena_ptr = self.arena.as_mut_ptr();
						for i in 0..*num_elements {
							let val = *arena_ptr.add(s_start + i);
							*arena_ptr.add(d_start + i) = val.exp();
						}
					}
				}
				Instruction::Softmax { src_offset, dst_offset, rows, cols } => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					for r in 0..*rows {
						let row_start = s_start + r * cols;
						let row_end = row_start + cols;
						let dst_row_start = d_start + r * cols;

						let max_val = self.arena[row_start..row_end].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
						let mut sum_exp = 0.0;
						for i in 0..*cols {
							let val = (self.arena[row_start + i] - max_val).exp();
							self.arena[dst_row_start + i] = val;
							sum_exp += val;
						}
						for i in 0..*cols {
							self.arena[dst_row_start + i] /= sum_exp;
						}
					}
				}
				Instruction::RMSNorm { src_offset, weight_offset, dst_offset, rows, cols, epsilon } => {
					let s_start = src_offset / size_of::<f32>();
					let w_start = weight_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();

					for r in 0..*rows {
						let row_start = s_start + r * cols;
						let dst_row_start = d_start + r * cols;

						unsafe {
							let arena_ptr = self.arena.as_mut_ptr();
							let src_row = std::slice::from_raw_parts(arena_ptr.add(row_start), *cols);
							let weights = std::slice::from_raw_parts(arena_ptr.add(w_start), *cols);
							let dst_row = std::slice::from_raw_parts_mut(arena_ptr.add(dst_row_start), *cols);

							let sum_sq: f32 = src_row.iter().map(|&x| x * x).sum();
							let inv_rms = 1.0 / ((sum_sq / *cols as f32) + epsilon).sqrt();

							for i in 0..*cols {
								dst_row[i] = src_row[i] * inv_rms * weights[i];
							}
						}
					}
				}
				Instruction::LayerNorm { src_offset, weight_offset, bias_offset, dst_offset, rows, cols, epsilon } => {
					let s_start = src_offset / size_of::<f32>();
					let w_start = weight_offset / size_of::<f32>();
					let b_start = bias_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();

					for r in 0..*rows {
						let row_start = s_start + r * cols;
						let dst_row_start = d_start + r * cols;

						unsafe {
							let arena_ptr = self.arena.as_mut_ptr();
							let src_row = std::slice::from_raw_parts(arena_ptr.add(row_start), *cols);
							let weights = std::slice::from_raw_parts(arena_ptr.add(w_start), *cols);
							let biases = std::slice::from_raw_parts(arena_ptr.add(b_start), *cols);
							let dst_row = std::slice::from_raw_parts_mut(arena_ptr.add(dst_row_start), *cols);

							let mean: f32 = src_row.iter().sum::<f32>() / *cols as f32;
							let variance: f32 = src_row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / *cols as f32;
							let inv_std = 1.0 / (variance + epsilon).sqrt();

							for i in 0..*cols {
								dst_row[i] = (src_row[i] - mean) * inv_std * weights[i] + biases[i];
							}
						}
					}
				}
				Instruction::Copy { src_offset, dst_offset, num_elements } => {
					let s_start = src_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();
					for i in 0..*num_elements {
						self.arena[d_start + i] = self.arena[s_start + i];
					}
				}
				Instruction::Embedding {
					indices_offset,
					weights_offset,
					dst_offset,
					num_indices,
					embedding_dim,
					.. // vocab_size
				} => {
					let i_start = indices_offset / size_of::<f32>();
					let w_start = weights_offset / size_of::<f32>();
					let d_start = dst_offset / size_of::<f32>();

					unsafe {
						let indices_ptr = self.arena.as_ptr().add(i_start);
						let weights_ptr = self.arena.as_ptr().add(w_start);
						let dst_ptr = self.arena.as_mut_ptr().add(d_start);

						for i in 0..*num_indices {
							let index = (*indices_ptr.add(i)) as usize;
							let src_offset = index * embedding_dim;
							let dst_offset = i * embedding_dim;
							std::ptr::copy_nonoverlapping(weights_ptr.add(src_offset), dst_ptr.add(dst_offset), *embedding_dim);
						}
					}
				}
				Instruction::FusedDotAddRelu {
					dot_input_offset,
					dot_weight_offset,
					add_input_offset,
					dst_offset,
					m, k, n, b
				} => {
					// TODO: optimize
					
					// dot part
					let dot_s1_start = dot_input_offset / size_of::<f32>();
					let dot_s2_start = dot_weight_offset / size_of::<f32>();
					let dot_d_start = dst_offset / size_of::<f32>();
					
					for bi in 0..*b {
						for i in 0..*m {
							for j in 0..*n {
								let mut sum = 0.0;
								for l in 0..*k {
									let a_idx = dot_s1_start + bi * m * k + i * k + l;
									let b_idx = dot_s2_start + bi * k * n + l * n + j;
									sum += self.arena[a_idx] * self.arena[b_idx];
								}
								let c_idx = dot_d_start + bi * m * n + i * n + j;
								self.arena[c_idx] = sum;
							}
						}
					}

					// add + relu part (in-place on the result of dot)
					let add_s2_start = add_input_offset / size_of::<f32>();
					let num_elements = b * m * n;
					for i in 0..num_elements {
						let val = self.arena[dot_d_start + i] + self.arena[add_s2_start + i];
						self.arena[dot_d_start + i] = val.max(0.0);
					}
				}
			}
		}

		plan.outputs
			.iter()
			.map(|(offset, size)| {
				let start = offset / size_of::<f32>();
				let end = start + size;
				&self.arena[start..end]
			})
			.collect()
	}
}