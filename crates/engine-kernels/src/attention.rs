use cubecl::prelude::*;

#[cube(launch)]
pub fn attention_scores_kernel<F: Float>(
	q: &Array<F>,
	k: &Array<F>,
	scores: &mut Array<F>,
	#[comptime] seq_len: u32,
	#[comptime] head_dim: u32,
) {
	let i = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
	let j = CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y;

	if i >= seq_len || j >= seq_len {
		terminate!();
	}

	if j > i {
		scores[(i * seq_len + j) as usize] = F::new(-99999.0);
	} else {
		let mut dot = F::new(0.0);
		for d in 0..head_dim {
			dot += q[(i * head_dim + d) as usize] * k[(j * head_dim + d) as usize];
		}
		let scale = F::new(1.0) / F::sqrt(F::cast_from(head_dim));
		scores[(i * seq_len + j) as usize] = dot * scale;
	}
}

#[cube(launch)]
pub fn attention_output_kernel<F: Float>(
	probs: &Array<F>,
	v: &Array<F>,
	output: &mut Array<F>,
	#[comptime] seq_len: u32,
	#[comptime] head_dim: u32,
) {
	let i = CUBE_POS_X * CUBE_DIM_X + UNIT_POS_X;
	let d = CUBE_POS_Y * CUBE_DIM_Y + UNIT_POS_Y;

	if i >= seq_len || d >= head_dim {
		terminate!();
	}
 
	let mut sum = F::new(0.0);
	for j in 0..seq_len {
		sum = sum + probs[(i * seq_len + j) as usize] * v[(j * head_dim + d) as usize];
	}
	output[(i * head_dim + d) as usize] = sum;
}