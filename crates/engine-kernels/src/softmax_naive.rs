use cubecl::prelude::*;

#[cube(launch)]
pub fn softmax_naive_kernel<F: Float>(
	input: &Array<F>, // [rows * cols]
	output: &mut Array<F>,
	#[comptime] cols: u32, // seq_len)
) {
	let row = ABSOLUTE_POS;
	let row_offset = row * cols as usize;

	let mut max_val = F::new(-1e9);
	for j in 0..cols {
		let val = input[row_offset + j as usize];
		max_val = F::max(max_val, val);
	}

	let mut sum = F::new(0.0);
	for j in 0..cols {
		let val = F::exp(input[row_offset + j as usize] - max_val);
		output[row_offset + j as usize] = val;
		sum += val;
	}

	for j in 0..cols {
		output[row_offset + j as usize] = output[row_offset + j as usize] / sum;
	}
}