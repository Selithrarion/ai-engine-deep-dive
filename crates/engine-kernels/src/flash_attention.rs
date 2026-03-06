use cubecl::prelude::*;

#[cube(launch)]
pub fn flash_attention_kernel<F: Float>(
	q: &Array<F>,
	k: &Array<F>,
	v: &Array<F>,
	output: &mut Array<F>,
	#[comptime] seq_len: u32,
	#[comptime] head_dim: u32,
	#[comptime] block_k: u32,
) {
	let query_row = ABSOLUTE_POS;
	if query_row >= seq_len as usize {
		terminate!();
	}

	let scale = F::new(1.0) / F::sqrt(F::cast_from(head_dim));

	let mut k_tile = SharedMemory::<F>::new((block_k * head_dim) as usize);
	let mut v_tile = SharedMemory::<F>::new((block_k * head_dim) as usize);

	let mut running_max = F::new(-1e9);
	let mut running_sum = F::new(0.0);

	let n_blocks = seq_len.div_ceil(block_k);

	for block_idx in 0..n_blocks {
		let block_start = block_idx * block_k;

		let mut load_idx = UNIT_POS;
		while load_idx < block_k * head_dim {
			let row = load_idx / head_dim;
			let col = load_idx % head_dim;
			let global_row = block_start + row;

			if global_row < seq_len {
				k_tile[load_idx as usize] = k[(global_row * head_dim + col) as usize];
				v_tile[load_idx as usize] = v[(global_row * head_dim + col) as usize];
			} else {
				k_tile[load_idx as usize] = F::new(0.0);
				v_tile[load_idx as usize] = F::new(0.0);
			}
			load_idx += CUBE_DIM;
		}

		sync_cube();

		let actual_block_end = u32::min(block_k, seq_len - block_start);

		for local_j in 0..actual_block_end {
			let global_j = block_start + local_j;
			if global_j as usize > query_row {
				break;
			}

			let mut dot = F::new(0.0);
			for d in 0..head_dim {
				dot += q[(query_row * head_dim as usize) + d as usize] * k_tile[(local_j * head_dim + d) as usize];
			}
			let score = dot * scale;

			let old_max = running_max;
			running_max = F::max(running_max, score);
			let correction = F::exp(old_max - running_max);
			running_sum = running_sum * correction + F::exp(score - running_max);

			let weight = F::exp(score - running_max);
			for d in 0..head_dim {
				let o_idx = (query_row * head_dim as usize) + d as usize;
				output[o_idx] = output[o_idx] * correction + weight * v_tile[(local_j * head_dim + d) as usize];
			}
		}

		sync_cube();
	}

	for d in 0..head_dim {
		let o_idx = (query_row * head_dim as usize) + d as usize;
		output[o_idx] = output[o_idx] / running_sum;
	}
}