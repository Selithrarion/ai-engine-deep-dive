use cubecl::prelude::*;

#[cube(launch)]
pub fn ssm_scan_kernel<F: Float>(
	_input_x: &Array<F>,
	disc_a: &Array<F>,
	disc_b: &Array<F>,
	c_matrix: &Array<F>,

	scan_a: &mut Array<F>,
	scan_bx: &mut Array<F>,

	output_y: &mut Array<F>, // y_t

	#[comptime] seq_len: u32,
) {
	// TODO: one workgroup for now
	let tid = ABSOLUTE_POS;
	if tid >= seq_len as usize {
		terminate!();
	}

	scan_a[tid] = disc_a[tid];
	scan_bx[tid] = disc_b[tid];

	sync_cube();

	let mut stride: u32 = 1;
	while stride < seq_len {
		let idx = (tid + 1) * stride as usize * 2 - 1;
		if idx < seq_len as usize {
			let left = idx - stride as usize;
			let a_right = scan_a[idx];
			scan_bx[idx] = a_right * scan_bx[left] + scan_bx[idx];
			scan_a[idx] = a_right * scan_a[left];
		}
		stride *= 2;
		sync_cube();
	}

	if tid == seq_len as usize - 1 {
		scan_a[tid] = F::from_int(1);
		scan_bx[tid] = F::from_int(0);
	}
	sync_cube();

	stride = seq_len / 2;
	while stride >= 1 {
		let idx = (tid + 1) * stride as usize * 2 - 1;
		if idx < seq_len as usize {
			let left = idx - stride as usize;
			let temp_a = scan_a[left];
			let temp_bx = scan_bx[left];

			scan_a[left] = scan_a[idx];
			scan_bx[left] = scan_bx[idx];

			scan_bx[idx] = temp_a * scan_bx[idx] + temp_bx;
			scan_a[idx] = temp_a * scan_a[idx];
		}
		stride /= 2;
		sync_cube();
	}

    let h_prev = scan_bx[tid];
    let a_curr = disc_a[tid];
    let b_curr = disc_b[tid];

    let h_curr = a_curr * h_prev + b_curr;

    output_y[tid] = c_matrix[tid] * h_curr;
}