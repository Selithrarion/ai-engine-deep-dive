use cubecl::prelude::*;

#[cube(launch)]
pub fn softmax_optimized_kernel<F: Float>(
    input: &Array<F>,
    output: &mut Array<F>,
    #[comptime] workgroup_size: u32,
    #[comptime] cols: u32,
) {
    let row = CUBE_POS_X;
    let tid = UNIT_POS_X;
    let row_start = row * cols;

    let mut shared_max = SharedMemory::<F>::new(workgroup_size as usize);
    let mut shared_sum = SharedMemory::<F>::new(workgroup_size as usize);

    let mut my_max = F::new(-1e9);
    let mut i = tid;
    while i < cols {
        my_max = F::max(my_max, input[row_start as usize + i as usize]);
        i += workgroup_size;
    }
    shared_max[tid as usize] = my_max;
    sync_cube();

    let mut stride = workgroup_size / 2;
    while stride > 0 {
        if tid < stride {
            shared_max[tid as usize] = F::max(shared_max[tid as usize], shared_max[(tid + stride) as usize]);
        }
        sync_cube();
        stride /= 2;
    }
    let row_max = shared_max[0];
    sync_cube();

    let mut my_sum = F::new(0.0);
    i = tid;
    while i < cols {
        let val = F::exp(input[row_start as usize + i as usize] - row_max);
        output[row_start as usize + i as usize] = val;
        my_sum += val;
        i += workgroup_size;
    }
    shared_sum[tid as usize] = my_sum;
    sync_cube();

    let mut stride = workgroup_size / 2;
    while stride > 0 {
        if tid < stride {
            shared_sum[tid as usize] = shared_sum[tid as usize] + shared_sum[tid as usize + stride as usize];
        }
        sync_cube();
        stride /= 2;
    }
    let row_sum = shared_sum[0];
    sync_cube();

    i = tid;
    while i < cols {
        output[row_start as usize + i as usize] /= row_sum;
        i += workgroup_size;
    }
}