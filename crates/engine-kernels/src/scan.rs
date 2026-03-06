use cubecl::prelude::*;

#[cube]
pub fn blelloch_workgroup_scan<F: Float>(
    input: &Array<Line<F>>,
    output: &mut Array<Line<F>>,
    #[comptime] workgroup_size: u32,
) {
    let mut shared_mem = SharedMemory::<Line<F>>::new(workgroup_size as usize);

    let thread_idx = UNIT_POS_X;

    let idx = CUBE_POS_X * workgroup_size + thread_idx;

    if idx < input.len() as u32 {
        shared_mem[thread_idx as usize] = input[idx as usize];
    } else {
        shared_mem[thread_idx as usize] = Line::new(F::new(0.0));
    }
    sync_cube();

    let mut stride = 1;
    while stride < workgroup_size {
        let current_idx = (thread_idx + 1) * (stride * 2) - 1;
        let prev_idx = current_idx - stride;
        let v = shared_mem[prev_idx as usize];
        shared_mem[current_idx as usize] += v;
        stride *= 2;
        sync_cube();
    }

    if thread_idx == 0 {
        shared_mem[(workgroup_size - 1) as usize] = Line::new(F::new(0.0));
    }
    sync_cube();

    let mut stride = workgroup_size / 2;
    while stride > 0 {
        let index = (thread_idx + 1) * stride * 2 - 1;
        if index < workgroup_size {
            let left_child = index - stride;
            let left_val = shared_mem[left_child as usize];
            let right_val = shared_mem[index as usize];
            shared_mem[left_child as usize] = right_val;
            shared_mem[index as usize] += left_val;
        }

        stride /= 2;
        sync_cube();
    }

    if idx < output.len() as u32 {
        output[idx as usize] = shared_mem[thread_idx as usize];
    }
}