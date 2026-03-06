use cubecl::{cube, prelude::*};

#[cube(launch)]
pub fn sigmoid_kernel<F: Float>(input: &Array<Line<F>>, output: &mut Array<Line<F>>) {
    let idx = ABSOLUTE_POS;

    if idx < input.len() {
        let x = input[idx];
        let one = Line::new(F::new(1.0));
        output[ABSOLUTE_POS] = one / (one + Line::exp(-x));
    }
}