use mini_cubecl::{cube, Client, CubeCount, Kernel, Tensor};

#[cube]
fn add_one(_input: &Tensor, _output: &mut Tensor) {
    let i = get_global_id(0);
    if i < 10 {
        let val = _input[i] + 1.0;
        _output[i] = val;
    }
}

fn main() {
    pollster::block_on(async {
        println!("--- mini_cubecl cli ---");

        let mut client = Client::new().await.expect("failed to create client");
        let input_data = Tensor { data: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] };
        let mut output_data = Tensor { data: vec![0.0; 10] };

        let cube_count = CubeCount::new_1d((input_data.data.len() as u32).div_ceil(256));

        let results = client
            .execute(AddOne, &cube_count, &[&input_data])
            .await;

        if let Some(result_data) = results.first() {
            output_data.data.copy_from_slice(result_data);
        }

        println!("output data: {:?}", output_data.data);
    });
}