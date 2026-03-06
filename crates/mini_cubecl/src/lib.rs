pub mod wgpu;
mod runtime;

pub use mini_cubecl_ir::{self as ir_core, core, ir, kernel::Kernel};
pub use mini_cubecl_macros::cube;

pub struct Tensor {
    pub data: Vec<f32>,
}

pub struct Client {
    pub runtime: runtime::WgpuRuntime,
}

impl Client {
    pub async fn new() -> Option<Self> {
        runtime::WgpuRuntime::new().await.map(|runtime| Self { runtime })
    }

    pub async fn execute<K: Kernel>(
        &mut self,
        _kernel: K,
        cube_count: &CubeCount,
        inputs: &[&Tensor],
    ) -> Vec<Vec<f32>> {
        let kernel_definition = K::build();
        // println!("--- KernelDefinition ---\n{:#?}\n----------------------", kernel_definition);

        let wgsl = crate::wgpu::compile_to_wgsl(&kernel_definition);
        println!("--- Generated WGSL ---\n{}\n--------------------", wgsl);

        let task = self.runtime.prepare(&kernel_definition, &wgsl);
        // println!("--- Task ---\n{:#?}\n--------------------", task);

        self.runtime.execute(&task, &kernel_definition, cube_count, inputs).await
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CubeCount {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl CubeCount {
    pub fn new_1d(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
}

pub async fn run() {
    println!("hello from mini_cubecl!");
}