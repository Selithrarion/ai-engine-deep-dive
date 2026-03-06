use crate::{CubeCount, Tensor};
use mini_cubecl_ir::ir::{KernelDefinition, Visibility};
use std::mem::size_of;
use std::{collections::HashMap, sync::Arc};

#[derive(Debug)]
pub struct ComputeTask {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

#[derive(Debug)]
pub struct WgpuRuntime { // TODO: add runtime trait
    device: wgpu::Device,
    queue: wgpu::Queue,
    cache: HashMap<String, Arc<ComputeTask>>,
}

impl WgpuRuntime {
    pub async fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                force_fallback_adapter: false,
                compatible_surface: None,
            })
            .await?;

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .ok()?;

        Some(Self {
            device,
            queue,
            cache: HashMap::new(),
        })
    }

    pub fn prepare(
        &mut self,
        kernel_def: &KernelDefinition,
        wgsl_code: &str,
    ) -> Arc<ComputeTask> {
        if let Some(task) = self.cache.get(wgsl_code) {
            return task.clone();
        }

        let shader_module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kernel_shader"),
            source: wgpu::ShaderSource::Wgsl(wgsl_code.into()),
        });

        let mut entries = Vec::with_capacity(kernel_def.buffers.len());
        for (i, binding) in kernel_def.buffers.iter().enumerate() {
            let read_only = match binding.visibility {
                Visibility::Read => true,
                Visibility::ReadWrite => false,
            };
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }

        let bind_group_layout = self
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bind_group_layout"),
                entries: &entries,
            });

        let pipeline_layout =
            self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pipeline_layout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });

        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("compute_pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader_module,
                entry_point: &kernel_def.options.kernel_name,
                compilation_options: Default::default(),
            });

        let task = Arc::new(ComputeTask {
            pipeline,
            bind_group_layout,
        });

        self.cache.insert(wgsl_code.to_string(), task.clone());
        task
    }

    pub async fn execute(
        &self,
        task: &ComputeTask,
        kernel_def: &KernelDefinition,
        cube_count: &CubeCount,
        inputs: &[&Tensor],
    ) -> Vec<Vec<f32>> {
        use wgpu::util::DeviceExt;

        let mut gpu_buffers = Vec::new();
        for (i, tensor) in inputs.iter().enumerate() {
            let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("buffer_{}", i)),
                contents: bytemuck::cast_slice(&tensor.data),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            });
            gpu_buffers.push(buffer);
        }

        let output_bindings: Vec<_> = kernel_def.buffers.iter().filter(|b| b.visibility == Visibility::ReadWrite).collect();
        for (i, _) in output_bindings.iter().enumerate() {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("output_buffer_{}", i)),
                size: (inputs[0].data.len() * size_of::<f32>()) as wgpu::BufferAddress, // TODO: assumes output size == input size
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            gpu_buffers.push(buffer);
        }

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind_group"),
            layout: &task.bind_group_layout,
            entries: &gpu_buffers
                .iter()
                .enumerate()
                .map(|(i, buffer)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: buffer.as_entire_binding(),
                })
                .collect::<Vec<_>>(),
        });

        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut compute_pass =
                encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            compute_pass.set_pipeline(&task.pipeline);
            compute_pass.set_bind_group(0, &bind_group, &[]);
            compute_pass.dispatch_workgroups(cube_count.x, cube_count.y, cube_count.z);
        }

        let mut staging_buffers = Vec::new();
        for i in 0..output_bindings.len() {
            let output_buffer_index = inputs.len() + i;
            let output_gpu_buffer = &gpu_buffers[output_buffer_index];
            let size = output_gpu_buffer.size();

            let staging_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("staging_buffer"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            encoder.copy_buffer_to_buffer(output_gpu_buffer, 0, &staging_buffer, 0, size);
            staging_buffers.push(staging_buffer);
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        let mut results = Vec::with_capacity(staging_buffers.len());
        for staging_buffer in staging_buffers {
            let buffer_slice = staging_buffer.slice(..);
            let (sender, receiver) = futures::channel::oneshot::channel();
            buffer_slice.map_async(wgpu::MapMode::Read, move |v| sender.send(v).unwrap());

            self.device.poll(wgpu::Maintain::Wait);

            if let Ok(Ok(())) = receiver.await {
                let data = buffer_slice.get_mapped_range();
                results.push(bytemuck::cast_slice(&data).to_vec());
                drop(data);
                staging_buffer.unmap();
            } else {
                panic!("failed to run compute on gpu!")
            }
        }
        results
    }
}