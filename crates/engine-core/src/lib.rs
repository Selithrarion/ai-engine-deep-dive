pub mod cpu;
pub mod gpu;

#[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "avx2"))]
pub mod avx;
pub mod tensor;
