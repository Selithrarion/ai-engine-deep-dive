use crate::ir::KernelDefinition;

pub trait Kernel {
    fn build() -> KernelDefinition;
}