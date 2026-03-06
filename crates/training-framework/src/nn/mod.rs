#![allow(dead_code)]

pub mod linear;
pub mod activation;
pub mod container;
pub mod embedding;
pub mod normalization;
pub mod attention;
pub mod transformer;

pub use linear::Linear;
pub use activation::{ReLU, Tanh};
pub use container::Sequential;
pub use embedding::Embedding;
pub use normalization::{LayerNorm, RMSNorm};
pub use attention::Attention;
pub use transformer::TinyTransformer;

#[macro_export]
macro_rules! seq {
    ( $( $layer:expr ),* $(,)? ) => {
        $crate::nn::container::Sequential::new(vec![ $( Box::new($layer) as Box<dyn engine_core::tensor::Module<_>> ),* ])
    };
}