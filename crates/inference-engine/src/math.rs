#![cfg_attr(feature = "simd", feature(portable_simd))]

use ndarray::{Array1, Array2, ArrayBase, Axis, Ix2};

#[cfg(all(feature = "simd", target_feature = "avx2"))]
use std::simd::{f32x8, Simd};

#[inline]
fn fast_exp_scalar(x: f32) -> f32 {
    let x = x.max(-15.0).min(15.0);
    1.0 + x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0)))
}

#[inline]
fn fast_cos(x: f32) -> f32 {
    let x = x % (2.0 * std::f32::consts::PI);
    let x = if x > std::f32::consts::PI { x - 2.0 * std::f32::consts::PI } else { x };
    let x = if x < -std::f32::consts::PI { x + 2.0 * std::f32::consts::PI } else { x };

    let x2 = x * x;
    1.0 - x2 / 2.0 * (1.0 - x2 / 12.0)
}

#[inline]
fn fast_sin(x: f32) -> f32 {
    let x = x % (2.0 * std::f32::consts::PI);
    let x = if x > std::f32::consts::PI { x - 2.0 * std::f32::consts::PI } else { x };
    let x = if x < -std::f32::consts::PI { x + 2.0 * std::f32::consts::PI } else { x };

    let x2 = x * x;
    x * (1.0 - x2 / 6.0 * (1.0 - x2 / 20.0))
}

pub fn sigmoid(x: &Array2<f32>) -> Array2<f32> {
    #[cfg(all(feature = "simd", target_feature = "avx2"))]
    {
        let mut result = Array2::zeros(x.dim());
        if x.is_standard_layout() && result.is_standard_layout() {
            let (res_slice, x_slice) = (result.as_slice_mut().unwrap(), x.as_slice().unwrap());
            let chunks_res = res_slice.chunks_exact_mut(8);
            let chunks_x = x_slice.chunks_exact(8);

            for (res_chunk, x_chunk) in chunks_res.zip(chunks_x) {
                let x_vec = f32x8::from_slice(x_chunk);
                let one_vec = f32x8::splat(1.0);

                let neg_x = -x_vec;
                let clamped_neg_x = neg_x.simd_max(f32x8::splat(-15.0)).simd_min(f32x8::splat(15.0));
                let exp_approx = one_vec + clamped_neg_x * (one_vec + clamped_neg_x / f32x8::splat(2.0) * (one_vec + clamped_neg_x / f32x8::splat(3.0) * (one_vec + clamped_neg_x / f32x8::splat(4.0))));

                let sigmoid_vec = one_vec / (one_vec + exp_approx);
                sigmoid_vec.write_to_slice(res_chunk);
            }

            for (res_val, &x_val) in res_slice.chunks_exact_mut(8).into_remainder().iter_mut().zip(x_slice.chunks_exact(8).remainder()) {
                *res_val = 1.0 / (1.0 + fast_exp_scalar(-x_val));
            }
            return result;
        }
    }

    x.mapv(|val| 1.0 / (1.0 + fast_exp_scalar(-val)))
}

pub struct RotaryCache {
    cos: Array2<f32>,
    sin: Array2<f32>,
}

impl RotaryCache {
    pub fn new(context_len: usize, embed_dim: usize, theta: f32) -> Self {
        let freqs: Vec<f32> = (0..embed_dim)
            .step_by(2)
            .map(|i| 1.0 / theta.powf(i as f32 / embed_dim as f32))
            .collect();

        let mut cos_cache = Array2::zeros((context_len, embed_dim / 2));
        let mut sin_cache = Array2::zeros((context_len, embed_dim / 2));

        for m in 0..context_len {
            for (i, freq) in freqs.iter().enumerate() {
                let angle = m as f32 * freq;
                cos_cache[[m, i]] = fast_cos(angle);
                sin_cache[[m, i]] = fast_sin(angle);
            }
        }
        Self { cos: cos_cache, sin: sin_cache }
    }
}

pub fn apply_rope_inplace<S>(x: &mut ArrayBase<S, ndarray::Ix2>, pos: usize, cache: &RotaryCache)
where
    S: ndarray::DataMut<Elem = f32>,
{
    let (seq_len, embed_dim) = x.dim();
    assert_eq!(embed_dim % 2, 0, "Embedding dimension must be even");

    for m in 0..seq_len {
        for i in 0..embed_dim / 2 {
            let cos_angle = cache.cos[[pos + m, i]];
            let sin_angle = cache.sin[[pos + m, i]];

            let x_m_2i = x[[m, 2 * i]];
            let x_m_2i_plus_1 = x[[m, 2 * i + 1]];

            x[[m, 2 * i]] = x_m_2i * cos_angle - x_m_2i_plus_1 * sin_angle;
            x[[m, 2 * i + 1]] = x_m_2i * sin_angle + x_m_2i_plus_1 * cos_angle;
        }
    }
}

#[inline]
fn fast_exp_softmax(x: f32) -> f32 {
    1.0 / fast_exp_scalar(-x)
}

pub fn softmax(x: &Array2<f32>) -> Array2<f32> {
    let max_vals = x.map_axis(Axis(1), |row| {
        row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
    });
    let max_broadcast = max_vals.insert_axis(Axis(1));

    let exp_x = (x - &max_broadcast).mapv(fast_exp_softmax);
    let sum_exp = exp_x.sum_axis(Axis(1)).insert_axis(Axis(1));

    exp_x / &sum_exp
}

pub fn attention<Sq, Sk, Sv, Sm>(
    q: &ArrayBase<Sq, Ix2>,
    k: &ArrayBase<Sk, Ix2>,
    v: &ArrayBase<Sv, Ix2>,
    mask: Option<&ArrayBase<Sm, Ix2>>,
) -> Array2<f32>
where
    Sq: ndarray::Data<Elem = f32>,
    Sk: ndarray::Data<Elem = f32>,
    Sv: ndarray::Data<Elem = f32>,
    Sm: ndarray::Data<Elem = f32>,
{
    let head_dim = q.dim().1;
    let scale = (head_dim as f32).sqrt();
    let mut scores = q.dot(&k.t()) / scale;

    if let Some(m) = mask {
        scores += m;
    }

    let weights = softmax(&scores);

    weights.dot(v)
}

pub fn rmsnorm(x: &Array2<f32>, weight: &Array1<f32>, eps: f32) -> Array2<f32> {
    let variance = x.mapv(|val| val.powi(2)).mean_axis(Axis(1)).unwrap();

    let rsqrt = (variance + eps)
        .mapv(|val| 1.0 / val.sqrt())
        .insert_axis(Axis(1));

    (x * &rsqrt) * weight
}

pub fn swiglu(x: &Array2<f32>, ffn_up: &Array2<f32>, ffn_gate: &Array2<f32>) -> Array2<f32> {
    let x_up = x.dot(ffn_up);
    let x_gate = x.dot(ffn_gate);

    // x_up * (x_gate * sigmoid(x_gate))
    let silu_x_gate = &x_gate * &sigmoid(&x_gate);

    silu_x_gate * x_up
}