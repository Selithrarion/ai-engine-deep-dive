use crate::autograd::TensorValue;
use ndarray::ArrayD;

pub trait Optimizer {
    fn step(&mut self);
    fn zero_grad(&self);
    fn parameters(&self) -> Vec<TensorValue>;
}

pub struct SGD {
    parameters: Vec<TensorValue>,
    learning_rate: f32,
}

impl SGD {
    pub fn new(parameters: Vec<TensorValue>, learning_rate: f32) -> Self {
        Self { parameters, learning_rate }
    }
}

impl Optimizer for SGD {
    fn step(&mut self) {
        for p in self.parameters() {
            let grad = p.data.borrow().grad.clone(); // TODO: Avoid clone
            p.data.borrow_mut().data -= &(grad * self.learning_rate);
        }
    }

    fn zero_grad(&self) {
        for p in self.parameters() {
            p.data.borrow_mut().grad.fill(0.0);
        }
    }

    fn parameters(&self) -> Vec<TensorValue> {
        self.parameters.clone()
    }
}

#[inline]
fn quantize_symmetric(val: f32) -> (i8, f32) {
    let abs_max = val.abs();
    if abs_max < 1e-8 {
        return (0, 0.0);
    }
    let scale = abs_max / 127.0;
    let quantized = (val / scale).round().max(-127.0).min(127.0) as i8;
    (quantized, scale)
}

#[inline]
fn dequantize_symmetric(quantized: i8, scale: f32) -> f32 {
    quantized as f32 * scale
}

pub struct Adam8bit {
    parameters: Vec<TensorValue>,
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    m: Vec<ArrayD<i8>>,
    v: Vec<ArrayD<i8>>,
    m_scales: Vec<ArrayD<f32>>,
    v_scales: Vec<ArrayD<f32>>,
    t: usize,
}

impl Adam8bit {
    pub fn new(parameters: Vec<TensorValue>, learning_rate: f32) -> Self {
        let m = parameters.iter().map(|p| ArrayD::zeros(p.data.borrow().data.shape())).collect();
        let v = parameters.iter().map(|p| ArrayD::zeros(p.data.borrow().data.shape())).collect();
        let m_scales = parameters.iter().map(|p| ArrayD::zeros(p.data.borrow().data.shape())).collect(); // This is inefficient, should be block-wise
        let v_scales = parameters.iter().map(|p| ArrayD::zeros(p.data.borrow().data.shape())).collect(); // This is inefficient, should be block-wise
        Self {
            parameters,
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            m,
            v,
            m_scales,
            v_scales,
            t: 0,
        }
    }
}

impl Optimizer for Adam8bit {
    fn step(&mut self) {
        self.t += 1;
        // TODO: need to implement
        let mut adam = Adam::new(self.parameters(), self.learning_rate);
        adam.t = self.t;
        adam.step();
        self.t = adam.t;
    }

    fn zero_grad(&self) {
        for p in self.parameters() {
            p.data.borrow_mut().grad.fill(0.0);
        }
    }

    fn parameters(&self) -> Vec<TensorValue> {
        self.parameters.clone()
    }
}

pub struct Adam {
    parameters: Vec<TensorValue>,
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    m: Vec<ArrayD<f32>>,
    v: Vec<ArrayD<f32>>,
    t: usize,
}

impl Adam {
    pub fn new(parameters: Vec<TensorValue>, learning_rate: f32) -> Self {
        let m = parameters.iter().map(|p| ArrayD::zeros(p.data.borrow().data.shape())).collect();
        let v = parameters.iter().map(|p| ArrayD::zeros(p.data.borrow().data.shape())).collect();
        Self {
            parameters,
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            m,
            v,
            t: 0,
        }
    }
}

impl Optimizer for Adam {
    fn step(&mut self) {
        self.t += 1;
        for (i, p) in self.parameters().iter().enumerate() {
            let grad = p.data.borrow().grad.clone(); // TODO: Avoid clone
            self.m[i] = &self.m[i] * self.beta1 + &(grad.clone() * (1.0 - self.beta1));
            self.v[i] = &self.v[i] * self.beta2 + &(grad.mapv(|x| x.powi(2)) * (1.0 - self.beta2));
            let m_hat = &self.m[i] / (1.0 - self.beta1.powi(self.t as i32));
            let v_hat = &self.v[i] / (1.0 - self.beta2.powi(self.t as i32));
            p.data.borrow_mut().data -= &(&m_hat / &(&v_hat.mapv(|x| x.sqrt()) + self.epsilon) * self.learning_rate);
        }
    }

    fn zero_grad(&self) {
        for p in self.parameters() {
            p.data.borrow_mut().grad.fill(0.0);
        }
    }

    fn parameters(&self) -> Vec<TensorValue> {
        self.parameters.clone()
    }
}