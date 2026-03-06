#![allow(dead_code)]

use engine_core::tensor::{Device, InitKind, TensorContext, TensorLike};
use ndarray::{ArrayD, Axis, Ix, array, Array, IxDyn};
use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt::{self, Display};
use std::ops::{Add, Mul, Neg, Sub};
use std::rc::Rc;
use ndarray_rand::rand_distr::Normal;
use ndarray_rand::RandomExt;

pub mod ops;
use crate::autograd::ops::*;

pub type TensorValueData = Rc<RefCell<_TensorValue>>;

#[derive(Clone, Default)]
pub struct TensorValue {
    pub data: TensorValueData,
}

#[derive(Default)]
pub struct OpContext {
    pub saved_tensors: Vec<TensorValue>,
    pub saved_shapes: Vec<Vec<usize>>,
}

#[derive(Default)]
pub struct _TensorValue {
    pub data: ArrayD<f32>,
    pub grad: ArrayD<f32>,
    pub device: Device,
    pub _prev: Vec<TensorValue>,
    _ctx: Option<(OpContext, Rc<dyn Operation>)>,
}

impl TensorValue {
    pub fn new(data: ArrayD<f32>, device: &Device) -> Self {
        let grad = ArrayD::zeros(data.shape());
        Self {
            data: Rc::new(RefCell::new(_TensorValue {
                data,
                grad,
                device: device.clone(),
                ..Default::default()
            })),
        }
    }
}

impl TensorValue {
    pub fn backward(&self) {
        assert_eq!(
            self.data.borrow().data.len(),
            1,
            "Backward can only be called on a scalar value (e.g., loss)"
        );
        let mut topo = Vec::new();
        let mut visited = HashSet::<*const RefCell<_TensorValue>>::new();

        fn build_topo(
            v: &TensorValue,
            visited: &mut HashSet<*const RefCell<_TensorValue>>,
            topo: &mut Vec<TensorValue>,
        ) {
            let v_ptr = Rc::as_ptr(&v.data);
            if !visited.contains(&v_ptr) {
                visited.insert(v_ptr);
                for child in &v.data.borrow()._prev {
                    build_topo(child, visited, topo);
                }
                topo.push(v.clone());
            }
        }
        build_topo(self, &mut visited, &mut topo);

        self.data.borrow_mut().grad.fill(1.0);

        for v in topo.iter().rev() {
            let ctx_op_pair = v.data.borrow_mut()._ctx.take();

            if let Some((ctx, op)) = ctx_op_pair {
                let out_grad = v.data.borrow().grad.clone();
                let parent_grads = op.backward(&ctx, &out_grad);
                for (parent_node, parent_grad) in v.data.borrow()._prev.iter().zip(parent_grads) {
                    parent_node.data.borrow_mut().grad += &parent_grad;
                }
            }
        }
    }
}

fn un_broadcast_grad(grad: ArrayD<f32>, target_shape: &[Ix]) -> ArrayD<f32> {
    let mut grad_unbroadcasted = grad;
    let grad_dims = grad_unbroadcasted.ndim();
    let target_dims = target_shape.len();
    
    if grad_dims > target_dims {
        let axes_to_sum: Vec<usize> = (0..(grad_dims - target_dims)).collect();
        for &axis in axes_to_sum.iter() {
            grad_unbroadcasted = grad_unbroadcasted.sum_axis(Axis(axis));
        }
    }
    
    let mut axes_to_sum = Vec::new();
    for i in 0..target_dims {
        if target_shape[i] == 1 && grad_unbroadcasted.shape()[i] > 1 {
            axes_to_sum.push(i);
        }
    }
    for &axis in axes_to_sum.iter().rev() {
        grad_unbroadcasted = grad_unbroadcasted.sum_axis(Axis(axis));
    }
    
    grad_unbroadcasted.to_shape(target_shape).unwrap().to_owned()
}

impl TensorValue {
    pub fn relu(&self) -> Self {
        apply_op(Rc::new(ReLUOp), vec![self], &self.device())
    }
    pub fn tanh(&self) -> Self {
        apply_op(Rc::new(TanhOp), vec![self], &self.device())
    }
    pub fn dot(&self, rhs: &Self) -> Self {
        apply_op(Rc::new(DotOp), vec![self, rhs], &self.device())
    }
    pub fn sum(&self) -> Self {
        apply_op(Rc::new(SumOp { axis: None, keep_dims: false }), vec![self], &self.device())
    }
    pub fn mean(&self) -> Self {
        apply_op(Rc::new(MeanOp { axis: None, keep_dims: false }), vec![self], &self.device())
    }
    pub fn powi(&self, power: i32) -> Self {
        apply_op(Rc::new(PowOp(power)), vec![self], &self.device())
    }
    pub fn neg(&self) -> Self {
        apply_op(Rc::new(NegOp), vec![self], &self.device())
    }
    pub fn sqrt(&self) -> Self {
        apply_op(Rc::new(SqrtOp), vec![self], &self.device())
    }
    pub fn embedding(&self, weights: &Self) -> Self {
        apply_op(Rc::new(EmbeddingOp), vec![self, weights], &self.device())
    }
    pub fn rms_norm(&self, weight: &Self, epsilon: f32) -> Self {
        apply_op(Rc::new(RMSNormOp { epsilon }), vec![self, weight], &self.device())
    }
    pub fn layer_norm(&self, weight: &Self, bias: &Self, epsilon: f32) -> Self {
        apply_op(Rc::new(LayerNormOp { epsilon }), vec![self, weight, bias], &self.device())
    }
    pub fn softmax(&self) -> Self {
        apply_op(Rc::new(SoftmaxOp), vec![self], &self.device())
    }
    pub fn shape(&self) -> Vec<usize> {
        self.data.borrow().data.shape().to_vec()
    }
    pub fn transpose(&self) -> Self {
        let ndim = self.shape().len();
        assert_eq!(ndim, 2, "use .permute() for n-d");
        apply_op(Rc::new(TransposeOp { permutation: vec![1, 0] }), vec![self], &self.device())
    }
    pub fn permute(&self, permutation: Vec<usize>) -> Self {
        let ndim = self.shape().len();
        assert_eq!(ndim, permutation.len(), "permutation length ({}) must match tensor dimensionality ({})", permutation.len(), ndim);
        // TODO: check is valid
        apply_op(Rc::new(TransposeOp { permutation }), vec![self], &self.device())
    }
    pub fn slice(&self, slices: Vec<std::ops::Range<usize>>) -> Self {
        assert_eq!(self.shape().len(), slices.len(), "slice ranges must match tensor dimensionality");
        apply_op(Rc::new(SliceOp { slices }), vec![self], &self.device())
    }
    pub fn view(&self, shape: Vec<usize>) -> Self {
        let current_elements: usize = self.shape().iter().product();
        let new_elements: usize = shape.iter().product();
        assert_eq!(current_elements, new_elements, "Cannot change the number of elements with view/reshape. Current: {}, New: {}", current_elements, new_elements);
        apply_op(Rc::new(ViewOp { shape }), vec![self], &self.device())
    }
    pub fn unsqueeze(&self, axis: usize) -> Self {
        apply_op(Rc::new(UnsqueezeOp { axis }), vec![self], &self.device())
    }
    pub fn mul_scalar(&self, scalar: f32) -> Self {
        self * &TensorValue::new(array!(scalar).into_dyn(), &self.device())
    }
}

impl TensorLike for TensorValue {
    fn add_ctx(&self, rhs: &Self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self + rhs
    }
    fn sub_ctx(&self, rhs: &Self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self - rhs
    }
    fn mul_ctx(&self, rhs: &Self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self * rhs
    }
    fn neg_ctx(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        -self.clone()
    }
    fn dot(&self, rhs: &Self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.dot(rhs)
    }
    fn relu(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.relu()
    }
    fn tanh(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.tanh()
    }
    fn powi(&self, power: i32, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.powi(power)
    }
    fn sum(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.sum()
    }
    fn mean(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.mean()
    }
    fn device(&self) -> Device {
        self.data.borrow().device.clone()
    }
    fn embedding(&self, weights: &Self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.embedding(weights)
    }
    fn rms_norm(&self, weight: &Self, epsilon: f32, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.rms_norm(weight, epsilon)
    }
    fn layer_norm(&self, weight: &Self, bias: &Self, epsilon: f32, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.layer_norm(weight, bias, epsilon)
    }
    fn sqrt(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.sqrt()
    }
    fn softmax(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.softmax()
    }
    fn shape(&self) -> Vec<usize> {
        self.shape()
    }
    fn transpose(&self, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.transpose()
    }
    fn permute(&self, permutation: Vec<usize>, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.permute(permutation)
    }
    fn slice(&self, slices: Vec<std::ops::Range<usize>>, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.slice(slices)
    }
    fn view(&self, shape: Vec<usize>, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.view(shape)
    }
    fn unsqueeze(&self, axis: usize, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.unsqueeze(axis)
    }
    fn mul_scalar(&self, scalar: f32, _ctx: &impl TensorContext<Tensor = Self>) -> Self {
        self.mul_scalar(scalar)
    }
}

pub struct AutogradContext {
    pub device: Device,
}

impl TensorContext for AutogradContext {
    type Tensor = TensorValue;

    fn new_weight(&self, shape: Vec<usize>, init: InitKind, _name: &str) -> Self::Tensor {
        let arr = match init {
            InitKind::Xavier => {
                let in_features = shape[0];
                let std_dev = (1.0 / in_features as f32).sqrt();
                Array::random(IxDyn(&shape), Normal::new(0.0, std_dev).unwrap())
            }
            InitKind::Kaiming => {
                let in_features = shape[0];
                let std_dev = (2.0 / in_features as f32).sqrt();
                Array::random(IxDyn(&shape), Normal::new(0.0, std_dev).unwrap())
            }
            InitKind::Ones => Array::ones(IxDyn(&shape)),
            InitKind::Zeros => Array::zeros(IxDyn(&shape)),
        };
        TensorValue::new(arr.into_dyn(), &self.device)
    }

    fn range(&self, start: i32, end: i32) -> Self::Tensor {
        let data: Vec<f32> = (start..end).map(|x| x as f32).collect();
        let arr = Array::from_vec(data).into_dyn();
        TensorValue::new(arr, &self.device)
    }

    fn from_ndarray(&self, arr: ArrayD<f32>) -> Self::Tensor {
        TensorValue::new(arr, &self.device)
    }

    fn new_input(&self, _name: &str, _shape: Vec<usize>) -> Self::Tensor {
        panic!("Cannot create a symbolic input in an autograd context. Inputs must be created from data via `from_ndarray`.");
    }
}

impl<'a, 'b> Add<&'b TensorValue> for &'a TensorValue {
    type Output = TensorValue;
    fn add(self, rhs: &'b TensorValue) -> Self::Output {
        apply_op(Rc::new(AddOp), vec![self, rhs], &self.device())
    }
}

impl<'a, 'b> Mul<&'b TensorValue> for &'a TensorValue {
    type Output = TensorValue;
    fn mul(self, rhs: &'b TensorValue) -> Self::Output {
        apply_op(Rc::new(MulOp), vec![self, rhs], &self.device())
    }
}

impl<'a, 'b> Sub<&'b TensorValue> for &'a TensorValue {
    type Output = TensorValue;
    fn sub(self, rhs: &'b TensorValue) -> Self::Output {
        self + &rhs.neg() // neg() will create its own context
    }
}

impl fmt::Debug for TensorValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data.borrow();
        write!(
            f,
            "TensorValue(shape={:?})\nData:\n{:?}\nGrad:\n{:?}",
            data.data.shape(),
            data.data,
            data.grad
        )
    }
}

impl Display for TensorValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let data = self.data.borrow();
        write!(f, "TensorValue(shape={:?})", data.data.shape())
    }
}

impl Add for TensorValue {
    type Output = TensorValue;
    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

impl Mul for TensorValue {
    type Output = TensorValue;
    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

impl Sub for TensorValue {
    type Output = TensorValue;
    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

impl Neg for TensorValue {
    type Output = TensorValue;
    fn neg(self) -> Self::Output {
        (&self).neg()
    }
}
