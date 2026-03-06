use crate::ops::{Graph, NodeID, Operation};
use engine_core::tensor::{Device, InitKind, TensorContext, TensorLike};
use ndarray::{ArrayD, Dimension, IxDyn};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[derive(Clone)]
pub struct TraceValue(pub NodeID, pub IxDyn);

#[derive(Default)]
pub struct Tracer {
	graph: Graph,
	leaf_nodes: HashSet<NodeID>,
	name_counts: HashMap<String, usize>,
}

impl Tracer {
	pub fn new() -> Rc<RefCell<Self>> {
		Rc::new(RefCell::new(Self::default()))
	}

	pub fn new_input(&mut self, name: &str, shape: IxDyn) -> TraceValue {
		let id = self.add_node(
			Operation::Input {
				name: name.to_string(),
			},
			shape.clone(),
			name.to_string(),
		);
		TraceValue(id, shape)
	}

	pub fn new_weight(&mut self, name: &str, shape: IxDyn) -> TraceValue {
		let id = self.add_node(
			Operation::Weight {
				name: name.to_string(),
			},
			shape.clone(),
			name.to_string(),
		);
		TraceValue(id, shape)
	}

	pub fn get_unique_name(&mut self, base_name: &str) -> String {
		let count = self.name_counts.entry(base_name.to_string()).or_insert(0);
		*count += 1;
		if *count == 1 {
			base_name.to_string()
		} else {
			format!("{}_{}", base_name, count)
		}
	}

	fn update_leaf_nodes(&mut self, op: &Operation) {
		for &input_id in &op.op_inputs() {
			self.leaf_nodes.remove(&input_id);
		}
	}

	pub fn add_node(&mut self, op: Operation, shape: IxDyn, name: String) -> NodeID {
		self.update_leaf_nodes(&op);

		let id = self.graph.nodes.len();
		self.graph.nodes.push(crate::ops::Node {
			id,
			op,
			shape,
			name,
		});
		self.leaf_nodes.insert(id);
		id
	}

	pub fn finish(mut self) -> Graph {
		self.graph.outputs = self.leaf_nodes.into_iter().collect();
		self.graph
	}
}

pub struct GraphContext(pub Rc<RefCell<Tracer>>);

impl TensorContext for GraphContext {
	type Tensor = TraceValue;

	fn new_weight(&self, shape: Vec<usize>, _init: InitKind, name: &str) -> Self::Tensor {
		self.0.borrow_mut().new_weight(name, IxDyn(&shape))
	}

	fn range(&self, start: i32, end: i32) -> Self::Tensor {
		let data: Vec<f32> = (start..end).map(|x| x as f32).collect();
		let arr = ndarray::Array::from_vec(data).into_dyn();
		let shape = arr.shape();
		let mut tracer = self.0.borrow_mut();
		let name = tracer.get_unique_name(&format!("range_{}_{}", start, end));
		let op = Operation::Constant { data: arr.clone() };
		let id = tracer.add_node(op, IxDyn(shape), name);
		TraceValue(id, IxDyn(shape))
	}

	fn from_ndarray(&self, arr: ArrayD<f32>) -> Self::Tensor {
		let shape = arr.shape();
		let mut tracer = self.0.borrow_mut();
		let name = tracer.get_unique_name("const");
		let op = Operation::Constant { data: arr.clone() };
		let id = tracer.add_node(op, IxDyn(shape), name);
		TraceValue(id, IxDyn(shape))
	}

	fn new_input(&self, name: &str, shape: Vec<usize>) -> Self::Tensor {
		self.0.borrow_mut().new_input(name, IxDyn(&shape))
	}
}

fn add_op_to_graph(ctx: &GraphContext, op: Operation, shape: IxDyn, base_name: &str) -> TraceValue {
	let mut tracer = ctx.0.borrow_mut();
	let name = tracer.get_unique_name(base_name);
	let id = tracer.add_node(op, shape.clone(), name);
	TraceValue(id, shape)
}

fn infer_broadcast_shape(shape_a: &[usize], shape_b: &[usize]) -> Vec<usize> {
	let mut a_rev = shape_a.iter().rev();
	let mut b_rev = shape_b.iter().rev();
	let mut out_shape_rev = Vec::new();

	loop {
		match (a_rev.next(), b_rev.next()) {
			(Some(&dim_a), Some(&dim_b)) => {
				if dim_a != dim_b && dim_a != 1 && dim_b != 1 {
					panic!("Broadcast error: shapes {:?} and {:?} are not compatible", shape_a, shape_b);
				}
				out_shape_rev.push(std::cmp::max(dim_a, dim_b));
			},
			(Some(&dim), None) | (None, Some(&dim)) => {
				out_shape_rev.push(dim);
			}
			(None, None) => break,
		}
	}
	out_shape_rev.reverse();
	out_shape_rev
}

impl std::ops::Add for &TraceValue {
	type Output = TraceValue;
	fn add(self, _rhs: Self) -> Self::Output {
		panic!("Add operation must be called with a context. Use `a.add(b, ctx)` instead of `a + b` during tracing.");
	}
}

impl std::ops::Sub for &TraceValue {
	type Output = TraceValue;
	fn sub(self, _rhs: Self) -> Self::Output {
		panic!("Sub operation must be called with a context.");
	}
}

impl std::ops::Mul for &TraceValue {
	type Output = TraceValue;
	fn mul(self, _rhs: Self) -> Self::Output {
		panic!("Mul operation must be called with a context.");
	}
}

impl std::ops::Neg for &TraceValue {
	type Output = TraceValue;
	fn neg(self) -> Self::Output {
		panic!("Neg operation must be called with a context.");
	}
}

impl TensorLike for TraceValue {
	fn add_ctx(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = IxDyn(&infer_broadcast_shape(self.1.slice(), rhs.1.slice()));
		let op = Operation::Add(self.0, rhs.0);
		add_op_to_graph(ctx, op, out_shape, "add")
	}
	fn sub_ctx(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = IxDyn(&infer_broadcast_shape(self.1.slice(), rhs.1.slice()));
		let op = Operation::Sub(self.0, rhs.0);
		add_op_to_graph(ctx, op, out_shape, "sub")
	}
	fn mul_ctx(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = IxDyn(&infer_broadcast_shape(self.1.slice(), rhs.1.slice()));
		let op = Operation::Mul(self.0, rhs.0);
		add_op_to_graph(ctx, op, out_shape, "mul")
	}
	fn neg_ctx(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::Neg(self.0);
		add_op_to_graph(ctx, op, out_shape, "neg")
	}
	fn dot(&self, rhs: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = {
			let self_shape = self.1.slice();
			let rhs_shape = rhs.1.slice();
			let self_ndim = self_shape.len();
			let rhs_ndim = rhs_shape.len();

			assert!(self_ndim >= 2 && rhs_ndim >= 2, "Dot product requires at least 2D tensors");
			assert_eq!(self_shape[self_ndim - 1], rhs_shape[rhs_ndim - 2], "Matrix multiplication dimension mismatch on contracting dimension");

			let self_batch = &self_shape[..self_ndim - 2];
			let rhs_batch = &rhs_shape[..rhs_ndim - 2];
			let batch_shape = infer_broadcast_shape(self_batch, rhs_batch);

			let mut out_shape_vec = batch_shape;
			out_shape_vec.push(self_shape[self_ndim - 2]); // M
			out_shape_vec.push(rhs_shape[rhs_ndim - 1]); // N

			IxDyn(&out_shape_vec)
		};
		let op = Operation::Dot(self.0, rhs.0);
		add_op_to_graph(ctx, op, out_shape, "dot")
	}
	fn relu(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::ReLU(self.0);
		add_op_to_graph(ctx, op, out_shape, "relu")
	}
	fn tanh(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::Tanh(self.0);
		add_op_to_graph(ctx, op, out_shape, "tanh")
	}
	fn powi(&self, power: i32, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::Pow(self.0, power);
		add_op_to_graph(ctx, op, out_shape, &format!("pow{}", power))
	}
	fn sum(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = IxDyn(&[]);
		let op = Operation::Sum { input: self.0, axis: None, keep_dims: false };
		add_op_to_graph(ctx, op, out_shape, "sum")
	}
	fn mean(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = IxDyn(&[]);
		let op = Operation::Mean { input: self.0, axis: None, keep_dims: false };
		add_op_to_graph(ctx, op, out_shape, "mean")
	}
	fn device(&self) -> Device {
		Device::Cpu
	}
	fn embedding(&self, weights: &Self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape_vec = {
			let mut out_shape = self.shape();
			let weights_shape = weights.shape();
			out_shape.push(*weights_shape.last().unwrap());
			out_shape
		};
		let op = Operation::Embedding(self.0, weights.0);
		add_op_to_graph(ctx, op, IxDyn(&out_shape_vec), "embedding")
	}
	fn rms_norm(&self, weight: &Self, epsilon: f32, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::RMSNorm { input: self.0, weight: weight.0, epsilon };
		add_op_to_graph(ctx, op, out_shape, "rms_norm")
	}
	fn layer_norm(&self, weight: &Self, bias: &Self, epsilon: f32, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::LayerNorm { input: self.0, weight: weight.0, bias: bias.0, epsilon };
		add_op_to_graph(ctx, op, out_shape, "layer_norm")
	}
	fn sqrt(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let op = Operation::Sqrt(self.0);
		add_op_to_graph(ctx, op, out_shape, "sqrt")
	}
	fn softmax(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let axis = out_shape.ndim() - 1;
		let op = Operation::Softmax { input: self.0, axis };
		add_op_to_graph(ctx, op, out_shape, "softmax")
	}
	fn shape(&self) -> Vec<usize> {
		self.1.slice().to_vec()
	}
	fn transpose(&self, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let shape = self.shape();
		assert_eq!(shape.len(), 2, "transpose() is only for 2D tensors, use permute() for N-D");
		self.permute(vec![1, 0], ctx)
	}
	fn permute(&self, permutation: Vec<usize>, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let new_shape: Vec<usize> = permutation.iter().map(|&i| self.1[i]).collect();
		let op = Operation::Permute(self.0, permutation);
		add_op_to_graph(ctx, op, IxDyn(&new_shape), "permute")
	}
	fn slice(&self, slices: Vec<std::ops::Range<usize>>, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let new_shape: Vec<_> = slices.iter().map(|r| r.end - r.start).collect();
		let op = Operation::Slice(self.0, slices);
		add_op_to_graph(ctx, op, IxDyn(&new_shape), "slice")
	}
	fn view(&self, shape: Vec<usize>, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let new_shape = IxDyn(&shape);
		let op = Operation::View(self.0, new_shape.clone());
		add_op_to_graph(ctx, op, new_shape, "view")
	}
	fn unsqueeze(&self, axis: usize, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let op = Operation::Unsqueeze(self.0, axis);
		let mut new_shape = self.shape();
		new_shape.insert(axis, 1);
		add_op_to_graph(ctx, op, IxDyn(&new_shape), "unsqueeze")
	}
	fn mul_scalar(&self, scalar: f32, ctx: &impl TensorContext<Tensor = Self>) -> Self {
		let ctx = downcast_context(ctx);
		let out_shape = self.1.clone();
		let const_id = {
			let mut tracer = ctx.0.borrow_mut();
			let scalar_data = ArrayD::from_elem(IxDyn(&[]), scalar);
			let const_op = Operation::Constant { data: scalar_data.clone() };
			tracer.add_node(const_op, IxDyn(&[]), format!("const_{}", scalar))
		};
		let op = Operation::Mul(self.0, const_id);
		add_op_to_graph(ctx, op, out_shape, "mul_scalar")
	}
}

fn downcast_context(ctx: &impl TensorContext<Tensor = TraceValue>) -> &GraphContext {
	unsafe { &*(ctx as *const dyn TensorContext<Tensor = TraceValue> as *const GraphContext) }
}

impl std::ops::Add for TraceValue { type Output = Self; fn add(self, rhs: Self) -> Self { &self + &rhs } }
impl std::ops::Sub for TraceValue { type Output = Self; fn sub(self, rhs: Self) -> Self { &self - &rhs } }
impl std::ops::Mul for TraceValue { type Output = Self; fn mul(self, rhs: Self) -> Self { &self * &rhs } }
impl std::ops::Neg for TraceValue { type Output = Self; fn neg(self) -> Self { (&self).neg() } }