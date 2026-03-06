use crate::optimize::{ConstantFoldingPass, DeadCodeEliminationPass, OptimizationPass};
use ndarray::{ArrayD, IxDyn};
use std::collections::HashMap;

pub type NodeID = usize;

#[derive(Debug, Clone)]
pub enum Operation {
	Input {
		name: String,
	},
	Weight {
		name: String,
	},
	Constant {
		data: ArrayD<f32>,
	},
	Add(NodeID, NodeID),
	Mul(NodeID, NodeID),
	Dot(NodeID, NodeID),
	Sub(NodeID, NodeID),
	Sigmoid(NodeID),
	Pow(NodeID, i32),
	Exp(NodeID),
	Tanh(NodeID),
	Neg(NodeID),
	ReLU(NodeID),
	Sum {
		input: NodeID,
		axis: Option<usize>,
		keep_dims: bool,
	},
	Mean {
		input: NodeID,
		axis: Option<usize>,
		keep_dims: bool,
	},
	Sqrt(NodeID),
	View(NodeID, IxDyn),
	Unsqueeze(NodeID, usize),
	Permute(NodeID, Vec<usize>),
	Slice(NodeID, Vec<std::ops::Range<usize>>),
	Softmax {
		input: NodeID,
		axis: usize,
	},
	LogSoftmax {
		input: NodeID,
		axis: usize,
	},
	Embedding(NodeID, NodeID),
	RMSNorm {
		input: NodeID,
		weight: NodeID,
		epsilon: f32,
	},
	LayerNorm {
		input: NodeID,
		weight: NodeID,
		bias: NodeID,
		epsilon: f32,
	},
	FusedDotAddRelu {
		dot_input: NodeID,
		dot_weight: NodeID,
		add_input: NodeID,
	},
	FusedAdd {
		inputs: Vec<NodeID>,
	},
}

#[derive(Debug, Clone)]
pub struct Node {
	pub id: NodeID,
	pub op: Operation,
	pub shape: IxDyn,
	pub name: String,
}

#[derive(Debug, Default)]
pub struct Graph {
	pub nodes: Vec<Node>,
	pub outputs: Vec<NodeID>,
}

impl Operation {
	pub fn op_inputs(&self) -> Vec<NodeID> {
		match self {
			Operation::Add(a, b)
			| Operation::Sub(a, b)
			| Operation::Mul(a, b)
			| Operation::Dot(a, b)
			| Operation::Embedding(a, b) => vec![*a, *b],
			Operation::Sigmoid(id)
			| Operation::Pow(id, _)
			| Operation::Exp(id)
			| Operation::Tanh(id)
			| Operation::Neg(id)
			| Operation::ReLU(id)
			| Operation::Sqrt(id)
			| Operation::View(id, _)
			| Operation::Unsqueeze(id, _)
			| Operation::Permute(id, _)
			| Operation::Slice(id, _) => vec![*id],
			Operation::Sum { input, .. }
			| Operation::Mean { input, .. }
			| Operation::Softmax { input, .. }
			| Operation::LogSoftmax { input, .. } => vec![*input],
			Operation::RMSNorm { input, weight, .. } => vec![*input, *weight],
			Operation::LayerNorm {
				input,
				weight,
				bias,
				..
			} => vec![*input, *weight, *bias],
			Operation::FusedDotAddRelu {
				dot_input,
				dot_weight,
				add_input,
			} => vec![*dot_input, *dot_weight, *add_input],
			Operation::FusedAdd { inputs } => inputs.clone(),
			Operation::Input { .. } | Operation::Weight { .. } | Operation::Constant { .. } => vec![],
		}
	}
	
	pub fn remap_inputs(&self, id_map: &HashMap<NodeID, NodeID>) -> Self {
		let inputs = self.op_inputs();
		if inputs.is_empty() {
			return self.clone();
		}

		let new_inputs: Vec<NodeID> = inputs.iter().map(|id| id_map.get(id).copied().unwrap_or(*id)).collect();
		if inputs == new_inputs {
			return self.clone();
		}

		Self::from_op_and_inputs(self, &new_inputs)
	}

	fn from_op_and_inputs(op_variant: &Operation, inputs: &[NodeID]) -> Self {
		match op_variant {
			Operation::Add(_, _) => Operation::Add(inputs[0], inputs[1]),
			Operation::Sub(_, _) => Operation::Sub(inputs[0], inputs[1]),
			Operation::Mul(_, _) => Operation::Mul(inputs[0], inputs[1]),
			Operation::Dot(_, _) => Operation::Dot(inputs[0], inputs[1]),
			Operation::Embedding(_, _) => Operation::Embedding(inputs[0], inputs[1]),
			Operation::Sigmoid(_) => Operation::Sigmoid(inputs[0]),
			Operation::Pow(_, p) => Operation::Pow(inputs[0], *p),
			Operation::Exp(_) => Operation::Exp(inputs[0]),
			Operation::Tanh(_) => Operation::Tanh(inputs[0]),
			Operation::Neg(_) => Operation::Neg(inputs[0]),
			Operation::ReLU(_) => Operation::ReLU(inputs[0]),
			Operation::Sqrt(_) => Operation::Sqrt(inputs[0]),
			Operation::View(_, shape) => Operation::View(inputs[0], shape.clone()),
			Operation::Unsqueeze(_, axis) => Operation::Unsqueeze(inputs[0], *axis),
			Operation::Permute(_, perm) => Operation::Permute(inputs[0], perm.clone()),
			Operation::Slice(_, slices) => Operation::Slice(inputs[0], slices.clone()),
			Operation::Sum { axis, keep_dims, .. } => Operation::Sum {
				input: inputs[0],
				axis: *axis,
				keep_dims: *keep_dims,
			},
			Operation::Mean { axis, keep_dims, .. } => Operation::Mean {
				input: inputs[0],
				axis: *axis,
				keep_dims: *keep_dims,
			},
			Operation::Softmax { axis, .. } => Operation::Softmax {
				input: inputs[0],
				axis: *axis,
			},
			Operation::LogSoftmax { axis, .. } => Operation::LogSoftmax {
				input: inputs[0],
				axis: *axis,
			},
			Operation::RMSNorm { epsilon, .. } => Operation::RMSNorm {
				input: inputs[0],
				weight: inputs[1],
				epsilon: *epsilon,
			},
			Operation::LayerNorm { epsilon, .. } => Operation::LayerNorm {
				input: inputs[0],
				weight: inputs[1],
				bias: inputs[2],
				epsilon: *epsilon,
			},
			Operation::FusedDotAddRelu { .. } => Operation::FusedDotAddRelu {
				dot_input: inputs[0],
				dot_weight: inputs[1],
				add_input: inputs[2],
			},
			Operation::FusedAdd { .. } => Operation::FusedAdd {
				inputs: inputs.to_vec(),
			},
			op @ (Operation::Input { .. } | Operation::Weight { .. } | Operation::Constant { .. }) => {
				op.clone()
			}
		}
	}

	pub fn remap_ids(&self, id_map: &HashMap<NodeID, NodeID>) -> Self {
		let inputs = self.op_inputs();
		if inputs.is_empty() {
			return self.clone();
		}
		let new_inputs: Vec<NodeID> = inputs.iter().map(|id| id_map[id]).collect();
		Self::from_op_and_inputs(self, &new_inputs)
	}
}

impl Graph {
	pub fn optimize(&mut self) {
		let passes: Vec<Box<dyn OptimizationPass>> = vec![
			Box::new(ConstantFoldingPass),
			Box::new(DeadCodeEliminationPass),
		];
		for pass in passes {
			pass.run(self);
		}
	}
}