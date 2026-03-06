use crate::ops::{Graph, Node, NodeID, Operation};
use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use ndarray::Dimension;

#[derive(Debug)]
pub enum Instruction {
	Add {
		src1_offset: usize,
		src2_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Mul {
		src1_offset: usize,
		src2_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Dot {
		src1_offset: usize,
		src2_offset: usize,
		dst_offset: usize,
		m: usize,
		k: usize,
		n: usize,
		b: usize, // batch size
	},
	ReLU {
		src_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Sqrt {
		src_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Neg {
		src_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Tanh {
		src_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Exp {
		src_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Softmax {
		src_offset: usize,
		dst_offset: usize,
		rows: usize,
		cols: usize,
	},
	RMSNorm {
		src_offset: usize,
		weight_offset: usize,
		dst_offset: usize,
		rows: usize,
		cols: usize,
		epsilon: f32,
	},
	LayerNorm {
		src_offset: usize,
		weight_offset: usize,
		bias_offset: usize,
		dst_offset: usize,
		rows: usize,
		cols: usize,
		epsilon: f32,
	},
	FusedDotAddRelu {
		dot_input_offset: usize,
		dot_weight_offset: usize,
		add_input_offset: usize,
		dst_offset: usize,
		m: usize,
		k: usize,
		n: usize,
		b: usize,
	},
	Copy {
		src_offset: usize,
		dst_offset: usize,
		num_elements: usize,
	},
	Embedding {
		indices_offset: usize,
		weights_offset: usize,
		dst_offset: usize,
		num_indices: usize,
		embedding_dim: usize,
		vocab_size: usize,
	},
}

#[derive(Debug, Default)]
pub struct CompiledPlan {
	pub instructions: Vec<Instruction>,
	pub memory_size: usize,
	pub weight_map: HashMap<String, usize>,
	pub input_map: HashMap<String, usize>,
	pub outputs: Vec<(usize, usize)>, // (offset, size in elements)
	pub constants: Vec<(usize, Vec<f32>)>, // (offset, data)
}

fn topological_sort(graph: &Graph) -> Vec<NodeID> {
	let num_nodes = graph.nodes.len();
	if num_nodes == 0 {
		return vec![];
	}

	let mut in_degree = vec![0; num_nodes];
	let mut adj: Vec<Vec<NodeID>> = vec![vec![]; num_nodes];

	for node in &graph.nodes {
		for &input_id in &node.op.op_inputs() {
			in_degree[node.id] += 1;
			adj[input_id].push(node.id);
		}
	}

	let mut queue: Vec<NodeID> = in_degree
		.iter()
		.enumerate()
		.filter(|&(_, &deg)| deg == 0)
		.map(|(id, _)| id)
		.collect();

	let mut sorted_order = Vec::new();
	let mut head = 0;
	while head < queue.len() {
		let u = queue[head];
		head += 1;
		sorted_order.push(u);

		for &v in &adj[u] {
			in_degree[v] -= 1;
			if in_degree[v] == 0 {
				queue.push(v);
			}
		}
	}

	if sorted_order.len() != graph.nodes.len() {
		panic!(
			"graph has a cycle, sorted order length: {}, graph nodes: {}",
			sorted_order.len(),
			graph.nodes.len()
		);
	}

	sorted_order
}

pub fn compile(graph: &Graph) -> CompiledPlan {
	let sorted_nodes_ids = topological_sort(graph);
	let sorted_nodes: Vec<&Node> = sorted_nodes_ids
		.iter()
		.map(|&id| &graph.nodes[id])
		.collect();

	let mut node_last_use = HashMap::new();
	for (i, &node) in sorted_nodes.iter().enumerate() {
		for &input_id in &node.op.op_inputs() {
			node_last_use.insert(input_id, i);
		}
	}

	let mut memory_map = HashMap::new();
	let mut free_blocks: Vec<(usize, usize)> = Vec::new();
	let mut arena_size = 0;
	let mut weight_map = HashMap::new();
	let mut input_map = HashMap::new();
	let mut constants_to_load = Vec::new();

	for (i, &node) in sorted_nodes.iter().enumerate() {
		let required_size = node.shape.slice().iter().product::<usize>() * size_of::<f32>();

		let is_persistent =
			matches!(node.op, Operation::Input { .. } | Operation::Weight { .. } | Operation::Constant { .. });

		let offset = if !is_persistent {
			if let Some(block_idx) = free_blocks
				.iter()
				.position(|&(_, size)| size >= required_size)
			{
				let (offset, size) = free_blocks.remove(block_idx);
				if size > required_size {
					free_blocks.push((offset + required_size, size - required_size));
				}
				offset
			} else {
				let offset = arena_size;
				arena_size += required_size;
				offset
			}
		} else {
			let offset = arena_size;
			arena_size += required_size;
			offset
		};

		memory_map.insert(node.id, offset);

		match &node.op {
			Operation::Input { name } => {
				input_map.insert(name.clone(), offset);
			}
			Operation::Weight { name } => {
				weight_map.insert(name.clone(), offset);
			}
			Operation::Constant { data } => {
				constants_to_load.push((offset, data.as_slice().expect("constant data should be contiguous").to_vec()));
			}
			_ => {}
		}

		for &input_id in &node.op.op_inputs() {
			if *node_last_use.get(&input_id).unwrap_or(&usize::MAX) == i {
				let input_node = &graph.nodes[input_id];
				if matches!(
                    input_node.op,
                    Operation::Input { .. } | Operation::Weight { .. } | Operation::Constant { .. }
                ) {
					continue;
				}
				let input_size =
					input_node.shape.slice().iter().product::<usize>() * size_of::<f32>();
				let input_offset = memory_map[&input_id];
				free_blocks.push((input_offset, input_size));
			}
		}
	}

	let mut instructions = Vec::new();
	for &node in &sorted_nodes {
		let dst_offset = memory_map[&node.id];
		let num_elements = node.shape.slice().iter().product();

		match &node.op {
			Operation::Add(id1, id2) => instructions.push(Instruction::Add {
				src1_offset: memory_map[id1],
				src2_offset: memory_map[id2],
				dst_offset,
				num_elements,
			}),
			Operation::Mul(id1, id2) => instructions.push(Instruction::Mul {
				src1_offset: memory_map[id1],
				src2_offset: memory_map[id2],
				dst_offset,
				num_elements,
			}),
			Operation::Dot(id1, id2) => {
				let node1 = &graph.nodes[*id1];
				let node2 = &graph.nodes[*id2];

				let s1 = node1.shape.slice();
				let s2 = node2.shape.slice();
				let b = s1.get(0).copied().unwrap_or(1);
				let m = s1.get(1).copied().unwrap_or(1);
				let k = s1.get(2).copied().unwrap_or(1);
				let n = s2.get(2).copied().unwrap_or(1);

				instructions.push(Instruction::Dot {
					src1_offset: memory_map[id1],
					src2_offset: memory_map[id2],
					dst_offset,
					m,
					k,
					n,
					b
				})
			}
			Operation::ReLU(id) => {
				instructions.push(Instruction::ReLU {
					src_offset: memory_map[id],
					dst_offset,
					num_elements,
				});
			}
			Operation::Sqrt(id) => {
				instructions.push(Instruction::Sqrt {
					src_offset: memory_map[id],
					dst_offset,
					num_elements,
				});
			}
			Operation::Neg(id) => {
				instructions.push(Instruction::Neg { src_offset: memory_map[id], dst_offset, num_elements });
			}
			Operation::Tanh(id) => {
				instructions.push(Instruction::Tanh {
					src_offset: memory_map[id],
					dst_offset,
					num_elements,
				});
			}
			Operation::Exp(id) => {
				instructions.push(Instruction::Exp {
					src_offset: memory_map[id],
					dst_offset,
					num_elements,
				});
			}
			Operation::Softmax { input, axis: _ } => {
				let input_node = &graph.nodes[*input];
				let shape = input_node.shape.slice();
				let last_dim = shape.last().copied().unwrap_or(0);
				let outer_dims_prod = shape[..shape.len().saturating_sub(1)].iter().product();
				instructions.push(Instruction::Softmax {
					src_offset: memory_map[input],
					dst_offset,
					rows: outer_dims_prod,
					cols: last_dim,
				});
			}
			Operation::RMSNorm { input, weight, epsilon } => {
				let input_node = &graph.nodes[*input];
				let shape = input_node.shape.slice();
				let last_dim = shape.last().copied().unwrap_or(0);
				let outer_dims_prod = shape[..shape.len().saturating_sub(1)].iter().product();
				instructions.push(Instruction::RMSNorm {
					src_offset: memory_map[input],
					weight_offset: memory_map[weight],
					dst_offset,
					rows: outer_dims_prod,
					cols: last_dim,
					epsilon: *epsilon,
				});
			}
			Operation::LayerNorm { input, weight, bias, epsilon } => {
				let input_node = &graph.nodes[*input];
				let shape = input_node.shape.slice();
				let last_dim = shape.last().copied().unwrap_or(0);
				let outer_dims_prod = shape[..shape.len()-1].iter().product();
				
				instructions.push(Instruction::LayerNorm {
					src_offset: memory_map[input],
					weight_offset: memory_map[weight],
					bias_offset: memory_map[bias],
					dst_offset,
					rows: outer_dims_prod,
					cols: last_dim,
					epsilon: *epsilon,
				});
			}

			Operation::Input { .. }
			| Operation::Weight { .. }
			| Operation::Constant { .. } => {}

			Operation::View(id, _)
			| Operation::Permute(id, _)
			| Operation::Unsqueeze(id, _)
			| Operation::Slice(id, _) => {
				instructions.push(Instruction::Copy {
					src_offset: memory_map[id],
					dst_offset,
					num_elements,
				});
			}

			Operation::Embedding(indices_id, weights_id) => {
				let weights_node = &graph.nodes[*weights_id];
				let indices_node = &graph.nodes[*indices_id];
				instructions.push(Instruction::Embedding {
					indices_offset: memory_map[indices_id],
					weights_offset: memory_map[weights_id],
					dst_offset,
					num_indices: indices_node.shape.slice().iter().product(),
					embedding_dim: weights_node.shape.slice()[1],
					vocab_size: weights_node.shape.slice()[0],
				});
			}
			_ => todo!("unhandled op in codegen: {:?}", node.op)
		}
	}

	let outputs = graph.outputs.iter().map(|id| {
		let offset = memory_map[id];
		let size = graph.nodes[*id].shape.slice().iter().product();
		(offset, size)
	}).collect();

	CompiledPlan {
		instructions,
		memory_size: arena_size,
		weight_map,
		input_map,
		outputs,
		constants: constants_to_load,
	}
}