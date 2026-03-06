use crate::ops::{Graph, Node, NodeID, Operation};
use std::collections::{HashMap, HashSet};

pub trait OptimizationPass {
	fn run(&self, graph: &mut Graph);
}

pub struct ConstantFoldingPass;
impl OptimizationPass for ConstantFoldingPass {
	fn run(&self, graph: &mut Graph) {
		println!("Running Constant Folding Pass...");

		loop {
			let mut changed_in_pass = false;

			for i in 0..graph.nodes.len() {
				let node_op = graph.nodes[i].op.clone();
				let inputs = node_op.op_inputs();

				if inputs.is_empty() {
					continue;
				}

				let all_inputs_are_const = inputs
					.iter()
					.all(|id| matches!(graph.nodes[*id].op, Operation::Constant { .. }));

				if all_inputs_are_const {
					let new_op = match node_op {
						Operation::Add(id1, id2) => {
							let data1 = if let Operation::Constant { data } = &graph.nodes[id1].op { data } else { unreachable!() };
							let data2 = if let Operation::Constant { data } = &graph.nodes[id2].op { data } else { unreachable!() };
							println!("Folding constant Add operation at node {}", graph.nodes[i].id);
							Some(Operation::Constant { data: data1 + data2 })
						},
						Operation::Mul(id1, id2) => {
							let data1 = if let Operation::Constant { data } = &graph.nodes[id1].op { data } else { unreachable!() };
							let data2 = if let Operation::Constant { data } = &graph.nodes[id2].op { data } else { unreachable!() };
							println!("Folding constant Mul operation at node {}", graph.nodes[i].id);
							Some(Operation::Constant { data: data1 * data2 })
						},
						_ => None
					};

					if let Some(op) = new_op {
						graph.nodes[i].op = op;
						changed_in_pass = true;
					}
				}
			}

			if !changed_in_pass {
				break;
			}
		}
	}
}

pub struct DeadCodeEliminationPass;
impl OptimizationPass for DeadCodeEliminationPass {
	fn run(&self, graph: &mut Graph) {
		println!("Running Dead Code Elimination Pass");
		let mut live_nodes = HashSet::new();
		let mut worklist: Vec<NodeID> = graph.outputs.clone();

		for &output_id in &graph.outputs {
			live_nodes.insert(output_id);
		}

		while let Some(node_id) = worklist.pop() {
			if let Some(node) = graph.nodes.iter().find(|n| n.id == node_id) {
				for &input_id in &node.op.op_inputs() {
					if live_nodes.insert(input_id) {
						worklist.push(input_id);
					}
				}
			}
		}

		let original_count = graph.nodes.len();
		let mut id_map = HashMap::new();
		let mut new_nodes = Vec::new();

		graph.nodes.sort_by_key(|n| n.id);
		for node in &graph.nodes {
			if live_nodes.contains(&node.id) {
				let new_id = new_nodes.len();
				id_map.insert(node.id, new_id);
				new_nodes.push(node.clone());
			}
		}

		for node in &mut new_nodes {
			node.id = id_map[&node.id];
			node.op = node.op.remap_ids(&id_map);
		}

		graph.outputs = graph
			.outputs
			.iter()
			.filter_map(|id| id_map.get(id).copied())
			.collect();
		graph.nodes = new_nodes;

		println!(
			"  Removed {} dead nodes.",
			original_count - graph.nodes.len()
		);
	}
}

pub struct KernelFusionPass;
impl OptimizationPass for KernelFusionPass {
	fn run(&self, graph: &mut Graph) {
		println!("Running Kernel Fusion Pass");
		let mut replacements = HashMap::new();

		for i in (0..graph.nodes.len()).rev() {
			if replacements
				.values()
				.any(|n: &Node| n.op.op_inputs().contains(&i))
			{
				continue;
			}

			let node = &graph.nodes[i];
			let Operation::ReLU(relu_input_id) = node.op else { continue };
			let Some(add_node) = graph.nodes.get(relu_input_id) else { continue };
			let Operation::Add(dot_output_id, add_input_id) = add_node.op else { continue };
			let Some(dot_node) = graph.nodes.get(dot_output_id) else { continue };
			let Operation::Dot(dot_input_id, dot_weight_id) = dot_node.op else { continue };

			println!(
				"Fusing nodes: Dot({}) -> Add({}) -> ReLU({})",
				dot_node.id, add_node.id, node.id
			);

			let fused_op = Operation::FusedDotAddRelu {
				dot_input: dot_input_id,
				dot_weight: dot_weight_id,
				add_input: add_input_id,
			};
			let fused_node = Node {
				id: node.id,
				op: fused_op,
				shape: node.shape.clone(),
				name: format!("fused_dot_add_relu_{}", node.id),
			};
			replacements.insert(node.id, fused_node);
		}

		if !replacements.is_empty() {
			let mut replaced_ids = HashSet::new();
			for (id, _node) in &replacements {
				if let Some(original_node) = graph.nodes.iter().find(|n| n.id == *id) {
					if let Operation::ReLU(add_id) = original_node.op {
						replaced_ids.insert(add_id);
						if let Some(add_node) = graph.nodes.iter().find(|n| n.id == add_id) {
							if let Operation::Add(dot_id, _) = add_node.op {
								replaced_ids.insert(dot_id);
							}
						}
					}
				}
			}

			for node in &mut graph.nodes {
				if let Some(new_node) = replacements.remove(&node.id) {
					*node = new_node;
				}
			}
			graph.nodes.retain(|node| !replaced_ids.contains(&node.id));
		}
	}
}