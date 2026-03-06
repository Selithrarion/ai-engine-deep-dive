use crate::layers::Linear;
use ndarray::{Array1, Array2, Array4, Axis, CowArray, Ix4, s, Array, Array3, ArrayView, IxDyn, SliceInfoElem};
use std::collections::HashMap;
use ndarray::linalg::Dot;

#[derive(Debug)]
pub struct OnnxGraph {
    pub nodes: Vec<ExecutableNode>,
    pub graph_inputs: Vec<String>,
    pub graph_outputs: Vec<String>,
    pub initializers: HashMap<String, IntermediateTensor>,
}

impl OnnxGraph {
    pub fn forward(&self, input: Array4<f32>) -> IntermediateTensor {
        self.forward_generic(IntermediateTensor::D4(input))
    }

    pub fn forward_generic(&self, input: IntermediateTensor) -> IntermediateTensor {
        let mut values = self.initializers.clone();
        values.insert(self.graph_inputs[0].clone(), input);

        for node in &self.nodes {
            println!("[EXECUTOR] running node '{}', op: {:?}", node.name, node.op);

            let input_shapes: Vec<_> = node.inputs.iter().map(|name| {
                values.get(name)
                    .map(|t| format!("{}: {}", name, t.shape_as_string()))
                    .unwrap_or_else(|| format!("{}: Not Found", name))
            }).collect();
            println!("[EXECUTOR]   inputs: [{}]", input_shapes.join(", "));

            let ins: Vec<&IntermediateTensor> = node
                .inputs
                .iter()
                .map(|name| {
                    values
                        .get(name)
                        .unwrap_or_else(|| panic!("[EXECUTOR] missing tensor '{}' for node '{}'", name, node.name))
                })
                .collect();

            let outs = node.op.eval(&ins, &node.outputs);
            for (name, t) in node.outputs.iter().zip(outs.into_iter()) {
                values.insert(name.clone(), t);
            }
        }

        values.get(&self.graph_outputs[0]).expect("graph output tensor not found").clone()
    }
}

#[derive(Debug)]
pub struct ExecutableNode {
    pub op: Op,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub name: String,
}

#[derive(Debug, Clone)]
pub enum IntermediateTensor {
    D1(Array1<f32>),
    D2(Array2<f32>),
    D3(Array3<f32>),
    D4(Array4<f32>),
    I64(Array<i64, IxDyn>),
    Dyn(Array<f32, IxDyn>),
    Bool(Array<bool, IxDyn>),
}

impl IntermediateTensor {
    pub fn ndim(&self) -> usize {
        match self {
            IntermediateTensor::D1(t) => t.ndim(),
            IntermediateTensor::D2(t) => t.ndim(),
            IntermediateTensor::D3(t) => t.ndim(),
            IntermediateTensor::D4(t) => t.ndim(),
            IntermediateTensor::I64(t) => t.ndim(),
            IntermediateTensor::Dyn(t) => t.ndim(),
            IntermediateTensor::Bool(t) => t.ndim(),
        }
    }

    pub fn shape_as_string(&self) -> String {
        match self {
            IntermediateTensor::D1(t) => format!("D1{:?}", t.shape()),
            IntermediateTensor::D2(t) => format!("D2{:?}", t.shape()),
            IntermediateTensor::D3(t) => format!("D3{:?}", t.shape()),
            IntermediateTensor::D4(t) => format!("D4{:?}", t.shape()),
            IntermediateTensor::I64(t) => format!("I64{:?}", t.shape()),
            IntermediateTensor::Dyn(t) => format!("Dyn{:?}", t.shape()),
            IntermediateTensor::Bool(t) => format!("Bool{:?}", t.shape()),
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            IntermediateTensor::D1(t) => t.shape(),
            IntermediateTensor::D2(t) => t.shape(),
            IntermediateTensor::D3(t) => t.shape(),
            IntermediateTensor::D4(t) => t.shape(),
            IntermediateTensor::I64(t) => t.shape(),
            IntermediateTensor::Dyn(t) => t.shape(),
            IntermediateTensor::Bool(t) => t.shape(),
        }
    }

    pub fn into_d2(self) -> Array2<f32> {
        match self {
            IntermediateTensor::D2(t) => t,
            other => panic!("expected d2, got {}", other.shape_as_string()),
        }
    }

    pub fn into_d3(self) -> Array3<f32> {
        match self {
            IntermediateTensor::D3(t) => t,
            other => panic!("expected d3, got {}", other.shape_as_string()),
        }
    }

    pub fn into_d4(self) -> Array4<f32> {
        match self {
            IntermediateTensor::D4(t) => t,
            other => panic!("expected d4, got {}", other.shape_as_string()),
        }
    }

    pub fn from_dyn_f32(dyn_array: Array<f32, IxDyn>) -> Self {
        match dyn_array.ndim() {
            2 => IntermediateTensor::D2(dyn_array.into_dimensionality().expect("dimensionality error")),
            3 => IntermediateTensor::D3(dyn_array.into_dimensionality().expect("dimensionality error")),
            4 => IntermediateTensor::D4(dyn_array.into_dimensionality().expect("dimensionality error")),
            _ => IntermediateTensor::Dyn(dyn_array),
        }
    }

    pub fn into_dyn(self) -> Array<f32, ndarray::IxDyn> {
        match self {
            IntermediateTensor::D1(t) => t.into_dyn(),
            IntermediateTensor::D2(t) => t.into_dyn(),
            IntermediateTensor::D3(t) => t.into_dyn(),
            IntermediateTensor::D4(t) => t.into_dyn(),
            IntermediateTensor::Dyn(t) => t,
            _ => panic!("cannot convert non-f32 tensor into_dyn"),
        }
    }

    pub fn to_dyn_view(&'_ self) -> ArrayView<'_, f32, ndarray::IxDyn> {
        match self {
            IntermediateTensor::D1(t) => t.view().into_dyn(),
            IntermediateTensor::D2(t) => t.view().into_dyn(),
            IntermediateTensor::D3(t) => t.view().into_dyn(),
            IntermediateTensor::D4(t) => t.view().into_dyn(),
            IntermediateTensor::Dyn(t) => t.view(),
            _ => panic!("cannot convert non-f32 tensor to_dyn_view"),
        }
    }

    pub fn to_dyn_i64_view(&'_ self) -> ArrayView<'_, i64, IxDyn> {
        match self {
            IntermediateTensor::I64(t) => t.view(),
            _ => panic!("cannot convert non-i64 tensor to_dyn_i64_view"),
        }
    }

    pub fn as_i64_scalar(&self) -> Option<i64> {
        match self {
            IntermediateTensor::I64(a) if a.ndim() == 0 => a.first().copied(),
            IntermediateTensor::I64(a) if a.len() == 1 => a.iter().next().copied(),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum Op {
    Conv(Conv),
    MaxPool(MaxPool2d),
    Flatten(Flatten),
    Relu(ReLU),
    Linear(Linear),

    Add, // TODO: make this a struct with params if needed
    Sub,
    Equal,
    Mul,
    Erf,
    Div,
    Pow,
    Sqrt,
    Sigmoid,
    Neg,
    Greater,
    ConstantOfShape { value: IntermediateTensor },
    Range,
    Trilu { upper: bool },
    ScatterND,
    Tanh,
    ReduceMean { axes: Option<Vec<i64>>, keep_dims: bool },
    MatMul,
    Gemm {
        alpha: f32,
        beta: f32,
        trans_a: bool,
        trans_b: bool,
    },
    Softmax { axis: i64 },
    Gelu(Gelu),
    Cast { to: i32 },

    Reshape,
    Shape,
    Transpose { perm: Vec<usize> },
    Squeeze { axes: Option<Vec<i64>> },
    Unsqueeze { axes: Vec<i64> },
    Concat { axis: i64 },
    Split { axis: i64, split: Option<Vec<i64>> },
    Where,
    Expand,
    Slice,
    Gather { axis: i64 },

    QuantizeLinear,
    DequantizeLinear,
}

impl Op {
    pub fn eval(&self, inputs: &[&IntermediateTensor], node_outputs: &[String]) -> Vec<IntermediateTensor> {
        match (self, inputs) {
            (Op::Conv(conv_params), [input, weight, bias]) => {
                // conv witп bias
                let input_arr = match input { IntermediateTensor::D4(t) => t, _ => panic!("conv input must be 4d") };
                let weight_arr = match weight { IntermediateTensor::D4(t) => t, _ => panic!("conv weight must be 4d") };
                let bias_arr = match bias { IntermediateTensor::D1(t) => t, _ => panic!("conv bias must be 1d") };
                let output = conv_params.forward(input_arr, weight_arr, bias_arr);
                vec![IntermediateTensor::D4(output)]
            }
            (Op::Conv(conv_params), [input, weight]) => {
                // conv without bias
                let input_arr = match input { IntermediateTensor::D4(t) => t, _ => panic!("conv input must be 4d") };
                let weight_arr = match weight { IntermediateTensor::D4(t) => t, _ => panic!("conv weight must be 4d") };
                let bias_arr = Array1::zeros(weight_arr.dim().0);
                let output = conv_params.forward(input_arr, weight_arr, &bias_arr);
                vec![IntermediateTensor::D4(output)]
            }
            (Op::MaxPool(params), [input]) => {
                let input_arr = match input { IntermediateTensor::D4(t) => t, _ => panic!("maxpool input must be 4d") };
                let output = params.forward(input_arr);
                vec![IntermediateTensor::D4(output)]
            }
            (Op::Flatten(params), [input]) => {
                let input_arr = match input { IntermediateTensor::D4(t) => t, _ => panic!("flatten input must be 4d") };
                let output = params.forward(input_arr);
                vec![IntermediateTensor::D2(output)]
            }
            (Op::Relu(params), [input]) => {
                let output = match input {
                    IntermediateTensor::D1(t) => IntermediateTensor::D1(params.forward(t)),
                    IntermediateTensor::D2(t) => IntermediateTensor::D2(params.forward(t)),
                    IntermediateTensor::D3(t) => IntermediateTensor::D3(params.forward(t)),
                    IntermediateTensor::D4(t) => IntermediateTensor::D4(params.forward(t)),
                    IntermediateTensor::Dyn(t) => IntermediateTensor::Dyn(params.forward(t)),
                    IntermediateTensor::I64(_) => panic!("cannot apply relu to i64 tensor"),
                    IntermediateTensor::Bool(_) => panic!("cannot apply relu to bool tensor"),
                };
                vec![output]
            }
            (Op::Gelu(params), [input]) => {
                let output = params.forward(input);
                vec![output]
            }
            (Op::Transpose { perm }, [input]) => {
                let result = match input {
                    IntermediateTensor::D4(t) => IntermediateTensor::D4(t.clone().into_dyn().permuted_axes(perm.as_slice()).into_dimensionality().unwrap()),
                    IntermediateTensor::D3(t) => IntermediateTensor::D3(t.clone().into_dyn().permuted_axes(perm.as_slice()).into_dimensionality().unwrap()),
                    IntermediateTensor::D2(t) => IntermediateTensor::D2(t.clone().into_dyn().permuted_axes(perm.as_slice()).into_dimensionality().unwrap()),
                    IntermediateTensor::Dyn(t) => IntermediateTensor::Dyn(t.clone().permuted_axes(perm.as_slice())),
                    _ => todo!("transpose for non 2d/3d/4d tensor")
                };
                vec![result]
            }
            (Op::Squeeze { axes }, [input]) => {
                let input_dyn = (*input).clone().into_dyn();
                let original_shape = input_dyn.shape();
                let new_shape: Vec<usize> = match axes {
                    Some(axes_to_squeeze) => original_shape
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &dim)| {
                            if !axes_to_squeeze.contains(&(i as i64)) || dim != 1 {
                                Some(dim)
                            } else {
                                None
                            }
                        })
                        .collect(),
                    None => original_shape.iter().filter(|&&dim| dim != 1).copied().collect(),
                };

                let squeezed = input_dyn.to_shape(new_shape).expect("failed to squeeze").to_owned();
                let out_tensor = match squeezed.ndim() {
                    1 => IntermediateTensor::D1(squeezed.into_dimensionality().unwrap()),
                    2 => IntermediateTensor::D2(squeezed.into_dimensionality().unwrap()),
                    3 => IntermediateTensor::D3(squeezed.into_dimensionality().unwrap()),
                    4 => IntermediateTensor::D4(squeezed.into_dimensionality().unwrap()),
                    _ => todo!("unsupported output ndim for squeeze"),
                };
                vec![out_tensor]
            }
            (Op::Unsqueeze { axes }, [input]) => {
                let out_tensor = match input {
                    IntermediateTensor::I64(t) => {
                        let mut output_dyn = t.clone();
                        for &axis in axes {
                            output_dyn = output_dyn.insert_axis(Axis(axis as usize));
                        }
                        IntermediateTensor::I64(output_dyn)
                    }
                    _ => {
                        let mut output_dyn = (*input).clone().into_dyn();
                        for &axis in axes {
                            output_dyn = output_dyn.insert_axis(Axis(axis as usize));
                        }
                        IntermediateTensor::from_dyn_f32(output_dyn)
                    }
                };
                vec![out_tensor]
            }
            (Op::Concat { axis }, inputs) => {
                if inputs.is_empty() {
                    panic!("Concat requires at least one input tensor");
                }

                let out_tensor = match inputs[0] {
                    IntermediateTensor::I64(_) => {
                        let views: Vec<_> = inputs.iter().map(|t| match t {
                            IntermediateTensor::I64(arr) => arr.view(),
                            _ => panic!("all inputs to Concat must have the same i64 type"),
                        }).collect();
                        let concatenated = ndarray::concatenate(Axis(*axis as usize), &views).expect("failed to concatenate i64 tensors");
                        IntermediateTensor::I64(concatenated)
                    }
                    _ => {
                        let views: Vec<_> = inputs.iter().map(|t| t.to_dyn_view()).collect();
                        let concatenated = ndarray::concatenate(Axis(*axis as usize), &views).expect("failed to concatenate f32 tensors");
                        IntermediateTensor::from_dyn_f32(concatenated)
                    }
                };

                vec![out_tensor]
            }
            (Op::Gather { axis }, [data, indices]) => {
                let axis_usize = *axis as usize;

                if let Some(idx) = indices.as_i64_scalar() {
                    let idx = idx as usize;
                    let result = match data {
                        IntermediateTensor::I64(d) => IntermediateTensor::I64(d.index_axis(Axis(axis_usize), idx).to_owned().into_dyn()),
                        IntermediateTensor::D2(d) => {
                            IntermediateTensor::D1(d.index_axis(Axis(axis_usize), idx).to_owned())
                        }
                        IntermediateTensor::D3(d) => {
                            IntermediateTensor::D2(d.index_axis(Axis(axis_usize), idx).to_owned())
                        }
                        _ => panic!("Gather: unsupported data type for scalar index"),
                    };
                    return vec![result];
                }

                let indices_arr = match indices {
                    IntermediateTensor::I64(i) if i.ndim() == 1 => i.iter().map(|&v| v as usize).collect::<Vec<_>>(),                    _ => panic!("gather indices must be a 1d i64 tensor for non-scalar gather"),
                };

                let result = match data {
                    IntermediateTensor::D1(d) => IntermediateTensor::D1(d.select(Axis(axis_usize), &indices_arr)),
                    IntermediateTensor::D2(d) => IntermediateTensor::D2(d.select(Axis(axis_usize), &indices_arr)),
                    IntermediateTensor::D3(d) => IntermediateTensor::D3(d.select(Axis(axis_usize), &indices_arr)),
                    IntermediateTensor::D4(d) => IntermediateTensor::D4(d.select(Axis(axis_usize), &indices_arr)),
                    IntermediateTensor::I64(d) => IntermediateTensor::I64(d.select(Axis(axis_usize), &indices_arr)),
                    IntermediateTensor::Dyn(d) => IntermediateTensor::Dyn(d.select(Axis(axis_usize), &indices_arr)),
                    IntermediateTensor::Bool(d) => IntermediateTensor::Bool(d.select(Axis(axis_usize), &indices_arr)),
                };
                vec![result]
            }
            (Op::Split { axis, split }, [input]) => {
                let input_dyn = (*input).clone().into_dyn();
                let mut outs = Vec::new();
                let mut current_offset = 0;

                let split_sizes = match split {
                    Some(s) => s.iter().map(|&val| val as usize).collect(),
                    None => {
                        let n_outputs = node_outputs.len();
                        let axis_len = input_dyn.shape()[*axis as usize];
                        if axis_len % n_outputs != 0 {
                            panic!("Split: cannot split axis of size {} into {} equal parts", axis_len, n_outputs);
                        }
                        vec![axis_len / n_outputs; n_outputs]
                    }
                };

                for &split_size in &split_sizes {
                    let view = input_dyn.slice_axis(Axis(*axis as usize), ndarray::Slice::from(current_offset..current_offset + split_size));
                    let out_tensor = IntermediateTensor::from_dyn_f32(view.to_owned());
                    outs.push(out_tensor);
                    current_offset += split_size;
                }
                outs
            }
            (Op::Reshape, [data, shape_tensor]) => {
                let shape_vec: Vec<i64> = match shape_tensor {
                    IntermediateTensor::I64(s) => s.iter().copied().collect(),
                    _ => panic!("reshape shape must be an i64 tensor")
                };
                
                let data_vec: Vec<f32> = data.to_dyn_view().iter().copied().collect();

                let mut final_shape: Vec<usize> = Vec::with_capacity(shape_vec.len());
                let mut neg_one_idx: Option<usize> = None;
                let mut known_prod = 1;

                for (i, &dim) in shape_vec.iter().enumerate() {
                    if dim == -1 {
                        if neg_one_idx.is_some() { panic!("only one -1 is allowed in reshape shape"); }
                        neg_one_idx = Some(i);
                        final_shape.push(0);
                    } else if dim == 0 {
                        panic!("reshape with dim=0 is not correctly implemented yet");
                    } else {
                        let d = dim as usize;
                        known_prod *= d;
                        final_shape.push(d);
                    }
                }

                if let Some(idx) = neg_one_idx {
                    let total_elements = data_vec.len();
                    final_shape[idx] = total_elements / known_prod;
                };

                println!("[DEBUG] Reshape: data_len={}, final_shape={:?}, product={}",
                    data_vec.len(),
                    final_shape,
                    final_shape.iter().product::<usize>()
                );

                let reshaped = Array::from_shape_vec(IxDyn(&final_shape), data_vec)
                    .expect("failed to reshape from collected vec");

                let out_tensor = IntermediateTensor::from_dyn_f32(reshaped);

                vec![out_tensor]
            }
            (Op::MatMul, [a, b]) => {
                let out = match (a, b) {
                    (IntermediateTensor::D2(a_arr), IntermediateTensor::D2(b_arr)) => {
                        IntermediateTensor::D2(a_arr.dot(b_arr))
                    }
                    (IntermediateTensor::D3(a_arr), IntermediateTensor::D2(b_arr)) => {
                        let batch_size = a_arr.dim().0;
                        let mut out_vec = Vec::new();
                        for i in 0..batch_size {
                            let a_slice = a_arr.slice(s![i, .., ..]);
                            out_vec.push(a_slice.dot(b_arr));
                        }
                        let views: Vec<_> = out_vec.iter().map(|a| a.view()).collect();
                        IntermediateTensor::D3(
                            ndarray::stack(Axis(0), &views)
                                .expect("failed to stack matmul results")
                        )
                    }
                    (IntermediateTensor::D3(a_arr), IntermediateTensor::D3(b_arr)) => {
                        let batch_size = a_arr.dim().0;
                        let mut out_vec = Vec::new();
                        for i in 0..batch_size {
                            let a_slice = a_arr.slice(s![i, .., ..]);
                            let b_slice = b_arr.slice(s![i, .., ..]);
                            out_vec.push(a_slice.dot(&b_slice));
                        }
                        let views: Vec<_> = out_vec.iter().map(|a| a.view()).collect();
                        IntermediateTensor::D3(ndarray::stack(Axis(0), &views).expect("failed to stack matmul results"))
                    }
                    (IntermediateTensor::D4(a_arr), IntermediateTensor::D4(b_arr)) => {
                        let (b1, b2, _, _) = a_arr.dim();
                        let mut out_vec = Vec::new();
                        for i in 0..b1 {
                            for j in 0..b2 {
                                let a_slice = a_arr.slice(s![i, j, .., ..]);
                                let b_slice = b_arr.slice(s![i, j, .., ..]);
                                out_vec.push(a_slice.dot(&b_slice));
                            }
                        }
                        let views: Vec<_> = out_vec.iter().map(|a| a.view()).collect();
                        let stacked = ndarray::stack(Axis(0), &views).expect("failed to stack matmul results");
                        let final_shape = (b1, b2, stacked.dim().1, stacked.dim().2);
                        IntermediateTensor::D4(stacked.into_shape(final_shape).expect("failed to reshape matmul output"))
                    }
                    (a, b) => {
                        panic!("unsupported matmul combination: {:?} x {:?}", a.ndim(), b.ndim())
                    }
                };
                vec![out]
            }
            (Op::Gemm { alpha, beta, trans_a, trans_b }, inputs) => {
                let a = inputs[0].to_dyn_view();
                let b = inputs[1].to_dyn_view();

                let a_final = if *trans_a { a.t() } else { a };
                let b_final = if *trans_b { b.t() } else { b };

                let mut result = a_final.dot(&b_final) * *alpha;

                if let Some(c) = inputs.get(2) {
                    let c_dyn = c.to_dyn_view();
                    if *beta != 0.0 {
                        result += &(&c_dyn * *beta);
                    }
                }

                let out_tensor = match result.ndim() {
                    2 => IntermediateTensor::D2(result.into_dimensionality().unwrap()),
                    _ => IntermediateTensor::from_dyn_f32(result),
                };

                vec![out_tensor]
            }
            (Op::Add, [a, b]) => {
                let out = match (a, b) {
                    (IntermediateTensor::I64(a_arr), IntermediateTensor::I64(b_arr)) => {
                        IntermediateTensor::I64(a_arr + b_arr)
                    }
                    _ => {
                        binary_op(a, b, |x, y| x + y)
                    }
                };
                vec![out]
            }            (Op::Sub, [a, b]) => vec![binary_op(a, b, |x, y| x - y)],
            (Op::Mul, [a, b]) => vec![binary_op(a, b, |x, y| x * y)],
            (Op::Div, [a, b]) => vec![binary_op(a, b, |x, y| x / y)],
            (Op::Erf, [input]) => {
                let out = match input {
                    IntermediateTensor::D1(t) => IntermediateTensor::D1(t.mapv(erf_approx)),
                    IntermediateTensor::D2(t) => IntermediateTensor::D2(t.mapv(erf_approx)),
                    IntermediateTensor::D3(t) => IntermediateTensor::D3(t.mapv(erf_approx)),
                    IntermediateTensor::D4(t) => IntermediateTensor::D4(t.mapv(erf_approx)),
                    _ => panic!("unsupported type for Erf"),
                };
                vec![out]
            }
            (Op::Where, [cond, x, y]) => {
                 println!("where {:?} {:?} {:?}", cond, x, y);

                let cond_arr = match cond {
                     IntermediateTensor::Bool(c) => c,
                     _ => panic!("where: condition must be bool"),
                 };

                 let is_i64 = matches!(x, IntermediateTensor::I64(_));
                 if is_i64 {
                     let x_view = x.to_dyn_i64_view();
                     let y_view = y.to_dyn_i64_view();

                     let target_shape = broadcast_shape(
                         &broadcast_shape(cond_arr.shape(), x_view.shape()),
                         y_view.shape(),
                     );

                     let result = Array::from_shape_fn(IxDyn(&target_shape), |idx| {
                         let c = cond_arr.broadcast(target_shape.clone()).unwrap()[idx.clone()];
                         if c {
                             x_view.broadcast(target_shape.clone()).unwrap()[idx.clone()]
                         } else {
                             y_view.broadcast(target_shape.clone()).unwrap()[idx.clone()]
                         }
                     });

                     vec![IntermediateTensor::I64(result)]
                 } else {
                     let x_view = x.to_dyn_view();
                     let y_view = y.to_dyn_view();

                     let target_shape = broadcast_shape(
                         &broadcast_shape(cond_arr.shape(), x_view.shape()),
                         y_view.shape(),
                     );

                     let result = Array::from_shape_fn(IxDyn(&target_shape), |idx| {
                         let c = cond_arr.broadcast(target_shape.clone()).unwrap()[idx.clone()];
                         if c {
                             x_view.broadcast(target_shape.clone()).unwrap()[idx.clone()]
                         } else {
                             y_view.broadcast(target_shape.clone()).unwrap()[idx.clone()]
                         }
                     });

                     vec![IntermediateTensor::from_dyn_f32(result)]
                 }
            }
            (Op::Equal, [a, b]) => {
                let a_view = a.to_dyn_i64_view();
                let b_view = b.to_dyn_i64_view();

                let target = broadcast_shape(a_view.shape(), b_view.shape());
                let target_dim = IxDyn(&target);

                let a_bc = a_view.broadcast(target_dim.clone())
                    .expect("Equal: failed to broadcast A");
                let b_bc = b_view.broadcast(target_dim)
                    .expect("Equal: failed to broadcast B");

                let result = ndarray::Zip::from(&a_bc)
                    .and(&b_bc)
                    .map_collect(|&a_val, &b_val| a_val == b_val);

                vec![IntermediateTensor::Bool(result)]
            }
            (Op::Shape, [input]) => {
                let shape: Vec<i64> = match input {
                    IntermediateTensor::D1(t) => t.shape().iter().map(|&d| d as i64).collect(),
                    IntermediateTensor::D2(t) => t.shape().iter().map(|&d| d as i64).collect(),
                    IntermediateTensor::D3(t) => t.shape().iter().map(|&d| d as i64).collect(),
                    IntermediateTensor::D4(t) => t.shape().iter().map(|&d| d as i64).collect(),
                    IntermediateTensor::I64(t)=> t.shape().iter().map(|&d| d as i64).collect(),
                    IntermediateTensor::Dyn(t) => t.shape().iter().map(|&d| d as i64).collect(),
                    IntermediateTensor::Bool(t) => t.shape().iter().map(|&d| d as i64).collect(),
                };
                vec![IntermediateTensor::I64(Array1::from_vec(shape).into_dyn())]
            }
            (Op::QuantizeLinear, [input, ..]) | (Op::DequantizeLinear, [input, ..]) => {
                // no-op since we dequantize everything to f32 at load time
                vec![(*input).clone()]
            },
            (Op::Slice, inputs) => {
                let data = inputs[0];
                let starts = inputs[1];
                let ends = inputs[2];
                let axes = inputs[3];
                let steps = if inputs.len() > 4 { Some(inputs[4]) } else { None };

                let starts_vec = match starts { IntermediateTensor::I64(s) => s.iter().map(|&v| v as isize).collect::<Vec<_>>(), _ => panic!("slice starts must be i64") };
                let ends_vec = match ends { IntermediateTensor::I64(s) => s.iter().map(|&v| v as isize).collect::<Vec<_>>(), _ => panic!("slice ends must be i64") };
                let axes_vec = match axes { IntermediateTensor::I64(s) => s.iter().map(|&v| v as usize).collect::<Vec<_>>(), _ => panic!("slice axes must be i64") };

                let steps_vec: Vec<isize> = steps.map_or_else(
                    || vec![1; axes_vec.len()],
                    |s| match s { IntermediateTensor::I64(st) => st.iter().map(|&v| v as isize).collect(), _ => panic!("slice steps must be i64") }
                );
                let mut s_exprs: Vec<SliceInfoElem> = (0..data.ndim())
                    .map(|_| SliceInfoElem::Slice { start: 0, end: None, step: 1 })
                    .collect();

                for i in 0..axes_vec.len() {
                    let axis = axes_vec[i];
                    s_exprs[axis] = SliceInfoElem::Slice {
                        start: starts_vec[i],
                        end: Some(ends_vec[i]),
                        step: steps_vec[i],
                    };
                }

                let out_tensor = match data {
                    IntermediateTensor::I64(d) => {
                        let sliced = d.slice(s_exprs.as_slice()).to_owned();
                        IntermediateTensor::I64(sliced)
                    }
                    _ => {
                        let data_dyn = (*data).clone().into_dyn();
                        let sliced = data_dyn.slice(s_exprs.as_slice()).to_owned();
                        IntermediateTensor::from_dyn_f32(sliced)
                    }
                };

                vec![out_tensor]
            }
            (Op::Cast { .. }, [input]) => {
                // no-op since we dequantize everything to f32 at load time
                vec![(*input).clone()]
            }
            (Op::Expand, [data, shape]) => {
                let shape_vec: Vec<usize> = match shape {
                    IntermediateTensor::I64(s) => s.iter().map(|&d| d as usize).collect(),
                    _ => panic!("expand shape must be an i64 tensor"),
                };

                let data_dyn = data.to_dyn_view();
                let data_shape = data_dyn.shape();

                let max_rank = shape_vec.len().max(data_shape.len());
                let mut padded_data_shape = vec![1usize; max_rank];
                let offset = max_rank - data_shape.len();
                for (i, &d) in data_shape.iter().enumerate() {
                    padded_data_shape[offset + i] = d;
                }

                let broadcast_target: Vec<usize> = padded_data_shape
                    .iter()
                    .zip(shape_vec.iter())
                    .map(|(&input_d, &target_d)| input_d.max(target_d))
                    .collect();

                let data_reshaped = data_dyn
                    .to_shape(padded_data_shape)
                    .expect("failed to reshape for broadcast");

                let expanded = data_reshaped
                    .broadcast(IxDyn(&broadcast_target))
                    .expect("failed to expand tensor")
                    .to_owned();

                vec![IntermediateTensor::from_dyn_f32(expanded)]
            }
            (Op::Softmax { axis }, [input]) => {
                let input_dyn = input.to_dyn_view();
                let ndim = input_dyn.ndim();
                let positive_axis = if *axis < 0 { (*axis + ndim as i64) as usize } else { *axis as usize };
                let axis_enum = Axis(positive_axis);

                let max = input_dyn.map_axis(axis_enum, |row| row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)));
                let max_broadcast = max.insert_axis(axis_enum);
                let exp = (&input_dyn - &max_broadcast).mapv(|v| v.exp());
                let sum = exp.sum_axis(axis_enum).insert_axis(axis_enum);
                let result = IntermediateTensor::from_dyn_f32(exp / sum);
                vec![result]
            }
            (Op::Pow, [base, power]) => vec![binary_op(base, power, |b, p| {
                if p.len() != 1 {
                    panic!("pow power input must be a scalar or a 1-element tensor, but got {} elements", p.len());
                }
                let p_scalar = p.first().expect("pow power must be a scalar");
                b.mapv(|base_val| base_val.powf(*p_scalar))
            })],
            (Op::Sqrt, [input]) => vec![unary_op(input, |x| x.mapv(f32::sqrt))],
            (Op::Tanh, [input]) => vec![unary_op(input, |x| x.mapv(f32::tanh))],
            (Op::Sigmoid, [input]) => vec![unary_op(input, |x| x.mapv(|v| 1.0 / (1.0 + (-v).exp())))],
            (Op::Neg, [input]) => vec![unary_op(input, |x| -&x)],
            (Op::Greater, [a, b]) => {
                let a_dyn = a.to_dyn_view();
                let b_dyn = b.to_dyn_view();
                let result = ndarray::Zip::from(&a_dyn).and(&b_dyn).map_collect(|&a_val, &b_val| a_val > b_val);
                vec![IntermediateTensor::Bool(result)]
            }
            (Op::ConstantOfShape { value }, [shape_tensor]) => {
                let shape_vec: Vec<usize> = match shape_tensor {
                    IntermediateTensor::I64(s) => s.iter().map(|&v| v as usize).collect(),
                    _ => panic!("ConstantOfShape input must be an i64 tensor"),
                };
                let fill_value = match value {
                    IntermediateTensor::D1(v) => v[0],
                    _ => panic!("ConstantOfShape value must be a scalar f32 tensor"),
                };
                let arr = Array::from_elem(IxDyn(&shape_vec), fill_value);
                vec![IntermediateTensor::from_dyn_f32(arr)]
            }
            (Op::Range, [start, limit, delta]) => {
                let start_val = start.as_i64_scalar().expect("range start must be a scalar") as f32;
                let limit_val = limit.as_i64_scalar().expect("range limit must be a scalar") as f32;
                let delta_val = delta.as_i64_scalar().expect("range delta must be a scalar") as f32;
                let result = Array1::range(start_val, limit_val, delta_val);
                vec![IntermediateTensor::D1(result)]
            }
            (Op::Trilu { upper }, inputs) => {
                let data = inputs[0];
                let k = if inputs.len() > 1 {
                    inputs[1].as_i64_scalar().expect("trilu k must be a scalar")
                } else {
                    0
                };

                let mut data_clone = data.clone().into_dyn();
                let (h, w) = (data_clone.shape()[data_clone.ndim() - 2], data_clone.shape()[data_clone.ndim() - 1]);

                for r in 0..h {
                    for c in 0..w {
                        let condition = if *upper {
                            (r as i64) > (c as i64) - k // zero out lower triangle
                        } else {
                            (r as i64) < (c as i64) - k // zero out upper triangle
                        };
                        if condition {
                            let mut idx = vec![0; data_clone.ndim()];
                            idx[data_clone.ndim() - 2] = r;
                            idx[data_clone.ndim() - 1] = c;
                            // slow, but correct for any ndim
                            if let Some(elem) = data_clone.get_mut(idx.as_slice()) {
                                *elem = 0.0;
                            }
                        }
                    }
                }
                vec![IntermediateTensor::from_dyn_f32(data_clone)]
            }
            (Op::ScatterND, [data, indices, updates]) => {
                let mut out = (*data).clone().into_dyn();

                let indices = indices.to_dyn_i64_view();
                let updates = updates.to_dyn_view();

                let k = *indices.shape().last().expect("indices must have last dim K");
                assert!(k <= out.ndim(), "K > rank(data)");

                let n = indices.len() / k;
                assert_eq!(indices.len() % k, 0);

                let indices2 = indices.to_shape((n, k)).expect("reshape indices");
                let tail_shape = &out.shape()[k..];

                let mut upd_shape = Vec::with_capacity(1 + tail_shape.len());
                upd_shape.push(n);
                upd_shape.extend_from_slice(tail_shape);
                let updates2 = updates
                    .to_shape(ndarray::IxDyn(&upd_shape))
                    .expect("reshape updates");

                for u in 0..n {
                    let idx_row = indices2.row(u);

                    let mut view = out.view_mut();
                    for (dim, &i64_idx) in idx_row.iter().enumerate() {
                        if i64_idx < 0 {
                            panic!("ScatterND: negative index at dim {dim}: {i64_idx}");
                        }
                        let i = i64_idx as usize;
                        if i >= view.len_of(Axis(0)) {
                            panic!("ScatterND: OOB at dim {dim}: {i} >= {}", view.len_of(Axis(0)));
                        }
                        view.index_axis_inplace(Axis(0), i);
                    }

                    let src = updates2.index_axis(Axis(0), u);
                    view.assign(&src);
                }

                vec![IntermediateTensor::from_dyn_f32(out)]
            }
            (Op::ReduceMean { axes, keep_dims }, [input]) => {
                let axes = axes.as_ref().expect("ReduceMean must have axes").clone();

                let ndim = input.ndim() as i64;
                let mut positive_axes: Vec<usize> = axes.into_iter().map(|a| {
                    if a < 0 { (a + ndim) as usize } else { a as usize }
                }).collect();

                positive_axes.sort_by(|a, b| b.cmp(a));
                positive_axes.dedup();

                let mut current_arr = (*input).clone().into_dyn();

                for &axis in &positive_axes {
                    current_arr = current_arr.mean_axis(Axis(axis)).expect("Failed to compute mean");
                    if *keep_dims {
                        current_arr = current_arr.insert_axis(Axis(axis)).to_owned();
                    }
                }
                
                let out_tensor = match current_arr.ndim() {
                    1 => IntermediateTensor::D1(current_arr.into_dimensionality().expect("dimensionality error").to_owned()),
                    2 => IntermediateTensor::D2(current_arr.into_dimensionality().expect("dimensionality error").to_owned()),
                    3 => IntermediateTensor::D3(current_arr.into_dimensionality().expect("dimensionality error").to_owned()),
                    4 => IntermediateTensor::D4(current_arr.into_dimensionality().expect("dimensionality error").to_owned()),
                    _ => panic!("unsupported output dimensionality: {}", current_arr.ndim()),
                };

                vec![out_tensor]
            }
            _ => todo!("evaluation for op {:?} with {} inputs is not implemented yet", self, inputs.len()),
        }
    }
}

#[derive(Debug)]
pub struct Conv {
    pub stride: (usize, usize),
    pub padding: (usize, usize),
    // TODO: add dilation, group
}

impl Conv {
    // 27ms for im2col vs 173ms for naive
    pub fn forward(&self, input: &Array4<f32>, weight: &Array4<f32>, bias: &Array1<f32>) -> Array4<f32> {
        let (out_channels, _in_channels, kernel_h, kernel_w) = weight.dim();
        let (batch_size, _in_c, in_h, in_w) = input.dim();
        let (stride_h, stride_w) = self.stride;
        let (pad_h, pad_w) = self.padding;

        let out_h = (in_h + 2 * pad_h - kernel_h) / stride_h + 1;
        let out_w = (in_w + 2 * pad_w - kernel_w) / stride_w + 1;

        let kernel_matrix = weight
            .to_shape((out_channels, _in_channels * kernel_h * kernel_w))
            .expect("failed to reshape kernel");

        let mut im2col_matrix = Array2::zeros((
            _in_channels * kernel_h * kernel_w,
            batch_size * out_h * out_w,
        ));
        let padded_input = pad_tensor(input, (pad_h, pad_w));

        for b in 0..batch_size {
            for y_out in 0..out_h {
                for x_out in 0..out_w {
                    let out_col_idx = b * (out_h * out_w) + y_out * out_w + x_out;
                    let mut current_col = im2col_matrix.column_mut(out_col_idx);
                    let mut col_offset = 0;

                    let y_in_start = y_out * stride_h;
                    let x_in_start = x_out * stride_w;

                    for c_in in 0.._in_c {
                        for y_k in 0..kernel_h {
                            for x_k in 0..kernel_w {
                                let val = padded_input[[b, c_in, y_in_start + y_k, x_in_start + x_k]];
                                current_col[col_offset] = val;
                                col_offset += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut result_matrix = kernel_matrix.dot(&im2col_matrix);

        for c in 0..out_channels {
            result_matrix.row_mut(c).mapv_inplace(|x| x + bias[c]);
        }

        result_matrix
            .to_shape((out_channels, batch_size, out_h, out_w))
            .expect("failed to reshape output")
            .permuted_axes([1, 0, 2, 3])
            .to_owned()
    }
}

#[derive(Debug)]
pub struct MaxPool2d {
    pub kernel_shape: (usize, usize),
    pub stride: (usize, usize),
    pub padding: (usize, usize),
}

impl MaxPool2d {
    pub fn forward(&self, input: &Array4<f32>) -> Array4<f32> {
        let (batch_size, num_channels, in_h, in_w) = input.dim();
        let (kernel_h, kernel_w) = self.kernel_shape;
        let (stride_h, stride_w) = self.stride;
        let (pad_h, pad_w) = self.padding;

        let out_h = (in_h + 2 * pad_h - kernel_h) / stride_h + 1;
        let out_w = (in_w + 2 * pad_w - kernel_w) / stride_w + 1;

        let mut output = Array4::zeros((batch_size, num_channels, out_h, out_w));
        let padded_input = pad_tensor(input, (pad_h, pad_w));

        for b in 0..batch_size {
            for c in 0..num_channels {
                let input_slice = padded_input.slice(s![b, c, .., ..]);
                let mut output_slice = output.slice_mut(s![b, c, .., ..]);

                for (h, row) in input_slice
                    .axis_windows(Axis(0), kernel_h)
                    .into_iter()
                    .step_by(stride_h)
                    .enumerate()
                {
                    for (w, window) in row
                        .axis_windows(Axis(1), kernel_w)
                        .into_iter()
                        .step_by(stride_w)
                        .enumerate()
                    {
                        if h < out_h && w < out_w {
                            let max_val = window.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                            output_slice[[h, w]] = max_val;
                        }
                    }
                }
            }
        }

        output
    }
}

#[derive(Debug)]
pub struct Flatten;

impl Flatten {
    pub fn forward(&self, input: &Array4<f32>) -> Array2<f32> {
        let batch_size = input.dim().0;
        let flattened_size = input
            .len()
            .checked_div(batch_size)
            .expect("batch size cannot be zero");
        input
            .to_shape((batch_size, flattened_size))
            .expect("failed to flatten tensor")
            .to_owned()
    }
}

#[derive(Debug)]
pub struct ReLU;

impl ReLU {
    pub fn forward<D: ndarray::Dimension>(&self, input: &Array<f32, D>) -> Array<f32, D> {
        input.mapv(|x| x.max(0.0f32))
    }
}

#[derive(Debug)]
pub struct Gelu;

impl Gelu {
    const SCALAR1: f32 = 0.79788456;
    const SCALAR2: f32 = 0.044715;

    fn gelu_fn(x: f32) -> f32 {
        0.5 * x * (1.0 + (Self::SCALAR1 * (x + Self::SCALAR2 * x.powi(3))).tanh())
    }

    pub fn forward(&self, input: &IntermediateTensor) -> IntermediateTensor {
        match input {
            IntermediateTensor::D1(t) => IntermediateTensor::D1(t.mapv(Self::gelu_fn)),
            IntermediateTensor::D2(t) => IntermediateTensor::D2(t.mapv(Self::gelu_fn)),
            IntermediateTensor::D3(t) => IntermediateTensor::D3(t.mapv(Self::gelu_fn)),
            IntermediateTensor::D4(t) => IntermediateTensor::D4(t.mapv(Self::gelu_fn)),
            IntermediateTensor::Dyn(t) => IntermediateTensor::Dyn(t.mapv(Self::gelu_fn)),
            IntermediateTensor::I64(_) => panic!("cannot apply gelu to i64 tensor"),
            IntermediateTensor::Bool(_) => panic!("cannot apply gelu to bool tensor"),
        }
    }
}

// Abramowitz and Stegun approximation for erf(x)
fn erf_approx(x: f32) -> f32 {
    let p = 0.3275911;
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;

    let sign = x.signum();
    let x_abs = x.abs();
    let t = 1.0 / (1.0 + p * x_abs);
    let term = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
    sign * (1.0 - term * (-x_abs * x_abs).exp())
}

fn pad_tensor(input: &'_ Array4<f32>, padding: (usize, usize)) -> CowArray<'_, f32, Ix4> {
    let (pad_h, pad_w) = padding;
    if pad_h == 0 && pad_w == 0 {
        return CowArray::from(input.view());
    }

    let (batch_size, num_channels, in_h, in_w) = input.dim();
    let mut padded = Array4::zeros((batch_size, num_channels, in_h + 2 * pad_h, in_w + 2 * pad_w));
    padded
        .slice_mut(s![.., .., pad_h..pad_h + in_h, pad_w..pad_w + in_w])
        .assign(input);
    CowArray::from(padded)
}

fn binary_op<'a, F>(a: &'a IntermediateTensor, b: &'a IntermediateTensor, op: F) -> IntermediateTensor
where
    F: Fn(&ArrayView<f32, IxDyn>, &ArrayView<f32, IxDyn>) -> Array<f32, IxDyn>,
{
    let a_dyn = a.to_dyn_view();
    let b_dyn = b.to_dyn_view();
    let result = op(&a_dyn, &b_dyn);
    IntermediateTensor::from_dyn_f32(result)
}

fn unary_op<'a, F>(a: &'a IntermediateTensor, op: F) -> IntermediateTensor
where
    F: Fn(ArrayView<f32, IxDyn>) -> Array<f32, IxDyn>,
{
    let a_dyn = a.to_dyn_view();
    IntermediateTensor::from_dyn_f32(op(a_dyn))
}

fn broadcast_shape(shape1: &[usize], shape2: &[usize]) -> Vec<usize> {
    let (a, b) = if shape1.len() > shape2.len() { (shape1, shape2) } else { (shape2, shape1) };
    let mut out_shape = a.to_vec();
    let b_len = b.len();
    let out_len = out_shape.len();

    for i in 0..b_len {
        let a_dim = out_shape[out_len - 1 - i];
        let b_dim = b[b_len - 1 - i];
        if a_dim != b_dim && a_dim != 1 && b_dim != 1 {
            panic!("shapes not broadcastable: {:?} vs {:?}", shape1, shape2);
        }
        out_shape[out_len - 1 - i] = a_dim.max(b_dim);
    }

    out_shape
}