use std::collections::{HashMap, HashSet};
use ndarray::{Array, Array1, Array2, Array3, Array4, IxDyn};
use crate::model_loader::{LoaderError};
use crate::{onnx_parser, vision_layers};
use crate::onnx_parser::onnx_proto::{NodeProto, TensorProto};
use crate::vision_layers::{ExecutableNode, OnnxGraph, Op, IntermediateTensor};

// proper graph traversing
pub fn build_graph_from_onnx(
	model_proto: &onnx_parser::onnx_proto::ModelProto,
) -> Result<OnnxGraph, LoaderError> {
    let graph = model_proto.graph.as_ref().ok_or_else(|| LoaderError::TensorNotFound("graph".to_string()))?;

    let initializers_proto = onnx_parser::build_initializer_map(graph);
    
    let mut initializers_map: HashMap<String, IntermediateTensor> = HashMap::new();
    for tensor_proto in &graph.initializer {
        let (name, tensor) = load_initializer(tensor_proto)?;
        initializers_map.insert(name, tensor);
    }

    for sparse_tensor_proto in &graph.sparse_initializer {
        let (name, tensor) = load_sparse_initializer(sparse_tensor_proto)?;
        initializers_map.insert(name, tensor);
    }

    let mut nodes: Vec<ExecutableNode> = Vec::new();
    let mut unsupported_ops = HashSet::new();

    for node_proto in &graph.node {
        println!("[PARSER] found {} node, op_type {}", node_proto.name, node_proto.op_type);

        let op_result = match node_proto.op_type.as_str() {
            "Conv" | "QLinearConv" => {
                let (op, inputs) = load_conv_op(node_proto, &initializers_proto, &mut initializers_map)?;
                (op, inputs)
            }
            "MaxPool" => {
                let op = load_maxpool_op(node_proto)?;
                (op, node_proto.input.clone())
            }
            "Relu" | "ReLU" => (Op::Relu(vision_layers::ReLU), node_proto.input.clone()),
            "Flatten" => (Op::Flatten(vision_layers::Flatten), node_proto.input.clone()),
            "Gelu" => (Op::Gelu(vision_layers::Gelu), node_proto.input.clone()),
            "Reshape" => (Op::Reshape, node_proto.input.clone()),
            "Shape" => (Op::Shape, node_proto.input.clone()),
            "Add" | "QLinearAdd" => {
                let (op, inputs) = load_add_op(node_proto, &initializers_proto, &mut initializers_map)?;
                (op, inputs)
            }
            "Sub" => (Op::Sub, node_proto.input.clone()),
            "Mul" => (Op::Mul, node_proto.input.clone()),
            "Div" => (Op::Div, node_proto.input.clone()),
            "Pow" => (Op::Pow, node_proto.input.clone()),
            "Sqrt" => (Op::Sqrt, node_proto.input.clone()),
            "MatMul" | "QLinearMatMul" => {
                let (op, inputs) = load_matmul_op(node_proto, &initializers_proto, &mut initializers_map)?;
                (op, inputs)
            }
            "Gemm" => {
                let alpha = onnx_parser::get_attr_float(node_proto, "alpha").unwrap_or(1.0);
                let beta = onnx_parser::get_attr_float(node_proto, "beta").unwrap_or(1.0);
                let trans_a = onnx_parser::get_attr_int(node_proto, "transA").unwrap_or(0) == 1;
                let trans_b = onnx_parser::get_attr_int(node_proto, "transB").unwrap_or(0) == 1;
                let op = Op::Gemm { alpha, beta, trans_a, trans_b };
                (op, node_proto.input.clone())
            }
            "Transpose" => {
                let perm = onnx_parser::get_attr_ints(node_proto, "perm")
                    .expect("transpose node must have 'perm' attribute")
                    .into_iter().map(|p| p as usize).collect();
                (Op::Transpose { perm }, node_proto.input.clone())
            }
            "Squeeze" => {
                let axes = onnx_parser::get_attr_ints(node_proto, "axes");
                (Op::Squeeze { axes }, node_proto.input.clone())
            }
            "Unsqueeze" => {
                if node_proto.input.len() > 1 {
                    let axes_tensor_name = &node_proto.input[1];
                    let axes_tensor = initializers_proto
                        .get(axes_tensor_name.as_str())
                        .unwrap_or_else(|| panic!("unsqueeze axes tensor '{}' not found in initializers", axes_tensor_name));
                    let axes = onnx_parser::tensor_to_i64(axes_tensor)?.into_owned();
                    (Op::Unsqueeze { axes }, vec![node_proto.input[0].clone()])
                } else { // legacy
                    let axes = onnx_parser::get_attr_ints(node_proto, "axes").expect("unsqueeze must have axes attribute");
                    (Op::Unsqueeze { axes }, node_proto.input.clone())
                }
            }
            "Concat" => {
                let axis = onnx_parser::get_attr_int(node_proto, "axis").expect("Concat must have axis");
                (Op::Concat { axis }, node_proto.input.clone())
            }
            "Split" => {
                let axis = onnx_parser::get_attr_int(node_proto, "axis").expect("Split must have axis");
                let split = onnx_parser::get_attr_ints(node_proto, "split");
                (Op::Split { axis, split }, node_proto.input.clone())
            }
            "Slice" => {
                (Op::Slice, node_proto.input.clone())
            }
            "Gather" => {
                let axis = onnx_parser::get_attr_int(node_proto, "axis").unwrap_or(0);
                (Op::Gather { axis }, node_proto.input.clone())
            }
            "Equal" => {
                (Op::Equal, node_proto.input.clone())
            }
            "Erf" => {
                (Op::Erf, node_proto.input.clone())
            }
            "Where" => {
                (Op::Where, node_proto.input.clone())
            }
            "Expand" => {
                (Op::Expand, node_proto.input.clone())
            }
            "ReduceMean" => {
                let axes = onnx_parser::get_attr_ints(node_proto, "axes");
                let keep_dims = onnx_parser::get_attr_int(node_proto, "keepdims").unwrap_or(1) == 1;
                (Op::ReduceMean { axes, keep_dims }, node_proto.input.clone())
            }
            "Softmax" => {
                let axis = onnx_parser::get_attr_int(node_proto, "axis").unwrap_or(-1);
                let op = Op::Softmax { axis };
                (op, node_proto.input.clone())
            }
            "QuantizeLinear" => (Op::QuantizeLinear, node_proto.input.clone()),
            "DequantizeLinear" => (Op::DequantizeLinear, node_proto.input.clone()),
            "Cast" => {
                let to_attr = onnx_parser::get_attr_int(node_proto, "to")
                    .expect("cast node must have 'to' attribute");
                let op = Op::Cast { to: to_attr as i32 };
                (op, node_proto.input.clone())
            }
            "Tanh" => {
                (Op::Tanh, node_proto.input.clone())
            }
            "Sigmoid" => (Op::Sigmoid, node_proto.input.clone()),
            "Neg" => (Op::Neg, node_proto.input.clone()),
            "Greater" => (Op::Greater, node_proto.input.clone()),
            "ConstantOfShape" => {
                let value_attr = node_proto
                    .attribute
                    .iter()
                    .find(|a| a.name == "value")
                    .expect("ConstantOfShape must have a value attribute")
                    .t
                    .as_ref()
                    .expect("value attribute must be a tensor");
                let value = load_initializer(value_attr)?.1;
                (Op::ConstantOfShape { value }, node_proto.input.clone())
            }
            "Range" => (Op::Range, node_proto.input.clone()),
            "Trilu" => {
                let upper = onnx_parser::get_attr_int(node_proto, "upper").unwrap_or(1) == 1;
                (Op::Trilu { upper }, node_proto.input.clone())
            }
            "ScatterND" => {
                // this is a complex op, we just pass all inputs
                (Op::ScatterND, node_proto.input.clone())
            }
            unsupported_op_type => {
                unsupported_ops.insert(unsupported_op_type.to_string());
                continue;
            }
        };
 
        let (op, inputs) = op_result;
        nodes.push(ExecutableNode { op, inputs, outputs: node_proto.output.clone(), name: node_proto.name.clone() });
    }

    if !unsupported_ops.is_empty() {
        let mut ops: Vec<String> = unsupported_ops.into_iter().collect();
        ops.sort();
        return Err(LoaderError::UnsupportedOps(ops));
    }

    Ok(OnnxGraph {
        nodes,
        initializers: initializers_map,
        graph_inputs: graph.input.iter().map(|vi| vi.name.clone()).collect(),
        graph_outputs: graph.output.iter().map(|vi| vi.name.clone()).collect(),
    })
}

fn load_initializer(tensor_proto: &TensorProto) -> Result<(String, IntermediateTensor), LoaderError> {
    let name = tensor_proto.name.clone();
    let dims = &tensor_proto.dims;

    let tensor = if tensor_proto.data_type == onnx_parser::onnx_proto::tensor_proto::DataType::Int64 as i32 {
        let data_i64 = onnx_parser::tensor_to_i64(tensor_proto)?.to_vec();
        match dims.len() {
            0 => IntermediateTensor::I64(Array::from_elem((), data_i64[0]).into_dyn()),
            _ => IntermediateTensor::I64(Array::from_shape_vec(dims.iter().map(|&d| d as usize).collect::<Vec<_>>(), data_i64).unwrap().into_dyn()),
        }
    } else {
        let data_f32 = onnx_parser::tensor_to_f32(tensor_proto)?.to_vec();
        match dims.len() {
            0 => IntermediateTensor::D1(Array1::from_vec(data_f32)),
            1 => IntermediateTensor::D1(Array1::from_vec(data_f32)),
            2 => IntermediateTensor::D2(Array2::from_shape_vec((dims[0] as usize, dims[1] as usize), data_f32).expect("bad shape")),
            3 => IntermediateTensor::D3(Array3::from_shape_vec((dims[0] as usize, dims[1] as usize, dims[2] as usize), data_f32).expect("bad shape")),
            4 => IntermediateTensor::D4(Array4::from_shape_vec((dims[0] as usize, dims[1] as usize, dims[2] as usize, dims[3] as usize), data_f32).expect("bad shape")),
            _ => todo!("unsupported f32 tensor dimension {} for initializer {}", dims.len(), name)
        }
    };

    Ok((name, tensor))
}

fn load_sparse_initializer(sparse_tensor_proto: &onnx_parser::onnx_proto::SparseTensorProto) -> Result<(String, IntermediateTensor), LoaderError> {
    let values_proto = sparse_tensor_proto.values.as_ref().expect("sparse tensor must have values");
    let indices_proto = sparse_tensor_proto.indices.as_ref().expect("sparse tensor must have indices");
    let name = values_proto.name.clone();

    let dims = &sparse_tensor_proto.dims;
    let dense_shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();

    let values = onnx_parser::tensor_to_f32(values_proto)?.to_vec();
    let indices = onnx_parser::tensor_to_i64(indices_proto)?.to_vec();

    let mut dense_array = Array::zeros(IxDyn(&dense_shape));

    let rank = dense_shape.len();
    let indices_chunks = indices.chunks_exact(rank);

    for (value, index_chunk) in values.iter().zip(indices_chunks) {
        let index_usize: Vec<usize> = index_chunk.iter().map(|&i| i as usize).collect();
        dense_array[IxDyn(&index_usize)] = *value;
    }

    let tensor = match dense_array.ndim() {
        1 => IntermediateTensor::D1(dense_array.into_dimensionality().unwrap()),
        2 => IntermediateTensor::D2(dense_array.into_dimensionality().unwrap()),
        3 => IntermediateTensor::D3(dense_array.into_dimensionality().unwrap()),
        4 => IntermediateTensor::D4(dense_array.into_dimensionality().unwrap()),
        _ => todo!("unsupported sparse tensor output dimension {}", dense_array.ndim())
    };

    Ok((name, tensor))
}

fn load_maxpool_op(node: &NodeProto) -> Result<Op, LoaderError> {
    let kernel_shape = onnx_parser::get_attr_ints(node, "kernel_shape").expect("maxpool must have kernel_shape");
    let strides = onnx_parser::get_attr_ints(node, "strides").unwrap_or(vec![1, 1]);
    let pads = onnx_parser::get_attr_ints(node, "pads").unwrap_or(vec![0, 0, 0, 0]);

    Ok(Op::MaxPool(vision_layers::MaxPool2d {
        kernel_shape: (kernel_shape[0] as usize, kernel_shape[1] as usize),
        stride: (strides[0] as usize, strides[1] as usize),
        padding: (pads[0] as usize, pads[1] as usize),
    }))
}

fn load_add_op(
    node: &NodeProto,
    initializers_proto: &HashMap<&str, &TensorProto>,
    initializers_map: &mut HashMap<String, IntermediateTensor>,
) -> Result<(Op, Vec<String>), LoaderError> {
    if node.op_type == "QLinearAdd" {
        let (b_data, _) = get_dequantized_tensor_from_inputs(
            initializers_proto,
            &node.input[3], // b
            &node.input[4], // b_scale
            &node.input[5], // b_zero_point
        )?;
        let bias_name = node.input[3].clone();
        initializers_map.insert(bias_name.clone(), IntermediateTensor::D1(Array1::from_vec(b_data)));
        
        let inputs = vec![node.input[0].clone(), bias_name];
        Ok((Op::Add, inputs))
    } else {
        Ok((Op::Add, node.input.clone()))
    }
}

fn load_matmul_op(
    node: &NodeProto,
    initializers_proto: &HashMap<&str, &TensorProto>,
    initializers_map: &mut HashMap<String, IntermediateTensor>,
) -> Result<(Op, Vec<String>), LoaderError> {
    if node.op_type == "QLinearMatMul" {
        let (w_data, w_shape) = get_dequantized_tensor_from_inputs(
            initializers_proto,
            &node.input[3], // b
            &node.input[4], // b_scale
            &node.input[5], // b_zero_point
        )?;

        let w_name = node.input[3].clone();
        let w_shape_usize = w_shape.iter().map(|&d| d as usize).collect::<Vec<_>>();
        if w_shape_usize.len() != 2 {
            todo!("unsupported QLinearMatMul weight dimension: {}", w_shape_usize.len());
        }
        let weight_arr = Array2::from_shape_vec(
            (w_shape_usize[0], w_shape_usize[1]),
            w_data,
        ).map_err(|e| LoaderError::ArrayCreation(w_name.clone(), e))?;
        initializers_map.insert(w_name.clone(), IntermediateTensor::D2(weight_arr));

        let inputs = vec![node.input[0].clone(), w_name];
        Ok((Op::MatMul, inputs))
    } else {
        Ok((Op::MatMul, node.input.clone()))
    }
}

fn load_conv_op(
    node: &NodeProto,
    initializers_proto: &HashMap<&str, &TensorProto>,
    initializers_map: &mut HashMap<String, IntermediateTensor>,
) -> Result<(Op, Vec<String>), LoaderError> {
    let mut inputs = vec![node.input[0].clone()];
    if node.op_type == "QLinearConv" {
        let (w_data, w_shape) = get_dequantized_tensor_from_inputs(
            initializers_proto,
            &node.input[3], // quantized weights
            &node.input[4], // weight scale
            &node.input[5], // weight zero_point
        )?;

        let w_name = node.input[3].clone();
        let w_shape_usize = w_shape.iter().map(|&d| d as usize).collect::<Vec<_>>();
        let weight_arr = Array4::from_shape_vec(
            (w_shape_usize[0], w_shape_usize[1], w_shape_usize[2], w_shape_usize[3]),
            w_data,
        ).map_err(|e| LoaderError::ArrayCreation(w_name.clone(), e))?;
        initializers_map.insert(w_name.clone(), IntermediateTensor::D4(weight_arr));
        inputs.push(w_name);

        if node.input.len() > 8 {
            let b_data = dequantize_bias(node, initializers_proto)?;
            let b_name = node.input[8].clone();
            initializers_map.insert(b_name.clone(), IntermediateTensor::D1(Array1::from_vec(b_data)));
            inputs.push(b_name);
        }
    } else {
        inputs.extend_from_slice(&node.input[1..]);
    }

    let strides_attr = onnx_parser::get_attr_ints(node, "strides").unwrap_or(vec![1, 1]);
    let pads_attr = calculate_auto_pad(node).unwrap_or_else(|| {
        onnx_parser::get_attr_ints(node, "pads").unwrap_or(vec![0, 0, 0, 0])
    });

    let op = Op::Conv(vision_layers::Conv {
        stride: (strides_attr[0] as usize, strides_attr[1] as usize),
        padding: (pads_attr[0] as usize, pads_attr[1] as usize),
    });

    Ok((op, inputs))
}

fn calculate_auto_pad(node: &NodeProto) -> Option<Vec<i64>> {
    let auto_pad = onnx_parser::get_attr_string(node, "auto_pad")?;
    if auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER" {
        let kernel_shape = onnx_parser::get_attr_ints(node, "kernel_shape")?;
        let kernel_h = kernel_shape.get(0)?;
        let kernel_w = kernel_shape.get(1)?;

        let pad_h = (kernel_h - 1) / 2;
        let pad_w = (kernel_w - 1) / 2;

        let pads = vec![pad_h, pad_w, pad_h, pad_w];
        println!("[PARSER] auto-calculated pads for {}: {:?}", node.name, pads);
        Some(pads)
    } else {
        None
    }
}

fn dequantize_bias(
    node: &NodeProto,
    initializers: &HashMap<&str, &TensorProto>,
) -> Result<Vec<f32>, LoaderError> {
    let x_scale_tensor = initializers.get(node.input[1].as_str()).ok_or_else(|| LoaderError::TensorNotFound(node.input[1].clone()))?;
    let x_scale = onnx_parser::tensor_to_f32(x_scale_tensor)?[0];

    let w_scale_tensor = initializers.get(node.input[4].as_str()).ok_or_else(|| LoaderError::TensorNotFound(node.input[4].clone()))?;
    let w_scale = onnx_parser::tensor_to_f32(w_scale_tensor)?.to_vec();

    let bias_tensor = initializers.get(node.input[8].as_str()).ok_or_else(|| LoaderError::TensorNotFound(node.input[8].clone()))?;
    let bias_raw = onnx_parser::tensor_to_f32(bias_tensor)?;

    let bias_data: Vec<f32> = bias_raw
        .iter()
        .enumerate()
        .map(|(c, &val)| {
            let ws = w_scale.get(c).copied().unwrap_or(w_scale[0]);
            val * x_scale * ws
        })
        .collect();
    Ok(bias_data)
}

fn dequantize_slice<T: Copy + Into<f32>>(slice: &[T], scale: &[f32], zero_point: &[f32]) -> Vec<f32> {
    if scale.len() <= 1 {
        let s = scale.first().copied().unwrap_or(1.0);
        let zp = zero_point.first().copied().unwrap_or(0.0);
        return slice.iter().map(|&val| (val.into() - zp) * s).collect();
    }

    let num_channels = scale.len();
    if !slice.len().is_multiple_of(num_channels) {
        panic!(
            "per-channel quantization: slice len {} not divisible by num_channels {}",
            slice.len(),
            num_channels
        );
    }
    let elements_per_channel = slice.len() / num_channels;
    slice
        .iter()
        .enumerate()
        .map(|(i, &val)| {
            let ch = i / elements_per_channel;
            let zp = zero_point.get(ch).copied().unwrap_or(0.0);
            (val.into() - zp) * scale[ch]
        })
        .collect()
}

fn get_dequantized_tensor_from_inputs<'a>(
    initializers: &HashMap<&'a str, &'a TensorProto>,
    q_name: &str,
    s_name: &str,
    z_name: &str,
) -> Result<(Vec<f32>, Vec<i64>), LoaderError> {
    let q_tensor = initializers.get(q_name).ok_or_else(|| LoaderError::TensorNotFound(q_name.to_string()))?;
    let s_tensor = initializers.get(s_name).ok_or_else(|| LoaderError::TensorNotFound(s_name.to_string()))?;
    let z_tensor = initializers.get(z_name).ok_or_else(|| LoaderError::TensorNotFound(z_name.to_string()))?;

    let scale_vec = onnx_parser::tensor_to_f32(s_tensor)?.to_vec();
    let zero_point_vec = onnx_parser::tensor_to_f32(z_tensor)?.to_vec();

    let data_type = onnx_parser::onnx_proto::tensor_proto::DataType::try_from(q_tensor.data_type)
        .map_err(|_| onnx_parser::OnnxError::UnsupportedType(q_tensor.data_type, q_name.to_string()))?;
    let dequantized_data = match data_type {
        onnx_parser::onnx_proto::tensor_proto::DataType::Int8 => {
            if !q_tensor.raw_data.is_empty() {
                let q_data: &[i8] = bytemuck::cast_slice(&q_tensor.raw_data);
                dequantize_slice(q_data, &scale_vec, &zero_point_vec)
            } else {
                let q_data: Vec<i8> = q_tensor.int32_data.iter().map(|&v| v as i8).collect();
                dequantize_slice(&q_data, &scale_vec, &zero_point_vec)
            }
        }
        onnx_parser::onnx_proto::tensor_proto::DataType::Uint8 => {
            if !q_tensor.raw_data.is_empty() {
                let q_data: &[u8] = bytemuck::cast_slice(&q_tensor.raw_data);
                dequantize_slice(q_data, &scale_vec, &zero_point_vec)
            } else {
                let q_data: Vec<u8> = q_tensor.int32_data.iter().map(|&v| v as u8).collect();
                dequantize_slice(&q_data, &scale_vec, &zero_point_vec)
            }
        }
        _ => {
            return Err(LoaderError::Onnx(
                onnx_parser::OnnxError::UnsupportedType(q_tensor.data_type, q_name.to_string()),
            ))
        }
    };
    Ok((dequantized_data, q_tensor.dims.clone()))
}