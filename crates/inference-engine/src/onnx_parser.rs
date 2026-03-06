#![allow(dead_code)]

use prost::Message;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::borrow::Cow;
use thiserror::Error;

pub mod onnx_proto {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

use onnx_proto::*;

#[derive(Error, Debug)]
pub enum OnnxError {
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("protobuf decoding error: {0}")]
    Decode(#[from] prost::DecodeError),
    #[error("unsupported data type {0:?} for tensor '{1}'")]
    UnsupportedType(i32, String),
    #[error("onnx model has no graph")]
    GraphNotFound,
}

pub fn load_onnx(file_path: &str) -> Result<ModelProto, OnnxError> {
    let mut file = File::open(file_path)?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    let model = ModelProto::decode(&data[..])?;
    Ok(model)
}

pub fn tensor_to_f32(tensor: &'_ TensorProto) -> Result<Cow<'_, [f32]>, OnnxError> {
    if !tensor.float_data.is_empty() {
        return Ok(Cow::Borrowed(&tensor.float_data));
    }

    if !tensor.raw_data.is_empty() {
        let data_type_result = tensor_proto::DataType::try_from(tensor.data_type);

        return match data_type_result {
            Ok(tensor_proto::DataType::Float) => {
                Ok(Cow::Borrowed(bytemuck::cast_slice(&tensor.raw_data)))
            }
            Ok(tensor_proto::DataType::Float16) => {
                let f16_slice: &[half::f16] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(f16_slice.iter().map(|v| v.to_f32()).collect()))
            }
            Ok(tensor_proto::DataType::Double) => {
                let f64_slice: &[f64] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(f64_slice.iter().map(|&v| v as f32).collect()))
            }
            Ok(tensor_proto::DataType::Int64) => {
                let i64_slice: &[i64] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(i64_slice.iter().map(|&v| v as f32).collect()))
            }
            Ok(tensor_proto::DataType::Int32) => {
                let i32_slice: &[i32] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(i32_slice.iter().map(|&v| v as f32).collect()))
            }
            Ok(tensor_proto::DataType::Int8) => {
                let i8_slice: &[i8] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(i8_slice.iter().map(|&v| v as f32).collect()))
            }
            Ok(tensor_proto::DataType::Uint8) => {
                let u8_slice: &[u8] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(u8_slice.iter().map(|&v| v as f32).collect()))
            }
            _ => Err(OnnxError::UnsupportedType(tensor.data_type, tensor.name.clone())),
        }
    }

    if !tensor.int32_data.is_empty() {
        return Ok(Cow::Owned(
            tensor.int32_data.iter().map(|&v| v as f32).collect(),
        ));
    }

    if !tensor.int64_data.is_empty() {
        return Ok(Cow::Owned(
            tensor.int64_data.iter().map(|&v| v as f32).collect(),
        ));
    }

    if !tensor.double_data.is_empty() {
        return Ok(Cow::Owned(
            tensor.double_data.iter().map(|&v| v as f32).collect(),
        ));
    }

    Ok(Cow::Owned(Vec::new()))
    
}

pub fn tensor_to_i64(tensor: &'_ TensorProto) -> Result<Cow<'_, [i64]>, OnnxError> {
    if !tensor.int64_data.is_empty() {
        return Ok(Cow::Borrowed(&tensor.int64_data));
    }

    if !tensor.raw_data.is_empty() {
        let data_type_result = tensor_proto::DataType::try_from(tensor.data_type);

        return match data_type_result {
            Ok(tensor_proto::DataType::Int64) => {
                Ok(Cow::Borrowed(bytemuck::cast_slice(&tensor.raw_data)))
            }
            Ok(tensor_proto::DataType::Int32) => {
                let i32_slice: &[i32] = bytemuck::cast_slice(&tensor.raw_data);
                Ok(Cow::Owned(i32_slice.iter().map(|&v| v as i64).collect()))
            }
            _ => Err(OnnxError::UnsupportedType(tensor.data_type, tensor.name.clone())),
        }
    }

    if !tensor.int32_data.is_empty() {
        return Ok(Cow::Owned(
            tensor.int32_data.iter().map(|&v| v as i64).collect(),
        ));
    }

    Ok(Cow::Owned(Vec::new()))
}

pub fn tensor_shape(tensor: &TensorProto) -> Vec<usize> {
    tensor.dims.iter().map(|&d| d as usize).collect()
}

pub type WeightsMap<'a> = HashMap<String, (Vec<usize>, Cow<'a, [f32]>)>;

pub fn build_weights_view(model: &'_ ModelProto) -> Result<WeightsMap<'_>, OnnxError> {
    let graph = model.graph.as_ref().ok_or(OnnxError::GraphNotFound)?;

    let mut weights = HashMap::new();
    for tensor in &graph.initializer {
        let shape = tensor_shape(tensor);
        let data = tensor_to_f32(tensor)?;
        weights.insert(tensor.name.clone(), (shape, data));
    }

    Ok(weights)
}

pub fn tensor_num_elements(tensor: &TensorProto) -> usize {
    tensor.dims.iter().product::<i64>() as usize
}

pub fn build_initializer_map(graph: &GraphProto) -> HashMap<&str, &TensorProto> {
    graph
        .initializer
        .iter()
        // .inspect(|t| println!("[DEBUG] loading initializer: {:#?}", t))
        .map(|t| (t.name.as_str(), t))
        .collect()
}

pub fn get_initializer<'a>(model: &'a ModelProto, name: &str) -> Option<&'a TensorProto> {
    model
        .graph
        .as_ref()?
        .initializer
        .iter()
        .find(|t| t.name == name)
}

pub fn get_attr_int(node: &NodeProto, name: &str) -> Option<i64> {
    node.attribute.iter().find(|a| a.name == name).map(|a| a.i)
}

pub fn get_attr_float(node: &NodeProto, name: &str) -> Option<f32> {
    node.attribute.iter().find(|a| a.name == name).map(|a| a.f)
}

pub fn get_attr_ints(node: &NodeProto, name: &str) -> Option<Vec<i64>> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .map(|a| a.ints.clone())
}

pub fn get_attr_string(node: &NodeProto, name: &str) -> Option<String> {
    node.attribute
        .iter()
        .find(|a| a.name == name)
        .map(|a| String::from_utf8_lossy(&a.s).to_string())
}

pub fn print_initializers(graph: &GraphProto) {
    println!("[debug] available initializers:");
    let mut names: Vec<_> = graph.initializer.iter().map(|t| &t.name).collect();
    names.sort();
    for name in names {
        println!("  - {}", name);
    }
}

pub fn print_tensors(graph: &GraphProto) {
    let mut sorted: Vec<_> = graph.initializer.iter().collect();
    sorted.sort_by_key(|t| &t.name);
    for tensor in sorted {
        let dt = tensor.data_type;
        let shape = tensor_shape(tensor);
        println!("[ONNX]   {}: {:?} {:?}", tensor.name, dt, shape);
    }
}

pub fn print_graph(graph: &GraphProto) {
    for (i, node) in graph.node.iter().enumerate() {
        println!(
            "[ONNX] node {}: {} '{}' {:?} → {:?}",
            i, node.op_type, node.name, node.input, node.output
        );
    }
}
