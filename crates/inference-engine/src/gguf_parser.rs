#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Cursor, Read};

use memmap2::Mmap;
use byteorder::{LittleEndian, ReadBytesExt};

// TODO: add imatrix support

const GGUF_MAGIC: u32 = 0x46554747;

#[derive(Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    Array {
        value_type: u32,
        values: Vec<GgufValue>,
    },
}

#[derive(Debug)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        if let GgufValue::U32(val) = self {
            Some(*val)
        } else {
            None
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        if let GgufValue::F32(val) = self {
            Some(*val)
        } else {
            None
        }
    }
}

#[derive(Debug)]
pub struct TensorInfo {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufFile<'a> {
    pub metadata: HashMap<String, GgufValue>,
    pub tensor_info_map: HashMap<String, TensorInfo>,
    pub tensors: HashMap<String, &'a [u8]>,
}


fn read_gguf_string<R: Read>(reader: &mut R) -> io::Result<String> {
    let len = reader.read_u64::<LittleEndian>()? as usize;
    let mut buf = vec![0; len];
    reader.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

fn read_gguf_value<R: Read>(reader: &mut R, value_type: u32) -> io::Result<GgufValue> {
    match value_type {
        0 => Ok(GgufValue::U8(reader.read_u8()?)),
        1 => Ok(GgufValue::I8(reader.read_i8()?)),
        2 => Ok(GgufValue::U16(reader.read_u16::<LittleEndian>()?)),
        3 => Ok(GgufValue::I16(reader.read_i16::<LittleEndian>()?)),
        4 => Ok(GgufValue::U32(reader.read_u32::<LittleEndian>()?)),
        5 => Ok(GgufValue::I32(reader.read_i32::<LittleEndian>()?)),
        6 => Ok(GgufValue::F32(reader.read_f32::<LittleEndian>()?)),
        7 => Ok(GgufValue::Bool(reader.read_u8()? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(reader)?)),
        9 => {
            let array_type = reader.read_u32::<LittleEndian>()?;
            let len = reader.read_u64::<LittleEndian>()? as usize;
            let mut values = Vec::with_capacity(len);
            for _ in 0..len {
                values.push(read_gguf_value(reader, array_type)?);
            }
            Ok(GgufValue::Array {
                value_type: array_type,
                values,
            })
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF value type: {}", value_type),
        )),
    }
}

#[allow(non_camel_case_types)]
#[derive(PartialEq, Debug, Clone, Copy)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    // Q4_2 = 4,
    // Q4_3 = 5,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(n: u32) -> Option<GgmlType> {
        match n {
            0 => Some(GgmlType::F32),
            1 => Some(GgmlType::F16),
            6 => Some(GgmlType::Q5_0),
            7 => Some(GgmlType::Q5_1),
            8 => Some(GgmlType::Q8_0),
            10 => Some(GgmlType::Q2K),
            11 => Some(GgmlType::Q3K),
            12 => Some(GgmlType::Q4K),
            20 => Some(GgmlType::IQ4_NL),
            14 => Some(GgmlType::Q6K),
            _ => None,
        }
    }
}

pub struct BlockInfo {
    pub  block_size: usize,
    pub type_size: usize,
}

fn get_tensor_size_in_bytes(tensor_info: &TensorInfo) -> io::Result<usize> {
    let num_elements = tensor_info.dimensions.iter().product::<u64>() as usize;
    let type_id = tensor_info.ggml_type;

    let ggml_type = GgmlType::from_u32(type_id).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Unsupported ggml_type: {}", type_id))
    })?;

    let block_info = get_block_info(ggml_type)?;

    let num_blocks = (num_elements + block_info.block_size - 1) / block_info.block_size;
    Ok(num_blocks * block_info.type_size)
}

pub fn get_block_info(ggml_type: GgmlType) -> io::Result<BlockInfo> {
    let block_info = match ggml_type {
        GgmlType::F32 => BlockInfo { block_size: 1, type_size: 4 },
        GgmlType::F16 => BlockInfo { block_size: 1, type_size: 2 },
        GgmlType::Q5_0 => BlockInfo { block_size: 32, type_size: 2 + 4 + 16 },
        GgmlType::Q5_1 => BlockInfo { block_size: 32, type_size: 2 + 2 + 4 + 16 },
        GgmlType::Q8_0 => BlockInfo { block_size: 32, type_size: 2 + 32 }, // d(f16) + qs(i8)*32
        GgmlType::Q2K => BlockInfo { block_size: 256, type_size: 256 / 16 + 256 / 4 + 2 + 2 }, // scales(u8)*16 + qs(u8)*64 + d(f16) + dmin(f16)
        GgmlType::Q3K => BlockInfo { block_size: 256, type_size: 256 / 8 + 256 / 4 + 12 + 2 }, // hmask(u8)*32 + qs(u8)*64 + scales(u8)*12 + d(f16)
        GgmlType::Q4K => BlockInfo { block_size: 256, type_size: 2 + 2 + 12 + 128 }, // d(f16) + dmin(f16) + scales(u8)*12 + qs(u8)*128
        GgmlType::Q5K => BlockInfo { block_size: 256, type_size: 2 + 2 + 12 + 256 / 8 + 256 / 2 }, // d(f16) + dmin(f16) + scales(u8)*12 + qh(u8)*32 + qs(u8)*128
        GgmlType::Q6K => BlockInfo { block_size: 256, type_size: 256 / 2 + 256 / 4 + 256 / 16 + 2 }, // ql(u8)*128 + qh(u8)*64 + scales(i8)*16 + d(f16)
        GgmlType::Q8K => BlockInfo { block_size: 256, type_size: 4 + 256 + 256 / 16 * 2 }, // d(f32) + qs(i8)*256 + bsums(i16)*16
        GgmlType::IQ4_NL => BlockInfo { block_size: 32, type_size: 2 + 16 },
        _ => todo!(),
    };
    Ok(block_info)
}

fn load_tensor_data<'a>(
    mmap_data: &'a [u8],
    tensor_info: &TensorInfo,
    data_section_offset: u64,
) -> io::Result<&'a [u8]> {
    let bytes_to_read = get_tensor_size_in_bytes(tensor_info)?;
    let start = (data_section_offset + tensor_info.offset) as usize;
    let end = start + bytes_to_read;
    Ok(&mmap_data[start..end])
}

pub fn load_gguf(file_path: &str) -> io::Result<GgufFile<'static>> {
    let file = File::open(file_path)?;
    let mmap = unsafe { Mmap::map(&file)? };
    let mut cursor = Cursor::new(&mmap);

    let magic = cursor.read_u32::<LittleEndian>()?;
    assert_eq!(magic, GGUF_MAGIC, "Not a GGUF file");

    let version = cursor.read_u32::<LittleEndian>()?;
    println!("[PARSER]: version GGUF V{}", version);

    let tensor_count = cursor.read_u64::<LittleEndian>()?;
    let metadata_kv_count = cursor.read_u64::<LittleEndian>()?;

    println!("[PARSER]: Dumping metadata keys/values.");
    let mut metadata = HashMap::new();
    for i in 0..metadata_kv_count {
        let key = read_gguf_string(&mut cursor)?;
        let value_type = cursor.read_u32::<LittleEndian>()?;
        let value = read_gguf_value(&mut cursor, value_type)?;
        let value_str = match &value {
            GgufValue::String(s) => format!("str              = {}", s),
            GgufValue::U32(u) => format!("u32              = {}", u),
            GgufValue::F32(f) => format!("f32              = {:e}", f),
            GgufValue::Array { value_type, values } => {
                let type_str = match value_type {
                    8 => "str",
                    6 => "f32",
                    _ => "i32",
                };
                format!("arr[{},{}]   = [...]", type_str, values.len())
            }
            _ => "other".to_string(),
        };
        println!("[PARSER]: - kv {:>3}: {:<40} {}", i, key, value_str);
        metadata.insert(key, value);
    }

    let mut tensor_info_map = HashMap::with_capacity(tensor_count as usize);
    let mut type_counts: HashMap<u32, usize> = HashMap::new();
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut cursor)?;
        let n_dims = cursor.read_u32::<LittleEndian>()? as usize;
        let mut dimensions = vec![0u64; n_dims];
        cursor.read_u64_into::<LittleEndian>(&mut dimensions)?;
        dimensions.reverse();
        let ggml_type = cursor.read_u32::<LittleEndian>()?;
        let offset = cursor.read_u64::<LittleEndian>()?;        
        *type_counts.entry(ggml_type).or_insert(0) += 1;
        tensor_info_map.insert(name.clone(), TensorInfo {
            name,
            dimensions,
            ggml_type,
            offset,
        });
    }
    
    let header_end = cursor.position();

    let alignment = metadata
        .get("general.alignment")
        .and_then(|v| match v {
            GgufValue::U32(val) => Some(*val as u64),
            GgufValue::U64(val) => Some(*val),
            _ => None,
        })
        .unwrap_or(32);

    let padding = (alignment - (header_end % alignment)) % alignment;
    let data_section_offset = header_end + padding;

    println!("[PARSER]: loading model tensors");
    let mut sorted_infos: Vec<&TensorInfo> = tensor_info_map.values().collect();
    sorted_infos.sort_by_key(|info| info.offset);
    
    let mmap_ref: &'static Mmap = Box::leak(Box::new(mmap));
    let mmap_data: &'static [u8] = &mmap_ref[..];
    
    let mut tensors = HashMap::new();
    for info in sorted_infos.iter() {
        let data = load_tensor_data(mmap_data, info, data_section_offset)?;
        tensors.insert(info.name.clone(), data);
    }

    let gguf_file = GgufFile { metadata,  tensor_info_map, tensors };

    Ok(gguf_file)
}