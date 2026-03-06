use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap};
use std::sync::OnceLock;

use crate::gguf_parser::{GgufFile, GgufValue};
use regex::Regex;
use thiserror::Error;

static BYTES_TO_UNICODE: OnceLock<BTreeMap<u8, char>> = OnceLock::new();

fn get_bytes_to_unicode_map() -> &'static BTreeMap<u8, char> {
    BYTES_TO_UNICODE.get_or_init(|| {
        let mut map = BTreeMap::new();
        for b in (b'!'..=b'~').chain(b'\xA1'..=b'\xAC').chain(b'\xAE'..=b'\xFF') {
            map.insert(b, b as char);
        }
        let mut n = 0;
        for b in 0..=255 {
            if map.get(&b).is_none() {
                map.insert(b, char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        map
    })
}


#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("Metadata key '{0}' not found in GGUF file")]
    MissingKey(String),
    #[error("Invalid value type for metadata key '{0}'")]
    InvalidValueType(String),
    #[error("Tokenizer data is corrupted: {0}")]
    CorruptedData(String),
    #[error("Unsupported tokenizer model: {0}")]
    UnsupportedModel(String),
}

#[derive(Debug, Clone)]
pub struct TokenData {
    pub text: String,
    pub id: u32,
    pub score: f32,
    #[allow(dead_code)]
    pub token_type: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerModel {
    Llama,
    Gpt2,
}

pub struct Tokenizer {
    vocab: Vec<TokenData>,
    token_to_id: HashMap<String, u32>,
    pre_tokenizer_regex: Regex,
    model: TokenizerModel,
    bos_token_id: u32,
    pub eos_token_id: u32,
}

impl Tokenizer {
    pub fn from_gguf(gguf_file: &GgufFile) -> Result<Self, TokenizerError> {
        let model_val = gguf_file.metadata.get("tokenizer.ggml.model")
            .ok_or_else(|| TokenizerError::MissingKey("tokenizer.ggml.model".to_string()))?;
        let model = match model_val {
            GgufValue::String(s) if s == "llama" => Ok(TokenizerModel::Llama),
            GgufValue::String(s) if s == "gpt2" => Ok(TokenizerModel::Gpt2),
            GgufValue::String(s) => Err(TokenizerError::UnsupportedModel(s.to_string())),
            _ => Err(TokenizerError::InvalidValueType("tokenizer.ggml.model".to_string())),
        }?;

        let vocab = Self::build_vocab(gguf_file)?;
        let token_to_id = Self::build_token_to_id_map(&vocab)?;
        let pre_tokenizer_regex = Regex::new(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+")
            .map_err(|e| TokenizerError::CorruptedData(format!("Failed to compile pre-tokenizer regex: {}", e)))?;

        let bos_token_id = gguf_file.metadata.get("tokenizer.ggml.bos_token_id")
            .and_then(|v| match v {
                GgufValue::U32(id) => Some(*id),
                _ => None,
            })
            .ok_or_else(|| TokenizerError::MissingKey("tokenizer.ggml.bos_token_id".to_string()))?;

        let eos_token_id = gguf_file.metadata.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| match v {
                GgufValue::U32(id) => Some(*id),
                _ => None,
            })
            .ok_or_else(|| TokenizerError::MissingKey("tokenizer.ggml.eos_token_id".to_string()))?;

        Ok(Self {
            vocab,
            token_to_id,
            pre_tokenizer_regex,
            model,
            bos_token_id,
            eos_token_id,
        })
    }
    

    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, TokenizerError> {
        let processed_text = if self.model == TokenizerModel::Llama && add_bos && !text.starts_with(' ') {
            format!(" {}", text)
        } else {
            text.to_string()
        };

        let words = self.pre_tokenize(&processed_text);
        let mut token_ids = if add_bos { vec![self.bos_token_id] } else { Vec::new() };

        for word in words {
            let processed_word: std::borrow::Cow<str> = if self.model == TokenizerModel::Llama && word.starts_with(' ') {
                word.replacen(' ', "\u{2581}", 1).into()
            } else {
                std::borrow::Cow::from(word)
            };

            if let Some(id) = self.token_to_id.get(processed_word.as_ref()) {
                token_ids.push(*id);
            } else {
                let parts = self.word_to_parts(processed_word.as_ref());
                let merged_parts = self.apply_bpe(parts)?;
                for part in merged_parts {
                    let id = self.token_to_id.get(&part).ok_or_else(|| TokenizerError::CorruptedData(format!("BPE produced unknown token: '{}' (Hex: {:02X?})", part, part.as_bytes())))?;
                    token_ids.push(*id);
                }
            }
        }

        Ok(token_ids)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut result = String::new();
        for &id in ids {
            if let Some(token_data) = self.vocab.get(id as usize) {
                let text_to_append = if self.model == TokenizerModel::Llama {
                    token_data.text.replace('\u{2581}', " ")
                } else {
                    token_data.text.clone()
                };
                result.push_str(&text_to_append);
            }
        }
        result
    }

    fn build_vocab(gguf_file: &GgufFile) -> Result<Vec<TokenData>, TokenizerError> {
        let tokens_val = gguf_file.metadata.get("tokenizer.ggml.tokens")
            .ok_or_else(|| TokenizerError::MissingKey("tokenizer.ggml.tokens".to_string()))?;
        let scores_val = gguf_file.metadata.get("tokenizer.ggml.scores")
            .ok_or_else(|| TokenizerError::MissingKey("tokenizer.ggml.scores".to_string()))?;
        let token_type_val = gguf_file.metadata.get("tokenizer.ggml.token_type")
            .ok_or_else(|| TokenizerError::MissingKey("tokenizer.ggml.token_type".to_string()))?;

        let tokens_array = match tokens_val {
            GgufValue::Array { values, .. } => values,
            _ => return Err(TokenizerError::InvalidValueType("tokenizer.ggml.tokens".to_string())),
        };
        let scores_array = match scores_val {
            GgufValue::Array { values, .. } => values,
            _ => return Err(TokenizerError::InvalidValueType("tokenizer.ggml.scores".to_string())),
        };
        let token_type_array = match token_type_val {
            GgufValue::Array { values, .. } => values,
            _ => return Err(TokenizerError::InvalidValueType("tokenizer.ggml.token_type".to_string())),
        };

        if tokens_array.len() != scores_array.len() || tokens_array.len() != token_type_array.len() {
            return Err(TokenizerError::CorruptedData(
                "Token, score, and type arrays have different lengths".into(),
            ));
        }

        let mut vocab = Vec::with_capacity(tokens_array.len());
        for i in 0..tokens_array.len() {
            let text = match &tokens_array[i] {
                GgufValue::String(s) => s.clone(),
                _ => return Err(TokenizerError::InvalidValueType(format!("tokenizer.ggml.tokens[{}]", i))),
            };
            let score = match &scores_array[i] {
                GgufValue::F32(n) => *n,
                GgufValue::F64(n) => *n as f32,
                _ => return Err(TokenizerError::InvalidValueType(format!("tokenizer.ggml.scores[{}] is not a number", i))),
            };
            let token_type = match &token_type_array[i] {
                GgufValue::I32(n) => *n,
                _ => return Err(TokenizerError::InvalidValueType(format!("tokenizer.ggml.token_type[{}] is not a number", i))),
            };

            vocab.push(TokenData {
                text,
                id: i as u32,
                score,
                token_type,
            });
        }

        Ok(vocab)
    }

    fn build_token_to_id_map(vocab: &[TokenData]) -> Result<HashMap<String, u32>, TokenizerError> {
        let mut map = HashMap::with_capacity(vocab.len());
        for token_data in vocab {
            map.insert(token_data.text.clone(), token_data.id);
        }
        Ok(map)
    }

    fn pre_tokenize(&self, text: &str) -> Vec<String> {
        self.pre_tokenizer_regex.find_iter(text)
            .map(|m| m.as_str().to_string())
            .collect()
    }

    fn word_to_parts(&self, word: &str) -> Vec<String> {
        word.as_bytes().iter().map(|&b| get_bytes_to_unicode_map()[&b].to_string()).collect()
    }

    fn apply_bpe(&self, parts: Vec<String>) -> Result<Vec<String>, TokenizerError> {
        if parts.is_empty() {
            return Ok(Vec::new());
        }

        let parts_len = parts.len();
        let mut word: Vec<BpeNode> = parts
            .into_iter()
            .enumerate()
            .map(|(i, text)| BpeNode {
                text,
                prev: if i > 0 { Some(i - 1) } else { None },
                next: if i < parts_len - 1 { Some(i + 1) } else { None },
            })
            .collect();

        let mut queue = BinaryHeap::new();

        for i in 0..word.len() - 1 {
            if let Some(merge) = self.get_merge(&word, i, i + 1) {
                queue.push(merge);
            }
        }

        while let Some(best_merge) = queue.pop() {
            let left_idx = best_merge.left_idx;
            let right_idx = best_merge.right_idx;

            if word[left_idx].next != Some(right_idx) || word[right_idx].prev != Some(left_idx) {
                continue;
            }

            let (left_part, right_part) = word.split_at_mut(right_idx);
            let left_node = &mut left_part[left_idx];
            let right_node = &mut right_part[0];

            // TODO: maybe remove strings at all and work only with ids
            left_node.text.push_str(&right_node.text);

            word[left_idx].next = word[right_idx].next;
            if let Some(next_next_idx) = word[right_idx].next {
                word[next_next_idx].prev = Some(left_idx);
            }

            if let Some(prev_idx) = word[left_idx].prev {
                if let Some(merge) = self.get_merge(&word, prev_idx, left_idx) {
                    queue.push(merge);
                }
            }
            if let Some(next_idx) = word[left_idx].next {
                if let Some(merge) = self.get_merge(&word, left_idx, next_idx) {
                    queue.push(merge);
                }
            }
        }

        let mut final_parts = Vec::new();
        let mut current_idx = word.iter().position(|node| node.prev.is_none());
        while let Some(idx) = current_idx {
            final_parts.push(word[idx].text.clone());
            current_idx = word[idx].next;
        }

        Ok(final_parts)
    }

    fn get_merge(&self, word: &[BpeNode], left_idx: usize, right_idx: usize) -> Option<Merge> {
        let merged_text = format!("{}{}", &word[left_idx].text, &word[right_idx].text);
        self.token_to_id
            .get(&merged_text)
            .map(|&id| self.vocab[id as usize].score)
            .map(|score| Merge {
                score,
                left_idx,
                right_idx,
            })
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Merge {
    score: f32,
    left_idx: usize,
    right_idx: usize,
}

#[derive(Debug, Clone)]
struct BpeNode {
    text: String,
    prev: Option<usize>,
    next: Option<usize>,
}

impl Ord for Merge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.partial_cmp(&other.score).unwrap_or(Ordering::Equal)
    }
}

impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Eq for Merge {}