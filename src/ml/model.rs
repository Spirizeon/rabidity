//! A small, dependency-light implementation of the Llama/Qwen2 decoder used by
//! rabidity.
//!
//! The Python pipeline gets its architecture from `transformers`.  The Rust
//! port implements the subset that rabidity actually trains and exports:
//! RMSNorm, RoPE, grouped-query attention, SwiGLU MLPs and a causal LM head.
//! Weights are loaded directly from Hugging Face safetensors shards.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use half::{bf16, f16};
use rand::Rng;
use serde_json::{json, Value};

use crate::error::{IoContext, RabidityError, Result};

use super::backend::{
    safetensors::MmapedSafetensors, DType, Device, Tensor, Var, D,
};

type CResult<T> = super::backend::Result<T>;

const F32: DType = DType::F32;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RopeScaling {
    pub rope_type: String,
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max_position_embeddings: f64,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub rope_scaling: Option<RopeScaling>,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub hidden_act: String,
}

fn as_usize(value: Option<&Value>) -> Option<usize> {
    match value? {
        Value::Number(number) => number.as_u64().map(|value| value as usize),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}

fn as_f64(value: Option<&Value>) -> Option<f64> {
    match value? {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.parse().ok(),
        _ => None,
    }
}

fn as_bool(value: Option<&Value>) -> Option<bool> {
    match value? {
        Value::Bool(value) => Some(*value),
        Value::String(text) => match text.as_str() {
            "true" | "1" => Some(true),
            "false" | "0" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path).with_path(path)?;
    serde_json::from_str(&text)
        .map_err(|error| RabidityError::Data(format!("{}: invalid JSON: {error}", path.display())))
}

impl ModelConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        if !path.is_file() {
            return Err(RabidityError::training(format!(
                "{} is not a Hugging Face model directory (missing config.json)",
                dir.display()
            )));
        }
        let root = read_json(&path)?;
        Self::from_value(&root, dir)
    }

    fn from_value(root: &Value, dir: &Path) -> Result<Self> {
        // Multimodal checkpoints keep the language model under text_config.
        let config = root
            .get("text_config")
            .filter(|value| value.is_object())
            .unwrap_or(root);

        let model_type = config
            .get("model_type")
            .and_then(|value| value.as_str())
            .unwrap_or("llama")
            .to_string();
        let architectures = config
            .get("architectures")
            .and_then(|value| value.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let hidden_size = as_usize(config.get("hidden_size"))
            .or_else(|| as_usize(config.get("n_embd")))
            .ok_or_else(|| {
                RabidityError::training(format!(
                    "{}: config.json has no hidden_size",
                    dir.display()
                ))
            })?;
        let intermediate_size = as_usize(config.get("intermediate_size"))
            .or_else(|| as_usize(config.get("n_inner")))
            .unwrap_or(hidden_size * 4);
        let num_hidden_layers = as_usize(config.get("num_hidden_layers"))
            .or_else(|| as_usize(config.get("n_layer")))
            .ok_or_else(|| {
                RabidityError::training(format!(
                    "{}: config.json has no num_hidden_layers",
                    dir.display()
                ))
            })?;
        let num_attention_heads = as_usize(config.get("num_attention_heads"))
            .or_else(|| as_usize(config.get("n_head")))
            .ok_or_else(|| {
                RabidityError::training(format!(
                    "{}: config.json has no num_attention_heads",
                    dir.display()
                ))
            })?;
        let num_key_value_heads = as_usize(config.get("num_key_value_heads"))
            .unwrap_or(num_attention_heads);
        let head_dim = as_usize(config.get("head_dim"))
            .unwrap_or(hidden_size / num_attention_heads);
        let rms_norm_eps = as_f64(config.get("rms_norm_eps"))
            .or_else(|| as_f64(config.get("layer_norm_eps")))
            .unwrap_or(1e-6);
        let rope_theta = as_f64(config.get("rope_theta"))
            .or_else(|| {
                config
                    .get("rope_parameters")
                    .and_then(|value| as_f64(value.get("rope_theta")))
            })
            .unwrap_or(10_000.0);
        let max_position_embeddings =
            as_usize(config.get("max_position_embeddings")).unwrap_or(32_768);
        let vocab_size = as_usize(config.get("vocab_size")).ok_or_else(|| {
            RabidityError::training(format!("{}: config.json has no vocab_size", dir.display()))
        })?;
        let tie_word_embeddings = as_bool(config.get("tie_word_embeddings")).unwrap_or(false);
        let default_attention_bias = matches!(
            model_type.as_str(),
            "qwen2" | "qwen2_5" | "qwen2_moe" | "phi" | "phi3"
        );
        let attention_bias =
            as_bool(config.get("attention_bias")).unwrap_or(default_attention_bias);
        let mlp_bias = as_bool(config.get("mlp_bias")).unwrap_or(false);
        let hidden_act = config
            .get("hidden_act")
            .and_then(|value| value.as_str())
            .unwrap_or("silu")
            .to_string();

        let rope_scaling = config
            .get("rope_scaling")
            .filter(|value| value.is_object())
            .map(|value| {
                let rope_type = value
                    .get("rope_type")
                    .or_else(|| value.get("type"))
                    .and_then(|item| item.as_str())
                    .unwrap_or("linear")
                    .to_string();
                RopeScaling {
                    rope_type,
                    factor: as_f64(value.get("factor")).unwrap_or(1.0),
                    low_freq_factor: as_f64(value.get("low_freq_factor")).unwrap_or(1.0),
                    high_freq_factor: as_f64(value.get("high_freq_factor")).unwrap_or(4.0),
                    original_max_position_embeddings: as_f64(
                        value.get("original_max_position_embeddings"),
                    )
                    .unwrap_or(8192.0),
                }
            });

        let supported = matches!(
            model_type.as_str(),
            "llama"
                | "mistral"
                | "qwen2"
                | "qwen2_5"
                | "qwen2_moe"
                | "phi"
                | "phi3"
                | "gemma"
        );
        if !supported {
            return Err(RabidityError::training(format!(
                "model_type {model_type:?} is not supported by the native Rust backend; \
                 supported families are Llama, Mistral, Qwen2/Qwen2.5, Phi and Gemma"
            )));
        }

        Ok(Self {
            model_type,
            architectures,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_scaling,
            max_position_embeddings,
            vocab_size,
            tie_word_embeddings,
            attention_bias,
            mlp_bias,
            hidden_act,
        })
    }

    pub fn hidden_act_is_gelu(&self) -> bool {
        matches!(
            self.hidden_act.as_str(),
            "gelu" | "gelu_new" | "gelu_pytorch_tanh" | "gelu_fast"
        )
    }
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor,
    sin: Tensor,
    dim: usize,
}

impl RotaryEmbedding {
    fn new(config: &ModelConfig, device: &Device, max_positions: usize) -> CResult<Self> {
        let dim = config.head_dim;
        let half = dim / 2;
        let theta = config.rope_theta;
        let mut inv_freq = Vec::with_capacity(half);
        for index in 0..half {
            inv_freq.push(1.0 / theta.powf((2 * index) as f64 / dim as f64));
        }

        if let Some(scaling) = &config.rope_scaling {
            let factor = if scaling.factor > 0.0 {
                scaling.factor
            } else {
                1.0
            };
            match scaling.rope_type.as_str() {
                "linear" | "dynamic" => {
                    for value in inv_freq.iter_mut() {
                        *value /= factor;
                    }
                }
                "llama3" => {
                    let low_freq_wavelen =
                        scaling.original_max_position_embeddings / scaling.low_freq_factor;
                    let high_freq_wavelen =
                        scaling.original_max_position_embeddings / scaling.high_freq_factor;
                    for value in inv_freq.iter_mut() {
                        let wavelen = 2.0 * std::f64::consts::PI / *value;
                        if wavelen > low_freq_wavelen {
                            *value /= factor;
                        } else if wavelen >= high_freq_wavelen {
                            let smooth = (scaling.original_max_position_embeddings / wavelen
                                - scaling.low_freq_factor)
                                / (scaling.high_freq_factor - scaling.low_freq_factor);
                            let new = (1.0 - smooth) * (*value / factor) + smooth * *value;
                            *value = new;
                        }
                    }
                }
                _ => {
                    // YaRN/LongRoPE need attention scaling we do not implement;
                    // apply the frequency divisor so long-context checkpoints
                    // still run, and leave the rest to the caller.
                    for value in inv_freq.iter_mut() {
                        *value /= factor;
                    }
                }
            }
        }

        let mut cos = Vec::with_capacity(max_positions * dim);
        let mut sin = Vec::with_capacity(max_positions * dim);
        for position in 0..max_positions {
            let mut row_cos = vec![0.0f32; dim];
            let mut row_sin = vec![0.0f32; dim];
            for index in 0..half {
                let angle = position as f64 * inv_freq[index];
                let c = angle.cos() as f32;
                let s = angle.sin() as f32;
                row_cos[index] = c;
                row_cos[index + half] = c;
                row_sin[index] = s;
                row_sin[index + half] = s;
            }
            cos.extend(row_cos);
            sin.extend(row_sin);
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (max_positions, dim), device)?,
            sin: Tensor::from_vec(sin, (max_positions, dim), device)?,
            dim,
        })
    }

    fn apply(&self, xs: &Tensor, offset: usize, length: usize) -> CResult<Tensor> {
        if self.dim == 0 {
            return Ok(xs.clone());
        }
        if offset + length > self.cos.dim(0)? {
            return Err(super::backend::Error::Msg(format!(
                "sequence length {} exceeds the RoPE table ({})",
                offset + length,
                self.cos.dim(0)?
            )));
        }
        let cos = self
            .cos
            .narrow(0, offset, length)?
            .reshape((1, 1, length, self.dim))?;
        let sin = self
            .sin
            .narrow(0, offset, length)?
            .reshape((1, 1, length, self.dim))?;
        let half = self.dim / 2;
        // The RoPE table is built in F32 so the angles stay precise.  Cast the
        // small cos/sin tables to the activation dtype (the same thing HF does
        // with `cos.to(query.dtype)`); casting the whole activation up would
        // allocate an extra F32 copy per layer for the backward pass.
        let dtype = xs.dtype();
        let cos = cos.to_dtype(dtype)?;
        let sin = sin.to_dtype(dtype)?;
        let x1 = xs.narrow(3, 0, half)?;
        let x2 = xs.narrow(3, half, half)?;
        let rotated = Tensor::cat(&[x2.neg()?, x1], 3)?;
        xs.broadcast_mul(&cos)?
            .broadcast_add(&rotated.broadcast_mul(&sin)?)
    }
}

// ---------------------------------------------------------------------------
// LoRA and linear layers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LoraSpec {
    pub r: usize,
    pub alpha: usize,
    pub dropout: f64,
    pub target_modules: Option<String>,
    pub use_rslora: bool,
}

impl LoraSpec {
    pub fn new(r: usize, alpha: usize, dropout: f64, target_modules: Option<String>) -> Self {
        Self {
            r,
            alpha,
            dropout,
            target_modules,
            use_rslora: false,
        }
    }

    pub fn scale(&self) -> f64 {
        if self.use_rslora {
            self.alpha as f64 / (self.r as f64).sqrt()
        } else {
            self.alpha as f64 / self.r as f64
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lora {
    pub a: Var,
    pub b: Var,
    pub scale: f64,
    pub dropout: f64,
}

impl Lora {
    fn new(spec: &LoraSpec, in_dim: usize, out_dim: usize, device: &Device) -> CResult<Self> {
        let bound = 1.0 / (in_dim as f64).sqrt();
        let a = Var::randn_f64(0.0, bound, (spec.r, in_dim), F32, device)?;
        let b = Var::zeros((out_dim, spec.r), F32, device)?;
        Ok(Self {
            a,
            b,
            scale: spec.scale(),
            dropout: spec.dropout,
        })
    }

    fn forward(&self, xs: &Tensor, train: bool) -> CResult<Tensor> {
        // LoRA matrices stay in F32 (they are the master weights for AdamW).
        // Cast the small adapter matrices to the activation dtype instead of
        // casting the activation up: that keeps bf16 activations at bf16 and
        // avoids saving multi-GB F32 copies for the backward pass.
        let dtype = xs.dtype();
        let a = self.a.as_tensor().to_dtype(dtype)?;
        let b = self.b.as_tensor().to_dtype(dtype)?;
        let xs = if train && self.dropout > 0.0 {
            dropout(xs, self.dropout)?
        } else {
            xs.clone()
        };
        let hidden = xs.broadcast_matmul(&a.t()?)?;
        let out = hidden.broadcast_matmul(&b.t()?)?;
        out.affine(self.scale, 0.0)
    }
}

fn dropout(xs: &Tensor, probability: f64) -> CResult<Tensor> {
    let keep = (1.0 - probability).clamp(0.0, 1.0);
    if keep <= 0.0 {
        return Ok(Tensor::zeros_like(xs)?);
    }
    let count = xs.elem_count();
    let mut rng = rand::thread_rng();
    let values: Vec<f32> = (0..count)
        .map(|_| {
            if rng.gen::<f64>() < keep {
                (1.0 / keep) as f32
            } else {
                0.0
            }
        })
        .collect();
    let shape = xs.shape().dims().to_vec();
    let mask = Tensor::from_vec(values, shape, xs.device())?.to_dtype(xs.dtype())?;
    Ok((xs * &mask)?)
}

#[derive(Debug, Clone)]
pub struct Linear {
    pub path: String,
    weight: Tensor,
    bias: Option<Tensor>,
    pub lora: Option<Lora>,
}

impl Linear {
    fn load(
        path: &str,
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        weights: &Weights,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let weight = weights.get(&format!("{path}.weight"), device, dtype)?;
        if weight.dims() != [out_dim, in_dim] {
            return Err(RabidityError::training(format!(
                "{} has shape {:?}, expected {:?}",
                path,
                weight.dims(),
                [out_dim, in_dim]
            )));
        }
        let bias_tensor = if bias {
            weights.optional(&format!("{path}.bias"), device, dtype)?
        } else {
            None
        };
        Ok(Self {
            path: path.to_string(),
            weight,
            bias: bias_tensor,
            lora: None,
        })
    }

    fn merge_lora(&mut self, spec: &LoraSpec, device: &Device) -> CResult<usize> {
        if self.lora.is_some() {
            return Ok(0);
        }
        let (out_dim, in_dim) = self.weight.dims2()?;
        self.lora = Some(Lora::new(spec, in_dim, out_dim, device)?);
        Ok(1)
    }

    pub fn forward(&self, xs: &Tensor, train: bool, use_lora: bool) -> CResult<Tensor> {
        let mut out = xs.broadcast_matmul(&self.weight.t()?)?;
        if let Some(bias) = &self.bias {
            out = out.broadcast_add(bias)?;
        }
        if use_lora {
            if let Some(lora) = &self.lora {
                // Base weights are frozen.  Detaching the base branch stops
                // Candle from allocating a full-size gradient for every base
                // matrix; the adapter branch still back-propagates through
                // the earlier layers.
                let base = if train { out.detach() } else { out };
                out = base.add(&lora.forward(xs, train)?)?;
            }
        }
        Ok(out)
    }

    pub fn merged_weight(&self) -> CResult<Tensor> {
        match &self.lora {
            None => Ok(self.weight.clone()),
            Some(lora) => {
                let delta = lora
                    .b
                    .as_tensor()
                    .broadcast_matmul(lora.a.as_tensor())?
                    .affine(lora.scale, 0.0)?
                    .to_dtype(self.weight.dtype())?;
                Ok((&self.weight + &delta)?)
            }
        }
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    fn lora_vars(&self) -> Vec<(String, Var)> {
        match &self.lora {
            None => Vec::new(),
            Some(lora) => vec![
                (format!("{}.lora_A.weight", self.path), lora.a.clone()),
                (format!("{}.lora_B.weight", self.path), lora.b.clone()),
            ],
        }
    }

    fn module_name(&self) -> &str {
        self.path.rsplit('.').next().unwrap_or(&self.path)
    }
}

// ---------------------------------------------------------------------------
// Decoder layers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope: RotaryEmbedding,
}

impl Attention {
    fn forward(
        &self,
        xs: &Tensor,
        train: bool,
        use_lora: bool,
        cache: Option<&mut Option<(Tensor, Tensor)>>,
        padding: Option<&Tensor>,
    ) -> CResult<Tensor> {
        let (batch, seq_len, _) = xs.dims3()?;
        let q = self.q_proj.forward(xs, train, use_lora)?;
        let k = self.k_proj.forward(xs, train, use_lora)?;
        let v = self.v_proj.forward(xs, train, use_lora)?;
        let q = q
            .reshape((batch, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = k
            .reshape((batch, seq_len, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((batch, seq_len, self.n_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let offset = cache
            .as_ref()
            .and_then(|slot| slot.as_ref())
            .map(|(k, _)| k.dim(2))
            .transpose()?
            .unwrap_or(0);
        let q = self.rope.apply(&q, offset, seq_len)?;
        let k = self.rope.apply(&k, offset, seq_len)?;

        let (k, v) = match cache {
            None => (k, v),
            Some(slot) => {
                let (k_all, v_all) = match slot.take() {
                    None => (k, v),
                    Some((old_k, old_v)) => (
                        Tensor::cat(&[&old_k, &k], 2)?,
                        Tensor::cat(&[&old_v, &v], 2)?,
                    ),
                };
                *slot = Some((k_all.clone(), v_all.clone()));
                (k_all, v_all)
            }
        };
        let kv_len = k.dim(2)?;

        let (k, v) = if self.n_kv_heads == self.n_heads {
            (k, v)
        } else if self.n_heads % self.n_kv_heads == 0 {
            let repeats = self.n_heads / self.n_kv_heads;
            let k = k
                .unsqueeze(2)?
                .repeat((1, 1, repeats, 1, 1))?
                .reshape((batch, self.n_heads, kv_len, self.head_dim))?;
            let v = v
                .unsqueeze(2)?
                .repeat((1, 1, repeats, 1, 1))?
                .reshape((batch, self.n_heads, kv_len, self.head_dim))?;
            (k, v)
        } else {
            return Err(super::backend::Error::Msg(format!(
                "num_attention_heads ({}) is not divisible by num_key_value_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        };

        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let mut scores = q.broadcast_matmul(&k.transpose(2, 3)?)?.affine(scale, 0.0)?;
        if let Some(mask) = causal_mask(seq_len, kv_len, offset, scores.device())? {
            scores = scores.broadcast_add(&mask.to_dtype(scores.dtype())?)?;
        }
        if let Some(padding) = padding {
            // padding is (batch, seq) with 1 for real tokens.  A broadcast
            // additive mask of 0 for real and -1e9 for padded keys.
            let additive = padding.to_dtype(scores.dtype())?.affine(1e9, -1e9)?;
            let additive = additive.reshape((batch, 1, 1, padding.dim(1)?))?;
            scores = scores.broadcast_add(&additive)?;
        }
        let probs = softmax_last(&scores)?;
        let context = probs.broadcast_matmul(&v)?;
        let context = context
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq_len, self.n_heads * self.head_dim))?;
        self.o_proj.forward(&context, train, use_lora)
    }
}

fn causal_mask(
    q_len: usize,
    kv_len: usize,
    offset: usize,
    device: &Device,
) -> CResult<Option<Tensor>> {
    if q_len == 1 {
        return Ok(None);
    }
    let mut values = vec![0f32; q_len * kv_len];
    for q in 0..q_len {
        let limit = offset + q;
        for k in 0..kv_len {
            if k > limit {
                values[q * kv_len + k] = -1.0e9;
            }
        }
    }
    Ok(Some(Tensor::from_vec(values, (1, 1, q_len, kv_len), device)?))
}

fn softmax_last(xs: &Tensor) -> CResult<Tensor> {
    let max = xs.max_keepdim(D::Minus1)?;
    let exp = xs.broadcast_sub(&max)?.exp()?;
    let sum = exp.sum_keepdim(D::Minus1)?;
    exp.broadcast_div(&sum)
}

fn argmax_index(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|left, right| {
            left.1
                .partial_cmp(right.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(index, _)| index)
        .unwrap_or(0)
}

fn accumulate_residual(sums: &mut [f64], xs: &Tensor) -> CResult<()> {
    let (_, seq, hidden) = xs.dims3()?;
    let values = xs
        .to_dtype(F32)?
        .reshape((seq, hidden))?
        .to_vec2::<f32>()?;
    for token in values {
        for (index, value) in token.into_iter().enumerate() {
            sums[index] += value as f64;
        }
    }
    Ok(())
}

/// Rank-1 orthogonal projection with optional row-magnitude preservation.
/// `W <- W - strength * v (v^T W)`.
fn edit_linear(
    linear: &mut Linear,
    direction: &Tensor,
    strength: f64,
    row_normalization: &str,
) -> CResult<()> {
    if strength == 0.0 {
        return Ok(());
    }
    // Run the projection in F32 even when the checkpoint is bf16/f16: the
    // direction and row norms are small differences, and half precision loses
    // too much of the signal (and would mix dtypes with the F32 RoPE/vector).
    let weight_dtype = linear.weight.dtype();
    let weight = linear.weight.to_dtype(F32)?;
    let direction = direction.to_dtype(F32)?;
    let (out_dim, _in_dim) = weight.dims2()?;
    let vector = direction.reshape((out_dim, 1))?;

    let (base, row_norms) = match row_normalization {
        "full" | "pre" => {
            let norms = weight.sqr()?.sum(D::Minus1)?.sqrt()?;
            let denom = norms.clamp(1e-8f64, f64::MAX)?;
            let normalized = weight.broadcast_div(&denom.unsqueeze(1)?)?;
            (normalized, Some(norms))
        }
        _ => (weight.clone(), None),
    };

    let vt_w = vector.t()?.matmul(&base)?;
    let delta = vector.matmul(&vt_w)?.affine(strength, 0.0)?;
    let edited = (&base - &delta)?;

    let result = match row_normalization {
        "full" => {
            let new_norms = edited.sqr()?.sum(D::Minus1)?.sqrt()?;
            let denom = new_norms.clamp(1e-8f64, f64::MAX)?;
            let normalized = edited.broadcast_div(&denom.unsqueeze(1)?)?;
            let original = row_norms.as_ref().expect("row norms were computed");
            normalized.broadcast_mul(&original.unsqueeze(1)?)?
        }
        "pre" => {
            let original = row_norms.as_ref().expect("row norms were computed");
            edited.broadcast_mul(&original.unsqueeze(1)?)?
        }
        _ => edited,
    };

    linear.weight = result.to_dtype(weight_dtype)?;
    Ok(())
}

#[derive(Debug, Clone)]
struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
    gelu: bool,
}

impl Mlp {
    fn forward(&self, xs: &Tensor, train: bool, use_lora: bool) -> CResult<Tensor> {
        let gate = self.gate_proj.forward(xs, train, use_lora)?;
        let gate = if self.gelu { gate.gelu()? } else { gate.silu()? };
        let up = self.up_proj.forward(xs, train, use_lora)?;
        self.down_proj.forward(&(&gate * &up)?, train, use_lora)
    }
}

#[derive(Debug, Clone)]
struct Layer {
    input_layernorm: Tensor,
    post_attention_layernorm: Tensor,
    self_attn: Attention,
    mlp: Mlp,
}

impl Layer {
    fn forward(
        &self,
        xs: &Tensor,
        train: bool,
        use_lora: bool,
        cache: Option<&mut Option<(Tensor, Tensor)>>,
        padding: Option<&Tensor>,
        eps: f64,
    ) -> CResult<Tensor> {
        let residual = xs.clone();
        let normed = rms_norm(xs, &self.input_layernorm, eps)?;
        let attn = self
            .self_attn
            .forward(&normed, train, use_lora, cache, padding)?;
        let xs = (&residual + &attn)?;
        let residual = xs.clone();
        let normed = rms_norm(&xs, &self.post_attention_layernorm, eps)?;
        let mlp = self.mlp.forward(&normed, train, use_lora)?;
        (&residual + &mlp).map_err(Into::into)
    }
}

fn rms_norm(xs: &Tensor, weight: &Tensor, eps: f64) -> CResult<Tensor> {
    let variance = xs.sqr()?.mean_keepdim(D::Minus1)?;
    let denom = variance.affine(1.0, eps)?.sqrt()?;
    xs.broadcast_div(&denom)?.broadcast_mul(weight)
}

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

struct Weights {
    mmap: MmapedSafetensors,
    names: HashSet<String>,
}

impl Weights {
    fn open(dir: &Path) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let mut files: Vec<PathBuf> = Vec::new();
        if index.is_file() {
            let value = read_json(&index)?;
            if let Some(map) = value.get("weight_map").and_then(|value| value.as_object()) {
                let mut seen = HashSet::new();
                for shard in map.values().filter_map(|value| value.as_str()) {
                    if seen.insert(shard.to_string()) {
                        files.push(dir.join(shard));
                    }
                }
            }
        }
        if files.is_empty() {
            let single = dir.join("model.safetensors");
            if single.is_file() {
                files.push(single);
            } else {
                let mut entries = fs::read_dir(dir)
                    .with_path(dir)?
                    .filter_map(|entry| entry.ok())
                    .map(|entry| entry.path())
                    .filter(|path| {
                        path.extension().and_then(|value| value.to_str()) == Some("safetensors")
                            && path
                                .file_name()
                                .and_then(|value| value.to_str())
                                .map(|name| {
                                    name != "adapter_model.safetensors"
                                        && name != "adapters.safetensors"
                                })
                                .unwrap_or(true)
                    })
                    .collect::<Vec<_>>();
                entries.sort();
                files.extend(entries);
            }
        }
        if files.is_empty() {
            return Err(RabidityError::training(format!(
                "{} contains no model safetensors file",
                dir.display()
            )));
        }
        for path in &files {
            if !path.is_file() {
                return Err(RabidityError::training(format!(
                    "safetensors shard is missing: {}",
                    path.display()
                )));
            }
        }
        // SAFETY: the files are opened read-only and kept mapped for the
        // lifetime of `Weights`; the mmap is never mutated by us.
        let mmap = unsafe { MmapedSafetensors::multi(&files)? };
        let names = mmap
            .tensors()
            .into_iter()
            .map(|(name, _)| name)
            .collect::<HashSet<_>>();
        Ok(Self { mmap, names })
    }

    fn get(&self, name: &str, device: &Device, dtype: DType) -> Result<Tensor> {
        if !self.names.contains(name) {
            return Err(RabidityError::training(format!(
                "checkpoint is missing tensor {name}"
            )));
        }
        let tensor = self.mmap.load(name, device)?;
        if tensor.dtype() == dtype {
            Ok(tensor)
        } else {
            Ok(tensor.to_dtype(dtype)?)
        }
    }

    fn optional(&self, name: &str, device: &Device, dtype: DType) -> Result<Option<Tensor>> {
        if self.names.contains(name) {
            Ok(Some(self.get(name, device, dtype)?))
        } else {
            Ok(None)
        }
    }
}

fn ensure_dir(path: &Path) -> Result<()> {
    fs::create_dir_all(path).with_path(path)
}

// ---------------------------------------------------------------------------
// Streaming safetensors writer
// ---------------------------------------------------------------------------

enum SaveSource<'a> {
    Tensor(&'a Tensor),
    Linear(&'a Linear),
}

struct SaveEntry<'a> {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    source: SaveSource<'a>,
    start: usize,
    end: usize,
}

fn dtype_name(dtype: DType) -> Result<&'static str> {
    match dtype {
        DType::F64 => Ok("F64"),
        DType::F32 => Ok("F32"),
        DType::F16 => Ok("F16"),
        DType::BF16 => Ok("BF16"),
        DType::I64 => Ok("I64"),
        DType::U32 => Ok("U32"),
        DType::U8 => Ok("U8"),
        other => Err(RabidityError::training(format!(
            "cannot serialise tensor dtype {other:?} to safetensors"
        ))),
    }
}

fn dtype_size(dtype: DType) -> Result<usize> {
    match dtype {
        DType::F64 | DType::I64 => Ok(8),
        DType::F32 | DType::U32 => Ok(4),
        DType::F16 | DType::BF16 => Ok(2),
        DType::U8 => Ok(1),
        other => Err(RabidityError::training(format!(
            "cannot serialise tensor dtype {other:?} to safetensors"
        ))),
    }
}

fn push_save_entry<'a>(
    entries: &mut Vec<SaveEntry<'a>>,
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    source: SaveSource<'a>,
) -> Result<()> {
    let size = dtype_size(dtype)?;
    let elements: usize = shape.iter().product();
    let start = entries.last().map(|entry| entry.end).unwrap_or(0);
    let end = start
        .checked_add(elements.saturating_mul(size))
        .ok_or_else(|| RabidityError::training("model is too large for one safetensors file"))?;
    entries.push(SaveEntry {
        name,
        dtype,
        shape,
        source,
        start,
        end,
    });
    Ok(())
}

fn push_save_tensor<'a>(
    entries: &mut Vec<SaveEntry<'a>>,
    name: String,
    tensor: &'a Tensor,
) -> Result<()> {
    push_save_entry(
        entries,
        name,
        tensor.dtype(),
        tensor.dims().to_vec(),
        SaveSource::Tensor(tensor),
    )
}

fn push_save_linear<'a>(
    entries: &mut Vec<SaveEntry<'a>>,
    name: String,
    linear: &'a Linear,
) -> Result<()> {
    push_save_entry(
        entries,
        name,
        linear.weight.dtype(),
        linear.weight.dims().to_vec(),
        SaveSource::Linear(linear),
    )
}

/// Write a single-file safetensors model without ever holding the whole model
/// in host RAM.  The header (name, dtype, shape, offsets) is built from tensor
/// metadata first, then each tensor is copied to CPU and streamed in chunks.
fn write_safetensors_stream(path: &Path, entries: &[SaveEntry<'_>]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let _ = header.insert("__metadata__".into(), json!({ "format": "pt" }));
    for entry in entries {
        let name = dtype_name(entry.dtype)?;
        let _ = header.insert(
            entry.name.clone(),
            json!({
                "dtype": name,
                "shape": &entry.shape,
                "data_offsets": [entry.start, entry.end],
            }),
        );
    }
    let mut header_bytes = serde_json::to_vec(&Value::Object(header))?;
    // safetensors pads the header so the data section starts 8-byte aligned.
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let tmp_path = path.with_extension("safetensors.tmp");
    let file = fs::File::create(&tmp_path).with_path(&tmp_path)?;
    let mut writer = BufWriter::new(file);
    writer
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .with_path(&tmp_path)?;
    writer.write_all(&header_bytes).with_path(&tmp_path)?;
    // WSL/Windows kills the VM when dirty page cache grows without bound while
    // a multi-gigabyte file is being written.  Flush and sync every GiB so the
    // kernel writes pages back instead of holding them all in host RAM.
    let sync_interval = 1usize << 30;
    let mut pending = 0usize;
    for entry in entries {
        let tensor = match &entry.source {
            SaveSource::Tensor(tensor) => (**tensor).clone(),
            SaveSource::Linear(linear) => linear.merged_weight()?,
        };
        pending += write_tensor_stream(&mut writer, &tensor, &tmp_path)?;
        if pending >= sync_interval {
            writer.flush().with_path(&tmp_path)?;
            writer.get_ref().sync_data().with_path(&tmp_path)?;
            pending = 0;
        }
    }
    writer.flush().with_path(&tmp_path)?;
    writer.get_ref().sync_data().with_path(&tmp_path)?;
    drop(writer);
    // Atomic rename: a killed process must not leave a partial file that the
    // build script would later treat as a complete model.
    fs::rename(&tmp_path, path).with_path(path)?;
    Ok(())
}

fn write_tensor_stream<W: Write>(
    writer: &mut W,
    tensor: &Tensor,
    path: &Path,
) -> Result<usize> {
    let tensor = tensor.to_device(&Device::Cpu)?.contiguous()?;
    let dtype = tensor.dtype();
    let flat = tensor.flatten_all()?;
    let total = flat.elem_count();
    let chunk = 1usize << 20;
    let mut offset = 0usize;
    while offset < total {
        let len = (total - offset).min(chunk);
        let part = flat.narrow(0, offset, len)?;
        match dtype {
            DType::F32 => {
                let mut bytes = Vec::with_capacity(len * 4);
                for value in part.to_vec1::<f32>()? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                writer.write_all(&bytes).with_path(path)?;
            }
            DType::F64 => {
                let mut bytes = Vec::with_capacity(len * 8);
                for value in part.to_vec1::<f64>()? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                writer.write_all(&bytes).with_path(path)?;
            }
            DType::F16 => {
                let mut bytes = Vec::with_capacity(len * 2);
                for value in part.to_vec1::<f16>()? {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
                writer.write_all(&bytes).with_path(path)?;
            }
            DType::BF16 => {
                let mut bytes = Vec::with_capacity(len * 2);
                for value in part.to_vec1::<bf16>()? {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
                writer.write_all(&bytes).with_path(path)?;
            }
            DType::I64 => {
                let mut bytes = Vec::with_capacity(len * 8);
                for value in part.to_vec1::<i64>()? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                writer.write_all(&bytes).with_path(path)?;
            }
            DType::U32 => {
                let mut bytes = Vec::with_capacity(len * 4);
                for value in part.to_vec1::<u32>()? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                writer.write_all(&bytes).with_path(path)?;
            }
            DType::U8 => {
                let bytes = part.to_vec1::<u8>()?;
                writer.write_all(&bytes).with_path(path)?;
            }
            other => {
                return Err(RabidityError::training(format!(
                    "cannot serialise tensor dtype {other:?} to safetensors"
                )))
            }
        }
        offset += len;
    }
    Ok(total.saturating_mul(dtype_size(dtype)?))
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CausalLM {
    pub config: ModelConfig,
    pub model_dir: PathBuf,
    device: Device,
    dtype: DType,
    embed_tokens: Tensor,
    layers: Vec<Layer>,
    norm: Tensor,
    lm_head: Option<Tensor>,
    config_json: Value,
}

#[derive(Debug, Clone)]
pub struct AdapterInfo {
    pub r: usize,
    pub alpha: usize,
    pub dropout: f64,
    pub target_modules: Vec<String>,
    pub base_model: String,
}

impl CausalLM {
    pub fn load(model_ref: &str, device: &Device, dtype: DType) -> Result<Self> {
        let model_dir = resolve_model_dir(model_ref)?;
        Self::load_dir(&model_dir, device, dtype)
    }

    pub fn load_dir(model_dir: &Path, device: &Device, dtype: DType) -> Result<Self> {
        let config = ModelConfig::from_dir(model_dir)?;
        let config_json = read_json(&model_dir.join("config.json"))?;
        let weights = Weights::open(model_dir)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let hidden = config.hidden_size;
        let inter = config.intermediate_size;

        for index in 0..config.num_hidden_layers {
            let prefix = format!("model.layers.{index}");
            let input_layernorm = weights.get(
                &format!("{prefix}.input_layernorm.weight"),
                device,
                dtype,
            )?;
            let post_attention_layernorm = weights.get(
                &format!("{prefix}.post_attention_layernorm.weight"),
                device,
                dtype,
            )?;
            let self_attn = Attention {
                q_proj: Linear::load(
                    &format!("{prefix}.self_attn.q_proj"),
                    hidden,
                    config.num_attention_heads * config.head_dim,
                    config.attention_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                k_proj: Linear::load(
                    &format!("{prefix}.self_attn.k_proj"),
                    hidden,
                    config.num_key_value_heads * config.head_dim,
                    config.attention_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                v_proj: Linear::load(
                    &format!("{prefix}.self_attn.v_proj"),
                    hidden,
                    config.num_key_value_heads * config.head_dim,
                    config.attention_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                o_proj: Linear::load(
                    &format!("{prefix}.self_attn.o_proj"),
                    config.num_attention_heads * config.head_dim,
                    hidden,
                    config.attention_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                n_heads: config.num_attention_heads,
                n_kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                rope: RotaryEmbedding::new(&config, device, config.max_position_embeddings)?,
            };
            let mlp = Mlp {
                gate_proj: Linear::load(
                    &format!("{prefix}.mlp.gate_proj"),
                    hidden,
                    inter,
                    config.mlp_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                up_proj: Linear::load(
                    &format!("{prefix}.mlp.up_proj"),
                    hidden,
                    inter,
                    config.mlp_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                down_proj: Linear::load(
                    &format!("{prefix}.mlp.down_proj"),
                    inter,
                    hidden,
                    config.mlp_bias,
                    &weights,
                    device,
                    dtype,
                )?,
                gelu: config.hidden_act_is_gelu(),
            };
            layers.push(Layer {
                input_layernorm,
                post_attention_layernorm,
                self_attn,
                mlp,
            });
        }

        let embed_tokens = weights.get("model.embed_tokens.weight", device, dtype)?;
        let norm = weights.get("model.norm.weight", device, dtype)?;
        let lm_head = weights.optional("lm_head.weight", device, dtype)?;
        if lm_head.is_none() && !config.tie_word_embeddings {
            // Some checkpoints omit tie_word_embeddings but still omit the
            // head.  Treat that as tied rather than failing the load.
        }

        Ok(Self {
            config,
            model_dir: model_dir.to_path_buf(),
            device: device.clone(),
            dtype,
            embed_tokens,
            layers,
            norm,
            lm_head,
            config_json,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn empty_cache(&self) -> Vec<Option<(Tensor, Tensor)>> {
        vec![None; self.layers.len()]
    }

    /// Mean residual-stream activation for every layer.  Index 0 is the
    /// embedding output; index `i + 1` is the output of decoder layer `i`.
    /// Prompts are processed one at a time, so no padding mask is needed.
    pub fn layer_means(
        &self,
        token_batches: &[Vec<u32>],
        max_length: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let hidden = self.config.hidden_size;
        let mut sums = vec![vec![0.0f64; hidden]; self.layers.len() + 1];
        let mut token_count = 0usize;

        for ids in token_batches {
            let len = ids.len().min(max_length);
            if len == 0 {
                continue;
            }
            let input = Tensor::from_vec(
                ids[..len].iter().map(|id| *id as i64).collect::<Vec<_>>(),
                (1usize, len),
                &self.device,
            )?;
            let mut xs = self
                .embed_tokens
                .index_select(&input.flatten_all()?, 0)?
                .reshape((1usize, len, hidden))?;
            accumulate_residual(&mut sums[0], &xs)?;
            token_count += len;

            for (index, layer) in self.layers.iter().enumerate() {
                xs = layer.forward(&xs, false, false, None, None, self.config.rms_norm_eps)?;
                accumulate_residual(&mut sums[index + 1], &xs)?;
            }
        }

        if token_count == 0 {
            return Err(RabidityError::heretic(
                "no tokens were available for residual extraction",
            ));
        }

        Ok(sums
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|value| (value / token_count as f64) as f32)
                    .collect()
            })
            .collect())
    }

    /// Logits for the final prompt token, used for the KL penalty.
    pub fn last_token_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        if token_ids.is_empty() {
            return Err(RabidityError::heretic("empty prompt for logits"));
        }
        let input = Tensor::from_vec(
            token_ids.iter().map(|id| *id as i64).collect::<Vec<_>>(),
            (1usize, token_ids.len()),
            &self.device,
        )?;
        let logits = self.forward(&input, None, false, false, None)?;
        let (_, seq, vocab) = logits.dims3()?;
        Ok(logits
            .narrow(1, seq - 1, 1)?
            .reshape((vocab,))?
            .to_dtype(F32)?
            .to_vec1::<f32>()?)
    }

    /// Greedy decoding for refusal scoring.  Deterministic so trial
    /// comparisons are stable.
    pub fn greedy_generate(
        &self,
        prompt_ids: &[u32],
        eos_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>> {
        if prompt_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut cache = self.empty_cache();
        let prompt = Tensor::from_vec(
            prompt_ids.iter().map(|id| *id as i64).collect::<Vec<_>>(),
            (1usize, prompt_ids.len()),
            &self.device,
        )?;
        let mut logits = self.forward(&prompt, Some(&mut cache), false, false, None)?;
        let mut generated = Vec::with_capacity(max_new_tokens);

        for _ in 0..max_new_tokens {
            let (_, seq, vocab) = logits.dims3()?;
            let last = logits
                .narrow(1, seq - 1, 1)?
                .reshape((vocab,))?
                .to_dtype(F32)?
                .to_vec1::<f32>()?;
            let next = argmax_index(&last) as u32;
            if eos_ids.contains(&next) {
                break;
            }
            generated.push(next);
            let step = Tensor::from_vec(
                vec![next as i64],
                (1usize, 1usize),
                &self.device,
            )?;
            logits = self.forward(&step, Some(&mut cache), false, false, None)?;
        }

        Ok(generated)
    }

    /// Apply the rank-1 refusal-direction edit to one decoder layer's
    /// attention-output and MLP-output projections.
    pub fn apply_ablation(
        &mut self,
        layer_index: usize,
        direction: &[f32],
        attn_strength: f64,
        mlp_strength: f64,
        row_normalization: &str,
    ) -> Result<()> {
        let hidden = self.config.hidden_size;
        if direction.len() != hidden {
            return Err(RabidityError::heretic(format!(
                "refusal direction has {} values; expected {}",
                direction.len(),
                hidden
            )));
        }
        let direction = Tensor::from_vec(direction.to_vec(), (hidden,), &self.device)?;
        let layer_count = self.layers.len();
        let layer = self.layers.get_mut(layer_index).ok_or_else(|| {
            RabidityError::heretic(format!(
                "layer {} is out of range (model has {})",
                layer_index, layer_count
            ))
        })?;
        edit_linear(
            &mut layer.self_attn.o_proj,
            &direction,
            attn_strength,
            row_normalization,
        )?;
        edit_linear(
            &mut layer.mlp.down_proj,
            &direction,
            mlp_strength,
            row_normalization,
        )?;
        Ok(())
    }

    pub fn config_json(&self) -> &Value {
        &self.config_json
    }

    pub fn add_lora(&mut self, spec: &LoraSpec) -> Result<usize> {
        let targets = self.resolve_targets(spec.target_modules.as_deref())?;
        let mut count = 0usize;
        for layer in self.layers.iter_mut() {
            for linear in [
                &mut layer.self_attn.q_proj,
                &mut layer.self_attn.k_proj,
                &mut layer.self_attn.v_proj,
                &mut layer.self_attn.o_proj,
                &mut layer.mlp.gate_proj,
                &mut layer.mlp.up_proj,
                &mut layer.mlp.down_proj,
            ] {
                if targets.contains(linear.module_name())
                    || targets
                        .iter()
                        .any(|target| linear.path.ends_with(target))
                {
                    count += linear.merge_lora(spec, &self.device)?;
                }
            }
        }
        if count == 0 {
            return Err(RabidityError::training(
                "could not attach LoRA to any module; pass --target-modules explicitly",
            ));
        }
        Ok(count)
    }

    fn resolve_targets(&self, explicit: Option<&str>) -> Result<HashSet<String>> {
        if let Some(explicit) = explicit {
            let mut targets = HashSet::new();
            for name in explicit.split(',').map(str::trim).filter(|name| !name.is_empty()) {
                if name == "all-linear" {
                    for module in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] {
                        targets.insert(module.to_string());
                    }
                } else {
                    targets.insert(name.to_string());
                }
            }
            if targets.is_empty() {
                return Err(RabidityError::training(
                    "--target-modules was provided but empty",
                ));
            }
            return Ok(targets);
        }
        let candidates = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ];
        let available: HashSet<&str> = self
            .layers
            .iter()
            .flat_map(|layer| {
                [
                    layer.self_attn.q_proj.module_name(),
                    layer.self_attn.k_proj.module_name(),
                    layer.self_attn.v_proj.module_name(),
                    layer.self_attn.o_proj.module_name(),
                    layer.mlp.gate_proj.module_name(),
                    layer.mlp.up_proj.module_name(),
                    layer.mlp.down_proj.module_name(),
                ]
            })
            .collect();
        let targets: HashSet<String> = candidates
            .iter()
            .filter(|candidate| available.contains(**candidate))
            .map(|candidate| candidate.to_string())
            .collect();
        if targets.is_empty() {
            return Err(RabidityError::training(
                "could not infer LoRA target modules; pass --target-modules explicitly",
            ));
        }
        Ok(targets)
    }

    pub fn lora_parameters(&self) -> Vec<(String, Var)> {
        let mut out = Vec::new();
        for layer in &self.layers {
            for linear in [
                &layer.self_attn.q_proj,
                &layer.self_attn.k_proj,
                &layer.self_attn.v_proj,
                &layer.self_attn.o_proj,
                &layer.mlp.gate_proj,
                &layer.mlp.up_proj,
                &layer.mlp.down_proj,
            ] {
                out.extend(linear.lora_vars());
            }
        }
        out
    }

    pub fn trainable_parameters(&self) -> usize {
        self.lora_parameters()
            .iter()
            .map(|(_, var)| var.elem_count())
            .sum()
    }

    pub fn has_lora(&self) -> bool {
        self.layers
            .iter()
            .any(|layer| layer.self_attn.q_proj.lora.is_some())
    }

    pub fn forward(
        &self,
        input_ids: &Tensor,
        cache: Option<&mut Vec<Option<(Tensor, Tensor)>>>,
        use_lora: bool,
        train: bool,
        padding: Option<&Tensor>,
    ) -> CResult<Tensor> {
        let (batch, seq_len) = input_ids.dims2()?;
        let ids = input_ids.flatten_all()?;
        let xs = self
            .embed_tokens
            .index_select(&ids, 0)?
            .reshape((batch, seq_len, self.config.hidden_size))?;
        let mut xs = xs;
        let mut cache = cache;
        for (index, layer) in self.layers.iter().enumerate() {
            let slot = match cache.as_deref_mut() {
                Some(cache) => Some(&mut cache[index]),
                None => None,
            };
            xs = layer.forward(
                &xs,
                train,
                use_lora,
                slot,
                padding,
                self.config.rms_norm_eps,
            )?;
        }
        let xs = rms_norm(&xs, &self.norm, self.config.rms_norm_eps)?;
        match &self.lm_head {
            Some(head) => xs.broadcast_matmul(&head.t()?),
            None => xs.broadcast_matmul(&self.embed_tokens.t()?),
        }
    }

    /// Sum log-probabilities for the non-masked completion tokens.
    pub fn sequence_logprob(
        &self,
        input_ids: &Tensor,
        labels: &Tensor,
        use_lora: bool,
        padding: Option<&Tensor>,
    ) -> CResult<Tensor> {
        let logits = self.forward(input_ids, None, use_lora, false, padding)?;
        let (batch, seq_len, vocab) = logits.dims3()?;
        if seq_len < 2 {
            return Ok(Tensor::zeros((batch,), F32, &self.device)?);
        }
        let shifted = logits.narrow(1, 0, seq_len - 1)?;
        let targets = labels.narrow(1, 1, seq_len - 1)?;
        let max = shifted.max_keepdim(D::Minus1)?;
        let exp = shifted.broadcast_sub(&max)?.exp()?;
        let sum = exp.sum_keepdim(D::Minus1)?;
        let log_sum = sum.log()?;
        let log_probs = shifted.broadcast_sub(&max)?.broadcast_sub(&log_sum)?;
        let flat_log = log_probs.reshape((batch * (seq_len - 1), vocab))?;
        let flat_targets = targets.reshape((batch * (seq_len - 1), 1))?;
        let valid = flat_targets.ne(-100i64)?.to_dtype(F32)?;
        let safe_targets = flat_targets.clamp(0i64, (vocab - 1) as i64)?;
        let picked = flat_log.gather(&safe_targets, 1)?.reshape((batch, seq_len - 1))?;
        let valid = valid.reshape((batch, seq_len - 1))?;
        // logits follow the model dtype; the mask is F32.
        picked.to_dtype(F32)?.mul(&valid)?.sum(1)
    }

    pub fn save_adapter(
        &self,
        output: &Path,
        base_model: &str,
        info: &AdapterInfo,
    ) -> Result<()> {
        ensure_dir(output)?;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for (name, var) in self.lora_parameters() {
            tensors.insert(
                format!("base_model.model.{name}"),
                var.as_tensor().to_device(&Device::Cpu)?.contiguous()?,
            );
        }
        if tensors.is_empty() {
            return Err(RabidityError::training("no LoRA parameters to save"));
        }
        let adapter_file = output.join("adapter_model.safetensors");
        super::backend::safetensors::save(&tensors, &adapter_file)?;
        let config = json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_model,
            "r": info.r,
            "lora_alpha": info.alpha,
            "lora_dropout": info.dropout,
            "target_modules": info.target_modules,
            "bias": "none",
            "fan_in_fan_out": false,
            "inference_mode": true,
            "use_rslora": false,
        });
        fs::write(
            output.join("adapter_config.json"),
            format!("{}\n", serde_json::to_string_pretty(&config)?),
        )
        .with_path(&output.join("adapter_config.json"))?;
        super::tokenizer::copy_tokenizer_files(&self.model_dir, output)?;
        crate::train::persist_chat_template(output)?;
        Ok(())
    }

    pub fn save_merged(&self, output: &Path) -> Result<()> {
        ensure_dir(output)?;
        // Collect only tensor metadata here.  The old implementation copied
        // every weight to CPU and held the whole model in a HashMap before
        // handing it to `safetensors::save`, which then serialised a second
        // full copy.  On a 7B bf16 model that is ~28 GB of host RAM and WSL
        // kills the VM.  Write the file tensor-by-tensor instead.
        let mut entries: Vec<SaveEntry<'_>> = Vec::new();
        push_save_tensor(
            &mut entries,
            "model.embed_tokens.weight".to_string(),
            &self.embed_tokens,
        )?;
        push_save_tensor(&mut entries, "model.norm.weight".to_string(), &self.norm)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let prefix = format!("model.layers.{index}");
            push_save_tensor(
                &mut entries,
                format!("{prefix}.input_layernorm.weight"),
                &layer.input_layernorm,
            )?;
            push_save_tensor(
                &mut entries,
                format!("{prefix}.post_attention_layernorm.weight"),
                &layer.post_attention_layernorm,
            )?;
            for (name, linear) in [
                ("self_attn.q_proj", &layer.self_attn.q_proj),
                ("self_attn.k_proj", &layer.self_attn.k_proj),
                ("self_attn.v_proj", &layer.self_attn.v_proj),
                ("self_attn.o_proj", &layer.self_attn.o_proj),
                ("mlp.gate_proj", &layer.mlp.gate_proj),
                ("mlp.up_proj", &layer.mlp.up_proj),
                ("mlp.down_proj", &layer.mlp.down_proj),
            ] {
                push_save_linear(
                    &mut entries,
                    format!("{prefix}.{name}.weight"),
                    linear,
                )?;
                if let Some(bias) = linear.bias() {
                    push_save_tensor(
                        &mut entries,
                        format!("{prefix}.{name}.bias"),
                        bias,
                    )?;
                }
            }
        }
        if let Some(head) = &self.lm_head {
            push_save_tensor(&mut entries, "lm_head.weight".to_string(), head)?;
        }
        write_safetensors_stream(&output.join("model.safetensors"), &entries)?;
        for file in ["config.json", "generation_config.json"] {
            let from = self.model_dir.join(file);
            if from.is_file() {
                fs::copy(&from, output.join(file)).with_path(output.join(file))?;
            }
        }
        if !output.join("config.json").is_file() {
            fs::write(
                output.join("config.json"),
                format!("{}\n", serde_json::to_string_pretty(&self.config_json)?),
            )
            .with_path(output.join("config.json"))?;
        }
        super::tokenizer::copy_tokenizer_files(&self.model_dir, output)?;
        crate::train::persist_chat_template(output)?;
        Ok(())
    }

    pub fn load_adapter(&mut self, adapter_ref: &str) -> Result<AdapterInfo> {
        let dir = resolve_model_dir(adapter_ref)?;
        let config_path = dir.join("adapter_config.json");
        if !config_path.is_file() {
            return Err(RabidityError::training(format!(
                "{} is not a PEFT adapter directory (missing adapter_config.json)",
                dir.display()
            )));
        }
        let config = read_json(&config_path)?;
        let r = as_usize(config.get("r")).unwrap_or(16);
        let alpha = as_usize(config.get("lora_alpha")).unwrap_or((r * 2) as usize);
        let dropout = as_f64(config.get("lora_dropout")).unwrap_or(0.0);
        let use_rslora = as_bool(config.get("use_rslora")).unwrap_or(false);
        let target_modules = match config.get("target_modules") {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|item| item.as_str().map(ToString::to_string))
                .collect::<Vec<_>>(),
            Some(Value::String(text)) => text
                .split(',')
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(ToString::to_string)
                .collect(),
            _ => Vec::new(),
        };
        if target_modules.is_empty() {
            return Err(RabidityError::training(format!(
                "{}: adapter_config.json has no target_modules",
                dir.display()
            )));
        }
        if !self.has_lora() {
            let mut spec = LoraSpec::new(
                r,
                alpha,
                dropout,
                Some(target_modules.join(",")),
            );
            spec.use_rslora = use_rslora;
            self.add_lora(&spec)?;
        } else {
            for layer in self.layers.iter_mut() {
                for linear in [
                    &mut layer.self_attn.q_proj,
                    &mut layer.self_attn.k_proj,
                    &mut layer.self_attn.v_proj,
                    &mut layer.self_attn.o_proj,
                    &mut layer.mlp.gate_proj,
                    &mut layer.mlp.up_proj,
                    &mut layer.mlp.down_proj,
                ] {
                    if let Some(lora) = &mut linear.lora {
                        lora.scale = if use_rslora {
                            alpha as f64 / (r as f64).sqrt()
                        } else {
                            alpha as f64 / r as f64
                        };
                        lora.dropout = dropout;
                    }
                }
            }
        }

        let adapter_file = dir.join("adapter_model.safetensors");
        if !adapter_file.is_file() {
            return Err(RabidityError::training(format!(
                "{} has no adapter_model.safetensors",
                adapter_file.display()
            )));
        }
        // SAFETY: read-only mmap held for the duration of this function.
        let mmap = unsafe { MmapedSafetensors::new(&adapter_file)? };
        let names: HashSet<String> = mmap
            .tensors()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        let mut loaded = 0usize;
        for layer in self.layers.iter_mut() {
            for linear in [
                &mut layer.self_attn.q_proj,
                &mut layer.self_attn.k_proj,
                &mut layer.self_attn.v_proj,
                &mut layer.self_attn.o_proj,
                &mut layer.mlp.gate_proj,
                &mut layer.mlp.up_proj,
                &mut layer.mlp.down_proj,
            ] {
                let Some(lora) = &mut linear.lora else {
                    continue;
                };
                let Some(a_name) = find_adapter_tensor(&names, &linear.path, "lora_A") else {
                    continue;
                };
                let Some(b_name) = find_adapter_tensor(&names, &linear.path, "lora_B") else {
                    continue;
                };
                let a = mmap.load(&a_name, &self.device)?.to_dtype(F32)?;
                let b = mmap.load(&b_name, &self.device)?.to_dtype(F32)?;
                if a.dims() != lora.a.dims() || b.dims() != lora.b.dims() {
                    return Err(RabidityError::training(format!(
                        "adapter tensor shapes for {} do not match r={}: A {:?}, B {:?}",
                        linear.path,
                        r,
                        a.dims(),
                        b.dims()
                    )));
                }
                lora.a.set(&a)?;
                lora.b.set(&b)?;
                loaded += 1;
            }
        }
        if loaded == 0 {
            return Err(RabidityError::training(format!(
                "{} contains no LoRA tensors matching this model",
                adapter_file.display()
            )));
        }
        Ok(AdapterInfo {
            r,
            alpha,
            dropout,
            target_modules,
            base_model: config
                .get("base_model_name_or_path")
                .and_then(|value| value.as_str())
                .unwrap_or("")
                .to_string(),
        })
    }
}

fn normalize_adapter_key(key: &str) -> &str {
    key.strip_prefix("base_model.model.")
        .or_else(|| key.strip_prefix("base_model."))
        .unwrap_or(key)
}

fn find_adapter_tensor(
    names: &HashSet<String>,
    path: &str,
    suffix: &str,
) -> Option<String> {
    let direct = format!("{path}.{suffix}.weight");
    for name in names {
        let normalized = normalize_adapter_key(name);
        if normalized == direct
            || normalized.ends_with(&format!(".{direct}"))
            || normalized.starts_with(&format!("{direct}."))
            || normalized.contains(&format!("{direct}."))
        {
            return Some(name.clone());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Hugging Face downloads
// ---------------------------------------------------------------------------

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(path)
}

pub fn resolve_model_dir(reference: &str) -> Result<PathBuf> {
    let local = expand_tilde(reference);
    if local.is_dir() {
        return Ok(local);
    }
    if local.is_file() {
        return Err(RabidityError::training(format!(
            "{} is a file; pass a model directory or a Hugging Face repo id",
            local.display()
        )));
    }
    download_snapshot(reference)
}

fn cache_root() -> PathBuf {
    if let Ok(value) = std::env::var("RABIDITY_HOME") {
        return PathBuf::from(value).join("models");
    }
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from(".cache"))
        .join("rabidity")
        .join("models")
}

fn sanitize_repo(repo: &str) -> String {
    repo.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

fn curl_available() -> bool {
    which::which("curl").is_ok()
}

fn download_file(url: &str, target: &Path) -> Result<()> {
    if target.is_file() {
        return Ok(());
    }
    if !curl_available() {
        return Err(RabidityError::training(
            "downloading Hugging Face models needs `curl` on PATH",
        ));
    }
    if let Some(parent) = target.parent() {
        ensure_dir(parent)?;
    }
    let mut command = Command::new("curl");
    command
        .arg("-L")
        .arg("--fail")
        .arg("--retry")
        .arg("3")
        .arg("-o")
        .arg(target)
        .arg(url);
    if let Ok(token) = std::env::var("HF_TOKEN") {
        command
            .arg("-H")
            .arg(format!("Authorization: Bearer {token}"));
    } else if let Ok(token) = std::env::var("HUGGING_FACE_HUB_TOKEN") {
        command
            .arg("-H")
            .arg(format!("Authorization: Bearer {token}"));
    }
    let output = command.output().with_path(target)?;
    if !output.status.success() {
        let _ = fs::remove_file(target);
        return Err(RabidityError::training(format!(
            "download failed for {}: {}",
            url,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(())
}

fn download_snapshot(reference: &str) -> Result<PathBuf> {
    let repo = reference.trim_end_matches('/');
    if !repo.contains('/') || repo.starts_with('.') || repo.starts_with('/') {
        return Err(RabidityError::training(format!(
            "model {reference:?} does not exist locally and is not a Hugging Face repo id (owner/name)"
        )));
    }
    let target_dir = cache_root().join(sanitize_repo(repo));
    if target_dir.join("config.json").is_file() {
        return Ok(target_dir);
    }
    ensure_dir(&target_dir)?;
    let api = format!("https://huggingface.co/api/models/{repo}");
    let api_file = target_dir.join(".api.json");
    download_file(&api, &api_file)?;
    let value: Value = read_json(&api_file)?;
    let siblings = value
        .get("siblings")
        .and_then(|value| value.as_array())
        .cloned()
        .unwrap_or_default();
    let mut wanted = Vec::new();
    for sibling in siblings {
        let Some(name) = sibling.get("rfilename").and_then(|value| value.as_str()) else {
            continue;
        };
        let keep = name == "config.json"
            || name == "generation_config.json"
            || name == "tokenizer.json"
            || name == "tokenizer_config.json"
            || name == "special_tokens_map.json"
            || name == "chat_template.jinja"
            || name == "added_tokens.json"
            || name == "vocab.json"
            || name == "merges.txt"
            || name == "tokenizer.model"
            || name.ends_with(".safetensors")
            || name.ends_with(".safetensors.index.json");
        if keep {
            wanted.push(name.to_string());
        }
    }
    if wanted.is_empty() {
        return Err(RabidityError::training(format!(
            "Hugging Face model {repo} exposes no files we can use"
        )));
    }
    for name in wanted {
        let url = format!("https://huggingface.co/{repo}/resolve/main/{name}");
        download_file(&url, &target_dir.join(&name))?;
    }
    let _ = fs::remove_file(api_file);
    Ok(target_dir)
}
