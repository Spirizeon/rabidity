//! Training loops on Candle: LoRA SFT with completion-only loss (AdamW,
//! warmup + cosine schedule, gradient clipping/accumulation) and DPO
//! preference tuning.
//!
//! Loss is computed on completion / assistant tokens only; prompt tokens are
//! masked with -100.  Base weights are frozen: only the LoRA `A`/`B` matrices
//! are trainable.  The base branch is detached in `Linear::forward`, so no
//! full-weight gradients are allocated.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde_json::{json, Map, Value};

use crate::data::Example;
use crate::devices::requested_device;
use crate::error::{IoContext, RabidityError, Result};
use crate::ml::backend::{DType, Device, Tensor, Var, D};
use crate::ml::model::{AdapterInfo, CausalLM, LoraSpec};
use crate::ml::tokenizer::{ChatTokenizer, EncodedExample};
use crate::train::{PreferenceOptions, TrainingOptions};

const F32: DType = DType::F32;
const IGNORE_INDEX: i64 = -100;

// ---------------------------------------------------------------------------
// Device / dtype selection
// ---------------------------------------------------------------------------

pub fn describe_device(device: &Device) -> &'static str {
    if device.is_cuda() {
        "cuda"
    } else if device.is_metal() {
        "metal"
    } else if device.is_cpu() {
        "cpu"
    } else {
        "rocm"
    }
}

/// Open the device named by `--device`, `RABIDITY_DEVICE`, or `auto`.
pub fn select_device(requested: Option<&str>) -> Result<Device> {
    let (name, _source) = requested_device(requested);
    select_named_device(&name)
}

/// Open one device by name.  `auto` prefers CUDA, then Metal, then CPU, so a
/// CPU-only host keeps working with no flags.
pub fn select_named_device(name: &str) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "cuda" | "gpu" => Device::new_cuda(0).map_err(|error| {
            RabidityError::training(format!(
                "could not open CUDA device: {error} (rebuild with --features cuda; check the \
                 NVIDIA driver and CUDA_VISIBLE_DEVICES)"
            ))
        }),
        "rocm" | "hip" | "amd" => open_rocm(),
        "mps" | "metal" => {
            #[cfg(feature = "metal")]
            {
                return Device::new_metal(0).map_err(|error| {
                    RabidityError::training(format!("could not open Metal device: {error}"))
                });
            }
            #[cfg(not(feature = "metal"))]
            {
                Err(RabidityError::training(
                    "MPS/Metal requires the `metal` cargo feature; rebuild with --features metal",
                ))
            }
        }
        "auto" | "" | "auto_cuda" => auto_device(),
        other => Err(RabidityError::training(format!(
            "unsupported device {other:?}; use cpu, cuda, rocm, mps, or auto"
        ))),
    }
}

#[cfg(feature = "rocm")]
fn open_rocm() -> Result<Device> {
    Device::new_rocm(0)
        .map_err(|error| RabidityError::training(format!("could not open ROCm device: {error}")))
}

#[cfg(not(feature = "rocm"))]
fn open_rocm() -> Result<Device> {
    Err(RabidityError::training(
        "ROCm support requires the `rocm` cargo feature; rebuild with --features rocm",
    ))
}

#[cfg(feature = "rocm")]
fn auto_device() -> Result<Device> {
    if crate::ml::backend::utils::rocm_is_available() {
        return open_rocm();
    }
    Ok(Device::Cpu)
}

#[cfg(not(feature = "rocm"))]
fn auto_device() -> Result<Device> {
    // `cuda_if_available` answers `Ok(Cpu)` (or an error) when the build or the
    // driver cannot provide CUDA, which is exactly the CPU fallback we want.
    if let Ok(device) = Device::cuda_if_available(0) {
        if !device.is_cpu() {
            return Ok(device);
        }
    }
    // Metal is never returned by `cuda_if_available`, so a macOS build with
    // `--features metal` used to need `--device mps` to reach the GPU at all.
    #[cfg(feature = "metal")]
    {
        if let Ok(device) = Device::new_metal(0) {
            return Ok(device);
        }
    }
    Ok(Device::Cpu)
}

/// Short name for a dtype, for log lines and JSON reports.
pub fn describe_dtype(dtype: DType) -> String {
    format!("{dtype:?}").to_lowercase()
}

pub fn select_dtype(device: &Device, bf16: bool, fp16: bool) -> DType {
    if !device.is_cpu() && bf16 {
        DType::BF16
    } else if !device.is_cpu() && fp16 {
        DType::F16
    } else {
        F32
    }
}

// ---------------------------------------------------------------------------
// Batching
// ---------------------------------------------------------------------------

fn pad_batch(
    encoded: &[EncodedExample],
    pad_token: u32,
    device: &Device,
) -> Result<(Tensor, Tensor, Tensor, usize)> {
    let width = encoded.iter().map(|example| example.input_ids.len()).max().unwrap_or(0).max(1);
    let batch = encoded.len();
    let mut ids = vec![pad_token as i64; batch * width];
    let mut mask = vec![0f32; batch * width];
    let mut labels = vec![IGNORE_INDEX; batch * width];
    for (row, example) in encoded.iter().enumerate() {
        for (column, id) in example.input_ids.iter().enumerate() {
            ids[row * width + column] = *id as i64;
            mask[row * width + column] = 1.0;
            labels[row * width + column] = example.labels[column];
        }
    }
    let input_ids = Tensor::from_vec(ids, (batch, width), device)?;
    let attention_mask = Tensor::from_vec(mask, (batch, width), device)?;
    let labels = Tensor::from_vec(labels, (batch, width), device)?;
    Ok((input_ids, attention_mask, labels, width))
}

// ---------------------------------------------------------------------------
// Loss
// ---------------------------------------------------------------------------

fn log_softmax_last(xs: &Tensor) -> std::result::Result<Tensor, crate::ml::backend::Error> {
    let max = xs.max_keepdim(D::Minus1)?;
    let exp = xs.broadcast_sub(&max)?.exp()?;
    let log_sum = exp.sum_keepdim(D::Minus1)?.log()?;
    xs.broadcast_sub(&max)?.broadcast_sub(&log_sum)
}

/// Token-mean cross entropy on shifted labels, ignoring -100.
fn completion_loss(
    logits: &Tensor,
    labels: &Tensor,
) -> std::result::Result<Tensor, crate::ml::backend::Error> {
    let (batch, seq_len, vocab) = logits.dims3()?;
    let seq_len = seq_len.max(1);
    if seq_len < 2 {
        // No token can predict a successor; return a zero that still depends
        // on the parameters so `backward` succeeds.
        return Ok(logits.sum_all()?.affine(0.0, 0.0)?);
    }
    let shifted_logits = logits
        .narrow(1, 0, seq_len - 1)?
        .contiguous()?
        .to_dtype(F32)?
        .reshape((batch * (seq_len - 1), vocab))?;
    let shifted_targets = labels
        .narrow(1, 1, seq_len - 1)?
        .contiguous()?
        .reshape((batch * (seq_len - 1), 1))?;
    let log_probs = log_softmax_last(&shifted_logits)?;
    let valid = shifted_targets.ne(IGNORE_INDEX)?.to_dtype(F32)?;
    let safe_targets = shifted_targets.clamp(0i64, vocab as i64 - 1)?;
    let picked = log_probs.gather(&safe_targets, 1)?;
    let n_valid = valid.sum_all()?.to_scalar::<f32>()?.max(1.0);
    picked.neg()?.broadcast_mul(&valid)?.sum_all()?.affine(1.0 / n_valid as f64, 0.0)
}

// ---------------------------------------------------------------------------
// AdamW
// ---------------------------------------------------------------------------

struct AdamW {
    params: Vec<(String, Var)>,
    m: Vec<Tensor>,
    v: Vec<Tensor>,
    t: u64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
}

impl AdamW {
    fn new(params: Vec<(String, Var)>, _lr: f64) -> std::result::Result<Self, crate::ml::backend::Error> {
        let mut m = Vec::with_capacity(params.len());
        let mut v = Vec::with_capacity(params.len());
        for (_, var) in &params {
            m.push(var.as_tensor().zeros_like()?);
            v.push(var.as_tensor().zeros_like()?);
        }
        Ok(Self {
            params,
            m,
            v,
            t: 0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
        })
    }

    fn len(&self) -> usize {
        self.params.len()
    }

    /// One optimizer step. `grads[i]` is the (already scaled & clipped) grad
    /// for param i, or `None`.
    fn step(
        &mut self,
        grads: &[Option<Tensor>],
        lr: f64,
    ) -> std::result::Result<(), crate::ml::backend::Error> {
        self.t += 1;
        let t = self.t as f64;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        for (index, (_, var)) in self.params.iter().enumerate() {
            let Some(grad) = &grads[index] else { continue };
            let param = var.as_tensor().to_dtype(F32)?;
            let grad = grad.to_dtype(F32)?;
            // m = b1*m + (1-b1)*g ; v = b2*v + (1-b2)*g^2
            let m_prev = self.m[index].clone();
            let m_new = m_prev.affine(self.beta1, 0.0)?.add(&grad.affine(1.0 - self.beta1, 0.0)?)?;
            let v_prev = self.v[index].clone();
            let v_new = v_prev.affine(self.beta2, 0.0)?.add(&grad.sqr()?.affine(1.0 - self.beta2, 0.0)?)?;
            self.m[index] = m_new.clone();
            self.v[index] = v_new.clone();
            let m_hat = m_new.affine(1.0 / bc1, 0.0)?;
            let v_hat = v_new.affine(1.0 / bc2, 0.0)?;
            // update = lr * m_hat / (sqrt(v_hat) + eps); decoupled weight decay
            let denom = v_hat.sqrt()?.affine(1.0, self.eps)?;
            let update = m_hat.broadcast_div(&denom)?.affine(lr, 0.0)?;
            let decayed = param.affine(1.0 - lr * self.weight_decay, 0.0)?;
            let new_param = decayed.sub(&update)?;
            var.set(&new_param)?;
        }
        Ok(())
    }
}

fn global_clip(
    grads: &mut [Option<Tensor>],
    max_norm: f64,
) -> std::result::Result<(), crate::ml::backend::Error> {
    if max_norm <= 0.0 {
        return Ok(());
    }
    let mut total_sq = 0f32;
    for grad in grads.iter().flatten() {
        total_sq += grad.sqr()?.sum_all()?.to_scalar::<f32>()?;
    }
    let norm = total_sq.sqrt();
    let clip_coef = (max_norm / (norm as f64 + 1e-6)).min(1.0);
    if clip_coef < 1.0 {
        for grad in grads.iter_mut().flatten() {
            *grad = grad.affine(clip_coef, 0.0)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// LR schedule: linear warmup + cosine decay
// ---------------------------------------------------------------------------

fn lr_at(step: usize, total_steps: usize, warmup_steps: usize, base_lr: f64) -> f64 {
    if total_steps == 0 {
        return base_lr;
    }
    if warmup_steps > 0 && step < warmup_steps {
        return base_lr * (step as f64 + 1.0) / warmup_steps as f64;
    }
    let progress = (step - warmup_steps.min(step)) as f64 / (total_steps.saturating_sub(warmup_steps).max(1)) as f64;
    let progress = progress.clamp(0.0, 1.0);
    let min_lr = base_lr * 0.0; // HF cosine decays to ~0
    min_lr + (base_lr - min_lr) * 0.5 * (1.0 + (std::f64::consts::PI * progress).cos())
}

// ---------------------------------------------------------------------------
// SFT
// ---------------------------------------------------------------------------

fn target_modules(params: &[(String, Var)]) -> Vec<String> {
    let mut set = std::collections::BTreeSet::new();
    for (name, _) in params {
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() >= 2 {
            set.insert(parts[parts.len() - 2].to_string());
        }
    }
    set.into_iter().collect()
}

fn resolve_model_and_tokenizer(options_model: &str) -> Result<(PathBuf, PathBuf)> {
    let model_dir = crate::ml::model::resolve_model_dir(options_model)?;
    Ok((model_dir.clone(), model_dir))
}

pub fn train_sft(
    options: &TrainingOptions,
    train_examples: &[Example],
    _eval_examples: &[Example],
) -> Result<Value> {
    options.validate()?;
    if train_examples.is_empty() {
        return Err(RabidityError::training("no training examples"));
    }
    if let Some(quantization) = &options.quantization {
        if !matches!(quantization.as_str(), "none" | "") {
            return Err(RabidityError::training(format!(
                "quantization {quantization:?} is not supported by the Rust backend; use --quantization none"
            )));
        }
    }

    let (request, source) = requested_device(options.device.as_deref());
    let device = select_named_device(&request)?;
    let dtype = select_dtype(&device, options.bf16, options.fp16);
    eprintln!(
        "[rabidity] training device: {} {} (request {request} via {})",
        describe_device(&device),
        describe_dtype(dtype),
        source.as_str()
    );
    let _ = device.set_seed(options.seed);

    let (model_dir, tokenizer_dir) = resolve_model_and_tokenizer(&options.model)?;
    let mut tokenizer = ChatTokenizer::load(&tokenizer_dir)?;
    let template_text = match &options.chat_template_file {
        Some(path) => {
            let path = expand_tilde(path);
            if !path.is_file() {
                return Err(RabidityError::training(format!(
                    "chat template file does not exist: {}",
                    path.display()
                )));
            }
            let text = fs::read_to_string(&path).with_path(&path)?;
            tokenizer.set_template(text.clone());
            Some(text)
        }
        None => None,
    };
    let pad_token = tokenizer.pad_token.or(tokenizer.eos_token).unwrap_or(0);

    let mut model = CausalLM::load_dir(&model_dir, &device, dtype)?;
    let adapter = match &options.adapter {
        Some(adapter) => {
            let info = model.load_adapter(adapter)?;
            info
        }
        None => {
            let spec = LoraSpec::new(
                options.lora_r,
                options.lora_alpha,
                options.lora_dropout,
                options.target_modules.clone(),
            );
            model.add_lora(&spec)?;
            AdapterInfo {
                r: options.lora_r,
                alpha: options.lora_alpha,
                dropout: options.lora_dropout,
                target_modules: Vec::new(),
                base_model: options.model.clone(),
            }
        }
    };

    // Encode dataset.
    let mut encoded: Vec<EncodedExample> = Vec::with_capacity(train_examples.len());
    for example in train_examples {
        encoded.push(encode_example(&tokenizer, example, options.max_length, options.chat_template)?);
    }

    let params = model.lora_parameters();
    if params.is_empty() {
        return Err(RabidityError::training("no trainable LoRA parameters"));
    }
    let target_list = {
        let listed = target_modules(&params);
        if !listed.is_empty() {
            listed
        } else {
            adapter.target_modules.clone()
        }
    };

    let batch_size = options.batch_size.max(1);
    let grad_accum = options.grad_accum.max(1);
    let effective = batch_size * grad_accum;
    let steps_per_epoch = (train_examples.len() + effective - 1) / effective;
    let epochs = options.epochs.ceil().max(1.0) as usize;
    let total_steps = (steps_per_epoch * epochs).max(1);
    let warmup_steps = (options.warmup_ratio * total_steps as f64).ceil() as usize;
    let base_lr = options.learning_rate;

    let mut optimizer = AdamW::new(params.clone(), base_lr)
        .map_err(|error| RabidityError::training(error.to_string()))?;
    let mut acc: Vec<Option<Tensor>> = vec![None; optimizer.len()];
    let mut rng = StdRng::seed_from_u64(options.seed);

    let mut global_step = 0usize;
    let mut micro_in_step = 0usize;
    let mut loss_sum = 0f32;
    let mut loss_count = 0usize;
    let mut last_loss = 0f32;

    for _epoch in 0..epochs {
        let mut order: Vec<usize> = (0..encoded.len()).collect();
        order.shuffle(&mut rng);
        for chunk in order.chunks(batch_size) {
            let batch: Vec<EncodedExample> = chunk.iter().map(|i| encoded[*i].clone()).collect();
            let (input_ids, attention_mask, labels, _) = pad_batch(&batch, pad_token, &device)?;
            let logits = model
                .forward(&input_ids, None, true, true, Some(&attention_mask))
                .map_err(|error| RabidityError::training(error.to_string()))?;
            let loss = completion_loss(&logits, &labels)
                .map_err(|error| RabidityError::training(error.to_string()))?;
            let loss_value = loss.to_scalar::<f32>().unwrap_or(0.0);
            last_loss = loss_value;
            loss_sum += loss_value;
            loss_count += 1;

            // Scale by 1/grad_accum for accumulation.
            let scaled = loss.affine(1.0 / grad_accum as f64, 0.0)
                .map_err(|error| RabidityError::training(error.to_string()))?;
            let grads = scaled.backward()
                .map_err(|error| RabidityError::training(error.to_string()))?;
            let params_now = model.lora_parameters();
            for (index, (_, var)) in params_now.iter().enumerate() {
                if let Some(grad) = grads.get(var.as_tensor()) {
                    let grad = grad.to_dtype(F32)
                        .map_err(|error| RabidityError::training(error.to_string()))?;
                    acc[index] = Some(match &acc[index] {
                        None => grad.clone(),
                        Some(prev) => prev.add(&grad)
                            .map_err(|error| RabidityError::training(error.to_string()))?,
                    });
                }
            }

            micro_in_step += 1;
            if micro_in_step % grad_accum == 0 {
                global_clip(&mut acc, options.max_grad_norm)
                    .map_err(|error| RabidityError::training(error.to_string()))?;
                let lr = lr_at(global_step, total_steps, warmup_steps, base_lr);
                optimizer.step(&acc, lr).map_err(|error| RabidityError::training(error.to_string()))?;
                acc = vec![None; optimizer.len()];
                global_step += 1;
                if options.logging_steps > 0 && global_step % options.logging_steps == 0 {
                    // no logging sink in the Rust backend; metrics returned at end
                }
            }
        }
    }
    // Flush a trailing partial accumulation window.
    if micro_in_step % grad_accum != 0 {
        let lr = lr_at(global_step, total_steps, warmup_steps, base_lr);
        global_clip(&mut acc, options.max_grad_norm).map_err(|e| RabidityError::training(e.to_string()))?;
        optimizer.step(&acc, lr).map_err(|e| RabidityError::training(e.to_string()))?;
        global_step += 1;
    }

    let output = &options.output;
    fs::create_dir_all(output).with_path(output)?;
    let info = AdapterInfo {
        r: adapter.r.max(1),
        alpha: adapter.alpha.max(1),
        dropout: options.lora_dropout,
        target_modules: target_list.clone(),
        base_model: options.model.clone(),
    };
    model.save_adapter(output, &options.model, &info)?;

    // chat template persistence
    if let Some(template) = &template_text {
        crate::train::install_chat_template(output, template)?;
    } else {
        crate::train::persist_chat_template(output)?;
    }

    let mut merged_path: Option<String> = None;
    if options.save_merged {
        let merged_dir = output.join("merged");
        fs::create_dir_all(&merged_dir).with_path(&merged_dir)?;
        model.save_merged(&merged_dir)?;
        if let Some(template) = &template_text {
            crate::train::install_chat_template(&merged_dir, template)?;
        } else {
            crate::train::persist_chat_template(&merged_dir)?;
        }
        merged_path = Some(merged_dir.to_string_lossy().to_string());
    }

    let mean_loss = if loss_count > 0 { loss_sum / loss_count as f32 } else { last_loss };
    let metrics = json!({
        "train_loss": mean_loss,
        "train_runtime_steps": global_step,
        "global_steps": global_step,
        "total_steps": total_steps,
        "trainable_parameters": model.trainable_parameters(),
    });
    let summary = json!({
        "model": options.model,
        "adapter": output.to_string_lossy(),
        "merged_model": merged_path,
        "train_examples": train_examples.len(),
        "eval_examples": _eval_examples.len(),
        "metrics": metrics,
    });
    fs::write(
        output.join("training_summary.json"),
        format!("{}\n", serde_json::to_string_pretty(&summary)?),
    )
    .with_path(&output.join("training_summary.json"))?;
    Ok(summary)
}

fn encode_example(
    tokenizer: &ChatTokenizer,
    example: &Example,
    max_length: usize,
    chat_template: bool,
) -> Result<EncodedExample> {
    if let Some(messages) = &example.messages {
        let tools = example.tools.as_deref();
        return tokenizer.encode_chat_example(messages, tools, max_length);
    }
    tokenizer.encode_example(&example.prompt, &example.completion, max_length, chat_template)
}

fn expand_tilde(path: &Path) -> PathBuf {
    if let Some(text) = path.to_str() {
        if let Some(rest) = text.strip_prefix("~/") {
            if let Some(home) = dirs::home_dir() {
                return home.join(rest);
            }
        }
    }
    path.to_path_buf()
}

// ---------------------------------------------------------------------------
// DPO preference training
// ---------------------------------------------------------------------------

struct EncodedPair {
    chosen: EncodedExample,
    rejected: EncodedExample,
}

fn softplus(x: &Tensor) -> std::result::Result<Tensor, crate::ml::backend::Error> {
    // log(1 + exp(x)); numerically guard large positive.
    x.exp()?.affine(1.0, 1.0)?.log()
}

pub fn train_preference(
    options: &PreferenceOptions,
    pairs: &[BTreeMap<String, String>],
    info: Map<String, Value>,
) -> Result<Value> {
    options.validate()?;
    if pairs.is_empty() {
        return Err(RabidityError::training("no preference pairs"));
    }

    let (request, source) = requested_device(options.device.as_deref());
    let device = select_named_device(&request)?;
    let dtype = select_dtype(&device, options.bf16, false);
    eprintln!(
        "[rabidity] preference device: {} {} (request {request} via {})",
        describe_device(&device),
        describe_dtype(dtype),
        source.as_str()
    );
    let _ = device.set_seed(options.seed);

    let model_dir = crate::ml::model::resolve_model_dir(&options.model)?;
    let tokenizer = ChatTokenizer::load(&model_dir)?;
    let pad_token = tokenizer.pad_token.or(tokenizer.eos_token).unwrap_or(0);

    let mut model = CausalLM::load_dir(&model_dir, &device, dtype)?;
    let (r, alpha, dropout, adapter_targets) = match &options.adapter {
        Some(adapter) => {
            let info = model.load_adapter(adapter)?;
            (info.r, info.alpha, info.dropout, info.target_modules)
        }
        None => {
            let spec = LoraSpec::new(options.lora_r, options.lora_alpha, options.lora_dropout, None);
            model.add_lora(&spec)?;
            (
                options.lora_r,
                options.lora_alpha,
                options.lora_dropout,
                Vec::new(),
            )
        }
    };

    let mut encoded_pairs = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let prompt = pair.get("prompt").cloned().unwrap_or_default();
        let chosen = pair.get("chosen").cloned().unwrap_or_default();
        let rejected = pair.get("rejected").cloned().unwrap_or_default();
        let chosen_enc = encode_pair(&tokenizer, &prompt, &chosen, options, pad_token)?;
        let rejected_enc = encode_pair(&tokenizer, &prompt, &rejected, options, pad_token)?;
        encoded_pairs.push(EncodedPair { chosen: chosen_enc, rejected: rejected_enc });
    }

    let params = model.lora_parameters();
    let mut optimizer = AdamW::new(params.clone(), options.learning_rate)
        .map_err(|error| RabidityError::training(error.to_string()))?;
    let grad_accum = options.grad_accum.max(1);
    let batch_size = options.batch_size.max(1);
    let steps_per_epoch = (encoded_pairs.len() + batch_size * grad_accum - 1) / (batch_size * grad_accum);
    let epochs = options.epochs.ceil().max(1.0) as usize;
    let total_steps = (steps_per_epoch * epochs).max(1);
    let base_lr = options.learning_rate;
    let beta = options.beta;

    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut acc: Vec<Option<Tensor>> = vec![None; optimizer.len()];
    let mut micro_in_step = 0usize;
    let mut global_step = 0usize;
    let mut loss_sum = 0f32;
    let mut loss_count = 0usize;

    for _epoch in 0..epochs {
        let mut order: Vec<usize> = (0..encoded_pairs.len()).collect();
        order.shuffle(&mut rng);
        for &index in &order {
            let pair = &encoded_pairs[index];
            let loss = dpo_loss(&model, pair, &tokenizer, pad_token, &device, beta, &options.loss_type)
                .map_err(|error| RabidityError::training(error.to_string()))?;
            let value = loss.to_scalar::<f32>().unwrap_or(0.0);
            loss_sum += value;
            loss_count += 1;
            let scaled = loss.affine(1.0 / grad_accum as f64, 0.0)
                .map_err(|error| RabidityError::training(error.to_string()))?;
            let grads = scaled.backward().map_err(|error| RabidityError::training(error.to_string()))?;
            let params_now = model.lora_parameters();
            for (i, (_, var)) in params_now.iter().enumerate() {
                if let Some(grad) = grads.get(var.as_tensor()) {
                    let grad = grad.to_dtype(F32).map_err(|e| RabidityError::training(e.to_string()))?;
                    acc[i] = Some(match &acc[i] {
                        None => grad.clone(),
                        Some(prev) => prev.add(&grad).map_err(|e| RabidityError::training(e.to_string()))?,
                    });
                }
            }
            micro_in_step += 1;
            if micro_in_step % grad_accum == 0 {
                let lr = lr_at(global_step, total_steps, 0, base_lr);
                global_clip(&mut acc, 1.0).map_err(|e| RabidityError::training(e.to_string()))?;
                optimizer.step(&acc, lr).map_err(|e| RabidityError::training(e.to_string()))?;
                acc = vec![None; optimizer.len()];
                global_step += 1;
            }
        }
    }
    if micro_in_step % grad_accum != 0 {
        let lr = lr_at(global_step, total_steps, 0, base_lr);
        global_clip(&mut acc, 1.0).map_err(|e| RabidityError::training(e.to_string()))?;
        optimizer.step(&acc, lr).map_err(|e| RabidityError::training(e.to_string()))?;
        global_step += 1;
    }

    let output = &options.output;
    fs::create_dir_all(output).with_path(output)?;
    let mut target_list = target_modules(&params);
    if target_list.is_empty() {
        target_list = adapter_targets;
    }
    let adapter_info = AdapterInfo {
        r,
        alpha,
        dropout,
        target_modules: target_list,
        base_model: options.model.clone(),
    };
    model.save_adapter(output, &options.model, &adapter_info)?;
    crate::train::persist_chat_template(output)?;

    let metrics = json!({
        "train_loss": if loss_count > 0 { loss_sum / loss_count as f32 } else { 0.0 },
        "global_steps": global_step,
    });
    let mut summary_map = info;
    summary_map.insert("device".into(), Value::String(describe_device(&device).to_string()));
    summary_map.insert("dtype".into(), Value::String(describe_dtype(dtype)));
    summary_map.insert("metrics".into(), metrics.clone());
    summary_map.insert("adapter".into(), Value::String(output.to_string_lossy().to_string()));
    let summary = Value::Object(summary_map);
    fs::write(
        output.join("training_summary.json"),
        format!("{}\n", serde_json::to_string_pretty(&summary)?),
    )
    .with_path(&output.join("training_summary.json"))?;
    Ok(summary)
}

fn encode_pair(
    tokenizer: &ChatTokenizer,
    prompt: &str,
    completion: &str,
    options: &PreferenceOptions,
    _pad_token: u32,
) -> Result<EncodedExample> {
    // render chat template for the prompt; completion appended raw.
    let prompt_text = tokenizer.render_prompt(prompt)?;
    let mut prompt_ids = tokenizer.encode(&prompt_text, false)?;
    if prompt_ids.len() > options.max_prompt_length {
        prompt_ids = prompt_ids[prompt_ids.len() - options.max_prompt_length..].to_vec();
    }
    let completion_ids = tokenizer.encode(completion, false)?;
    let bos = tokenizer.bos_token.into_iter().collect::<Vec<_>>();
    let eos = tokenizer.eos_token.into_iter().collect::<Vec<_>>();
    let max_length = options.max_length;
    let mut completion_ids = completion_ids;
    if bos.len() + prompt_ids.len() + completion_ids.len() + eos.len() > max_length {
        let completion_budget = max_length.saturating_sub(bos.len() + eos.len() + prompt_ids.len());
        if completion_budget < 1 {
            // drop prompt tokens from the front to make room
            let room = max_length.saturating_sub(bos.len() + eos.len() + 1);
            prompt_ids = if prompt_ids.len() > room { prompt_ids[prompt_ids.len() - room..].to_vec() } else { prompt_ids };
            completion_ids.truncate(max_length.saturating_sub(bos.len() + eos.len() + prompt_ids.len()));
        } else {
            completion_ids.truncate(completion_budget);
        }
    }
    let mut input_ids = Vec::new();
    input_ids.extend(&bos);
    input_ids.extend(&prompt_ids);
    input_ids.extend(&completion_ids);
    input_ids.extend(&eos);
    let mut labels = vec![IGNORE_INDEX; bos.len() + prompt_ids.len()];
    labels.extend(completion_ids.iter().map(|id| *id as i64));
    labels.extend(eos.iter().map(|id| *id as i64));
    let attention_mask = vec![1u32; input_ids.len()];
    Ok(EncodedExample { input_ids, labels, attention_mask })
}

fn sequence_logprob(
    model: &CausalLM,
    example: &EncodedExample,
    pad_token: u32,
    device: &Device,
    use_lora: bool,
) -> std::result::Result<Tensor, crate::ml::backend::Error> {
    let (input_ids, attention_mask, labels, _) = pad_batch(std::slice::from_ref(example), pad_token, device)
        .map_err(|e| crate::ml::backend::Error::Msg(e.to_string()))?;
    model.sequence_logprob(&input_ids, &labels, use_lora, Some(&attention_mask))
}

fn dpo_loss(
    model: &CausalLM,
    pair: &EncodedPair,
    _tokenizer: &ChatTokenizer,
    pad_token: u32,
    device: &Device,
    beta: f64,
    loss_type: &str,
) -> std::result::Result<Tensor, crate::ml::backend::Error> {
    let policy_chosen = sequence_logprob(model, &pair.chosen, pad_token, device, true)?;
    let policy_rejected = sequence_logprob(model, &pair.rejected, pad_token, device, true)?;
    // reference: base weights, no adapter
    let ref_chosen = sequence_logprob(model, &pair.chosen, pad_token, device, false)?.detach();
    let ref_rejected = sequence_logprob(model, &pair.rejected, pad_token, device, false)?.detach();

    let chosen_logratio = policy_chosen.sub(&ref_chosen)?;
    let rejected_logratio = policy_rejected.sub(&ref_rejected)?;
    let logits = chosen_logratio.sub(&rejected_logratio)?.affine(beta, 0.0)?;
    let loss = match loss_type {
        "ipo" => {
            // (logits - 1/(2*beta))^2 ; mean over batch
            let target = 1.0 / (2.0 * beta.max(1e-9));
            let diff = logits.affine(1.0, -target)?;
            diff.sqr()?.mean_all()?
        }
        "hinge" => {
            // max(0, 1 - logits)
            let m = logits.affine(-1.0, 1.0)?.relu()?;
            m.mean_all()?
        }
        _ => {
            // sigmoid DPO: -log sigmoid(logits) = softplus(-logits)
            let neg = logits.neg()?;
            softplus(&neg)?.mean_all()?
        }
    };
    Ok(loss)
}
