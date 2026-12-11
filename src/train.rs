//! LoRA supervised fine-tuning for payload generation.
//!
//! Loss is computed on the completion only: prompt tokens are masked with
//! -100, so the model learns to emit the payload rather than memorize the
//! specification.  Tensor work lives in [`crate::ml`]; this module owns option
//! validation, dry-run reporting and chat-template persistence.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::data::{read_jsonl, Example};
use crate::error::{IoContext, RabidityError, Result};

/// Device names the native backend accepts, including the aliases
/// `select_named_device` understands.  Shared so `--device` never validates in
/// one place and fails to open in another.
pub fn is_known_device(name: &str) -> bool {
    matches!(
        name,
        "cpu" | "cuda" | "gpu" | "rocm" | "hip" | "amd" | "mps" | "metal" | "auto" | "auto_cuda" | ""
    )
}

#[derive(Debug, Clone)]
pub struct TrainingOptions {
    pub model: String,
    pub train_file: PathBuf,
    pub output: PathBuf,
    pub eval_file: Option<PathBuf>,
    pub adapter: Option<String>,
    pub device_map: Option<String>,
    pub device: Option<String>,
    pub quantization: Option<String>,
    pub epochs: f64,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub max_length: usize,
    pub lora_r: usize,
    pub lora_alpha: usize,
    pub lora_dropout: f64,
    pub target_modules: Option<String>,
    pub warmup_ratio: f64,
    pub max_grad_norm: f64,
    pub logging_steps: usize,
    pub seed: u64,
    pub bf16: bool,
    pub fp16: bool,
    pub gradient_checkpointing: bool,
    pub chat_template: bool,
    pub chat_template_file: Option<PathBuf>,
    pub save_merged: bool,
}

impl TrainingOptions {
    pub fn new(
        model: impl Into<String>,
        train_file: impl Into<PathBuf>,
        output: impl Into<PathBuf>,
    ) -> Self {
        Self {
            model: model.into(),
            train_file: train_file.into(),
            output: output.into(),
            eval_file: None,
            adapter: None,
            device_map: None,
            device: None,
            quantization: None,
            epochs: 3.0,
            learning_rate: 2e-4,
            batch_size: 2,
            grad_accum: 8,
            max_length: 1024,
            lora_r: 32,
            lora_alpha: 64,
            lora_dropout: 0.05,
            target_modules: None,
            warmup_ratio: 0.03,
            max_grad_norm: 0.3,
            logging_steps: 10,
            seed: 42,
            bf16: false,
            fp16: false,
            gradient_checkpointing: true,
            chat_template: false,
            chat_template_file: None,
            save_merged: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.epochs <= 0.0 {
            return Err(RabidityError::training("epochs must be > 0"));
        }
        if self.learning_rate <= 0.0 {
            return Err(RabidityError::training("learning_rate must be > 0"));
        }
        if self.batch_size < 1 || self.grad_accum < 1 {
            return Err(RabidityError::training(
                "batch_size and grad_accum must be >= 1",
            ));
        }
        if self.max_length < 64 {
            return Err(RabidityError::training("max_length must be >= 64"));
        }
        if self.lora_r < 1 || self.lora_alpha < 1 {
            return Err(RabidityError::training(
                "lora_r and lora_alpha must be >= 1",
            ));
        }
        if self.bf16 && self.fp16 {
            return Err(RabidityError::training(
                "choose either bf16 or fp16, not both",
            ));
        }
        if let Some(device) = &self.device {
            if !is_known_device(device) {
                return Err(RabidityError::training(
                    "device must be cpu, cuda (alias gpu), rocm (hip/amd), mps (metal), or auto",
                ));
            }
        }
        if let Some(quantization) = &self.quantization {
            if !matches!(quantization.as_str(), "none" | "bnb_4bit" | "bnb_8bit") {
                return Err(RabidityError::training(
                    "quantization must be none, bnb_4bit, or bnb_8bit",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct PreferenceOptions {
    pub model: String,
    pub data: PathBuf,
    pub output: PathBuf,
    pub adapter: Option<String>,
    /// `--device` / `RABIDITY_DEVICE`; `None` means `auto`.
    pub device: Option<String>,
    pub max_length: usize,
    pub max_prompt_length: usize,
    pub epochs: f64,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub lora_r: usize,
    pub lora_alpha: usize,
    pub lora_dropout: f64,
    pub beta: f64,
    pub loss_type: String,
    pub bf16: bool,
    pub gradient_checkpointing: bool,
    pub seed: u64,
}

impl PreferenceOptions {
    pub fn new(model: impl Into<String>, data: impl Into<PathBuf>, output: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            data: data.into(),
            output: output.into(),
            adapter: None,
            device: None,
            max_length: 1024,
            max_prompt_length: 512,
            epochs: 1.0,
            learning_rate: 5e-5,
            batch_size: 1,
            grad_accum: 8,
            lora_r: 16,
            lora_alpha: 32,
            lora_dropout: 0.05,
            beta: 0.1,
            loss_type: "sigmoid".to_string(),
            bf16: false,
            gradient_checkpointing: true,
            seed: 42,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !matches!(self.loss_type.as_str(), "sigmoid" | "ipo" | "hinge") {
            return Err(RabidityError::training(
                "loss_type must be sigmoid, ipo, or hinge",
            ));
        }
        if self.epochs <= 0.0 {
            return Err(RabidityError::training("epochs must be > 0"));
        }
        if let Some(device) = &self.device {
            if !is_known_device(device) {
                return Err(RabidityError::training(
                    "device must be cpu, cuda (alias gpu), rocm (hip/amd), mps (metal), or auto",
                ));
            }
        }
        Ok(())
    }
}

/// Read preference pairs: `{prompt, chosen, rejected}`.
pub fn read_preference_jsonl(path: &Path) -> Result<Vec<BTreeMap<String, String>>> {
    if !path.is_file() {
        return Err(RabidityError::training(format!(
            "preference file does not exist: {}",
            path.display()
        )));
    }
    let text = std::fs::read_to_string(path).with_path(path)?;
    let mut pairs = Vec::new();
    for (line_number, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line).map_err(|error| {
            RabidityError::training(format!(
                "{}:{}: invalid JSON: {}",
                path.display(),
                line_number + 1,
                error
            ))
        })?;
        let object = value.as_object().ok_or_else(|| {
            RabidityError::training(format!(
                "{}:{}: need prompt, chosen, rejected",
                path.display(),
                line_number + 1
            ))
        })?;
        if !object.contains_key("prompt")
            || !object.contains_key("chosen")
            || !object.contains_key("rejected")
        {
            return Err(RabidityError::training(format!(
                "{}:{}: need prompt, chosen, rejected",
                path.display(),
                line_number + 1
            )));
        }
        let mut pair = BTreeMap::new();
        for key in ["prompt", "chosen", "rejected"] {
            pair.insert(key.to_string(), value_to_string(&object[key]));
        }
        pairs.push(pair);
    }
    if pairs.is_empty() {
        return Err(RabidityError::training(format!(
            "{} contains no preference pairs",
            path.display()
        )));
    }
    Ok(pairs)
}

fn value_to_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Fold `chat_template.jinja` into `tokenizer_config.json`.
pub fn persist_chat_template(directory: &Path) -> Result<()> {
    let template_file = directory.join("chat_template.jinja");
    let config_file = directory.join("tokenizer_config.json");
    if !template_file.is_file() || !config_file.is_file() {
        return Ok(());
    }
    let template = std::fs::read_to_string(&template_file).with_path(&template_file)?;
    let text = std::fs::read_to_string(&config_file).with_path(&config_file)?;
    let mut config: Value = match serde_json::from_str(&text) {
        Ok(config) => config,
        Err(_) => return Ok(()),
    };
    let Some(object) = config.as_object_mut() else {
        return Ok(());
    };
    if object
        .get("chat_template")
        .map(|template| !template.is_null())
        .unwrap_or(false)
    {
        return Ok(());
    }
    object.insert("chat_template".into(), Value::String(template));
    std::fs::write(
        &config_file,
        format!("{}\n", serde_json::to_string_pretty(&config)?),
    )
    .with_path(&config_file)?;
    Ok(())
}

/// Write a template as both a sidecar and the tokenizer_config key.
pub fn install_chat_template(directory: &Path, template: &str) -> Result<()> {
    let template_file = directory.join("chat_template.jinja");
    std::fs::write(&template_file, template).with_path(&template_file)?;
    let config_file = directory.join("tokenizer_config.json");
    let mut config: Value = if config_file.is_file() {
        std::fs::read_to_string(&config_file)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_else(|| json!({}))
    } else {
        json!({})
    };
    if !config.is_object() {
        config = json!({});
    }
    config
        .as_object_mut()
        .expect("object")
        .insert("chat_template".into(), Value::String(template.to_string()));
    std::fs::write(
        &config_file,
        format!("{}\n", serde_json::to_string_pretty(&config)?),
    )
    .with_path(&config_file)?;
    Ok(())
}

/// Character-level tokenizer used only for dry-run summaries.
struct StubTokenizer;

impl StubTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars().map(|c| (c as usize) % 32000).collect()
    }

    fn apply_chat_template(&self, messages: &[Value], add_generation_prompt: bool) -> String {
        let mut parts = Vec::new();
        for message in messages {
            let role = message
                .get("role")
                .and_then(|value| value.as_str())
                .unwrap_or("");
            let content = message
                .get("content")
                .and_then(|value| value.as_str())
                .unwrap_or("");
            parts.push(format!("<{}>\n{}\n", role, content));
        }
        if add_generation_prompt {
            parts.push("<assistant>\n".to_string());
        }
        parts.join("")
    }
}

fn prompt_text(example: &Example, chat_template: bool) -> String {
    if chat_template {
        let messages = vec![json!({"role": "user", "content": example.prompt})];
        return StubTokenizer.apply_chat_template(&messages, true);
    }
    example.prompt.clone()
}

fn describe_sample(example: &Example, max_length: usize, chat_template: bool) -> (usize, usize) {
    if let Some(messages) = &example.messages {
        let text = StubTokenizer.apply_chat_template(messages, false);
        let total = StubTokenizer.encode(&text).len();
        let mut supervised = 0usize;
        for message in messages {
            if message.get("role").and_then(|value| value.as_str()) == Some("assistant") {
                if let Some(content) = message.get("content").and_then(|value| value.as_str()) {
                    supervised += StubTokenizer.encode(content).len();
                }
            }
        }
        return (total.min(max_length), supervised.min(total));
    }
    let prompt_ids = StubTokenizer.encode(&prompt_text(example, chat_template));
    let completion_ids = StubTokenizer.encode(&example.completion);
    let total = 1 + prompt_ids.len() + completion_ids.len() + 1;
    (total.min(max_length), completion_ids.len() + 1)
}

pub fn describe(options: &TrainingOptions) -> Result<Value> {
    options.validate()?;
    let train_examples = read_jsonl(&options.train_file)?;
    let eval_examples = match &options.eval_file {
        Some(path) => read_jsonl(path)?.len(),
        None => 0,
    };
    let (total, supervised) = describe_sample(&train_examples[0], options.max_length, options.chat_template);
    let mut info = Map::new();
    info.insert("model".into(), Value::String(options.model.clone()));
    info.insert("train_examples".into(), Value::from(train_examples.len()));
    info.insert("eval_examples".into(), Value::from(eval_examples));
    info.insert("epochs".into(), Value::from(options.epochs));
    info.insert(
        "effective_batch_size".into(),
        Value::from(options.batch_size * options.grad_accum),
    );
    info.insert("max_length".into(), Value::from(options.max_length));
    info.insert(
        "lora".into(),
        json!({
            "r": options.lora_r,
            "alpha": options.lora_alpha,
            "dropout": options.lora_dropout,
            "target_modules": options.target_modules.clone().unwrap_or_else(|| "auto".to_string()),
        }),
    );
    info.insert("chat_template".into(), Value::Bool(options.chat_template));
    info.insert("save_merged".into(), Value::Bool(options.save_merged));
    info.insert(
        "sample_token_counts".into(),
        json!({ "total": total, "supervised": supervised }),
    );
    Ok(Value::Object(info))
}

/// Run LoRA SFT and return a summary of the result.
pub fn train(options: &TrainingOptions, dry_run: bool) -> Result<Value> {
    options.validate()?;
    let train_examples = read_jsonl(&options.train_file)?;
    let eval_examples = match &options.eval_file {
        Some(path) => read_jsonl(path)?,
        None => Vec::new(),
    };

    if dry_run {
        let mut summary = describe(options)?;
        summary
            .as_object_mut()
            .expect("object")
            .insert("dry_run".into(), Value::Bool(true));
        return Ok(summary);
    }

    crate::ml::train_sft(options, &train_examples, &eval_examples)
}

/// Preference tuning after SFT. 'chosen' = working PoC, 'rejected' = broken.
pub fn train_preference(options: &PreferenceOptions, dry_run: bool) -> Result<Value> {
    options.validate()?;
    let pairs = read_preference_jsonl(&options.data)?;
    let mut info = Map::new();
    info.insert("model".into(), Value::String(options.model.clone()));
    info.insert(
        "adapter".into(),
        match &options.adapter {
            Some(adapter) => Value::String(adapter.clone()),
            None => Value::Null,
        },
    );
    info.insert("pairs".into(), Value::from(pairs.len()));
    if let Some(device) = &options.device {
        info.insert("device_request".into(), Value::String(device.clone()));
    }
    info.insert("beta".into(), Value::from(options.beta));
    info.insert(
        "loss_type".into(),
        Value::String(options.loss_type.clone()),
    );
    if dry_run {
        info.insert("dry_run".into(), Value::Bool(true));
        return Ok(Value::Object(info));
    }

    crate::ml::train_preference(options, &pairs, info)
}
