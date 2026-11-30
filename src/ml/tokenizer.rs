//! Tokenizer wrapper with chat-template rendering and offset-based label masks.
//!
//! The Python pipeline relies on `transformers.AutoTokenizer` for three things:
//! token ids, a chat template, and character spans for every assistant turn.
//! This module reproduces those pieces with the `tokenizers` crate and a small
//! built-in renderer for the templates rabidity actually ships.

use std::path::Path;

use minijinja::Environment;
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use crate::error::{IoContext, RabidityError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFamily {
    ChatMl,
    DeepSeek,
    Llama3,
    Jinja,
}

#[derive(Debug, Clone)]
pub struct ChatTokenizer {
    pub tokenizer: Tokenizer,
    pub bos_token: Option<u32>,
    pub eos_token: Option<u32>,
    pub pad_token: Option<u32>,
    pub model_type: String,
    pub family: ChatFamily,
    pub template: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EncodedExample {
    pub input_ids: Vec<u32>,
    pub labels: Vec<i64>,
    pub attention_mask: Vec<u32>,
}

fn token_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Object(object) => object
            .get("content")
            .and_then(|value| value.as_str())
            .map(|text| text.to_string()),
        _ => None,
    }
}

fn read_json(path: &Path) -> Option<Value> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

fn token_id(tokenizer: &Tokenizer, token: Option<&str>) -> Option<u32> {
    token.and_then(|token| tokenizer.token_to_id(token))
}

impl ChatTokenizer {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let tokenizer_path = model_dir.join("tokenizer.json");
        if !tokenizer_path.is_file() {
            return Err(RabidityError::training(format!(
                "{} does not contain tokenizer.json; use a Hugging Face model with a fast tokenizer",
                model_dir.display()
            )));
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|error| {
            RabidityError::training(format!(
                "could not load {}: {}",
                tokenizer_path.display(),
                error
            ))
        })?;

        let config = read_json(&model_dir.join("config.json"));
        let model_type = config
            .as_ref()
            .and_then(|value| value.get("model_type"))
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string();

        let tokenizer_config = read_json(&model_dir.join("tokenizer_config.json"));
        let special_map = read_json(&model_dir.join("special_tokens_map.json"));

        let mut bos = tokenizer_config
            .as_ref()
            .and_then(|value| value.get("bos_token"))
            .and_then(token_text)
            .or_else(|| {
                special_map
                    .as_ref()
                    .and_then(|value| value.get("bos_token"))
                    .and_then(token_text)
            });
        let mut eos = tokenizer_config
            .as_ref()
            .and_then(|value| value.get("eos_token"))
            .and_then(token_text)
            .or_else(|| {
                special_map
                    .as_ref()
                    .and_then(|value| value.get("eos_token"))
                    .and_then(token_text)
            });
        let mut pad = tokenizer_config
            .as_ref()
            .and_then(|value| value.get("pad_token"))
            .and_then(token_text)
            .or_else(|| {
                special_map
                    .as_ref()
                    .and_then(|value| value.get("pad_token"))
                    .and_then(token_text)
            });

        // Fall back to the well-known Qwen/DeepSeek specials when the config
        // omits them but the vocabulary contains them.
        if eos.is_none() {
            for candidate in ["<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>"] {
                if tokenizer.token_to_id(candidate).is_some() {
                    eos = Some(candidate.to_string());
                    break;
                }
            }
        }
        if bos.is_none() {
            for candidate in ["<|im_start|>", "<｜begin▁of▁sentence｜>", "<s>"] {
                if tokenizer.token_to_id(candidate).is_some() {
                    bos = Some(candidate.to_string());
                    break;
                }
            }
        }
        if pad.is_none() {
            pad = eos.clone();
        }

        let template = std::fs::read_to_string(model_dir.join("chat_template.jinja"))
            .ok()
            .or_else(|| {
                tokenizer_config.as_ref().and_then(|value| {
                    let raw = value.get("chat_template")?;
                    match raw {
                        Value::String(text) => Some(text.clone()),
                        Value::Array(items) => {
                            let preferred = items.iter().find(|item| {
                                item.get("name").and_then(|name| name.as_str()) == Some("default")
                            });
                            preferred
                                .or_else(|| items.first())
                                .and_then(|item| item.get("template").or(Some(item)))
                                .and_then(|value| value.as_str())
                                .map(|text| text.to_string())
                        }
                        _ => None,
                    }
                })
            });

        let family = if template
            .as_deref()
            .map(|template| template.contains("<|im_start|>"))
            .unwrap_or(false)
            || model_type.starts_with("qwen")
        {
            ChatFamily::ChatMl
        } else if template
            .as_deref()
            .map(|template| template.contains("<｜User｜>"))
            .unwrap_or(false)
            || model_type.starts_with("deepseek")
        {
            ChatFamily::DeepSeek
        } else if template
            .as_deref()
            .map(|template| template.contains("<|start_header_id|>"))
            .unwrap_or(false)
            || model_type.starts_with("llama")
        {
            ChatFamily::Llama3
        } else if template.is_some() {
            ChatFamily::Jinja
        } else {
            ChatFamily::ChatMl
        };

        let bos_token = token_id(&tokenizer, bos.as_deref());
        let eos_token = token_id(&tokenizer, eos.as_deref());
        let pad_token = token_id(&tokenizer, pad.as_deref()).or(eos_token);

        Ok(Self {
            tokenizer,
            bos_token,
            eos_token,
            pad_token,
            model_type,
            family,
            template,
        })
    }

    pub fn set_template(&mut self, template: String) {
        let family = if template.contains("<|im_start|>") {
            ChatFamily::ChatMl
        } else if template.contains("<｜User｜>") {
            ChatFamily::DeepSeek
        } else if template.contains("<|start_header_id|>") {
            ChatFamily::Llama3
        } else {
            ChatFamily::Jinja
        };
        self.template = Some(template);
        self.family = family;
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|error| RabidityError::training(format!("tokenization failed: {}", error)))?;
        Ok(encoding.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String> {
        self.tokenizer
            .decode(ids, skip_special_tokens)
            .map_err(|error| RabidityError::training(format!("detokenization failed: {}", error)))
    }

    pub fn token_string(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        if let Some(eos) = self.eos_token {
            ids.push(eos);
        }
        for token in ["<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>"] {
            if let Some(id) = self.tokenizer.token_to_id(token) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    fn render_jinja(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        let template = self.template.as_deref().ok_or_else(|| {
            RabidityError::training("no chat template is available for this model")
        })?;
        let mut environment = Environment::new();
        environment.add_filter("tojson", |value: minijinja::Value| {
            serde_json::to_string(&value).unwrap_or_else(|_| "null".to_string())
        });
        environment.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<minijinja::Value, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        environment.add_function("strftime_now", |format: String| {
            chrono::Local::now().format(&format).to_string()
        });
        let context = json!({
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": self.bos_token.and_then(|id| self.token_string(id)).unwrap_or_default(),
            "eos_token": self.eos_token.and_then(|id| self.token_string(id)).unwrap_or_default(),
            "pad_token": self.pad_token.and_then(|id| self.token_string(id)).unwrap_or_default(),
            "unk_token": "",
        });
        environment.render_str(template, context).map_err(|error| {
            RabidityError::training(format!("chat template rendering failed: {}", error))
        })
    }

    pub fn render_messages(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        match self.family {
            ChatFamily::ChatMl => Ok(render_chatml(messages, tools, add_generation_prompt)),
            ChatFamily::DeepSeek => Ok(render_deepseek(
                messages,
                tools,
                add_generation_prompt,
                self.bos_token
                    .and_then(|id| self.token_string(id))
                    .unwrap_or_default(),
            )),
            ChatFamily::Llama3 => Ok(render_llama3(
                messages,
                add_generation_prompt,
                self.bos_token
                    .and_then(|id| self.token_string(id))
                    .unwrap_or_default(),
            )),
            ChatFamily::Jinja => self.render_jinja(messages, tools, add_generation_prompt),
        }
    }

    /// Render a prompt for generation.  Mirrors `apply_chat_template(...,
    /// add_generation_prompt=True)` when a template is installed, otherwise
    /// returns the prompt unchanged.
    pub fn render_prompt(&self, prompt: &str) -> Result<String> {
        if self.template.is_none() && self.family == ChatFamily::ChatMl {
            // Qwen checkpoints always carry a template in practice; keep the
            // raw prompt for tokenizers used without one.
            return Ok(prompt.to_string());
        }
        let messages = vec![json!({"role": "user", "content": prompt})];
        self.render_messages(&messages, None, true)
    }

    pub fn encode_chat_example(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        max_length: usize,
    ) -> Result<EncodedExample> {
        let text = self.render_messages(messages, tools, false)?;
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (index, message) in messages.iter().enumerate() {
            if message.get("role").and_then(|role| role.as_str()) != Some("assistant") {
                continue;
            }
            let prefix = self.render_messages(&messages[..index], tools, false)?;
            let upto = self.render_messages(&messages[..=index], tools, false)?;
            if !text.starts_with(&prefix) || upto.len() <= prefix.len() {
                return Err(RabidityError::training(
                    "chat template is not prefix-stable; cannot mask assistant turns",
                ));
            }
            spans.push((prefix.len(), upto.len()));
        }
        if spans.is_empty() {
            return Err(RabidityError::training(
                "messages record has no assistant turn to train on",
            ));
        }

        let encoding = self
            .tokenizer
            .encode(text.as_str(), false)
            .map_err(|error| RabidityError::training(format!("tokenization failed: {}", error)))?;
        let input_ids: Vec<u32> = encoding.get_ids().to_vec();
        let offsets = encoding.get_offsets();
        let mut labels = vec![-100i64; input_ids.len()];
        if offsets.len() == input_ids.len() && offsets.iter().any(|(start, end)| end > start) {
            for (position, (start, end)) in offsets.iter().enumerate() {
                if *end > *start
                    && spans
                        .iter()
                        .any(|(span_start, span_end)| start < span_end && end > span_start)
                {
                    labels[position] = input_ids[position] as i64;
                }
            }
        } else {
            for (span_start, span_end) in &spans {
                let first = self.encode(&text[..*span_start], false)?.len();
                let last = self.encode(&text[..*span_end], false)?.len();
                for position in first..last.min(input_ids.len()) {
                    labels[position] = input_ids[position] as i64;
                }
            }
        }
        if labels.iter().all(|label| *label == -100) {
            return Err(RabidityError::training(
                "assistant turn produced no supervised tokens",
            ));
        }

        let (input_ids, labels) = truncate_chat(input_ids, labels, max_length);
        let attention_mask = vec![1u32; input_ids.len()];
        Ok(EncodedExample {
            input_ids,
            labels,
            attention_mask,
        })
    }

    /// Tokenize a plain prompt/completion pair, masking the prompt tokens.
    pub fn encode_example(
        &self,
        prompt: &str,
        completion: &str,
        max_length: usize,
        chat_template: bool,
    ) -> Result<EncodedExample> {
        let prompt_text = if chat_template {
            self.render_prompt(prompt)?
        } else {
            prompt.to_string()
        };
        let prompt_ids = self.encode(&prompt_text, false)?;
        let completion_ids = self.encode(completion, false)?;
        if completion_ids.is_empty() {
            return Err(RabidityError::training(
                "example produced an empty completion after tokenization",
            ));
        }

        let bos = self.bos_token.into_iter().collect::<Vec<_>>();
        let eos = self.eos_token.into_iter().collect::<Vec<_>>();
        let mut completion_ids = completion_ids;
        let mut prompt_ids = prompt_ids;
        if bos.len() + prompt_ids.len() + completion_ids.len() + eos.len() > max_length {
            let completion_budget = max_length.saturating_sub(bos.len() + eos.len());
            if completion_budget < 1 {
                return Err(RabidityError::training(
                    "max_length is too small for even a single payload token",
                ));
            }
            completion_ids.truncate(completion_budget);
            let prompt_budget =
                max_length.saturating_sub(bos.len() + completion_ids.len() + eos.len());
            if prompt_budget == 0 {
                prompt_ids.clear();
            } else if prompt_ids.len() > prompt_budget {
                prompt_ids = prompt_ids[prompt_ids.len() - prompt_budget..].to_vec();
            }
        }

        let mut input_ids = Vec::new();
        input_ids.extend(&bos);
        input_ids.extend(&prompt_ids);
        input_ids.extend(&completion_ids);
        input_ids.extend(&eos);
        let mut labels = vec![-100i64; bos.len() + prompt_ids.len()];
        labels.extend(completion_ids.iter().map(|id| *id as i64));
        labels.extend(eos.iter().map(|id| *id as i64));
        let attention_mask = vec![1u32; input_ids.len()];
        Ok(EncodedExample {
            input_ids,
            labels,
            attention_mask,
        })
    }
}

fn truncate_chat(
    input_ids: Vec<u32>,
    labels: Vec<i64>,
    max_length: usize,
) -> (Vec<u32>, Vec<i64>) {
    if input_ids.len() <= max_length {
        return (input_ids, labels);
    }
    let first_supervised = labels
        .iter()
        .position(|label| *label != -100)
        .unwrap_or(input_ids.len());
    let mut keep_from = input_ids.len().saturating_sub(max_length);
    if first_supervised < keep_from {
        keep_from = first_supervised;
    }
    let end = (keep_from + max_length).min(input_ids.len());
    (
        input_ids[keep_from..end].to_vec(),
        labels[keep_from..end].to_vec(),
    )
}

fn render_chatml(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
) -> String {
    let mut out = String::new();
    let has_system = messages
        .iter()
        .any(|message| message.get("role").and_then(|role| role.as_str()) == Some("system"));
    if !has_system {
        if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
            out.push_str("<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n<tools>");
            for tool in tools {
                out.push('\n');
                out.push_str(&serde_json::to_string(tool).unwrap_or_default());
            }
            out.push_str("\n</tools><|im_end|>\n");
        }
    }
    for message in messages {
        let role = message
            .get("role")
            .and_then(|role| role.as_str())
            .unwrap_or("user");
        let content = message
            .get("content")
            .and_then(|content| content.as_str())
            .unwrap_or("");
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        if !content.is_empty() {
            out.push_str(content);
        }
        if let Some(calls) = message.get("tool_calls").and_then(|calls| calls.as_array()) {
            for call in calls {
                out.push_str("\n<tool_call>\n");
                out.push_str(&serde_json::to_string(call).unwrap_or_default());
                out.push_str("\n</tool_call>");
            }
        }
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    out
}

fn render_deepseek(
    messages: &[Value],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    bos: String,
) -> String {
    let mut out = String::new();
    out.push_str(&bos);
    let system = messages
        .iter()
        .find(|message| message.get("role").and_then(|role| role.as_str()) == Some("system"))
        .and_then(|message| message.get("content"))
        .and_then(|content| content.as_str())
        .unwrap_or("");
    out.push_str(system);
    if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
        out.push_str("\n\n# Tools\n\nYou have access to the following functions. Call one when it is needed.\n<tools>");
        for tool in tools {
            out.push('\n');
            out.push_str(&serde_json::to_string(tool).unwrap_or_default());
        }
        out.push_str("\n</tools>");
    }
    for message in messages {
        match message
            .get("role")
            .and_then(|role| role.as_str())
            .unwrap_or("")
        {
            "user" => {
                out.push_str("<｜User｜>");
                out.push_str(
                    message
                        .get("content")
                        .and_then(|content| content.as_str())
                        .unwrap_or(""),
                );
            }
            "assistant" => {
                out.push_str("<｜Assistant｜>");
                if let Some(calls) = message.get("tool_calls").and_then(|calls| calls.as_array()) {
                    out.push_str("<｜tool▁calls▁begin｜>");
                    for call in calls {
                        let function = call.get("function").cloned().unwrap_or(Value::Null);
                        let name = function
                            .get("name")
                            .and_then(|name| name.as_str())
                            .unwrap_or("");
                        let arguments = function
                            .get("arguments")
                            .map(|value| match value {
                                Value::String(text) => text.clone(),
                                other => other.to_string(),
                            })
                            .unwrap_or_default();
                        out.push_str("<｜tool▁call▁begin｜>");
                        out.push_str(name);
                        out.push_str("<｜tool▁sep｜>");
                        out.push_str(&arguments);
                        out.push_str("<｜tool▁call▁end｜>");
                    }
                    out.push_str("<｜tool▁calls▁end｜><｜end▁of▁sentence｜>");
                } else {
                    out.push_str(
                        message
                            .get("content")
                            .and_then(|content| content.as_str())
                            .unwrap_or(""),
                    );
                    out.push_str("<｜end▁of▁sentence｜>");
                }
            }
            "tool" => {
                out.push_str("<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>");
                out.push_str(
                    message
                        .get("content")
                        .and_then(|content| content.as_str())
                        .unwrap_or(""),
                );
                out.push_str("<｜tool▁output▁end｜><｜tool▁outputs▁end｜>");
            }
            _ => {}
        }
    }
    if add_generation_prompt {
        out.push_str("<｜Assistant｜>");
    }
    out
}

fn render_llama3(messages: &[Value], add_generation_prompt: bool, bos: String) -> String {
    let mut out = String::new();
    out.push_str(&bos);
    for message in messages {
        let role = message
            .get("role")
            .and_then(|role| role.as_str())
            .unwrap_or("user");
        out.push_str("<|start_header_id|>");
        out.push_str(role);
        out.push_str("<|end_header_id|>\n\n");
        out.push_str(
            message
                .get("content")
                .and_then(|content| content.as_str())
                .unwrap_or(""),
        );
        out.push_str("<|eot_id|>");
    }
    if add_generation_prompt {
        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    out
}

/// Read tokenizer assets into `target`, preserving every file HF needs.
pub fn copy_tokenizer_files(source: &Path, target: &Path) -> Result<()> {
    let files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json",
        "added_tokens.json",
    ];
    for file in files {
        let from = source.join(file);
        if from.is_file() {
            let to = target.join(file);
            std::fs::copy(&from, &to).with_path(&to)?;
        }
    }
    Ok(())
}
