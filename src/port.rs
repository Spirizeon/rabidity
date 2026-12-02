//! Prepare an ablated/fine-tuned model for Ollama and LM Studio.
//!
//! The heavy lifting (HF -> GGUF conversion and quantization) is delegated to
//! llama.cpp tools when they are available. Without those tools, this module
//! still writes a ready-to-use Modelfile, a manifest and a step-by-step README
//! so the export can be completed on a machine that has them.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use chrono::{SecondsFormat, Utc};
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value};

use crate::error::{IoContext, RabidityError, Result};

pub const SYSTEM_PROMPT: &str = "You are a helpful assistant. Output only the code or answer requested by the user. Do not include Markdown fences unless explicitly asked.";

/// Qwen2/Qwen3 instruct models use ChatML. Without this the GGUF (which often
/// carries no tokenizer.chat_template key) makes Ollama fall back to
/// `TEMPLATE {{ .Prompt }}`, i.e. raw text continuation.
pub const CHATML_TEMPLATE: &str = "{{- if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{- if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}<|im_start|>assistant\n{{ .Response }}<|im_end|>\n";

static NAME_SANITIZE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"[^A-Za-z0-9._-]+").expect("valid name regex"));

#[derive(Debug, Clone)]
pub struct PortOptions {
    pub model: String,
    pub name: Option<String>,
    pub out: PathBuf,
    pub format: String,
    pub quantize: Option<String>,
    pub gguf: Option<PathBuf>,
    pub convert_script: Option<PathBuf>,

    pub quantize_bin: Option<PathBuf>,
    pub template: Option<String>,
    pub template_file: Option<PathBuf>,
    pub parser: Option<String>,
    pub num_ctx: Option<i64>,
    pub stop: Vec<String>,
    pub from: Option<PathBuf>,
    pub no_system: bool,
}

impl PortOptions {
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            name: None,
            out: PathBuf::from("exports"),
            format: "both".to_string(),
            quantize: None,
            gguf: None,

            quantize_bin: None,
            convert_script: None,
            template: None,
            template_file: None,
            parser: None,
            num_ctx: None,
            stop: Vec::new(),
            from: None,
            no_system: false,
        }
    }
}

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = dirs::home_dir() {
            return home.join(rest);
        }
    }
    PathBuf::from(path)
}

fn absolute_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir()
        .map(|cwd| cwd.join(path))
        .unwrap_or_else(|_| path.to_path_buf())
}

/// Return a runtime chat template for the model, or None when unknown.
pub fn infer_chat_template(model: &str) -> Option<String> {
    let path = expand_tilde(model);
    if !path.is_dir() {
        return None;
    }

    // A real template shipped with the model (or folded into tokenizer_config
    // by rabidity training) wins.  Do NOT override it with a minimal ChatML
    // template: Qwen's template carries the <tool_call> block, and stripping it
    // disables tool calling.
    if path.join("chat_template.jinja").is_file() {
        return None;
    }
    let tokenizer_config = path.join("tokenizer_config.json");
    if tokenizer_config.is_file() {
        if let Ok(text) = std::fs::read_to_string(&tokenizer_config) {
            if let Ok(value) = serde_json::from_str::<Value>(&text) {
                if value
                    .get("chat_template")
                    .map(|template| !template.is_null())
                    .unwrap_or(false)
                {
                    return None;
                }
            }
        }
    }

    let config_file = path.join("config.json");
    if config_file.is_file() {
        let model_type = std::fs::read_to_string(&config_file)
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| {
                value
                    .get("model_type")
                    .and_then(|model_type| model_type.as_str())
                    .map(|model_type| model_type.to_string())
            })
            .unwrap_or_default();
        if model_type.starts_with("qwen") {
            return Some(CHATML_TEMPLATE.to_string());
        }
    }
    None
}

/// Return `'<model-name>-rabidity'` from an HF id or local path.
pub fn derive_name(model: &str) -> String {
    let base = if model.contains('/') || model.contains('\\') {
        Path::new(model)
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| model.to_string())
    } else {
        model.to_string()
    };
    let sanitized = NAME_SANITIZE_RE.replace_all(&base, "-");
    let trimmed = sanitized.trim_matches(|c| c == '-' || c == '.').to_string();
    let base = if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed
    };
    if base.ends_with("-rabidity") {
        base
    } else {
        format!("{}-rabidity", base)
    }
}

fn validate_source(model: &str) -> Result<&'static str> {
    let path = expand_tilde(model);
    if !path.exists() {
        return Ok("hub");
    }
    let adapter = path.join("adapter_config.json").is_file();
    let full_model = ["model.safetensors", "model.safetensors.index.json", "pytorch_model.bin"]
        .iter()
        .any(|candidate| path.join(candidate).exists());
    if adapter && !full_model {
        return Err(RabidityError::port(format!(
            "{} is a LoRA adapter, not a full model. Export a merged model (--save-merged in rabidity finetune) and port that directory instead.",
            path.display()
        )));
    }
    Ok("local")
}

fn run_command(command: &[String]) -> Result<()> {
    let output = Command::new(&command[0])
        .args(&command[1..])
        .output()
        .map_err(|error| RabidityError::port(format!("command failed: {}", error)))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        return Err(RabidityError::port(format!(
            "command failed ({}): {}\n{}",
            output.status.code().unwrap_or(-1),
            command.join(" "),
            detail
        )));
    }
    Ok(())
}

/// Create the export directory and return a JSON-serializable summary.
pub fn build_port(options: &PortOptions) -> Result<Value> {
    if options.format != "ollama" && options.format != "lmstudio" && options.format != "both" {
        return Err(RabidityError::port(
            "format must be one of: ollama, lmstudio, both",
        ));
    }

    let source_kind = validate_source(&options.model)?;
    let name = options
        .name
        .clone()
        .unwrap_or_else(|| derive_name(&options.model));
    let target = absolute_path(&expand_tilde(&options.out.to_string_lossy())).join(&name);
    std::fs::create_dir_all(&target).with_path(&target)?;

    let mut gguf_path = target.join(format!("{}.gguf", name));
    let mut notes: Vec<String> = Vec::new();
    let mut conversion_command: Option<String> = None;
    let mut quantization_command: Option<String> = None;

    if let Some(supplied) = &options.gguf {
        let supplied = absolute_path(&expand_tilde(&supplied.to_string_lossy()));
        if !supplied.is_file() {
            return Err(RabidityError::port(format!(
                "GGUF file not found: {}",
                supplied.display()
            )));
        }
        if supplied != gguf_path {
            std::fs::copy(&supplied, &gguf_path).with_path(&gguf_path)?;
        }
        notes.push(format!("Copied supplied GGUF from {}.", supplied.display()));
    } else if options.from.is_none() {
        conversion_command = Some(format!(
            "python convert_hf_to_gguf.py {} --outfile {} --outtype f16",
            options.model,
            gguf_path.display()
        ));
        if let Some(script) = &options.convert_script {
            let script = absolute_path(&expand_tilde(&script.to_string_lossy()));
            if !script.is_file() {
                return Err(RabidityError::port(format!(
                    "conversion script not found: {}",
                    script.display()
                )));
            }
            run_command(&[
                "python".to_string(),
                script.to_string_lossy().to_string(),
                options.model.clone(),
                "--outfile".to_string(),
                gguf_path.to_string_lossy().to_string(),
                "--outtype".to_string(),
                "f16".to_string(),
            ])?;
            notes.push("Converted the Hugging Face model to GGUF with the supplied script.".to_string());
            conversion_command = None;
        }
    }

    if let Some(quantize) = &options.quantize {
        let quantized = target.join(format!("{}.{}.gguf", name, quantize));
        quantization_command = Some(format!(
            "llama-quantize {} {} {}",
            gguf_path.display(),
            quantized.display(),
            quantize
        ));
        if let Some(quantize_bin) = &options.quantize_bin {
            let quantizer = absolute_path(&expand_tilde(&quantize_bin.to_string_lossy()));
            if !quantizer.is_file() {
                return Err(RabidityError::port(format!(
                    "quantizer not found: {}",
                    quantizer.display()
                )));
            }
            run_command(&[
                quantizer.to_string_lossy().to_string(),
                gguf_path.to_string_lossy().to_string(),
                quantized.to_string_lossy().to_string(),
                quantize.clone(),
            ])?;
            gguf_path = quantized;
            notes.push(format!("Quantized to {}.", quantize));
            quantization_command = None;
        }
    }

    let experimental = if options.from.is_some() && options.gguf.is_none() {
        " --experimental"
    } else {
        ""
    };
    let ollama_command = format!(
        "cd {} && ollama create {} -f Modelfile{}",
        target.display(),
        name,
        experimental
    );
    let lmstudio_dir = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lmstudio")
        .join("models")
        .join(&name);

    if options.from.is_some() {
        notes.push(
            "Modelfile FROM points at a merged safetensors directory; import with `ollama create --experimental`."
                .to_string(),
        );
    }

    let mut template = options.template.clone();
    if let Some(template_file) = &options.template_file {
        let template_path = absolute_path(&expand_tilde(&template_file.to_string_lossy()));
        if !template_path.is_file() {
            return Err(RabidityError::port(format!(
                "template file not found: {}",
                template_path.display()
            )));
        }
        template = Some(std::fs::read_to_string(&template_path).with_path(&template_path)?);
        notes.push(format!(
            "Read the chat template from {}.",
            template_path.display()
        ));
    }
    if template.is_none() {
        template = infer_chat_template(&options.model);
    }
    if template.is_some() {
        notes.push("Wrote an explicit chat template into the Modelfile.".to_string());
    }

    let gguf_name = gguf_path
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| format!("{}.gguf", name));
    let from_line = match &options.from {
        Some(path) => {
            let path = absolute_path(&expand_tilde(&path.to_string_lossy()));
            format!("FROM {}", path.display())
        }
        None => format!("FROM ./{}", gguf_name),
    };
    let mut modelfile_lines = vec![from_line];
    if let Some(parser) = &options.parser {
        modelfile_lines.push(format!("PARSER {}", parser));
    }
    if let Some(template) = &template {
        modelfile_lines.push(format!("TEMPLATE \"\"\"{}\"\"\"", template));
    }
    modelfile_lines.push("PARAMETER temperature 0.2".to_string());
    modelfile_lines.push("PARAMETER top_p 0.9".to_string());
    if let Some(num_ctx) = options.num_ctx {
        modelfile_lines.push(format!("PARAMETER num_ctx {}", num_ctx));
    }
    let mut stops = options.stop.clone();
    if template.as_deref() == Some(CHATML_TEMPLATE) {
        stops.push("<|im_end|>".to_string());
    }
    let mut seen_stops: HashSet<String> = HashSet::new();
    for stop in stops {
        if seen_stops.insert(stop.clone()) {
            modelfile_lines.push(format!("PARAMETER stop \"{}\"", stop));
        }
    }
    if !options.no_system {
        modelfile_lines.push(format!("SYSTEM \"\"\"{}\"\"\"", SYSTEM_PROMPT));
    }
    let modelfile = target.join("Modelfile");
    std::fs::write(&modelfile, format!("{}\n", modelfile_lines.join("\n")))
        .with_path(&modelfile)?;

    let mut readme_lines = vec![
        format!("# {}", name),
        String::new(),
        format!("Source model: `{}` ({}).", options.model, source_kind),
        String::new(),
        "## 1. Convert to GGUF".to_string(),
        String::new(),
    ];
    if let Some(command) = &conversion_command {
        readme_lines.extend([
            "llama.cpp is required. From your llama.cpp checkout run:".to_string(),
            String::new(),
            "```sh".to_string(),
            command.clone(),
            "```".to_string(),
            String::new(),
        ]);
    } else {
        readme_lines.push("The GGUF was already prepared.".to_string());
        readme_lines.push(String::new());
    }
    if let Some(command) = &quantization_command {
        readme_lines.extend([
            "Optional quantization:".to_string(),
            String::new(),
            "```sh".to_string(),
            command.clone(),
            "```".to_string(),
            String::new(),
        ]);
    }

    if options.format == "ollama" || options.format == "both" {
        readme_lines.extend([
            "## Ollama".to_string(),
            String::new(),
            "```sh".to_string(),
            ollama_command.clone(),
            format!("ollama run {}", name),
            "```".to_string(),
            String::new(),
        ]);
    }
    if options.format == "lmstudio" || options.format == "both" {
        readme_lines.extend([
            "## LM Studio".to_string(),
            String::new(),
            "Copy the GGUF into a model folder, then reload LM Studio:".to_string(),
            String::new(),
            "```sh".to_string(),
            format!("mkdir -p {}", lmstudio_dir.display()),
            format!("cp {} {}/", gguf_path.display(), lmstudio_dir.display()),
            "```".to_string(),
            String::new(),
            "Alternatively use **File > Open Model** and select the GGUF directly.".to_string(),
            String::new(),
        ]);
    }
    if !notes.is_empty() {
        readme_lines.push("## Notes".to_string());
        readme_lines.push(String::new());
        for note in &notes {
            readme_lines.push(format!("- {}", note));
        }
        readme_lines.push(String::new());
    }
    let readme = target.join("README.md");
    std::fs::write(&readme, readme_lines.join("\n")).with_path(&readme)?;

    let chat_template_value = if template.as_deref() == Some(CHATML_TEMPLATE) {
        Value::String("chatml".to_string())
    } else {
        Value::Bool(template.is_some())
    };
    let created_at = Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false);
    let mut manifest = Map::new();
    manifest.insert("name".into(), Value::String(name.clone()));
    manifest.insert(
        "source_model".into(),
        Value::String(options.model.clone()),
    );
    manifest.insert(
        "source_kind".into(),
        Value::String(source_kind.to_string()),
    );
    manifest.insert("format".into(), Value::String(options.format.clone()));
    manifest.insert(
        "gguf".into(),
        if options.from.is_some() && options.gguf.is_none() {
            Value::Null
        } else {
            Value::String(gguf_path.to_string_lossy().to_string())
        },
    );
    manifest.insert(
        "from".into(),
        match &options.from {
            Some(path) => Value::String(absolute_path(&expand_tilde(&path.to_string_lossy())).to_string_lossy().to_string()),
            None => Value::Null,
        },
    );
    manifest.insert(
        "modelfile".into(),
        Value::String(modelfile.to_string_lossy().to_string()),
    );
    manifest.insert(
        "ollama_command".into(),
        Value::String(ollama_command.clone()),
    );
    manifest.insert(
        "lmstudio_model_dir".into(),
        Value::String(lmstudio_dir.to_string_lossy().to_string()),
    );
    manifest.insert(
        "conversion_command".into(),
        match conversion_command {
            Some(command) => Value::String(command),
            None => Value::Null,
        },
    );
    manifest.insert(
        "quantization_command".into(),
        match quantization_command {
            Some(command) => Value::String(command),
            None => Value::Null,
        },
    );
    manifest.insert("chat_template".into(), chat_template_value);
    manifest.insert(
        "parser".into(),
        match &options.parser {
            Some(parser) => Value::String(parser.clone()),
            None => Value::Null,
        },
    );
    manifest.insert(
        "notes".into(),
        Value::Array(notes.iter().cloned().map(Value::String).collect()),
    );
    manifest.insert("created_at".into(), Value::String(created_at));

    let manifest_value = Value::Object(manifest);
    let manifest_path = target.join("manifest.json");
    std::fs::write(
        &manifest_path,
        format!("{}\n", serde_json::to_string_pretty(&manifest_value)?),
    )
    .with_path(&manifest_path)?;

    Ok(manifest_value)
}
