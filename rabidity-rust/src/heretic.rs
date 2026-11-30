//! Headless driver for the abliteration engine behind `rabidity ablate`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{Map, Value};

use crate::error::{IoContext, RabidityError, Result};

pub const MODIFIER_ARA: &str = "ara";
pub const MODIFIER_ABLITERATION: &str = "abliteration";

fn modifier_plugin(modifier: &str) -> Option<&'static str> {
    match modifier {
        MODIFIER_ARA => Some("heretic.modifiers.ara.ARA"),
        MODIFIER_ABLITERATION => Some("heretic.modifiers.abliteration.Abliteration"),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub struct AblationOptions {
    pub model: String,
    pub output: PathBuf,
    pub workdir: PathBuf,
    pub n_trials: i64,
    pub trial_index: i64,
    pub modifier: String,
    pub export_strategy: String,
    pub quantization: Option<String>,
    pub checkpoint_action: String,
    pub max_shard_size: String,
    pub batch_size: Option<i64>,
    pub seed: Option<i64>,
    pub offload_folder: Option<PathBuf>,
    pub extra: Value,
}

impl AblationOptions {
    pub fn new(model: impl Into<String>, output: impl Into<PathBuf>) -> Self {
        Self {
            model: model.into(),
            output: output.into(),
            workdir: PathBuf::from("."),
            n_trials: 30,
            trial_index: 0,
            modifier: MODIFIER_ABLITERATION.to_string(),
            export_strategy: "merge".to_string(),
            quantization: None,
            checkpoint_action: "restart".to_string(),
            max_shard_size: "5GB".to_string(),
            batch_size: None,
            seed: None,
            offload_folder: None,
            extra: Value::Object(Map::new()),
        }
    }

    pub fn validate(&self) -> Result<()> {
        if modifier_plugin(&self.modifier).is_none() {
            return Err(RabidityError::heretic(format!(
                "unknown modifier '{}'; expected one of ara, abliteration",
                self.modifier
            )));
        }
        if self.export_strategy != "merge" && self.export_strategy != "adapter" {
            return Err(RabidityError::heretic(
                "export_strategy must be 'merge' or 'adapter'",
            ));
        }
        if self.n_trials < 1 {
            return Err(RabidityError::heretic("n_trials must be >= 1"));
        }
        if self.trial_index < 0 || self.trial_index >= self.n_trials {
            return Err(RabidityError::heretic(
                "trial_index must be within [0, n_trials)",
            ));
        }
        if self.checkpoint_action != "restart" && self.checkpoint_action != "continue" {
            return Err(RabidityError::heretic(
                "checkpoint_action must be 'restart' or 'continue'",
            ));
        }
        Ok(())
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

/// Parse `KEY=VALUE` overrides, supporting dotted paths for nested tables.
pub fn parse_overrides(expressions: &[String]) -> Result<Value> {
    let mut overrides = Value::Object(Map::new());
    for expression in expressions {
        let (path, raw) = expression.split_once('=').ok_or_else(|| {
            RabidityError::heretic(format!(
                "invalid override '{}'; expected KEY=VALUE",
                expression
            ))
        })?;
        let keys: Vec<&str> = path
            .trim()
            .split('.')
            .filter(|part| !part.is_empty())
            .collect();
        if keys.is_empty() {
            return Err(RabidityError::heretic(format!(
                "invalid override key in '{}'",
                expression
            )));
        }
        let value = serde_json::from_str::<Value>(raw)
            .unwrap_or_else(|_| Value::String(raw.to_string()));

        let mut target = &mut overrides;
        for key in &keys[..keys.len() - 1] {
            let object = target.as_object_mut().ok_or_else(|| {
                RabidityError::heretic(format!(
                    "override path '{}' conflicts with scalar value",
                    path
                ))
            })?;
            if !object.contains_key(*key) {
                object.insert((*key).to_string(), Value::Object(Map::new()));
            }
            target = object.get_mut(*key).expect("just inserted");
            if !target.is_object() {
                return Err(RabidityError::heretic(format!(
                    "override path '{}' conflicts with scalar value",
                    path
                )));
            }
        }
        let object = target.as_object_mut().expect("root is object");
        object.insert(keys[keys.len() - 1].to_string(), value);
    }
    Ok(overrides)
}

/// Recursively merge `updates` into a copy of `base`.
pub fn deep_merge(base: &Value, updates: &Value) -> Value {
    match (base, updates) {
        (Value::Object(base_map), Value::Object(update_map)) => {
            let mut result = base_map.clone();
            for (key, value) in update_map {
                let merged = match result.get(key) {
                    Some(existing) if existing.is_object() && value.is_object() => {
                        deep_merge(existing, value)
                    }
                    _ => value.clone(),
                };
                result.insert(key.clone(), merged);
            }
            Value::Object(result)
        }
        _ => updates.clone(),
    }
}

/// Build the abliteration TOML settings object for a non-interactive run.
pub fn build_config(options: &AblationOptions, base: Option<&Value>) -> Result<Value> {
    options.validate()?;
    let plugin = modifier_plugin(&options.modifier).expect("validated modifier");
    let mut overrides = Map::new();
    overrides.insert("model".into(), Value::String(options.model.clone()));
    overrides.insert("n_trials".into(), Value::from(options.n_trials));
    overrides.insert("trial_index".into(), Value::from(options.trial_index));
    overrides.insert(
        "checkpoint_action".into(),
        Value::String(options.checkpoint_action.clone()),
    );
    overrides.insert(
        "export_strategy".into(),
        Value::String(options.export_strategy.clone()),
    );
    overrides.insert("model_action".into(), Value::String("save".into()));
    overrides.insert(
        "save_directory".into(),
        Value::String(
            absolute_path(&options.output)
                .to_string_lossy()
                .to_string(),
        ),
    );
    overrides.insert(
        "max_shard_size".into(),
        Value::String(options.max_shard_size.clone()),
    );
    overrides.insert(
        "modified_model_type".into(),
        Value::String("abliterated".into()),
    );
    overrides.insert(
        "modifiers".into(),
        Value::Array(vec![serde_json::json!({ "plugin": plugin })]),
    );
    if let Some(quantization) = &options.quantization {
        overrides.insert("quantization".into(), Value::String(quantization.clone()));
    }
    if let Some(batch_size) = options.batch_size {
        overrides.insert("batch_size".into(), Value::from(batch_size));
    }
    if let Some(seed) = options.seed {
        overrides.insert("seed".into(), Value::from(seed));
    }
    let overrides = Value::Object(overrides);
    let merged = deep_merge(&Value::Object(Map::new()), &overrides);
    let merged = if let Value::Object(extra) = &options.extra {
        if extra.is_empty() {
            merged
        } else {
            deep_merge(&merged, &options.extra)
        }
    } else {
        merged
    };
    Ok(match base {
        Some(base) => deep_merge(base, &merged),
        None => merged,
    })
}

fn toml_value(value: &Value) -> Result<String> {
    match value {
        Value::Bool(value) => Ok(if *value { "true" } else { "false" }.to_string()),
        Value::Number(number) => {
            if let Some(integer) = number.as_i64() {
                Ok(integer.to_string())
            } else if let Some(unsigned) = number.as_u64() {
                Ok(unsigned.to_string())
            } else if let Some(float) = number.as_f64() {
                Ok(format_float(float))
            } else {
                Ok(number.to_string())
            }
        }
        Value::String(text) => Ok(serde_json::to_string(text)?),
        Value::Array(items) => {
            let rendered: Result<Vec<String>> = items.iter().map(toml_value).collect();
            Ok(format!("[{}]", rendered?.join(", ")))
        }
        Value::Object(map) => {
            let mut items = Vec::new();
            for (key, item) in map {
                let name = if key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                    key.clone()
                } else {
                    serde_json::to_string(key)?
                };
                items.push(format!("{} = {}", name, toml_value(item)?));
            }
            if items.is_empty() {
                Ok("{}".to_string())
            } else {
                Ok(format!("{{ {} }}", items.join(", ")))
            }
        }
        Value::Null => Err(RabidityError::heretic("cannot serialize null to TOML")),
    }
}

fn format_float(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 {
        format!("{:.1}", value)
    } else {
        format!("{}", value)
    }
}

fn safe_key(key: &str) -> String {
    if key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        key.to_string()
    } else {
        serde_json::to_string(key).unwrap_or_else(|_| key.to_string())
    }
}

/// Render a nested mapping as TOML (scalars first, then tables).
pub fn render_toml(config: &Value, prefix: &str) -> Result<String> {
    let map = config
        .as_object()
        .ok_or_else(|| RabidityError::heretic("TOML root must be a table"))?;
    let mut lines: Vec<String> = Vec::new();
    let mut tables: Vec<(&String, &Value)> = Vec::new();
    for (key, value) in map {
        if value.is_object() {
            tables.push((key, value));
        } else {
            lines.push(format!("{} = {}", key, toml_value(value)?));
        }
    }
    for (name, table) in tables {
        let section = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{}.{}", prefix, name)
        };
        let safe = section
            .split('.')
            .map(safe_key)
            .collect::<Vec<_>>()
            .join(".");
        lines.push(String::new());
        lines.push(format!("[{}]", safe));
        lines.push(render_toml(table, &section)?.trim_end().to_string());
    }
    Ok(format!("{}\n", lines.join("\n").trim_end()))
}

/// Write the generated abliteration config to `path`.
pub fn write_config(config: &Value, path: &Path) -> Result<PathBuf> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_path(parent)?;
        }
    }
    std::fs::write(path, render_toml(config, "")?).with_path(path)?;
    Ok(path.to_path_buf())
}

/// Locate the abliteration executable.
pub fn find_heretic(explicit: Option<&str>) -> Result<String> {
    if let Some(explicit) = explicit {
        let candidate = expand_tilde(explicit);
        if candidate.exists() {
            return Ok(candidate
                .canonicalize()
                .unwrap_or(candidate)
                .to_string_lossy()
                .to_string());
        }
        return Ok(explicit.to_string());
    }
    match which::which("heretic") {
        Ok(found) => Ok(found.to_string_lossy().to_string()),
        Err(_) => Err(RabidityError::heretic(
            "abliteration engine not found; install heretic-llm or pass --heretic-bin",
        )),
    }
}

/// Check that abliteration actually produced a loadable model directory.
pub fn verify_output(output: &Path) -> Result<PathBuf> {
    if !output.is_dir() {
        return Err(RabidityError::heretic(format!(
            "no output directory was created: {}",
            output.display()
        )));
    }
    let markers = [
        "config.json",
        "adapter_config.json",
        "model.safetensors.index.json",
    ];
    if !markers.iter().any(|marker| output.join(marker).exists()) {
        return Err(RabidityError::heretic(format!(
            "{} does not look like a model directory",
            output.display()
        )));
    }
    Ok(output.to_path_buf())
}

/// Python shim used only when `--offload-folder` is requested.  Heretic is a
/// Python program; this reproduces `hmcli._heretic_launcher` without requiring
/// the Python package to be installed.
const OFFLOAD_LAUNCHER: &str = r#"import os, sys

def _install_shim(offload_folder):
    os.makedirs(offload_folder, exist_ok=True)
    from transformers.integrations import accelerate as hf_accelerate
    original_offload_weight = hf_accelerate.offload_weight

    def offload_weight(weight, weight_name, offload_folder_arg, offload_index):
        return original_offload_weight(weight, weight_name, offload_folder_arg or offload_folder, offload_index)

    hf_accelerate.offload_weight = offload_weight
    from accelerate import big_modeling as accelerate_big_modeling
    original_dispatch = accelerate_big_modeling.dispatch_model

    def dispatch_model(*args, **kwargs):
        if kwargs.get("offload_dir") is None:
            device_map = kwargs.get("device_map")
            if device_map is None and len(args) >= 2:
                device_map = args[1]
            if isinstance(device_map, dict) and "disk" in device_map.values():
                kwargs["offload_dir"] = offload_folder
        return original_dispatch(*args, **kwargs)

    accelerate_big_modeling.dispatch_model = dispatch_model
    hf_accelerate.dispatch_model = dispatch_model

offload_folder = os.environ.get("RABIDITY_OFFLOAD_FOLDER")
if offload_folder:
    try:
        _install_shim(offload_folder)
    except Exception as error:
        print(f"[rabidity] offload shim warning: {error}", file=sys.stderr)

from heretic.main import main as heretic_main
raise SystemExit(int(heretic_main() or 0))
"#;

/// Run abliteration and return (model_directory, generated_config_path).
pub fn ablate(
    options: &AblationOptions,
    heretic_bin: Option<&str>,
    base_config: Option<&Path>,
    dry_run: bool,
) -> Result<(PathBuf, PathBuf)> {
    let base: Value = match base_config {
        Some(path) => {
            if !path.is_file() {
                return Err(RabidityError::heretic(format!(
                    "base config does not exist: {}",
                    path.display()
                )));
            }
            let text = std::fs::read_to_string(path).with_path(path)?;
            toml::from_str::<Value>(&text).map_err(RabidityError::TomlDe)?
        }
        None => Value::Object(Map::new()),
    };

    let config = build_config(options, Some(&base))?;
    let config_path = options.workdir.join("heretic.toml");
    write_config(&config, &config_path)?;

    let mut env: Vec<(String, String)> = Vec::new();
    env.push((
        "HERETIC_CONFIG_FILE".to_string(),
        absolute_path(&config_path).to_string_lossy().to_string(),
    ));

    let mut command: Vec<String> = Vec::new();
    if let Some(offload) = &options.offload_folder {
        let offload = expand_tilde(&offload.to_string_lossy());
        let offload = absolute_path(&offload);
        if !dry_run {
            std::fs::create_dir_all(&offload).with_path(&offload)?;
        }
        env.push((
            "RABIDITY_OFFLOAD_FOLDER".to_string(),
            offload.to_string_lossy().to_string(),
        ));
        let launcher = options.workdir.join("_rabidity_heretic_launcher.py");
        if !dry_run {
            std::fs::write(&launcher, OFFLOAD_LAUNCHER).with_path(&launcher)?;
        }
        let python = if cfg!(windows) { "python" } else { "python3" };
        command.push(python.to_string());
        command.push(launcher.to_string_lossy().to_string());
    } else if dry_run {
        command.push(heretic_bin.unwrap_or("heretic").to_string());
    } else {
        command.push(find_heretic(heretic_bin)?);
    }

    if dry_run {
        println!("[rabidity] dry-run cd {}", options.workdir.display());
        println!(
            "[rabidity] dry-run config={} {}",
            config_path.display(),
            command.join(" ")
        );
        return Ok((options.output.clone(), config_path));
    }

    std::fs::create_dir_all(&options.output).with_path(&options.output)?;
    let mut process = Command::new(&command[0]);
    process.args(&command[1..]);
    process.current_dir(&options.workdir);
    for (key, value) in env {
        process.env(key, value);
    }
    let status = process.status().map_err(|error| {
        RabidityError::heretic(format!("could not execute {}: {}", command[0], error))
    })?;
    if !status.success() {
        let code = status.code().unwrap_or(-1);
        return Err(RabidityError::heretic(format!(
            "abliteration exited with status {}",
            code
        )));
    }
    Ok((verify_output(&options.output)?, config_path))
}

/// Collect the refusal metric from Heretic's checkpoint JSONL, if present.
pub fn refusal_metrics(workdir: &Path) -> Vec<String> {
    let checkpoints = workdir.join("checkpoints");
    let mut lines = Vec::new();
    let Ok(entries) = std::fs::read_dir(checkpoints) else {
        return lines;
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().map(|ext| ext == "jsonl").unwrap_or(false))
        .collect();
    paths.sort();
    for path in paths {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        for line in text.lines() {
            let Ok(event) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let scores = event
                .get("user_attr")
                .and_then(|attr| attr.get("scores"))
                .and_then(|scores| scores.as_array());
            let Some(scores) = scores else {
                continue;
            };
            for score in scores {
                if score.get("name").and_then(|name| name.as_str()) == Some("Refusals") {
                    let baseline = score
                        .get("baseline")
                        .and_then(|value| value.get("md_display"))
                        .and_then(|value| value.as_str())
                        .unwrap_or("?");
                    let after = score
                        .get("score")
                        .and_then(|value| value.get("md_display"))
                        .and_then(|value| value.as_str())
                        .unwrap_or("?");
                    lines.push(format!(
                        "  refusals: baseline {} -> {}",
                        baseline, after
                    ));
                }
            }
        }
    }
    lines
}

pub fn plugins() -> HashSet<&'static str> {
    [MODIFIER_ARA, MODIFIER_ABLITERATION].into_iter().collect()
}
