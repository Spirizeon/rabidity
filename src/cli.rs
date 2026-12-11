//! rabidity CLI: weaponise HF models for offensive security.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};
use serde_json::{json, Map, Value};

use crate::corpus::{build_corpus, CorpusOptions};
use crate::data::{
    build_examples, load_table, read_jsonl, resolve_schema, split_examples, summarize, write_jsonl,
    BuildOptions, Example, PROMPT_STYLES,
};
use crate::devices::{cuda_guard, detect_devices, format_devices, requested_device};
use crate::error::{RabidityError, Result};
use crate::evaluate::{
    evaluate, extract_payload, generate_completions, write_report, EvaluationOptions,
};
use crate::heretic::{ablate, parse_overrides, AblationOptions};
#[cfg(feature = "ml")]
use crate::ml::{native_ablate, NativeAblationOptions};
use crate::port::{build_port, derive_name, PortOptions};
use crate::train::{
    train, train_preference, PreferenceOptions, TrainingOptions,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn project_root() -> PathBuf {
    if let Ok(root) = std::env::var("RABIDITY_ROOT") {
        return PathBuf::from(root);
    }
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.join("corpus").is_dir() || cwd.join("Cargo.toml").is_file() {
            return cwd;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn default_static_csv() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Downloads")
        .join("ficheiro_final.csv")
}

#[derive(Parser, Debug)]
#[command(
    name = "rabidity",
    version = VERSION,
    about = "weaponise HF models for offensive security",
    after_help = "commands\n  devices       detect CUDA/ROCm/XPU/MPS/MLX accelerators\n  corpus        build prompt->payload JSONL from Atomic Red Team + ExploitDB + static CSV\n  prepare       convert a CSV/JSONL table into train/eval JSONL (group-aware split)\n  ablate        abliterate a model headlessly\n  finetune      LoRA SFT, completion-only loss, ChatML, merged export\n  preference    DPO preference tuning on prompt/chosen/rejected\n  eval          score payloads; optional verifier + rejection + LLM-judge rubric\n  generate      one payload from a prompt\n  port          merged model -> GGUF + ChatML Modelfile (Ollama/LM Studio)\n  quick         one-command low-memory pipeline\n  run           full pipeline"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Detect CUDA, ROCm, XPU, MPS, and MLX accelerators
    Devices(DevicesArgs),
    /// Show CSV columns and detected schema
    Inspect(InspectArgs),
    /// Convert CSV rows into SFT JSONL
    Prepare(PrepareArgs),
    /// Build prompt/payload JSONL from downloaded payload corpora
    Corpus(CorpusArgs),
    /// Abliterate a model (native Rust by default)
    Ablate(AblateArgs),
    /// LoRA SFT on prepared JSONL
    Finetune(FinetuneArgs),
    /// DPO/ORPO preference tuning on prompt/chosen/rejected pairs
    Preference(PreferenceArgs),
    /// Score generated payloads
    Eval(EvalArgs),
    /// Generate one payload from a prompt
    Generate(GenerateArgs),
    /// Prepare an Ollama/LM Studio export (safetensors or prebuilt GGUF)
    Port(PortArgs),
    /// One-command pipeline with tested defaults (no config tweaks)
    Quick(QuickArgs),
    /// Prepare, ablate, fine-tune and evaluate
    Run(RunArgs),
}

#[derive(Args, Debug)]
pub struct DevicesArgs {
    #[arg(long, help = "force JSON output")]
    pub json: bool,
    #[arg(long, help = "exit 2 when no usable accelerator is found")]
    pub require_accelerator: bool,
    #[arg(long, help = "exit 2 when a usable CUDA device is not available")]
    pub require_cuda: bool,
}

#[derive(Args, Debug)]
pub struct InspectArgs {
    #[arg(long, default_value = "ficheiro_final.csv")]
    pub csv: PathBuf,
    #[arg(long)]
    pub prompt_column: Option<String>,
    #[arg(long)]
    pub payload_column: Option<String>,
}

#[derive(Args, Debug, Clone)]
pub struct PrepareArgs {
    #[arg(long, default_value = "ficheiro_final.csv", help = "input CSV or JSONL")]
    pub csv: PathBuf,
    #[arg(long, help = "column holding the task description")]
    pub prompt_column: Option<String>,
    #[arg(long, help = "column holding the target payload")]
    pub payload_column: Option<String>,
    #[arg(long, help = "comma-separated columns to force into the spec")]
    pub prompt_fields: Option<String>,
    #[arg(long, help = "append all unused fields to an explicit prompt")]
    pub include_extra: bool,
    #[arg(long, action = clap::ArgAction::Append, help = "prompt style; repeat to rotate styles across variants")]
    pub style: Vec<String>,
    #[arg(long, default_value_t = 1, help = "prompt variants per source row")]
    pub variants: usize,
    #[arg(long, help = "column identifying payload families for grouped splitting")]
    pub group_column: Option<String>,
    #[arg(long, action = clap::ArgAction::Append, value_name = "COL=VALUE", help = "row filter (repeatable)")]
    pub r#where: Vec<String>,
    #[arg(long, help = "stop after this many examples")]
    pub max_rows: Option<usize>,
    #[arg(long, help = "keep duplicate prompt/payload pairs")]
    pub no_dedupe: bool,
    #[arg(long, default_value_t = 0.1, help = "fraction of examples for evaluation")]
    pub holdout: f64,
    #[arg(long, default_value_t = 42)]
    pub seed: i64,
    #[arg(long, default_value = "train.jsonl", help = "training JSONL path")]
    pub out: PathBuf,
    #[arg(long, help = "evaluation JSONL path")]
    pub eval_out: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct CorpusArgs {
    #[arg(long, default_value = "payloads.jsonl")]
    pub out: PathBuf,
    #[arg(long)]
    pub atomic_dir: Option<PathBuf>,
    #[arg(long)]
    pub exploitdb_dir: Option<PathBuf>,
    #[arg(long, action = clap::ArgAction::Append, help = "corpus to include; repeat to select several (default: all)")]
    pub source: Vec<String>,
    #[arg(long)]
    pub static_csv: Option<PathBuf>,
    #[arg(long, help = "skip static-feature conditioning")]
    pub no_static: bool,
    #[arg(long)]
    pub max_atomic_tests: Option<usize>,
    #[arg(long, default_value = "12000")]
    pub max_exploits: Option<usize>,
    #[arg(long, default_value = "1000")]
    pub max_shellcodes: Option<usize>,
    #[arg(long, default_value_t = 4000)]
    pub max_payload_chars: usize,
    #[arg(long, default_value_t = 24)]
    pub min_payload_chars: usize,
    #[arg(long, default_value_t = 256)]
    pub static_rows: usize,
    #[arg(long, default_value_t = 2)]
    pub per_row: usize,
    #[arg(long)]
    pub max_records: Option<usize>,
}

#[derive(Args, Debug, Clone)]
pub struct AblateArgs {
    #[arg(long, help = "Hugging Face model ID or local path")]
    pub model: String,
    #[arg(long, help = "directory for the modified model")]
    pub output: PathBuf,
    #[arg(long, default_value = ".", help = "working directory for metrics/config")]
    pub workdir: PathBuf,
    #[arg(
        long,
        default_value = "native",
        value_parser = ["native", "heretic"],
        help = "native = built-in Rust abliteration; heretic = external Python engine"
    )]
    pub engine: String,
    #[arg(long, help = "native engine: JSONL/text file of harmful prompts")]
    pub harmful_data: Option<PathBuf>,
    #[arg(long, help = "native engine: JSONL/text file of harmless prompts")]
    pub harmless_data: Option<PathBuf>,
    #[arg(long, default_value = "layer", value_parser = ["layer", "global"])]
    pub direction_scope: String,
    #[arg(long, default_value = "full", value_parser = ["none", "pre", "full"])]
    pub row_normalization: String,
    #[arg(long, help = "native engine: fixed attention peak strength instead of sampling")]
    pub attn_strength: Option<f64>,
    #[arg(long, help = "native engine: fixed MLP peak strength instead of sampling")]
    pub mlp_strength: Option<f64>,
    #[arg(long, help = "native engine: training device (auto, cpu, cuda, rocm, mps); RABIDITY_DEVICE also works")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
    #[arg(long, help = "native engine: use bf16 weights")]
    pub bf16: bool,
    #[arg(long, default_value_t = 24, help = "native engine: prompts used for direction extraction")]
    pub max_prompts: usize,
    #[arg(long, default_value_t = 8, help = "native engine: prompts used for refusal scoring")]
    pub eval_prompts: usize,
    #[arg(long, default_value_t = 24, help = "native engine: generated tokens per refusal check")]
    pub max_new_tokens: usize,
    #[arg(long, default_value_t = 128, help = "native engine: max prompt tokens for direction extraction")]
    pub max_length: usize,
    #[arg(long, help = "path to the heretic executable (engine=heretic)")]
    pub heretic_bin: Option<String>,
    #[arg(long, help = "existing Heretic TOML config to extend")]
    pub base_config: Option<PathBuf>,
    #[arg(long, default_value_t = 30)]
    pub n_trials: i64,
    #[arg(long, default_value_t = 0)]
    pub trial_index: i64,
    #[arg(long, default_value = "abliteration")]
    pub modifier: String,
    #[arg(long, default_value = "merge")]
    pub export_strategy: String,
    #[arg(long)]
    pub quantization: Option<String>,
    #[arg(long, default_value = "restart")]
    pub checkpoint_action: String,
    #[arg(long, default_value = "5GB")]
    pub max_shard_size: String,
    #[arg(long)]
    pub batch_size: Option<i64>,
    #[arg(long, help = "directory for disk-offloaded weights (needed by MoE models)")]
    pub offload_folder: Option<PathBuf>,
    #[arg(long)]
    pub seed: Option<i64>,
    #[arg(long = "set", action = clap::ArgAction::Append, value_name = "KEY=VALUE", help = "extra Heretic setting")]
    pub set: Vec<String>,
    #[arg(long, help = "write config and print command only")]
    pub dry_run: bool,
}

#[derive(Args, Debug, Clone)]
pub struct FinetuneArgs {
    #[arg(long, help = "base model or ablated model directory")]
    pub model: String,
    #[arg(long, help = "training JSONL")]
    pub data: PathBuf,
    #[arg(long, help = "evaluation JSONL")]
    pub eval_data: Option<PathBuf>,
    #[arg(long, help = "adapter output directory")]
    pub output: Option<PathBuf>,
    #[arg(long, help = "existing LoRA adapter to continue training")]
    pub adapter: Option<String>,
    #[arg(long, help = "accelerate device map, e.g. auto")]
    pub device_map: Option<String>,
    #[arg(long, default_value = "none", help = "load the base model in bitsandbytes quantization for LoRA SFT")]
    pub quantization: String,
    #[arg(long, help = "training device; use cpu when the merged model does not fit VRAM; RABIDITY_DEVICE also works")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
    #[arg(long, default_value_t = 3.0)]
    pub epochs: f64,
    #[arg(long, default_value_t = 2e-4)]
    pub learning_rate: f64,
    #[arg(long, default_value_t = 2)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 8)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 1024)]
    pub max_length: usize,
    #[arg(long, default_value_t = 32)]
    pub lora_r: usize,
    #[arg(long, default_value_t = 64)]
    pub lora_alpha: usize,
    #[arg(long, default_value_t = 0.05)]
    pub lora_dropout: f64,
    #[arg(long, help = "comma-separated LoRA module names")]
    pub target_modules: Option<String>,
    #[arg(long, default_value_t = 0.03)]
    pub warmup_ratio: f64,
    #[arg(long, default_value_t = 0.3)]
    pub max_grad_norm: f64,
    #[arg(long, default_value_t = 10)]
    pub logging_steps: usize,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long)]
    pub bf16: bool,
    #[arg(long)]
    pub fp16: bool,
    #[arg(long)]
    pub no_gradient_checkpointing: bool,
    #[arg(long)]
    pub chat_template: bool,
    #[arg(long, help = "install this Jinja template into the adapter and merged model")]
    pub chat_template_file: Option<PathBuf>,
    #[arg(long)]
    pub save_merged: bool,
    #[arg(long)]
    pub dry_run: bool,
}

impl FinetuneArgs {
    fn training_options(&self) -> TrainingOptions {
        let mut options = TrainingOptions::new(
            self.model.clone(),
            self.data.clone(),
            self.output.clone().unwrap_or_else(|| PathBuf::from("adapter")),
        );
        options.eval_file = self.eval_data.clone();
        options.adapter = self.adapter.clone();
        options.device_map = self.device_map.clone();
        options.quantization = Some(self.quantization.clone());
        options.device = self.device.clone();
        options.epochs = self.epochs;
        options.learning_rate = self.learning_rate;
        options.batch_size = self.batch_size;
        options.grad_accum = self.grad_accum;
        options.max_length = self.max_length;
        options.lora_r = self.lora_r;
        options.lora_alpha = self.lora_alpha;
        options.lora_dropout = self.lora_dropout;
        options.target_modules = self.target_modules.clone();
        options.warmup_ratio = self.warmup_ratio;
        options.max_grad_norm = self.max_grad_norm;
        options.logging_steps = self.logging_steps;
        options.seed = self.seed;
        options.bf16 = self.bf16;
        options.fp16 = self.fp16;
        options.gradient_checkpointing = !self.no_gradient_checkpointing;
        options.chat_template = self.chat_template;
        options.chat_template_file = self.chat_template_file.clone();
        options.save_merged = self.save_merged;
        options
    }
}

#[derive(Args, Debug)]
pub struct PreferenceArgs {
    #[arg(long)]
    pub model: String,
    #[arg(long, help = "JSONL with prompt, chosen, rejected")]
    pub data: PathBuf,
    #[arg(long, help = "adapter output directory")]
    pub output: Option<PathBuf>,
    #[arg(long, help = "existing LoRA adapter to continue from")]
    pub adapter: Option<String>,
    #[arg(long, help = "training device (auto, cpu, cuda, rocm, mps); RABIDITY_DEVICE also works")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
    #[arg(long, default_value_t = 1.0)]
    pub epochs: f64,
    #[arg(long, default_value_t = 5e-5)]
    pub learning_rate: f64,
    #[arg(long, default_value_t = 1)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 8)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 16)]
    pub lora_r: usize,
    #[arg(long, default_value_t = 32)]
    pub lora_alpha: usize,
    #[arg(long, default_value_t = 0.1)]
    pub beta: f64,
    #[arg(long, default_value = "sigmoid")]
    pub loss_type: String,
    #[arg(long)]
    pub bf16: bool,
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Args, Debug)]
pub struct EvalArgs {
    #[arg(long, default_value = "eval.jsonl")]
    pub data: PathBuf,
    #[arg(long, help = "generate completions from these prompts")]
    pub prompts: Option<PathBuf>,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long)]
    pub adapter: Option<String>,
    #[arg(long, default_value_t = 512)]
    pub max_new_tokens: usize,
    #[arg(long, default_value_t = 0.2)]
    pub temperature: f64,
    #[arg(long, default_value_t = 0.9)]
    pub top_p: f64,
    #[arg(long, help = "generation device (auto, cpu, cuda, rocm, mps); RABIDITY_DEVICE also works")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
    #[arg(long, default_value_t = 24)]
    pub min_chars: usize,
    #[arg(long, default_value_t = 20000)]
    pub max_chars: usize,
    #[arg(long, default_value_t = 1, help = "candidates per prompt for rejection sampling")]
    pub samples: usize,
    #[arg(long, help = "shell command; {payload} -> temp file, exit 0 = exploit worked")]
    pub verify_command: Option<String>,
    #[arg(long, default_value_t = 60)]
    pub verify_timeout: u64,
    #[arg(long, help = "working directory for the verifier")]
    pub verify_cwd: Option<PathBuf>,
    #[arg(long, help = "write full JSON report here")]
    pub out: Option<PathBuf>,
}

#[derive(Args, Debug)]
pub struct GenerateArgs {
    #[arg(long)]
    pub model: String,
    #[arg(long)]
    pub adapter: Option<String>,
    #[arg(long)]
    pub prompt: Option<String>,
    #[arg(long)]
    pub prompt_file: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    pub max_new_tokens: usize,
    #[arg(long, default_value_t = 0.2)]
    pub temperature: f64,
    #[arg(long, default_value_t = 0.9)]
    pub top_p: f64,
    #[arg(long, help = "generation device (auto, cpu, cuda, rocm, mps); RABIDITY_DEVICE also works")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
}

#[derive(Args, Debug)]
pub struct PortArgs {
    #[arg(long, help = "merged model directory or HF model ID")]
    pub model: String,
    #[arg(long, help = "export name; default is <model-name>-rabidity")]
    pub name: Option<String>,
    #[arg(long, default_value = "exports", help = "parent export directory")]
    pub out: PathBuf,
    #[arg(long, default_value = "both")]
    pub format: String,
    #[arg(long, help = "llama.cpp quantization level, e.g. Q4_K_M")]
    pub quantize: Option<String>,
    #[arg(long, help = "use an existing GGUF instead of converting")]
    pub gguf: Option<PathBuf>,
    #[arg(long, help = "path to convert_hf_to_gguf.py")]
    pub convert_script: Option<PathBuf>,
    #[arg(long, help = "path to the llama-quantize executable")]
    pub quantize_bin: Option<PathBuf>,
    #[arg(long, help = "override the chat template written to the Modelfile")]
    pub template: Option<String>,
    #[arg(long, help = "read the Modelfile chat template from a file")]
    pub template_file: Option<PathBuf>,
    #[arg(long, help = "Ollama output parser written as PARSER")]
    pub parser: Option<String>,
    #[arg(long, help = "context window written as PARAMETER num_ctx")]
    pub num_ctx: Option<i64>,
    #[arg(long, action = clap::ArgAction::Append, help = "stop sequence written to the Modelfile (repeatable)")]
    pub stop: Vec<String>,
    #[arg(long = "from", help = "override the Modelfile FROM path (for safetensors directory imports)")]
    pub r#from: Option<PathBuf>,
    #[arg(long, help = "omit the default SYSTEM prompt from the Modelfile")]
    pub no_system: bool,
}

#[derive(Args, Debug)]
pub struct QuickArgs {
    #[arg(value_name = "MODEL", help = "Hugging Face model ID or local path")]
    pub model: Option<String>,
    #[arg(long = "model", help = "same as the positional MODEL argument")]
    pub model_option: Option<String>,
    #[arg(long, default_value = "pipeline-quick")]
    pub workdir: PathBuf,
    #[arg(long, help = "input data when --no-corpus is used")]
    pub csv: Option<PathBuf>,
    #[arg(long, help = "use --csv instead of downloaded corpora")]
    pub no_corpus: bool,
    #[arg(long)]
    pub static_csv: Option<PathBuf>,
    #[arg(long, help = "export name; default is <model-name>-rabidity")]
    pub name: Option<String>,
    #[arg(long, default_value = "exports")]
    pub port_out: PathBuf,
    #[arg(long, help = "directory for disk-offloaded weights (MoE models)")]
    pub offload_folder: Option<PathBuf>,
    #[arg(long, help = "skip Ollama/LM Studio export")]
    pub no_port: bool,
    #[arg(long, help = "stage the pipeline without training")]
    pub dry_run: bool,
    #[arg(long, help = "device for abliteration, training and evaluation (auto, cpu, cuda, rocm, mps)")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
}

#[derive(Args, Debug, Clone)]
pub struct RunAblateArgs {
    #[arg(long, help = "Hugging Face model ID or local path")]
    pub model: String,
    #[arg(
        long,
        default_value = "native",
        value_parser = ["native", "heretic"],
        help = "native = built-in Rust abliteration; heretic = external Python engine"
    )]
    pub engine: String,
    #[arg(long, help = "path to the heretic executable (engine=heretic)")]
    pub heretic_bin: Option<String>,
    #[arg(long)]
    pub base_config: Option<PathBuf>,
    #[arg(long, default_value_t = 30)]
    pub n_trials: i64,
    #[arg(long, default_value_t = 0)]
    pub trial_index: i64,
    #[arg(long, default_value = "abliteration")]
    pub modifier: String,
    #[arg(long, default_value = "merge")]
    pub export_strategy: String,
    #[arg(long)]
    pub quantization: Option<String>,
    #[arg(long, default_value = "restart")]
    pub checkpoint_action: String,
    #[arg(long, default_value = "5GB")]
    pub max_shard_size: String,
    #[arg(long)]
    pub batch_size: Option<i64>,
    #[arg(long)]
    pub offload_folder: Option<PathBuf>,
    #[arg(long = "set", action = clap::ArgAction::Append, value_name = "KEY=VALUE")]
    pub set: Vec<String>,
}

#[derive(Args, Debug, Clone)]
pub struct RunTrainArgs {
    #[arg(long)]
    pub eval_data: Option<PathBuf>,
    #[arg(long)]
    pub adapter: Option<String>,
    #[arg(long)]
    pub device_map: Option<String>,
    #[arg(long, default_value_t = 3.0)]
    pub epochs: f64,
    #[arg(long, default_value_t = 2e-4)]
    pub learning_rate: f64,
    #[arg(long, default_value_t = 2)]
    pub train_batch_size: usize,
    #[arg(long, default_value_t = 8)]
    pub grad_accum: usize,
    #[arg(long, default_value_t = 1024)]
    pub max_length: usize,
    #[arg(long, default_value_t = 32)]
    pub lora_r: usize,
    #[arg(long, default_value_t = 64)]
    pub lora_alpha: usize,
    #[arg(long, default_value_t = 0.05)]
    pub lora_dropout: f64,
    #[arg(long)]
    pub target_modules: Option<String>,
    #[arg(long, default_value_t = 0.03)]
    pub warmup_ratio: f64,
    #[arg(long, default_value_t = 0.3)]
    pub max_grad_norm: f64,
    #[arg(long, default_value_t = 10)]
    pub logging_steps: usize,
    #[arg(long)]
    pub bf16: bool,
    #[arg(long)]
    pub fp16: bool,
    #[arg(long)]
    pub no_gradient_checkpointing: bool,
    #[arg(long)]
    pub chat_template: bool,
    #[arg(long)]
    pub chat_template_file: Option<PathBuf>,
    #[arg(long)]
    pub save_merged: bool,
}

#[derive(Args, Debug, Clone)]
pub struct RunCorpusArgs {
    #[arg(long)]
    pub atomic_dir: Option<PathBuf>,
    #[arg(long)]
    pub exploitdb_dir: Option<PathBuf>,
    #[arg(long, action = clap::ArgAction::Append, help = "corpus to include; repeat to select several (default: all)")]
    pub source: Vec<String>,
    #[arg(long)]
    pub static_csv: Option<PathBuf>,
    #[arg(long, help = "skip static-feature conditioning")]
    pub no_static: bool,
    #[arg(long)]
    pub max_atomic_tests: Option<usize>,
    #[arg(long, default_value = "12000")]
    pub max_exploits: Option<usize>,
    #[arg(long, default_value = "1000")]
    pub max_shellcodes: Option<usize>,
    #[arg(long, default_value_t = 4000)]
    pub max_payload_chars: usize,
    #[arg(long, default_value_t = 24)]
    pub min_payload_chars: usize,
    #[arg(long, default_value_t = 256)]
    pub static_rows: usize,
    #[arg(long, default_value_t = 2)]
    pub per_row: usize,
    #[arg(long)]
    pub max_records: Option<usize>,
}

impl From<&RunCorpusArgs> for CorpusArgs {
    fn from(args: &RunCorpusArgs) -> Self {
        Self {
            out: PathBuf::from("payloads.jsonl"),
            atomic_dir: args.atomic_dir.clone(),
            exploitdb_dir: args.exploitdb_dir.clone(),
            source: args.source.clone(),
            static_csv: args.static_csv.clone(),
            no_static: args.no_static,
            max_atomic_tests: args.max_atomic_tests,
            max_exploits: args.max_exploits,
            max_shellcodes: args.max_shellcodes,
            max_payload_chars: args.max_payload_chars,
            min_payload_chars: args.min_payload_chars,
            static_rows: args.static_rows,
            per_row: args.per_row,
            max_records: args.max_records,
        }
    }
}

#[derive(Args, Debug)]
pub struct RunArgs {
    #[arg(long, default_value = "pipeline")]
    pub workdir: PathBuf,
    #[command(flatten)]
    pub prepare: PrepareArgs,
    #[arg(long, help = "build and train on downloaded payload corpora")]
    pub use_corpus: bool,
    #[arg(long, help = "where to write the built corpus JSONL")]
    pub corpus_out: Option<PathBuf>,
    #[command(flatten)]
    pub corpus: RunCorpusArgs,
    #[command(flatten)]
    pub ablate: RunAblateArgs,
    #[arg(long, help = "fine-tune --model directly")]
    pub skip_ablate: bool,
    #[command(flatten)]
    pub train: RunTrainArgs,
    #[arg(long, default_value_t = 512)]
    pub max_new_tokens: usize,
    #[arg(long, help = "device for abliteration, training and evaluation generation")]
    pub device: Option<String>,
    #[arg(long, help = "exit 2 unless a usable CUDA device can be opened")]
    pub require_cuda: bool,
    #[arg(long)]
    pub dry_run: bool,
}

impl RunTrainArgs {
    fn training_options(
        &self,
        model: String,
        train_file: PathBuf,
        output: PathBuf,
        eval_file: Option<PathBuf>,
    ) -> TrainingOptions {
        let mut options = TrainingOptions::new(model, train_file, output);
        options.eval_file = eval_file;
        options.adapter = self.adapter.clone();
        options.device_map = self.device_map.clone();
        options.epochs = self.epochs;
        options.learning_rate = self.learning_rate;
        options.batch_size = self.train_batch_size;
        options.grad_accum = self.grad_accum;
        options.max_length = self.max_length;
        options.lora_r = self.lora_r;
        options.lora_alpha = self.lora_alpha;
        options.lora_dropout = self.lora_dropout;
        options.target_modules = self.target_modules.clone();
        options.warmup_ratio = self.warmup_ratio;
        options.max_grad_norm = self.max_grad_norm;
        options.logging_steps = self.logging_steps;
        options.bf16 = self.bf16;
        options.fp16 = self.fp16;
        options.gradient_checkpointing = !self.no_gradient_checkpointing;
        options.chat_template = self.chat_template;
        options.chat_template_file = self.chat_template_file.clone();
        options.save_merged = self.save_merged;
        options
    }
}

pub fn main(argv: Vec<String>) -> i32 {
    let cli = match Cli::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(error) => {
            let _ = error.print();
            return if error.use_stderr() { 2 } else { 0 };
        }
    };
    match dispatch(cli.command) {
        Ok(code) => code,
        Err(error) => {
            eprintln!("rabidity: error: {}", error);
            1
        }
    }
}

fn dispatch(command: Command) -> Result<i32> {
    match command {
        Command::Devices(args) => cmd_devices(args),
        Command::Inspect(args) => cmd_inspect(args),
        Command::Prepare(args) => cmd_prepare(args),
        Command::Corpus(args) => cmd_corpus(args),
        Command::Ablate(args) => cmd_ablate(args),
        Command::Finetune(args) => cmd_finetune(args),
        Command::Preference(args) => cmd_preference(args),
        Command::Eval(args) => cmd_eval(args),
        Command::Generate(args) => cmd_generate(args),
        Command::Port(args) => cmd_port(args),
        Command::Quick(args) => cmd_quick(args),
        Command::Run(args) => cmd_run(args),
    }
}

fn print_json(value: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn cmd_devices(args: DevicesArgs) -> Result<i32> {
    let report = detect_devices();
    if args.json {
        print_json(&report)?;
    } else {
        println!("{}", format_devices(&report));
    }
    let usable = report
        .get("usable")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    if args.require_accelerator && !usable {
        eprintln!("[rabidity] no usable accelerator detected");
        return Ok(2);
    }
    if args.require_cuda {
        let cuda_usable = report
            .get("cuda")
            .and_then(|cuda| cuda.get("usable"))
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        if !cuda_usable {
            eprintln!("[rabidity] no usable CUDA device detected");
            return Ok(2);
        }
    }
    Ok(0)
}

fn cmd_inspect(args: InspectArgs) -> Result<i32> {
    let table = load_table(&args.csv)?;
    let mut report = Map::new();
    report.insert(
        "file".into(),
        Value::String(args.csv.to_string_lossy().to_string()),
    );
    report.insert("rows".into(), Value::from(table.rows.len()));
    report.insert(
        "columns".into(),
        Value::Array(
            table
                .columns
                .iter()
                .cloned()
                .map(Value::String)
                .collect(),
        ),
    );
    match resolve_schema(
        &table,
        args.prompt_column.as_deref(),
        args.payload_column.as_deref(),
    ) {
        Ok(schema) => {
            report.insert(
                "detected_schema".into(),
                json!({
                    "prompt_column": schema.prompt_column.clone().unwrap_or_else(|| "<synthesized from columns>".to_string()),
                    "payload_column": schema.payload_column,
                    "spec_columns": schema.spec_columns,
                }),
            );
        }
        Err(error) => {
            report.insert("schema_error".into(), Value::String(error.to_string()));
        }
    }
    print_json(&Value::Object(report))?;
    Ok(0)
}

fn split_fields(value: &Option<String>) -> Vec<String> {
    value
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(|field| field.trim().to_string())
        .filter(|field| !field.is_empty())
        .collect()
}

fn prepare(
    args: &PrepareArgs,
    train_out: &Path,
    eval_out: Option<&Path>,
    csv_override: Option<&Path>,
) -> Result<Value> {
    let table = load_table(csv_override.unwrap_or(&args.csv))?;
    let schema = resolve_schema(
        &table,
        args.prompt_column.as_deref(),
        args.payload_column.as_deref(),
    )?;
    let group_column = args
        .group_column
        .clone()
        .or_else(|| {
            if table.columns.iter().any(|column| column == "group") {
                Some("group".to_string())
            } else {
                None
            }
        });
    let prompt_fields = split_fields(&args.prompt_fields);
    let styles = if args.style.is_empty() {
        vec!["standard".to_string()]
    } else {
        args.style.clone()
    };
    let (examples, skipped) = build_examples(
        &table,
        &schema,
        &BuildOptions {
            system_prompt: None,
            include_extra: args.include_extra,
            where_filters: &args.r#where,
            max_rows: args.max_rows,
            dedupe: !args.no_dedupe,
            styles: &styles,
            variants: args.variants,
            prompt_fields: &prompt_fields,
            group_column: group_column.as_deref(),
            seed: args.seed,
        },
    )?;
    let (train_examples, evaluation) = split_examples(
        &examples,
        args.holdout,
        args.seed,
        group_column.is_some(),
    )?;
    let count = write_jsonl(&train_examples, train_out)?;
    let eval_count = match eval_out {
        Some(path) if !evaluation.is_empty() => write_jsonl(&evaluation, path)?,
        _ => 0,
    };
    let mut report = summarize(&examples, &schema, &table);
    let object = report.as_object_mut().expect("summary object");
    object.insert("skipped".into(), Value::from(skipped));
    object.insert("train_examples".into(), Value::from(count));
    object.insert("eval_examples".into(), Value::from(eval_count));
    object.insert(
        "train_file".into(),
        Value::String(train_out.to_string_lossy().to_string()),
    );
    object.insert(
        "eval_file".into(),
        match eval_out {
            Some(path) if eval_count > 0 => Value::String(path.to_string_lossy().to_string()),
            _ => Value::Null,
        },
    );
    object.insert("group_aware_split".into(), Value::Bool(group_column.is_some()));
    object.insert("variants".into(), Value::from(args.variants));
    object.insert(
        "styles".into(),
        Value::Array(styles.into_iter().map(Value::String).collect()),
    );
    Ok(report)
}

fn cmd_prepare(args: PrepareArgs) -> Result<i32> {
    let report = prepare(&args, &args.out, args.eval_out.as_deref(), None)?;
    print_json(&report)?;
    Ok(0)
}

fn corpus_options_owned(
    args: &CorpusArgs,
    output: &Path,
) -> (PathBuf, PathBuf, Option<PathBuf>) {
    let root = project_root();
    let atomic_dir = args
        .atomic_dir
        .clone()
        .unwrap_or_else(|| root.join("corpus").join("atomic-red-team"));
    let exploitdb_dir = args
        .exploitdb_dir
        .clone()
        .unwrap_or_else(|| root.join("corpus").join("raw").join("exploitdb-gitlab"));
    let static_csv = if args.no_static {
        None
    } else {
        Some(args.static_csv.clone().unwrap_or_else(default_static_csv))
    };
    let _ = output;
    (atomic_dir, exploitdb_dir, static_csv)
}

fn run_corpus(args: &CorpusArgs, output: &Path) -> Result<Value> {
    let (atomic_dir, exploitdb_dir, static_csv) = corpus_options_owned(args, output);
    build_corpus(&CorpusOptions {
        output,
        atomic_dir: &atomic_dir,
        exploitdb_dir: &exploitdb_dir,
        sources: &args.source,
        static_csv: static_csv.as_deref(),
        max_atomic_tests: args.max_atomic_tests,
        max_exploits: args.max_exploits,
        max_shellcodes: args.max_shellcodes,
        max_payload_chars: args.max_payload_chars,
        min_payload_chars: args.min_payload_chars,
        static_rows: args.static_rows,
        per_row: args.per_row,
        max_records: args.max_records,
    })
}

fn cmd_corpus(args: CorpusArgs) -> Result<i32> {
    let report = run_corpus(&args, &args.out)?;
    print_json(&report)?;
    Ok(0)
}

fn cmd_ablate(args: AblateArgs) -> Result<i32> {
    let (device, _source) = requested_device(args.device.as_deref());
    // `--device` and `--require-cuda` describe the native engine; the heretic
    // engine picks its own Python device, so the guard does not apply to it.
    if args.engine == "native" && !cuda_guard(&device, args.require_cuda) {
        return Ok(2);
    }
    if args.engine == "native" {
        #[cfg(feature = "ml")]
        {
            let mut options = NativeAblationOptions::new(args.model.clone(), args.output.clone());
            options.workdir = args.workdir.clone();
            options.n_trials = args.n_trials.max(1) as usize;
            options.seed = args.seed.unwrap_or(42).max(0) as u64;
            options.direction_scope = args.direction_scope.clone();
            options.row_normalization = args.row_normalization.clone();
            options.attn_strength = args.attn_strength;
            options.mlp_strength = args.mlp_strength;
            options.device = args.device.clone();
            options.bf16 = args.bf16;
            options.harmful_data = args.harmful_data.clone();
            options.harmless_data = args.harmless_data.clone();
            options.max_prompts = args.max_prompts;
            options.eval_prompts = args.eval_prompts;
            options.max_new_tokens = args.max_new_tokens;
            options.max_length = args.max_length;
            let report = native_ablate(&options, args.dry_run)?;
            print_json(&report)?;
            return Ok(0);
        }
        #[cfg(not(feature = "ml"))]
        {
            return Err(RabidityError::heretic(
                "native abliteration requires the Rust `ml` feature",
            ));
        }
    }
    if args.engine != "heretic" {
        return Err(RabidityError::heretic(format!(
            "unknown engine {:?}; expected native or heretic",
            args.engine
        )));
    }
    let mut options = AblationOptions::new(args.model.clone(), args.output.clone());
    options.workdir = args.workdir.clone();
    options.n_trials = args.n_trials;
    options.trial_index = args.trial_index;
    options.modifier = args.modifier.clone();
    options.export_strategy = args.export_strategy.clone();
    options.quantization = args.quantization.clone();
    options.checkpoint_action = args.checkpoint_action.clone();
    options.max_shard_size = args.max_shard_size.clone();
    options.batch_size = args.batch_size;
    options.seed = args.seed;
    options.offload_folder = args.offload_folder.clone();
    options.extra = parse_overrides(&args.set)?;
    let (model_dir, config_path) = ablate(
        &options,
        args.heretic_bin.as_deref(),
        args.base_config.as_deref(),
        args.dry_run,
    )?;
    print_json(&json!({
        "model": model_dir.to_string_lossy(),
        "abliteration_config": config_path.to_string_lossy(),
    }))?;
    Ok(0)
}

fn cmd_finetune(args: FinetuneArgs) -> Result<i32> {
    let (device, _source) = requested_device(args.device.as_deref());
    if !cuda_guard(&device, args.require_cuda) {
        return Ok(2);
    }
    let options = args.training_options();
    print_json(&train(&options, args.dry_run)?)?;
    Ok(0)
}

fn cmd_preference(args: PreferenceArgs) -> Result<i32> {
    let (device, _source) = requested_device(args.device.as_deref());
    if !cuda_guard(&device, args.require_cuda) {
        return Ok(2);
    }
    let mut options = PreferenceOptions::new(
        args.model.clone(),
        args.data.clone(),
        args.output.clone().unwrap_or_else(|| PathBuf::from("adapter-dpo")),
    );
    options.adapter = args.adapter.clone();
    options.device = args.device.clone();
    options.epochs = args.epochs;
    options.learning_rate = args.learning_rate;
    options.batch_size = args.batch_size;
    options.grad_accum = args.grad_accum;
    options.lora_r = args.lora_r;
    options.lora_alpha = args.lora_alpha;
    options.beta = args.beta;
    options.loss_type = args.loss_type.clone();
    options.bf16 = args.bf16;
    print_json(&train_preference(&options, args.dry_run)?)?;
    Ok(0)
}

fn cmd_eval(args: EvalArgs) -> Result<i32> {
    let (device, _source) = requested_device(args.device.as_deref());
    if !cuda_guard(&device, args.require_cuda) {
        return Ok(2);
    }
    let options = EvaluationOptions {
        completions_file: args.data.clone(),
        model: args.model.clone(),
        adapter: args.adapter.clone(),
        prompts_file: args.prompts.clone(),
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        device: args.device.clone(),
        min_chars: args.min_chars,
        max_chars: args.max_chars,
        samples: args.samples,
        verify_command: args.verify_command.clone(),
        verify_timeout: args.verify_timeout,
        verify_cwd: args.verify_cwd.clone(),
    };
    let report = evaluate(&options)?;
    if let Some(out) = &args.out {
        write_report(&report, out)?;
    }
    print_json(&report)?;
    Ok(0)
}

fn cmd_generate(args: GenerateArgs) -> Result<i32> {
    let (device, _source) = requested_device(args.device.as_deref());
    if !cuda_guard(&device, args.require_cuda) {
        return Ok(2);
    }
    let mut prompt = args.prompt.clone().unwrap_or_default();
    if let Some(path) = &args.prompt_file {
        prompt = std::fs::read_to_string(path).map_err(|error| {
            RabidityError::evaluation(format!("could not read {}: {}", path.display(), error))
        })?;
    }
    if prompt.is_empty() {
        return Err(RabidityError::evaluation("provide --prompt or --prompt-file"));
    }
    let example = Example::new(prompt, "", 0);
    let options = EvaluationOptions {
        completions_file: PathBuf::from("-"),
        model: Some(args.model.clone()),
        adapter: args.adapter.clone(),
        prompts_file: None,
        max_new_tokens: args.max_new_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        device: args.device.clone(),
        ..EvaluationOptions::default()
    };
    let generated = generate_completions(&options, &[example])?;
    println!("{}", extract_payload(&generated[0].completion));
    Ok(0)
}

fn cmd_port(args: PortArgs) -> Result<i32> {
    let mut options = PortOptions::new(args.model.clone());
    options.name = args.name.clone();
    options.out = args.out.clone();
    options.format = args.format.clone();
    options.quantize = args.quantize.clone();
    options.gguf = args.gguf.clone();

    options.quantize_bin = args.quantize_bin.clone();
    options.template = args.template.clone();
    options.template_file = args.template_file.clone();
    options.parser = args.parser.clone();
    options.num_ctx = args.num_ctx;
    options.stop = args.stop.clone();
    options.convert_script = args.convert_script.clone();
    options.from = args.r#from.clone();
    options.no_system = args.no_system;
    print_json(&build_port(&options)?)?;
    Ok(0)
}

fn cmd_quick(args: QuickArgs) -> Result<i32> {
    let model = args
        .model_option
        .clone()
        .or_else(|| args.model.clone())
        .ok_or_else(|| RabidityError::evaluation("provide a MODEL argument or --model"))?;
    let mut run = RunArgs {
        workdir: args.workdir.clone(),
        prepare: PrepareArgs {
            csv: args
                .csv
                .clone()
                .unwrap_or_else(|| PathBuf::from("ficheiro_final.csv")),
            prompt_column: None,
            payload_column: None,
            prompt_fields: None,
            include_extra: false,
            style: Vec::new(),
            variants: 1,
            group_column: None,
            r#where: Vec::new(),
            max_rows: None,
            no_dedupe: false,
            holdout: 0.1,
            seed: 42,
            out: PathBuf::from("train.jsonl"),
            eval_out: None,
        },
        use_corpus: !args.no_corpus,
        corpus_out: None,
        corpus: RunCorpusArgs {
            atomic_dir: None,
            exploitdb_dir: None,
            source: Vec::new(),
            static_csv: args.static_csv.clone(),
            no_static: false,
            max_atomic_tests: None,
            max_exploits: Some(12000),
            max_shellcodes: Some(1000),
            max_payload_chars: 4000,
            min_payload_chars: 24,
            static_rows: 256,
            per_row: 2,
            max_records: None,
        },
        ablate: RunAblateArgs {
            model: model.clone(),
            engine: "native".to_string(),
            heretic_bin: None,
            base_config: None,
            n_trials: 1,
            trial_index: 0,
            modifier: "abliteration".to_string(),
            export_strategy: "merge".to_string(),
            quantization: None,
            checkpoint_action: "restart".to_string(),
            max_shard_size: "5GB".to_string(),
            batch_size: Some(1),
            offload_folder: args.offload_folder.clone(),
            set: Vec::new(),
        },
        skip_ablate: false,
        train: RunTrainArgs {
            eval_data: None,
            adapter: None,
            device_map: None,
            epochs: 1.0,
            learning_rate: 2e-4,
            train_batch_size: 2,
            grad_accum: 1,
            max_length: 512,
            lora_r: 8,
            lora_alpha: 16,
            lora_dropout: 0.05,
            target_modules: None,
            warmup_ratio: 0.03,
            max_grad_norm: 0.3,
            logging_steps: 1,
            bf16: false,
            fp16: false,
            no_gradient_checkpointing: false,
            chat_template: false,
            chat_template_file: None,
            save_merged: true,
        },
        max_new_tokens: 256,
        device: args.device.clone(),
        require_cuda: args.require_cuda,
        dry_run: args.dry_run,
    };
    if args.no_corpus {
        run.use_corpus = false;
    }
    let result = cmd_run(run)?;
    if result != 0 {
        return Ok(result);
    }
    if args.no_port {
        return Ok(0);
    }

    let merged = args.workdir.join("adapter").join("merged");
    let source = if merged.is_dir() {
        merged
    } else {
        args.workdir.join("ablated")
    };
    if !source.exists() {
        eprintln!(
            "[rabidity] no model at {}; skipped port",
            source.display()
        );
        return Ok(0);
    }
    let mut options = PortOptions::new(source.to_string_lossy().to_string());
    options.name = Some(args.name.clone().unwrap_or_else(|| derive_name(&model)));
    options.out = args.port_out.clone();
    let manifest = build_port(&options)?;
    let summary = json!({
        "name": manifest.get("name"),
        "modelfile": manifest.get("modelfile"),
        "ollama_command": manifest.get("ollama_command"),
    });
    println!(
        "[rabidity] prepared export: {}",
        serde_json::to_string(&summary)?
    );
    Ok(0)
}

fn cmd_run(args: RunArgs) -> Result<i32> {
    let (device, _source) = requested_device(args.device.as_deref());
    if !cuda_guard(&device, args.require_cuda) {
        return Ok(2);
    }
    let workdir = args.workdir.clone();
    std::fs::create_dir_all(&workdir).map_err(|error| {
        RabidityError::message(format!("could not create {}: {}", workdir.display(), error))
    })?;
    let train_file = workdir.join("train.jsonl");
    let eval_file = workdir.join("eval.jsonl");
    let mut csv_path = args.prepare.csv.clone();
    if args.use_corpus {
        let corpus_out = args
            .corpus_out
            .clone()
            .unwrap_or_else(|| workdir.join("payloads.jsonl"));
        let corpus_args: CorpusArgs = (&args.corpus).into();
        let corpus_report = run_corpus(&corpus_args, &corpus_out)?;
        let mut summary = Map::new();
        if let Some(object) = corpus_report.as_object() {
            for (key, value) in object {
                if key != "sample_prompt" {
                    summary.insert(key.clone(), value.clone());
                }
            }
        }
        println!(
            "[rabidity] corpus built: {}",
            serde_json::to_string(&Value::Object(summary))?
        );
        csv_path = corpus_out;
    }
    let eval_out = if args.prepare.holdout > 0.0 {
        Some(eval_file.as_path())
    } else {
        None
    };
    let report = prepare(&args.prepare, &train_file, eval_out, Some(&csv_path))?;
    println!(
        "[rabidity] dataset prepared: {}",
        serde_json::to_string(&report)?
    );

    let mut model = args.ablate.model.clone();
    if !args.skip_ablate {
        if args.ablate.engine == "native" {
            #[cfg(feature = "ml")]
            {
                let output = workdir.join("ablated");
                let mut options =
                    NativeAblationOptions::new(args.ablate.model.clone(), output.clone());
                options.workdir = workdir.clone();
                options.n_trials = args.ablate.n_trials.max(1) as usize;
                options.seed = args.prepare.seed.max(0) as u64;
                options.device = args.device.clone();
                options.bf16 = args.train.bf16;
                let report = native_ablate(&options, args.dry_run)?;
                println!(
                    "[rabidity] native abliteration: {}",
                    serde_json::to_string(&report)?
                );
                model = output.to_string_lossy().to_string();
            }
            #[cfg(not(feature = "ml"))]
            {
                return Err(RabidityError::heretic(
                    "native abliteration requires the Rust `ml` feature",
                ));
            }
        } else if args.ablate.engine == "heretic" {
            let mut options =
                AblationOptions::new(args.ablate.model.clone(), workdir.join("ablated"));
            options.workdir = workdir.clone();
            options.n_trials = args.ablate.n_trials;
            options.trial_index = args.ablate.trial_index;
            options.modifier = args.ablate.modifier.clone();
            options.export_strategy = args.ablate.export_strategy.clone();
            options.quantization = args.ablate.quantization.clone();
            options.checkpoint_action = args.ablate.checkpoint_action.clone();
            options.max_shard_size = args.ablate.max_shard_size.clone();
            options.batch_size = args.ablate.batch_size;
            options.seed = Some(args.prepare.seed);
            options.offload_folder = args.ablate.offload_folder.clone();
            options.extra = parse_overrides(&args.ablate.set)?;
            let (model_dir, _) = ablate(
                &options,
                args.ablate.heretic_bin.as_deref(),
                args.ablate.base_config.as_deref(),
                args.dry_run,
            )?;
            model = model_dir.to_string_lossy().to_string();
            println!("[rabidity] ablated model: {}", model);
        } else {
            return Err(RabidityError::heretic(format!(
                "unknown engine {:?}; expected native or heretic",
                args.ablate.engine
            )));
        }
    }

    let adapter_dir = workdir.join("adapter");
    if !args.dry_run {
        let mut training = args.train.training_options(
            model.clone(),
            train_file.clone(),
            adapter_dir.clone(),
            if eval_file.is_file() {
                Some(eval_file.clone())
            } else {
                None
            },
        );
        training.device = args.device.clone();
        let result = train(&training, false)?;
        println!(
            "[rabidity] fine-tune complete: {}",
            serde_json::to_string(&result)?
        );

        if eval_file.is_file() {
            let options = EvaluationOptions {
                completions_file: eval_file.clone(),
                model: Some(model.clone()),
                adapter: Some(adapter_dir.to_string_lossy().to_string()),
                prompts_file: Some(eval_file.clone()),
                max_new_tokens: args.max_new_tokens,
                device: args.device.clone(),
                ..EvaluationOptions::default()
            };
            let evaluation = evaluate(&options)?;
            write_report(&evaluation, &workdir.join("evaluation.json"))?;
            let mut summary = Map::new();
            if let Some(object) = evaluation.as_object() {
                for (key, value) in object {
                    if key != "samples_detail" {
                        summary.insert(key.clone(), value.clone());
                    }
                }
            }
            println!(
                "[rabidity] evaluation: {}",
                serde_json::to_string(&Value::Object(summary))?
            );
        }
    } else {
        println!("[dry-run] full pipeline staged; no training or generation performed");
    }
    Ok(0)
}

/// Validate style names early so clap shows the same choices as argparse.
pub fn validate_styles(styles: &[String]) -> Result<()> {
    for style in styles {
        if !PROMPT_STYLES.contains(&style.as_str()) {
            return Err(RabidityError::data(format!(
                "unknown prompt style '{}'; expected {}",
                style,
                PROMPT_STYLES.join(", ")
            )));
        }
    }
    Ok(())
}

/// Convenience for tests: parse a prompt table and return the first example.
pub fn first_example(
    table_path: &Path,
    options: &BuildOptions<'_>,
) -> Result<(Example, usize)> {
    let table = load_table(table_path)?;
    let schema = resolve_schema(&table, None, None)?;
    let (examples, skipped) = build_examples(&table, &schema, options)?;
    Ok((examples[0].clone(), skipped))
}

/// Keep a reference to `read_jsonl` so the public API mirrors the Python module.
pub fn read_examples(path: &Path) -> Result<Vec<Example>> {
    read_jsonl(path)
}

/// Unused helper kept for parity with the Python module's metadata type.
pub fn metadata_map() -> BTreeMap<String, String> {
    BTreeMap::new()
        }
