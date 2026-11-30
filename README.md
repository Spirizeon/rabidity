# rabidity-rust

A single-crate Rust port of the `rabidity` payload-generation pipeline. It
mirrors every command of the Python `hmcli`: `devices`, `inspect`, `prepare`,
`corpus`, `ablate`, `finetune`, `preference`, `eval`, `generate`, `port`,
`quick`, `run`. Pure data/corpus/port/scoring logic is native Rust; ML
(training + generation) runs on a native Candle backend.

## Binaries

- `rabidity` (alias `hmcli`)
- `compliance_corpus` — port of `scripts/compliance_corpus.py`
- `tool_corpus` — port of `scripts/tool_corpus.py`

## Features

```toml
default = ["ml"]
ml      = []          # Candle tensor backend + LoRA SFT + DPO + generation
cuda    = ["ml", "candle-core/cuda"]   # NVIDIA CUDA
rocm    = ["ml", "dep:candle-core-rocm"] # AMD ROCm/HIP
metal   = ["ml", "candle-core/metal"]  # Apple Metal
```

Build with no tensor stack: `cargo build --no-default-features`.

## Build

Cargo writes targets outside `/mnt/c` (the mount is small). Use:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR=/tmp/opencode/rabidity-target

# CPU
cargo build                       # default `ml`
cargo build --no-default-features # pure pipeline only

# NVIDIA CUDA (requires CUDA toolkit + driver; feature `cuda`)
cargo build --features cuda

# AMD ROCm/HIP (requires ROCm + HIP + rocBLAS; hipcc; ROCM_PATH=/opt/rocm)
cargo build --features rocm
# inspect wiring without a ROCm runtime:
cargo check --features rocm
cargo metadata --features rocm

# verify CUDA feature wiring (needs CUDA toolkit to fully build):
cargo check --features cuda
```

## GPU device selection

`--device` accepts `cpu`, `cuda`, `rocm`, `mps`, or `auto`. Native CUDA needs
`--features cuda`; native ROCm needs `--features rocm`; Metal needs
`--features metal`. `rabidity devices` reports what is usable.

## External tools

- `ablate` shells out to `heretic`.
- `port` shells out to llama.cpp `convert_hf_to_gguf.py`, `llama-quantize`,
  `llama-export-lora`.

## What is native vs delegated

Pure Rust: CSV/JSONL loading, group-aware splitting, corpus construction,
compliance scoring, refusal markers, LLM-judge rubric parsing, Heretic config
emission, GGUF/Modelfile emission, ChatML/DeepSeek/Llama3/Jinja chat templates,
assistant-span label masking, RMSNorm/RoPE/GQA/SwiGLU, LoRA, AdamW + warmup +
cosine + grad clipping/accumulation, completion-only SFT loss, DPO
(sigmoid/ipo/hinge), KV-cache generation, temperature/top-p sampling, rejection
sampling + verifier, merged safetensors export, PEFT-compatible adapter export.

Delegated: `heretic` abliteration; llama.cpp GGUF conversion/quantization.

## Tests

```sh
CARGO_TARGET_DIR=/tmp/opencode/rabidity-target cargo test
```

`tests/ml_smoke.rs` builds a synthetic Llama checkpoint and verifies forward,
LoRA attach, and adapter gradients on Candle.
