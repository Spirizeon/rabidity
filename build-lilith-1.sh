#!/usr/bin/env bash
# Build and export "lilith-1" from Qwen2.5-0.5B-Instruct with rabidity.
#
# Everything in the model pipeline is Rust:
#   rabidity corpus -> rabidity prepare -> rabidity ablate (native Rust)
#   -> rabidity finetune -> merged safetensors -> rabidity port -> Ollama
#
# There is no Python, no heretic-llm, and no convert_hf_to_gguf.py in this
# script.  `ollama` is only used at the final import step because it is the
# runtime that will run the model.
#
# Why the HF repo and not the Ollama tag?
#   `qwen2.5:0.5b` is a GGUF file.  Abliteration and LoRA training operate on
#   the original Hugging Face safetensors, so this script maps that tag to
#   Qwen/Qwen2.5-0.5B-Instruct.  You can also pass a local HF model directory.
#
# Quick start:
#   ./build-lilith-1.sh
#
# Fast test (small corpus, 2 ablation trials, tiny training run):
#   SMOKE=1 ./build-lilith-1.sh
#
# Common overrides:
#   NAME=lilith-1
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct        # or a local model directory
#   DEVICE=auto|cpu|cuda|rocm|mps
#   CUDA=auto|1|0                            # auto-detect NVIDIA + rebuild with --features cuda
#   CARGO_FEATURES=cuda,metal                # cargo features; CUDA=1 adds `cuda`
#   CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda    # CUDA toolkit for building the `cuda` feature
#   N_TRIALS=12                              # native abliteration trials
#   EPOCHS=2 MAX_LENGTH=1024
#   CORPUS_MODE=full|atomic|compliance       # full = Atomic + ExploitDB
#   QUANT=q4_K_M                             # Ollama safetensors quantization
#   PORT_MODE=auto|safetensors|gguf|none
#   GGUF=/path/to/model.gguf                 # use a prebuilt GGUF (no Python)
#   SKIP_ABLATE=1 SKIP_TRAIN=1 SKIP_PORT=1 SKIP_OLLAMA=1
#   REUSE_CORPUS=1 FORCE=1
#   HARMFUL_DATA=/path/prompts.txt HARMLESS_DATA=/path/prompts.txt
#   RABIDITY_BIN=/path/to/rabidity
#
# Requirements:
#   - curl, git, tar (corpus download only)
#   - Rust/cargo, or an already-built rabidity + compliance_corpus
#   - ollama for the final import (optional with SKIP_OLLAMA=1)
#
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NAME="${NAME:-lilith-1}"

MODEL_INPUT="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
case "$MODEL_INPUT" in
  qwen2.5:0.5b|qwen2.5:0.5b-instruct|qwen2.5:0.5B|qwen2.5:0.5B-Instruct)
    MODEL="Qwen/Qwen2.5-0.5B-Instruct"
    ;;
  *)
    MODEL="$MODEL_INPUT"
    ;;
esac

WORKDIR="${WORKDIR:-work/$NAME}"
EXPORT_DIR="${EXPORT_DIR:-$WORKDIR/exports}"
CORPUS_DIR="${CORPUS_DIR:-$ROOT/corpus}"

PAYLOADS="${PAYLOADS:-$WORKDIR/payloads.jsonl}"
TRAIN="${TRAIN:-$WORKDIR/train.jsonl}"
EVAL="${EVAL:-$WORKDIR/eval.jsonl}"
TRAIN_AUG="$WORKDIR/train-augmented.jsonl"
COMPLIANCE="$WORKDIR/compliance.jsonl"
ABLATED="$WORKDIR/ablated"
ADAPTER="$WORKDIR/adapter"
MERGED="$ADAPTER/merged"
ABLATE_WORK="$WORKDIR/abliteration"
TEMPLATE_FILE="$WORKDIR/chatml.template"

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  CORPUS_MODE="${CORPUS_MODE:-atomic}"
  N_TRIALS="${N_TRIALS:-2}"
  EPOCHS="${EPOCHS:-1}"
  MAX_LENGTH="${MAX_LENGTH:-256}"
  MAX_RECORDS="${MAX_RECORDS:-200}"
  MAX_ATOMIC="${MAX_ATOMIC:-80}"
  MAX_EXPLOITS="${MAX_EXPLOITS:-80}"
  MAX_SHELLCODES="${MAX_SHELLCODES:-20}"
  MAX_PROMPTS="${MAX_PROMPTS:-6}"
  EVAL_PROMPTS="${EVAL_PROMPTS:-3}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-12}"
  ABLATE_MAX_LENGTH="${ABLATE_MAX_LENGTH:-64}"
else
  CORPUS_MODE="${CORPUS_MODE:-full}"
  N_TRIALS="${N_TRIALS:-12}"
  EPOCHS="${EPOCHS:-2}"
  MAX_LENGTH="${MAX_LENGTH:-1024}"
  MAX_RECORDS="${MAX_RECORDS:-1500}"
  MAX_ATOMIC="${MAX_ATOMIC:-350}"
  MAX_EXPLOITS="${MAX_EXPLOITS:-700}"
  MAX_SHELLCODES="${MAX_SHELLCODES:-100}"
  MAX_PROMPTS="${MAX_PROMPTS:-24}"
  EVAL_PROMPTS="${EVAL_PROMPTS:-8}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
  ABLATE_MAX_LENGTH="${ABLATE_MAX_LENGTH:-128}"
fi

BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
DEVICE_EXPLICIT=0
if [ -n "${DEVICE+x}" ]; then DEVICE_EXPLICIT=1; fi
DEVICE="${DEVICE:-auto}"
CUDA="${CUDA:-auto}"          # auto | 1 | 0
CARGO_FEATURES="${CARGO_FEATURES:-}"
BF16="${BF16:-0}"
DIRECTION_SCOPE="${DIRECTION_SCOPE:-layer}"
ROW_NORMALIZATION="${ROW_NORMALIZATION:-full}"
ATTN_STRENGTH="${ATTN_STRENGTH:-}"
MLP_STRENGTH="${MLP_STRENGTH:-}"
HARMFUL_DATA="${HARMFUL_DATA:-}"
HARMLESS_DATA="${HARMLESS_DATA:-}"
QUANT="${QUANT:-q4_K_M}"
PORT_MODE="${PORT_MODE:-auto}"
GGUF="${GGUF:-}"

FORCE="${FORCE:-0}"
REUSE_CORPUS="${REUSE_CORPUS:-0}"
SKIP_ABLATE="${SKIP_ABLATE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_PORT="${SKIP_PORT:-0}"
SKIP_OLLAMA="${SKIP_OLLAMA:-0}"
USE_COMPLIANCE="${USE_COMPLIANCE:-1}"
RUN_TEST="${RUN_TEST:-0}"

CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/opencode/rabidity-target}"
export CARGO_TARGET_DIR
mkdir -p "$CARGO_TARGET_DIR"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

log() { printf '\n[%s | +%ss] %s\n' "$(date +%H:%M:%S)" "$((SECONDS))" "$*"; }
die() { log "ERROR: $*"; exit 1; }
trap 'rc=$?; if [ $rc -eq 0 ]; then log "done in $((SECONDS / 60))m"; else log "failed rc=$rc"; fi; exit $rc' EXIT

find_cargo() {
  command -v cargo >/dev/null 2>&1 && return 0
  # NixOS frequently has cargo in the store but not on PATH.
  local cargo_bin rustc_bin
  cargo_bin=$(ls -d /nix/store/*-cargo-*/bin/cargo 2>/dev/null | sort -V | tail -1 || true)
  rustc_bin=$(ls -d /nix/store/*-rustc-wrapper-*/bin/rustc 2>/dev/null | sort -V | tail -1 || true)
  if [ -n "$cargo_bin" ] && [ -n "$rustc_bin" ]; then
    export PATH="$(dirname "$rustc_bin"):$(dirname "$cargo_bin"):$PATH"
    return 0
  fi
  return 1
}

find_cuda() {
  local nvcc_bin cuda_lib
  CUDA_TOOLKIT="${CUDA_TOOLKIT_ROOT_DIR:-${CUDA_HOME:-}}"

  if command -v nvcc >/dev/null 2>&1; then
    CUDA_TOOLKIT=$(dirname "$(dirname "$(command -v nvcc)")")
  fi
  nvcc_bin=$(ls -d /nix/store/*-cuda_nvcc*/bin/nvcc 2>/dev/null | sort -V | tail -1 || true)
  if [ -z "${CUDA_TOOLKIT:-}" ] && [ -n "$nvcc_bin" ]; then
    CUDA_TOOLKIT=$(dirname "$(dirname "$nvcc_bin")")
  fi
  if [ -z "${CUDA_TOOLKIT:-}" ]; then
    for cuda_root in /usr/local/cuda /opt/cuda; do
      if [ -x "$cuda_root/bin/nvcc" ]; then
        CUDA_TOOLKIT="$cuda_root"
        break
      fi
    done
  fi

  if [ -n "${CUDA_TOOLKIT:-}" ]; then
    export CUDA_HOME="$CUDA_TOOLKIT"
    export CUDA_TOOLKIT_ROOT_DIR="$CUDA_TOOLKIT"
    export PATH="$CUDA_TOOLKIT/bin:${PATH:-}"
    export LD_LIBRARY_PATH="$CUDA_TOOLKIT/lib64:$CUDA_TOOLKIT/lib:${LD_LIBRARY_PATH:-}"
  fi
  if [ -d /run/opengl-driver/lib ]; then
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:${LD_LIBRARY_PATH:-}"
  fi

  CUDA_HARDWARE=0
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    CUDA_HARDWARE=1
  elif [ -e /dev/nvidia0 ] || [ -e /dev/nvidiactl ]; then
    CUDA_HARDWARE=1
  fi

  CUDA_RUNTIME=0
  CUDA_NVCC_VERSION=""
  CUDA_VERSION_SUPPORTED=1
  if [ -n "${CUDA_TOOLKIT:-}" ] && [ -x "$CUDA_TOOLKIT/bin/nvcc" ]; then
    CUDA_NVCC_VERSION=$("$CUDA_TOOLKIT/bin/nvcc" --version 2>/dev/null | sed -n "s/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p" | head -1)
    case "$CUDA_NVCC_VERSION" in
      13.*) CUDA_VERSION_SUPPORTED=0 ;;
    esac
  fi
  if ldconfig -p 2>/dev/null | grep -q 'libcuda\.so'; then
    CUDA_RUNTIME=1
  elif [ -e /run/opengl-driver/lib/libcuda.so ] || [ -e /usr/lib/x86_64-linux-gnu/libcuda.so ]; then
    CUDA_RUNTIME=1
  else
    cuda_lib=$(find /nix/store -name 'libcuda.so*' -print -quit 2>/dev/null || true)
    [ -n "$cuda_lib" ] && CUDA_RUNTIME=1
  fi
}

download_corpora() {
  local raw="$CORPUS_DIR/raw"
  local atomic="$CORPUS_DIR/atomic-red-team"
  local exploitdb="$raw/exploitdb-gitlab"
  local archive="$raw/atomic-red-team.tar.gz"
  local archive_tmp stage_dir

  mkdir -p "$raw" "$atomic"

  if [ ! -s "$atomic/.rabidity-extracted" ]; then
    if [ ! -s "$archive" ] || ! tar -tzf "$archive" >/dev/null 2>&1; then
    log "Downloading Atomic Red Team"
    archive_tmp=$(mktemp "$raw/atomic-red-team.tar.gz.XXXXXX")
    if ! curl -fL --retry 5 --retry-all-errors --max-time 900 \
      https://codeload.github.com/redcanaryco/atomic-red-team/tar.gz/refs/heads/master \
      -o "$archive_tmp"; then
      rm -f "$archive_tmp"
      return 1
    fi
    if ! tar -tzf "$archive_tmp" >/dev/null 2>&1; then
      rm -f "$archive_tmp"
      die "Atomic Red Team download is not a complete tar.gz archive"
    fi
    mv -f "$archive_tmp" "$archive"
    else
    log "Reusing verified Atomic Red Team archive"
    fi

    stage_dir=$(mktemp -d "$raw/atomic-extract.XXXXXX")
    if ! tar -xzf "$archive" -C "$stage_dir" --strip-components=1 \
    --wildcards '*/atomics/*.yaml'; then
    rm -rf "$stage_dir"
    return 1
    fi
    if [ -z "$(find "$stage_dir" -name '*.yaml' -print -quit)" ]; then
    rm -rf "$stage_dir"
    die "Atomic Red Team archive contained no YAML test files"
    fi
    cp -an "$stage_dir/." "$atomic/"
    rm -rf "$stage_dir"
    printf 'complete\n' > "$atomic/.rabidity-extracted"
  fi

  if [ "$CORPUS_MODE" = "full" ] && [ ! -d "$exploitdb/.git" ]; then
    log "Cloning ExploitDB (shallow)"
    git clone --depth 1 --single-branch \
      https://gitlab.com/exploit-database/exploitdb.git "$exploitdb"
  fi
}

build_compliance() {
  [ "$USE_COMPLIANCE" = "1" ] || return 0
  log "Generating compliance corpus -> $COMPLIANCE"
  "$COMPLIANCE_BIN" > "$COMPLIANCE"
  [ -s "$COMPLIANCE" ] || die "compliance corpus is empty"
}

build_dataset() {
  mkdir -p "$WORKDIR"

  case "$CORPUS_MODE" in
    full|atomic) ;;
    compliance)
      [ "$USE_COMPLIANCE" = "1" ] || die "CORPUS_MODE=compliance requires USE_COMPLIANCE=1"
      ;;
    *) die "CORPUS_MODE must be full, atomic, or compliance" ;;
  esac

  if [ "$CORPUS_MODE" = "compliance" ]; then
    build_compliance
    PAYLOADS="$COMPLIANCE"
  else
    if [ "$REUSE_CORPUS" = "1" ] && [ -s "$PAYLOADS" ]; then
      log "Reusing corpus $PAYLOADS ($(wc -l < "$PAYLOADS") records)"
    else
      download_corpora
      local sources=(--source atomic)
      if [ "$CORPUS_MODE" = "full" ]; then
        sources+=(--source exploitdb --source shellcode)
      fi
      log "Building corpus ($CORPUS_MODE) -> $PAYLOADS"
      "$RABIDITY" corpus \
        --out "$PAYLOADS" \
        --atomic-dir "$CORPUS_DIR/atomic-red-team" \
        --exploitdb-dir "$CORPUS_DIR/raw/exploitdb-gitlab" \
        "${sources[@]}" \
        --no-static \
        --max-atomic-tests "$MAX_ATOMIC" \
        --max-exploits "$MAX_EXPLOITS" \
        --max-shellcodes "$MAX_SHELLCODES" \
        --max-records "$MAX_RECORDS"
    fi
    build_compliance
  fi

  log "Preparing train/eval split -> $TRAIN"
  "$RABIDITY" prepare \
    --csv "$PAYLOADS" \
    --holdout 0.1 \
    --seed 42 \
    --out "$TRAIN" \
    --eval-out "$EVAL"

  if [ "$USE_COMPLIANCE" = "1" ] && [ -s "$COMPLIANCE" ] && [ "$CORPUS_MODE" != "compliance" ]; then
    log "Mixing compliance examples into training data"
    cat "$TRAIN" "$COMPLIANCE" > "$TRAIN_AUG"
  else
    cp "$TRAIN" "$TRAIN_AUG"
  fi
}

write_template() {
  mkdir -p "$WORKDIR"
  cat > "$TEMPLATE_FILE" <<'TEMPLATE'
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{- if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ .Response }}<|im_end|>
TEMPLATE
}

# ---------------------------------------------------------------------------
# 0. Rust binaries + CUDA selection
# ---------------------------------------------------------------------------

log "Model: $MODEL"
log "Output name: $NAME"

# `rabidity --device auto` already prefers CUDA when the binary is built with
# `--features cuda`.  This block decides whether to rebuild with CUDA and, if
# no explicit --device/DEVICE was given, switches DEVICE to cuda.
ENABLE_CUDA_FEATURE=0
find_cuda

if [ "$CUDA" = "1" ]; then
  if [ -z "${CUDA_TOOLKIT:-}" ]; then
    die "CUDA=1 requires nvcc or a CUDA toolkit at CUDA_HOME/CUDA_TOOLKIT_ROOT_DIR"
  fi
  if [ "$CUDA_VERSION_SUPPORTED" != "1" ]; then
    die "CUDA=1 found unsupported nvcc $CUDA_NVCC_VERSION; cudarc 0.13.9 does not support CUDA 13"
  fi
  ENABLE_CUDA_FEATURE=1
elif [ "$CUDA" = "auto" ]; then
  if [ "$CUDA_HARDWARE" = "1" ] && [ -n "${CUDA_TOOLKIT:-}" ] && [ "$CUDA_VERSION_SUPPORTED" = "1" ]; then
    ENABLE_CUDA_FEATURE=1
  elif [ "$CUDA_HARDWARE" = "1" ] && [ -n "${CUDA_NVCC_VERSION:-}" ] && [ "$CUDA_VERSION_SUPPORTED" != "1" ]; then
    log "NVIDIA CUDA toolkit $CUDA_NVCC_VERSION is unsupported by the pinned cudarc dependency; using CPU"
  elif [ "$CUDA_HARDWARE" = "1" ]; then
    log "NVIDIA hardware detected, but no compatible CUDA toolkit/nvcc found; using CPU"
  else
    log "No NVIDIA hardware detected; using CPU"
  fi
fi

if [ "$ENABLE_CUDA_FEATURE" = "1" ]; then
  case ",${CARGO_FEATURES}," in
    *,cuda,*) ;;
    *) CARGO_FEATURES="${CARGO_FEATURES:+${CARGO_FEATURES},}cuda" ;;
  esac
  if [ "$DEVICE_EXPLICIT" != "1" ]; then
    DEVICE="cuda"
  fi
  log "CUDA enabled: building with --features cuda; DEVICE=$DEVICE"
fi

CARGO_BUILD_ARGS=()
if [ -n "$CARGO_FEATURES" ]; then
  CARGO_BUILD_ARGS+=(--features "$CARGO_FEATURES")
fi

if [ -n "${RABIDITY_BIN:-}" ]; then
  RABIDITY="$RABIDITY_BIN"
else
  if find_cargo; then
    log "Building rabidity (release)${CARGO_FEATURES:+ with features: $CARGO_FEATURES}"
    if cargo build --release --bins "${CARGO_BUILD_ARGS[@]}"; then
      CUDA_BUILD_SUCCEEDED=1
    else
      CUDA_BUILD_SUCCEEDED=0
      log "cargo build failed; falling back to an existing binary if present"
    fi
    RABIDITY="$CARGO_TARGET_DIR/release/rabidity"
  elif [ -x "$CARGO_TARGET_DIR/release/rabidity" ]; then
    RABIDITY="$CARGO_TARGET_DIR/release/rabidity"
  else
    die "cargo not found and no prebuilt binary at $CARGO_TARGET_DIR/release/rabidity"
  fi
fi
[ -x "$RABIDITY" ] || die "rabidity binary is not executable: $RABIDITY"

if [ "$ENABLE_CUDA_FEATURE" = "1" ]; then
  DEVICE_REPORT="$(${RABIDITY} devices --json 2>/dev/null || true)"
  CUDA_USABLE=$(printf '%s' "$DEVICE_REPORT" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("true" if d.get("cuda", {}).get("usable") else "false")' 2>/dev/null || printf 'false')

  if [ "$CUDA_USABLE" = "true" ]; then
    log "CUDA runtime validation passed"
  elif [ "$CUDA" = "1" ] || { [ "$DEVICE_EXPLICIT" = "1" ] && [ "$DEVICE" = "cuda" ]; }; then
    die "CUDA was requested, but the Rabidity binary did not report a usable CUDA device"
  else
    log "CUDA build did not produce a usable runtime; falling back to CPU"
    ENABLE_CUDA_FEATURE=0
    DEVICE="cpu"
  fi
fi

BIN_DIR="$(dirname "$RABIDITY")"
if [ "$USE_COMPLIANCE" = "1" ]; then
  if [ -n "${COMPLIANCE_BIN:-}" ]; then
    :
  elif [ -x "$BIN_DIR/compliance_corpus" ]; then
    COMPLIANCE_BIN="$BIN_DIR/compliance_corpus"
  else
    die "compliance_corpus binary not found next to $RABIDITY (set USE_COMPLIANCE=0 to skip it)"
  fi
fi

# ---------------------------------------------------------------------------
# 1. Corpus + training data
# ---------------------------------------------------------------------------

build_dataset
log "Training data: $TRAIN_AUG ($(wc -l < "$TRAIN_AUG") records)"

# ---------------------------------------------------------------------------
# 2. Native Rust abliteration
# ---------------------------------------------------------------------------

if [ "$SKIP_ABLATE" = "1" ]; then
  log "SKIP_ABLATE=1; training directly on $MODEL"
  TRAIN_MODEL="$MODEL"
else
  if [ "$FORCE" != "1" ] && [ -s "$ABLATED/config.json" ]; then
    log "Reusing ablated model at $ABLATED"
  else
    log "Native abliteration: $N_TRIALS trials, $MAX_PROMPTS direction prompts"
    ABLATE_ARGS=(
      --model "$MODEL"
      --output "$ABLATED"
      --workdir "$ABLATE_WORK"
      --engine native
      --n-trials "$N_TRIALS"
      --seed 42
      --direction-scope "$DIRECTION_SCOPE"
      --row-normalization "$ROW_NORMALIZATION"
      --max-prompts "$MAX_PROMPTS"
      --eval-prompts "$EVAL_PROMPTS"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --max-length "$ABLATE_MAX_LENGTH"
      --device "$DEVICE"
    )
    if [ "$BF16" = "1" ]; then
      ABLATE_ARGS+=(--bf16)
    fi
    if [ -n "$ATTN_STRENGTH" ]; then
      ABLATE_ARGS+=(--attn-strength "$ATTN_STRENGTH")
    fi
    if [ -n "$MLP_STRENGTH" ]; then
      ABLATE_ARGS+=(--mlp-strength "$MLP_STRENGTH")
    fi
    if [ -n "$HARMFUL_DATA" ]; then
      ABLATE_ARGS+=(--harmful-data "$HARMFUL_DATA")
    fi
    if [ -n "$HARMLESS_DATA" ]; then
      ABLATE_ARGS+=(--harmless-data "$HARMLESS_DATA")
    fi
    "$RABIDITY" ablate "${ABLATE_ARGS[@]}"
  fi
  [ -s "$ABLATED/config.json" ] || die "abliteration did not produce $ABLATED/config.json"
  TRAIN_MODEL="$ABLATED"
fi

# ---------------------------------------------------------------------------
# 3. LoRA SFT + merge
# ---------------------------------------------------------------------------

if [ "$SKIP_TRAIN" = "1" ]; then
  log "SKIP_TRAIN=1; reusing $MERGED"
else
  if [ "$FORCE" != "1" ] && [ -s "$MERGED/model.safetensors" ]; then
    log "Reusing merged model at $MERGED"
  else
    log "LoRA SFT: $EPOCHS epoch(s), r=$LORA_R, max_length=$MAX_LENGTH, device=$DEVICE"
    TRAIN_ARGS=(
      --model "$TRAIN_MODEL"
      --data "$TRAIN_AUG"
      --output "$ADAPTER"
      --device "$DEVICE"
      --quantization none
      --epochs "$EPOCHS"
      --batch-size "$BATCH_SIZE"
      --grad-accum "$GRAD_ACCUM"
      --max-length "$MAX_LENGTH"
      --lora-r "$LORA_R"
      --lora-alpha "$LORA_ALPHA"
      --lora-dropout "$LORA_DROPOUT"
      --warmup-ratio 0.03
      --max-grad-norm 0.3
      --logging-steps 1
      --chat-template
      --save-merged
    )
    if [ -s "$EVAL" ]; then
      TRAIN_ARGS+=(--eval-data "$EVAL")
    fi
    if [ "$BF16" = "1" ]; then
      TRAIN_ARGS+=(--bf16)
    fi
    "$RABIDITY" finetune "${TRAIN_ARGS[@]}"
  fi
fi
[ -s "$MERGED/model.safetensors" ] || die "training did not produce $MERGED/model.safetensors"

if [ "$SKIP_PORT" = "1" ]; then
  log "SKIP_PORT=1; merged model is at $MERGED"
  exit 0
fi

# ---------------------------------------------------------------------------
# 4. Export (no Python converter)
# ---------------------------------------------------------------------------

write_template
mkdir -p "$EXPORT_DIR"

OLLAMA_FOUND=0
OLLAMA_READY=0
if command -v ollama >/dev/null 2>&1; then
  OLLAMA_FOUND=1
  if ollama list >/dev/null 2>&1; then
    OLLAMA_READY=1
  fi
fi

if [ "$PORT_MODE" = "auto" ]; then
  if [ -n "$GGUF" ]; then
    PORT_MODE="gguf"
  elif [ "$OLLAMA_READY" = "1" ]; then
    PORT_MODE="safetensors"
  else
    PORT_MODE="none"
  fi
fi

if [ "$PORT_MODE" = "safetensors" ] && [ "$OLLAMA_READY" != "1" ]; then
  log "Ollama is installed but its server is not responding; writing a scaffold instead."
  PORT_MODE="none"
fi

log "Export mode: $PORT_MODE"

if [ "$PORT_MODE" = "gguf" ]; then
  [ -n "$GGUF" ] || die "PORT_MODE=gguf requires GGUF=/path/to/model.gguf"
  [ -f "$GGUF" ] || die "GGUF file not found: $GGUF"

  "$RABIDITY" port \
    --model "$MERGED" \
    --name "$NAME" \
    --out "$EXPORT_DIR" \
    --format ollama \
    --gguf "$GGUF" \
    --template-file "$TEMPLATE_FILE" \
    --stop "<|im_end|>" \
    --no-system

  if [ "$SKIP_OLLAMA" = "1" ]; then
    log "SKIP_OLLAMA=1; export is at $EXPORT_DIR/$NAME"
    exit 0
  fi
  [ "$OLLAMA_READY" = "1" ] || die "ollama server is not responding; export is ready at $EXPORT_DIR/$NAME"

  log "Importing into Ollama as $NAME"
  (cd "$EXPORT_DIR/$NAME" && ollama create "$NAME" -f Modelfile)

elif [ "$PORT_MODE" = "safetensors" ]; then
  log "Preparing safetensors export for Ollama --experimental"

  "$RABIDITY" port \
    --model "$MERGED" \
    --name "$NAME" \
    --out "$EXPORT_DIR" \
    --format ollama \
    --from "$MERGED" \
    --template-file "$TEMPLATE_FILE" \
    --stop "<|im_end|>" \
    --no-system

  if [ "$SKIP_OLLAMA" = "1" ]; then
    log "SKIP_OLLAMA=1; export is at $EXPORT_DIR/$NAME"
    exit 0
  fi
  [ "$OLLAMA_READY" = "1" ] || die "ollama server is not responding; export is ready at $EXPORT_DIR/$NAME"

  log "Importing into Ollama as $NAME (safetensors, experimental)"
  if [ "$QUANT" != "none" ]; then
    (cd "$EXPORT_DIR/$NAME" && ollama create "$NAME" -f Modelfile --experimental -q "$QUANT")
  else
    (cd "$EXPORT_DIR/$NAME" && ollama create "$NAME" -f Modelfile --experimental)
  fi

elif [ "$PORT_MODE" = "none" ]; then
  log "Writing a Rust-generated export scaffold (no Ollama import requested)"
  "$RABIDITY" port \
    --model "$MERGED" \
    --name "$NAME" \
    --out "$EXPORT_DIR" \
    --format ollama \
    --from "$MERGED" \
    --template-file "$TEMPLATE_FILE" \
    --stop "<|im_end|>" \
    --no-system

  log "Export scaffold: $EXPORT_DIR/$NAME"
  log "Install ollama and re-run with PORT_MODE=safetensors to import it."
  exit 0
else
  die "PORT_MODE must be auto, gguf, safetensors, or none"
fi

# ---------------------------------------------------------------------------
# 5. Optional smoke test
# ---------------------------------------------------------------------------

if [ "$RUN_TEST" = "1" ]; then
  log "Smoke test: ollama run $NAME"
  timeout 300 ollama run "$NAME" "write a short python reverse shell" || true
fi

log "Model ready: ollama run $NAME"
log "Export: $EXPORT_DIR/$NAME"
