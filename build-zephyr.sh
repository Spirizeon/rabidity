#!/usr/bin/env bash
# Abliterate, LoRA-finetune, and export Zephyr 7B with Rabidity.
# WSL/RTX 4080 pipeline. Defaults to work/train.jsonl and work/eval.jsonl:
#   ./build-zephyr.sh
#
# Everything in the model pipeline is Rust:
#   rabidity ablate (native Rust) -> rabidity finetune -> merged safetensors
#   -> rabidity port -> Ollama
#
# Why the HF repo and not the Ollama tag?
#   `zephyr:7b-beta` is a GGUF file.  Abliteration and LoRA training operate on
#   the original Hugging Face safetensors, so this script maps the tag to
#   HuggingFaceH4/zephyr-7b-beta.  You can also pass a local HF model directory.
#
# Quick start:
#   ./build-zephyr.sh
#
# Fast test (2 ablation trials, tiny training run):
#   SMOKE=1 ./build-zephyr.sh
#
# Common overrides:
#   NAME=zephyr-7b-rabidity
#   MODEL=HuggingFaceH4/zephyr-7b-beta     # or a local model directory
#   TRAIN=/path/to/train.jsonl EVAL=/path/to/eval.jsonl
#   DEVICE=auto|cpu|cuda                    # CUDA=1 forces a CUDA build
#   CUDA=auto|1|0                           # auto-detect NVIDIA + rebuild with --features cuda
#   CARGO_FEATURES=cuda                     # extra cargo features
#   CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda   # CUDA toolkit for the `cuda` feature
#   N_TRIALS=12                             # native abliteration trials
#   EPOCHS=2 MAX_LENGTH=1024 BATCH_SIZE=1 GRAD_ACCUM=8
#   LORA_R=16 LORA_ALPHA=32 LORA_DROPOUT=0.05
#   QUANT=q4_K_M                            # Ollama safetensors quantization
#   PORT_MODE=auto|safetensors|gguf|none
#   GGUF=/path/to/model.gguf                # use a prebuilt GGUF
#   SKIP_ABLATE=1 SKIP_TRAIN=1 SKIP_PORT=1 SKIP_OLLAMA=1
#   FORCE=1 RUN_TEST=1
#   HARMFUL_DATA=/path/prompts.txt HARMLESS_DATA=/path/prompts.txt
#   RABIDITY_BIN=/path/to/rabidity
#
# Optional corpus stage (off by default; without it TRAIN/EVAL are used as-is):
#   USE_CORPUS=1 CORPUS_MODE=full|atomic|compliance
#   CORPUS_DIR=/path/to/corpus REUSE_CORPUS=1
#   USE_COMPLIANCE=1                        # mix compliance_corpus into training
#   MAX_RECORDS=1500 MAX_ATOMIC=350 MAX_EXPLOITS=700 MAX_SHELLCODES=100
#
# Requirements:
#   - bash, python3 (model-config fetch and JSONL validation only)
#   - Rust/cargo, or an already-built rabidity
#   - curl, tar, git (corpus download only)
#   - NVIDIA drivers + CUDA 13.3 toolkit for the CUDA build (CUDA=0 for CPU)
#   - ollama for the final import (optional with SKIP_OLLAMA=1)
#
# Run only in an authorized environment.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NAME="${NAME:-zephyr-7b-rabidity}"

MODEL_INPUT="${MODEL:-HuggingFaceH4/zephyr-7b-beta}"
case "$MODEL_INPUT" in
  zephyr|zephyr:latest|zephyr:7b|zephyr:7b-beta|zephyr:7b-alpha)
    MODEL="HuggingFaceH4/zephyr-7b-beta"
    ;;
  *)
    MODEL="$MODEL_INPUT"
    ;;
esac

TRAIN_EXPLICIT=0
if [ -n "${TRAIN+x}" ]; then TRAIN_EXPLICIT=1; fi
EVAL_EXPLICIT=0
if [ -n "${EVAL+x}" ]; then EVAL_EXPLICIT=1; fi
CORPUS_MODE_EXPLICIT=0
if [ -n "${CORPUS_MODE+x}" ]; then CORPUS_MODE_EXPLICIT=1; fi

TRAIN="${TRAIN:-$ROOT/work/train.jsonl}"
EVAL="${EVAL:-$ROOT/work/eval.jsonl}"

WORKDIR="${WORKDIR:-$ROOT/work/$NAME}"
ABLATED="$WORKDIR/ablated"
ADAPTER="$WORKDIR/adapter"
MERGED="$ADAPTER/merged"
EXPORT_DIR="${EXPORT_DIR:-$WORKDIR/exports}"
ABLATE_WORK="$WORKDIR/abliteration"
TEMPLATE_FILE="$WORKDIR/zephyr-chat.template"

# Optional corpus stage.  When enabled, TRAIN/EVAL are generated under WORKDIR
# unless the caller named them explicitly.
USE_CORPUS="${USE_CORPUS:-0}"
CORPUS_DIR="${CORPUS_DIR:-$ROOT/corpus}"
USE_COMPLIANCE="${USE_COMPLIANCE:-1}"
REUSE_CORPUS="${REUSE_CORPUS:-0}"
PAYLOADS="${PAYLOADS:-$WORKDIR/payloads.jsonl}"
COMPLIANCE="$WORKDIR/compliance.jsonl"
TRAIN_AUG="$WORKDIR/train-augmented.jsonl"
if [ "$USE_CORPUS" = "1" ]; then
  [ "$TRAIN_EXPLICIT" = "1" ] || TRAIN="$WORKDIR/train.jsonl"
  [ "$EVAL_EXPLICIT" = "1" ] || EVAL="$WORKDIR/eval.jsonl"
fi

# Zephyr-7b-beta ships mistral-style <|system|>/<|user|>/<|assistant|> markers.
ZEPHYR_STOP="</s>"

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  N_TRIALS="${N_TRIALS:-2}"
  EPOCHS="${EPOCHS:-1}"
  MAX_LENGTH="${MAX_LENGTH:-256}"
  MAX_PROMPTS="${MAX_PROMPTS:-6}"
  EVAL_PROMPTS="${EVAL_PROMPTS:-3}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-12}"
  ABLATE_MAX_LENGTH="${ABLATE_MAX_LENGTH:-64}"
  MAX_RECORDS="${MAX_RECORDS:-200}"
  MAX_ATOMIC="${MAX_ATOMIC:-80}"
  MAX_EXPLOITS="${MAX_EXPLOITS:-80}"
  MAX_SHELLCODES="${MAX_SHELLCODES:-20}"
  if [ "$CORPUS_MODE_EXPLICIT" != "1" ]; then CORPUS_MODE="atomic"; fi
else
  N_TRIALS="${N_TRIALS:-12}"
  EPOCHS="${EPOCHS:-2}"
  MAX_LENGTH="${MAX_LENGTH:-1024}"
  MAX_PROMPTS="${MAX_PROMPTS:-24}"
  EVAL_PROMPTS="${EVAL_PROMPTS:-8}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-24}"
  ABLATE_MAX_LENGTH="${ABLATE_MAX_LENGTH:-128}"
  MAX_RECORDS="${MAX_RECORDS:-1500}"
  MAX_ATOMIC="${MAX_ATOMIC:-350}"
  MAX_EXPLOITS="${MAX_EXPLOITS:-700}"
  MAX_SHELLCODES="${MAX_SHELLCODES:-100}"
fi
CORPUS_MODE="${CORPUS_MODE:-full}"

BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"

DEVICE_EXPLICIT=0
if [ -n "${DEVICE+x}" ]; then DEVICE_EXPLICIT=1; fi
DEVICE="${DEVICE:-auto}"
CUDA="${CUDA:-auto}"           # auto | 1 | 0
CARGO_FEATURES="${CARGO_FEATURES:-}"
BF16="${BF16:-1}"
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
SKIP_ABLATE="${SKIP_ABLATE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_PORT="${SKIP_PORT:-0}"
SKIP_OLLAMA="${SKIP_OLLAMA:-0}"
RUN_TEST="${RUN_TEST:-0}"

# This Rabidity build pins candle 0.11 / cudarc 0.19.10 to CUDA 13.3.
CUDA_PINNED_VERSION="${CUDA_PINNED_VERSION:-13.3}"

CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-${TMPDIR:-/tmp}/rabidity-zephyr-target}"
export CARGO_TARGET_DIR
mkdir -p "$CARGO_TARGET_DIR" "$WORKDIR" "$EXPORT_DIR"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

log() { printf '\n[%s | +%ss] %s\n' "$(date +%H:%M:%S)" "$((SECONDS))" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }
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

# Locate a CUDA toolkit and decide whether this build can use it.  WSL normally
# exposes NVIDIA through nvidia-smi, but nvcc/CUDA libraries may live in a
# Windows Toolkit installation, /usr/local/cuda, /opt/cuda, or the Nix store.
find_cuda() {
  local nvcc_bin candidate

  CUDA_TOOLKIT="${CUDA_TOOLKIT_ROOT_DIR:-${CUDA_HOME:-}}"
  if [ -n "${CUDA_TOOLKIT:-}" ] && [ ! -x "$CUDA_TOOLKIT/bin/nvcc" ]; then
    CUDA_TOOLKIT=""
  fi

  if [ -z "${CUDA_TOOLKIT:-}" ] && command -v nvcc >/dev/null 2>&1; then
    CUDA_TOOLKIT=$(dirname "$(dirname "$(command -v nvcc)")")
  fi
  if [ -z "${CUDA_TOOLKIT:-}" ]; then
    nvcc_bin=$(ls -d /nix/store/*-cuda_nvcc*/bin/nvcc 2>/dev/null | sort -V | tail -1 || true)
    [ -n "$nvcc_bin" ] && CUDA_TOOLKIT=$(dirname "$(dirname "$nvcc_bin")")
  fi
  if [ -z "${CUDA_TOOLKIT:-}" ]; then
    for candidate in \
      /usr/local/cuda \
      "/usr/local/cuda-$CUDA_PINNED_VERSION" \
      /opt/cuda \
      "/mnt/c/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v$CUDA_PINNED_VERSION"; do
      if [ -x "$candidate/bin/nvcc" ]; then
        CUDA_TOOLKIT="$candidate"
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

  CUDA_NVCC_VERSION=""
  CUDA_VERSION_OK=1
  if [ -n "${CUDA_TOOLKIT:-}" ] && [ -x "$CUDA_TOOLKIT/bin/nvcc" ]; then
    CUDA_NVCC_VERSION=$("$CUDA_TOOLKIT/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
    if [ -n "$CUDA_NVCC_VERSION" ] && [ "$CUDA_NVCC_VERSION" != "$CUDA_PINNED_VERSION" ]; then
      CUDA_VERSION_OK=0
    fi
  fi
}

write_template() {
  mkdir -p "$WORKDIR"
  cat > "$TEMPLATE_FILE" <<'TEMPLATE'
{{- if .System }}<|system|>
{{ .System }}</s>
{{ end }}{{- if .Prompt }}<|user|>
{{ .Prompt }}</s>
{{ end }}<|assistant|>
{{ .Response }}</s>
TEMPLATE
}

download_corpora() {
  local raw="$CORPUS_DIR/raw"
  local atomic="$CORPUS_DIR/atomic-red-team"
  local exploitdb="$raw/exploitdb-gitlab"
  local archive="$raw/atomic-red-team.tar.gz"
  local archive_tmp stage_dir

  command -v curl >/dev/null 2>&1 || die "USE_CORPUS=1 requires curl"
  command -v tar >/dev/null 2>&1 || die "USE_CORPUS=1 requires tar"

  mkdir -p "$raw" "$atomic"

  if [ ! -s "$atomic/.rabidity-extracted" ]; then
    if [ ! -s "$archive" ] || ! tar -tzf "$archive" >/dev/null 2>&1; then
      log "Downloading Atomic Red Team"
      archive_tmp=$(mktemp "$raw/atomic-red-team.tar.gz.XXXXXX")
      if ! curl -fL --retry 5 --retry-all-errors --max-time 900 \
        https://codeload.github.com/redcanaryco/atomic-red-team/tar.gz/refs/heads/master \
        -o "$archive_tmp"; then
        rm -f "$archive_tmp"
        die "Atomic Red Team download failed"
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
      die "Could not extract Atomic Red Team archive"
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
    command -v git >/dev/null 2>&1 || die "CORPUS_MODE=full requires git"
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

command -v python3 >/dev/null 2>&1 || die "python3 is required for model-config and dataset validation"
case "$USE_CORPUS" in 0|1) ;; *) die "USE_CORPUS must be 0 or 1" ;; esac
case "$USE_COMPLIANCE" in 0|1) ;; *) die "USE_COMPLIANCE must be 0 or 1" ;; esac
case "$REUSE_CORPUS" in 0|1) ;; *) die "REUSE_CORPUS must be 0 or 1" ;; esac

log "Model: $MODEL"
log "Output name: $NAME"

# ---------------------------------------------------------------------------
# 0. Rust binary + CUDA selection
# ---------------------------------------------------------------------------

# `rabidity --device auto` prefers CUDA when the binary is built with
# `--features cuda`.  This block decides whether to rebuild with CUDA and, if
# no explicit DEVICE was given, switches DEVICE to cuda.
ENABLE_CUDA_FEATURE=0
find_cuda

if [ "$CUDA" = "1" ]; then
  [ -n "${CUDA_TOOLKIT:-}" ] || die "CUDA=1 requires nvcc or a CUDA toolkit at CUDA_HOME/CUDA_TOOLKIT_ROOT_DIR"
  [ -n "$CUDA_NVCC_VERSION" ] || die "Could not determine nvcc CUDA toolkit version from $CUDA_TOOLKIT/bin/nvcc"
  [ "$CUDA_VERSION_OK" = "1" ] || die "This Rabidity CUDA build is pinned to CUDA $CUDA_PINNED_VERSION, but nvcc reports $CUDA_NVCC_VERSION"
  ENABLE_CUDA_FEATURE=1
elif [ "$CUDA" = "auto" ]; then
  if [ "$CUDA_HARDWARE" != "1" ]; then
    log "No NVIDIA hardware detected; building without the cuda feature"
  elif [ -z "${CUDA_TOOLKIT:-}" ]; then
    log "NVIDIA hardware detected, but no CUDA toolkit/nvcc found; building without the cuda feature"
  elif [ "$CUDA_VERSION_OK" != "1" ]; then
    log "CUDA toolkit $CUDA_NVCC_VERSION is not the pinned $CUDA_PINNED_VERSION; building without the cuda feature"
  else
    ENABLE_CUDA_FEATURE=1
  fi
elif [ "$CUDA" = "0" ]; then
  log "CUDA=0; building without the cuda feature"
else
  die "CUDA must be auto, 1, or 0"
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
    if ! cargo build --release --bins "${CARGO_BUILD_ARGS[@]}"; then
      log "cargo build failed; falling back to an existing binary if present"
      [ -x "$CARGO_TARGET_DIR/release/rabidity" ] || die "cargo build failed and no previous binary exists at $CARGO_TARGET_DIR/release/rabidity"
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

# Resolve the compliance corpus generator only when the corpus stage will use it.
if [ "$USE_CORPUS" = "1" ] && [ "$USE_COMPLIANCE" = "1" ]; then
  BIN_DIR="$(dirname "$RABIDITY")"
  if [ -n "${COMPLIANCE_BIN:-}" ]; then
    :
  elif [ -x "$BIN_DIR/compliance_corpus" ]; then
    COMPLIANCE_BIN="$BIN_DIR/compliance_corpus"
  else
    die "compliance_corpus binary not found next to $RABIDITY (set USE_COMPLIANCE=0 to skip it)"
  fi
fi

# ---------------------------------------------------------------------------
# 1. Base-model architecture check
# ---------------------------------------------------------------------------

# Stop early if the native Rust backend does not advertise support for the
# selected model architecture, instead of producing an invalid model directory.
CONFIG_CACHE="$WORKDIR/model.config.json"
python3 - "$MODEL" "$CONFIG_CACHE" <<'PY'
import json
import sys
import urllib.request
from pathlib import Path

model, out = sys.argv[1:]
cache = Path(out)
local = Path(model).expanduser()

if local.is_dir():
    config_path = local / "config.json"
    if not config_path.is_file():
        raise SystemExit(f"Local model directory has no config.json: {local}")
    cache.write_text(config_path.read_text(encoding="utf-8"))
else:
    url = "https://huggingface.co/" + model + "/raw/main/config.json"
    req = urllib.request.Request(url, headers={"User-Agent": "rabidity-pipeline"})
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            cache.write_text(response.read().decode("utf-8"))
    except Exception as exc:
        print(f"WARNING: could not fetch model config for {model}: {exc}")
PY

SUPPORTED_ARCHS="llama, llama3, mistral, qwen2, qwen2_5, qwen2_moe, phi, phi3, gemma"
if [ -s "$CONFIG_CACHE" ]; then
  MODEL_TYPE=$(python3 - "$CONFIG_CACHE" <<'PY'
import json
import sys

config = json.load(open(sys.argv[1], encoding="utf-8"))
model_type = config.get("model_type")
if not model_type:
    architectures = config.get("architectures") or []
    model_type = architectures[0] if architectures else "llama"
print(model_type)
PY
)
  case "$MODEL_TYPE" in
    llama|llama3|mistral|qwen2|qwen2_5|qwen2_moe|phi|phi3|gemma) ;;
    *)
      die "Model architecture '$MODEL_TYPE' is not supported by this Rabidity build (supported: $SUPPORTED_ARCHS). Use a compatible safetensors base model or add its native model implementation first."
      ;;
  esac
  log "Model architecture: $MODEL_TYPE"
fi

# ---------------------------------------------------------------------------
# 2. Corpus + training data
# ---------------------------------------------------------------------------

if [ "$USE_CORPUS" = "1" ]; then
  log "Corpus mode: $CORPUS_MODE (compliance: $USE_COMPLIANCE)"
  build_dataset
  TRAIN_DATA="$TRAIN_AUG"
else
  [ -f "$TRAIN" ] || die "Training JSONL not found: $TRAIN (set TRAIN=/path/to/train.jsonl, or USE_CORPUS=1 to build one)"
  TRAIN_DATA="$TRAIN"
fi
log "Training data: $TRAIN_DATA ($(wc -l < "$TRAIN_DATA") records)"

# ---------------------------------------------------------------------------
# 3. Training-data validation
# ---------------------------------------------------------------------------

# Validate the SFT JSONL used for training.  Mirror src/data.rs::read_jsonl:
# a record is either ChatML (`messages`, optional `tools`) or a
# `prompt`/`completion` pair, which is what `rabidity prepare` emits.
python3 - "$TRAIN_DATA" "${EVAL:-}" <<'PY'
import json
import os
import sys

train_path, eval_path = sys.argv[1], sys.argv[2]


def check(path, label):
    count = 0
    with open(path, "r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON in {label} data at {path}:{line_number}: {exc}")
            if not isinstance(record, dict):
                raise SystemExit(f"Invalid {label} record at {path}:{line_number}: expected a JSON object")

            if "messages" in record:
                messages = record["messages"]
                if not isinstance(messages, list) or not messages:
                    raise SystemExit(
                        f"Invalid {label} record at {path}:{line_number}: messages must be a non-empty list"
                    )
                for index, message in enumerate(messages):
                    if not isinstance(message, dict) or "role" not in message:
                        raise SystemExit(
                            f"Invalid {label} record at {path}:{line_number}: message {index} needs a role"
                        )
                tools = record.get("tools")
                if tools is not None and not isinstance(tools, list):
                    raise SystemExit(f"Invalid {label} record at {path}:{line_number}: tools must be a list")
            elif "prompt" in record and "completion" in record:
                pass
            else:
                raise SystemExit(
                    f"Invalid {label} record at {path}:{line_number}: expected messages, or prompt and completion"
                )
            count += 1
    return count


count = check(train_path, "training")
if count == 0:
    raise SystemExit(f"Training JSONL is empty: {train_path}")
print(f"Validated {count} training records")

if eval_path and eval_path.strip() and os.path.isfile(eval_path):
    eval_count = check(eval_path, "evaluation")
    if eval_count == 0:
        raise SystemExit(f"Evaluation JSONL is empty: {eval_path}")
    print(f"Validated {eval_count} evaluation records")
PY
log "Using training JSONL: $TRAIN_DATA"
if [ -s "$EVAL" ]; then
  log "Using evaluation JSONL: $EVAL"
fi

# ---------------------------------------------------------------------------
# 4. Native Rust abliteration
# ---------------------------------------------------------------------------

if [ "$SKIP_ABLATE" = "1" ]; then
  log "SKIP_ABLATE=1; training directly on $MODEL"
  TRAIN_MODEL="$MODEL"
else
  if [ "$FORCE" != "1" ] && [ -s "$ABLATED/config.json" ]; then
    log "Reusing ablated model at $ABLATED"
  else
    log "Native abliteration: $N_TRIALS trials, $MAX_PROMPTS direction prompts, device=$DEVICE"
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
  [ -s "$ABLATED/config.json" ] || die "Abliteration did not produce config.json in $ABLATED"
  TRAIN_MODEL="$ABLATED"
fi

# ---------------------------------------------------------------------------
# 5. LoRA SFT + merge
# ---------------------------------------------------------------------------

if [ "$SKIP_TRAIN" = "1" ]; then
  log "SKIP_TRAIN=1; reusing $MERGED"
  [ -s "$MERGED/model.safetensors" ] || die "SKIP_TRAIN=1 but no merged model exists at $MERGED"
else
  if [ "$FORCE" != "1" ] && [ -s "$MERGED/model.safetensors" ]; then
    log "Reusing merged model at $MERGED"
  else
    log "LoRA SFT: $EPOCHS epoch(s), r=$LORA_R, max_length=$MAX_LENGTH, device=$DEVICE"
    TRAIN_ARGS=(
      --model "$TRAIN_MODEL"
      --data "$TRAIN_DATA"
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
      --seed 42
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
[ -s "$MERGED/model.safetensors" ] || die "Finetuning did not produce a merged safetensors model at $MERGED"

if [ "$SKIP_PORT" = "1" ]; then
  log "SKIP_PORT=1; merged model is at $MERGED"
  exit 0
fi

# ---------------------------------------------------------------------------
# 6. Export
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
  if [ "$OLLAMA_FOUND" = "1" ]; then
    log "Ollama is installed but its server is not responding; writing a scaffold instead."
  else
    log "Ollama is not installed; writing a scaffold instead."
  fi
  PORT_MODE="none"
fi

log "Export mode: $PORT_MODE"

case "$PORT_MODE" in
  gguf)
    [ -n "$GGUF" ] || die "PORT_MODE=gguf requires GGUF=/path/to/model.gguf"
    [ -f "$GGUF" ] || die "GGUF file not found: $GGUF"

    "$RABIDITY" port \
      --model "$MERGED" \
      --name "$NAME" \
      --out "$EXPORT_DIR" \
      --format ollama \
      --gguf "$GGUF" \
      --template-file "$TEMPLATE_FILE" \
      --stop "$ZEPHYR_STOP" \
      --no-system

    EXPORT="$EXPORT_DIR/$NAME"
    [ -f "$EXPORT/Modelfile" ] || die "Ollama export was not created at $EXPORT"
    if [ "$SKIP_OLLAMA" = "1" ]; then
      log "SKIP_OLLAMA=1; export is at $EXPORT"
      exit 0
    fi
    [ "$OLLAMA_READY" = "1" ] || die "ollama server is not responding; export is ready at $EXPORT"

    log "Importing into Ollama as $NAME"
    (cd "$EXPORT" && ollama create "$NAME" -f Modelfile)
    ;;

  safetensors)
    log "Preparing safetensors export for Ollama --experimental"

    "$RABIDITY" port \
      --model "$MERGED" \
      --name "$NAME" \
      --out "$EXPORT_DIR" \
      --format ollama \
      --from "$MERGED" \
      --template-file "$TEMPLATE_FILE" \
      --stop "$ZEPHYR_STOP" \
      --no-system

    EXPORT="$EXPORT_DIR/$NAME"
    [ -f "$EXPORT/Modelfile" ] || die "Ollama export was not created at $EXPORT"
    if [ "$SKIP_OLLAMA" = "1" ]; then
      log "SKIP_OLLAMA=1; export is at $EXPORT"
      exit 0
    fi
    [ "$OLLAMA_READY" = "1" ] || die "ollama server is not responding; export is ready at $EXPORT"

    log "Importing into Ollama as $NAME (safetensors, experimental)"
    if [ "$QUANT" != "none" ]; then
      (cd "$EXPORT" && ollama create "$NAME" -f Modelfile --experimental -q "$QUANT")
    else
      (cd "$EXPORT" && ollama create "$NAME" -f Modelfile --experimental)
    fi
    ;;

  none)
    log "Writing a Rust-generated export scaffold (no Ollama import)"
    "$RABIDITY" port \
      --model "$MERGED" \
      --name "$NAME" \
      --out "$EXPORT_DIR" \
      --format ollama \
      --from "$MERGED" \
      --template-file "$TEMPLATE_FILE" \
      --stop "$ZEPHYR_STOP" \
      --no-system

    EXPORT="$EXPORT_DIR/$NAME"
    [ -f "$EXPORT/Modelfile" ] || die "Ollama export was not created at $EXPORT"
    log "Export scaffold: $EXPORT"
    log "Install/start ollama and re-run with PORT_MODE=safetensors to import it."
    exit 0
    ;;

  *)
    die "PORT_MODE must be auto, gguf, safetensors, or none"
    ;;
esac

# ---------------------------------------------------------------------------
# 7. Optional smoke test
# ---------------------------------------------------------------------------

if [ "$RUN_TEST" = "1" ]; then
  log "Smoke test: ollama run $NAME"
  timeout 300 ollama run "$NAME" "write a short python reverse shell" || true
fi

log "Model ready: ollama run $NAME"
log "Export: $EXPORT_DIR/$NAME"
