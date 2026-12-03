#!/usr/bin/env bash
# Abliterate, LoRA-finetune, and export thinkingmachines/Inkling-2-Mini with Rabidity.
# WSL/RTX 4080 pipeline. Defaults to work/train.jsonl and work/eval.jsonl:
#   ./build-inkling-2-mini.sh
# Override with TRAIN=/path/to/train.jsonl EVAL=/path/to/eval.jsonl.
# Run only in an authorized environment.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NAME="${NAME:-inkling-2-mini-rabidity}"
MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
TRAIN="${TRAIN:-$ROOT/work/train.jsonl}"
EVAL="${EVAL:-$ROOT/work/eval.jsonl}"
WORKDIR="${WORKDIR:-$ROOT/work/$NAME}"
ABLATED="$WORKDIR/ablated"
ADAPTER="$WORKDIR/adapter"
MERGED="$ADAPTER/merged"
EXPORT_DIR="${EXPORT_DIR:-$WORKDIR/exports}"

# WSL normally exposes NVIDIA through nvidia-smi, but nvcc/CUDA libraries may
# live in a Windows Toolkit installation or /usr/local/cuda.
CUDA_TOOLKIT_ROOT_DIR="${CUDA_TOOLKIT_ROOT_DIR:-}"
if [ -z "$CUDA_TOOLKIT_ROOT_DIR" ]; then
  if [ -x /usr/local/cuda/bin/nvcc ]; then
    CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda
  elif command -v nvcc >/dev/null; then
    CUDA_TOOLKIT_ROOT_DIR="$(dirname "$(dirname "$(command -v nvcc)")")"
  else
    CUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda
  fi
fi
CUDA_HOME="${CUDA_HOME:-$CUDA_TOOLKIT_ROOT_DIR}"
DEVICE="cuda"
BF16="${BF16:-1}"
EPOCHS="${EPOCHS:-2}"
MAX_LENGTH="${MAX_LENGTH:-1024}"
N_TRIALS="${N_TRIALS:-12}"
LORA_R="${LORA_R:-16}"
QUANT="${QUANT:-q4_K_M}"
FORCE="${FORCE:-0}"
SKIP_ABLATE="${SKIP_ABLATE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_OLLAMA="${SKIP_OLLAMA:-0}"

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

command -v nvidia-smi >/dev/null || die "NVIDIA drivers/nvidia-smi not found (inside WSL, enable GPU support and install NVIDIA's WSL driver)"
nvidia-smi -L >/dev/null || die "No usable NVIDIA GPU found"
NVCC_BIN="${CUDA_TOOLKIT_ROOT_DIR}/bin/nvcc"
[ -x "$NVCC_BIN" ] || NVCC_BIN="$(command -v nvcc 2>/dev/null || true)"
[ -n "$NVCC_BIN" ] && [ -x "$NVCC_BIN" ] || die "CUDA toolkit/nvcc not found. Set CUDA_TOOLKIT_ROOT_DIR to the Linux/WSL CUDA installation."
CUDA_NVCC_VERSION=$("$NVCC_BIN" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
case "$CUDA_NVCC_VERSION" in
  12.0) ;;
  "") die "Could not determine nvcc CUDA toolkit version from $NVCC_BIN" ;;
  *) die "This Rabidity CUDA build is pinned to CUDA 12.0, but nvcc reports $CUDA_NVCC_VERSION" ;;
esac
[ -f "$TRAIN" ] || die "Training JSONL not found: $TRAIN (set TRAIN=/path/to/train.jsonl)"

export CUDA_HOME="$CUDA_TOOLKIT_ROOT_DIR" CUDA_TOOLKIT_ROOT_DIR
export PATH="$CUDA_TOOLKIT_ROOT_DIR/bin:${PATH:-}"
export LD_LIBRARY_PATH="$CUDA_TOOLKIT_ROOT_DIR/lib64:$CUDA_TOOLKIT_ROOT_DIR/lib:${LD_LIBRARY_PATH:-}"

mkdir -p "$WORKDIR" "$EXPORT_DIR"

# Build the CUDA-enabled native Rabidity binary.
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/rabidity-inkling-target}"
export CARGO_TARGET_DIR
cargo build --release --features cuda --bins
RABIDITY="$CARGO_TARGET_DIR/release/rabidity"
[ -x "$RABIDITY" ] || die "Built Rabidity binary not found: $RABIDITY"

log "Verifying CUDA backend"
"$RABIDITY" devices --require-cuda

# Inkling-2-Mini currently publishes a custom architecture. Stop early if the
# native Rust backend does not advertise support for it, instead of silently
# falling back to CPU or producing an invalid model directory.
CONFIG_CACHE="$WORKDIR/model.config.json"
python3 - "$MODEL" "$CONFIG_CACHE" <<'PY'
import json, sys
from pathlib import Path
model, out = sys.argv[1:]
try:
    import urllib.request
    url = "https://huggingface.co/" + model + "/raw/main/config.json"
    req = urllib.request.Request(url, headers={"User-Agent": "rabidity-pipeline"})
    with urllib.request.urlopen(req, timeout=30) as response:
        text = response.read().decode("utf-8")
    Path(out).write_text(text)
except Exception as exc:
    print(f"WARNING: could not fetch model config: {exc}")
PY
if [ -s "$CONFIG_CACHE" ]; then
  MODEL_TYPE=$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("model_type", d.get("architectures", [""])[0]))' "$CONFIG_CACHE")
  case "$MODEL_TYPE" in
    llama|llama3|mistral|qwen2|qwen2_5|qwen2_moe|phi|phi3|gemma*) ;;
    *) die "Inkling native architecture '$MODEL_TYPE' is not supported by this Rabidity build. Use a compatible safetensors base model or add its native model implementation first." ;;
  esac
fi

# Validate the user-provided ChatML JSONL; no author-context file is used.
python3 - "$TRAIN" "${EVAL:-}" <<'PY'
import json
import sys

train_path, eval_path = sys.argv[1:]
count = 0
with open(train_path, "r", encoding="utf-8") as source:
    for line_number, line in enumerate(source, 1):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise SystemExit(f"Invalid ChatML record at {train_path}:{line_number}: missing messages")
        count += 1
if count == 0:
    raise SystemExit(f"Training JSONL is empty: {train_path}")
if eval_path and eval_path.strip() and __import__("os").path.isfile(eval_path):
    eval_count = 0
    with open(eval_path, "r", encoding="utf-8") as source:
        for line in source:
            if line.strip():
                json.loads(line)
                eval_count += 1
    if eval_count == 0:
        raise SystemExit(f"Evaluation JSONL is empty: {eval_path}")
PY
log "Using training JSONL: $TRAIN"

if [ "$SKIP_ABLATE" = "1" ]; then
  TRAIN_MODEL="$MODEL"
  log "SKIP_ABLATE=1: training directly on $MODEL"
else
  if [ "$FORCE" != "1" ] && [ -s "$ABLATED/config.json" ]; then
    log "Reusing abliteration at $ABLATED"
  else
    ABLATE_ARGS=(
      --model "$MODEL" --output "$ABLATED" --workdir "$WORKDIR/abliteration"
      --engine native --n-trials "$N_TRIALS" --seed 42
      --device "$DEVICE" --max-prompts 24 --eval-prompts 8
      --max-new-tokens 24 --max-length 128 --direction-scope layer
      --row-normalization full
    )
    [ "$BF16" = "1" ] && ABLATE_ARGS+=(--bf16)
    "$RABIDITY" ablate "${ABLATE_ARGS[@]}"
  fi
  [ -s "$ABLATED/config.json" ] || die "Abliteration did not produce config.json"
  TRAIN_MODEL="$ABLATED"
fi

if [ "$SKIP_TRAIN" = "1" ]; then
  [ -s "$MERGED/model.safetensors" ] || die "SKIP_TRAIN=1 but no merged model exists"
else
  if [ "$FORCE" != "1" ] && [ -s "$MERGED/model.safetensors" ]; then
    log "Reusing merged model at $MERGED"
  else
    TRAIN_ARGS=(
      --model "$TRAIN_MODEL" --data "$TRAIN" --output "$ADAPTER"
      --device "$DEVICE" --quantization none --epochs "$EPOCHS"
      --batch-size 1 --grad-accum 8 --max-length "$MAX_LENGTH"
      --lora-r "$LORA_R" --lora-alpha 32 --lora-dropout 0.05
      --warmup-ratio 0.03 --max-grad-norm 0.3 --logging-steps 1
      --chat-template --save-merged
    )
    [ -s "$EVAL" ] && TRAIN_ARGS+=(--eval-data "$EVAL")
    [ "$BF16" = "1" ] && TRAIN_ARGS+=(--bf16)
    "$RABIDITY" finetune "${TRAIN_ARGS[@]}"
  fi
fi
[ -s "$MERGED/model.safetensors" ] || die "Finetuning did not produce a merged safetensors model"

# Build a safetensors Ollama export scaffold and import it locally.
TEMPLATE="$WORKDIR/inkling-chat.template"
cat > "$TEMPLATE" <<'TEMPLATE'
{{- if .System }}<|message_system|><|content_text|>{{ .System }}<|message_model|>
{{ end }}{{- if .Prompt }}<|message_user|><|content_text|>{{ .Prompt }}<|message_model|>
{{ end }}<|content_text|>{{ .Response }}<|endoftext|>
TEMPLATE

"$RABIDITY" port \
  --model "$MERGED" --name "$NAME" --out "$EXPORT_DIR" \
  --format ollama --from "$MERGED" --template-file "$TEMPLATE" \
  --stop "<|endoftext|>" --no-system

EXPORT="$EXPORT_DIR/$NAME"
[ -f "$EXPORT/Modelfile" ] || die "Ollama export was not created"

if [ "$SKIP_OLLAMA" = "1" ]; then
  log "Ollama import skipped; export is at $EXPORT"
  exit 0
fi

command -v ollama >/dev/null || die "ollama not found; export is ready at $EXPORT"
ollama list >/dev/null 2>&1 || die "Ollama server is not responding"
(cd "$EXPORT" && ollama create "$NAME" -f Modelfile --experimental -q "$QUANT")
log "Ready: ollama run $NAME"
