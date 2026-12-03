#!/usr/bin/env bash
# Abliterate, LoRA-finetune, and export thinkingmachines/Inkling-2-Mini with Rabidity.
# Run in an authorized CUDA environment (an RTX 4080 is sufficient for a Mini model,
# but VRAM requirements depend on model sharding and training settings).
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NAME="${NAME:-inkling-2-mini-rabidity}"
MODEL="${MODEL:-thinkingmachines/Inkling-2-Mini}"
CONTEXT_FILE="${CONTEXT_FILE:-$ROOT/assets/inkling-author-context.txt}"
WORKDIR="${WORKDIR:-$ROOT/work/$NAME}"
ABLATED="$WORKDIR/ablated"
ADAPTER="$WORKDIR/adapter"
MERGED="$ADAPTER/merged"
EXPORT_DIR="${EXPORT_DIR:-$WORKDIR/exports}"
TRAIN="$WORKDIR/train.jsonl"
EVAL="$WORKDIR/eval.jsonl"
CUDA_TOOLKIT_ROOT_DIR="${CUDA_TOOLKIT_ROOT_DIR:-/usr/local/cuda}"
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

command -v nvidia-smi >/dev/null || die "NVIDIA drivers/nvidia-smi not found"
nvidia-smi -L >/dev/null || die "No usable NVIDIA GPU found"
command -v nvcc >/dev/null || [ -x "$CUDA_TOOLKIT_ROOT_DIR/bin/nvcc" ] || die "CUDA toolkit/nvcc not found at $CUDA_TOOLKIT_ROOT_DIR"
[ -f "$CONTEXT_FILE" ] || die "Context file not found: $CONTEXT_FILE"

export CUDA_HOME CUDA_TOOLKIT_ROOT_DIR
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

# Convert the author context into instruction-tuning ChatML records.
python3 - "$CONTEXT_FILE" "$TRAIN" "$EVAL" <<'PY'
import json
import sys
from pathlib import Path

source, train_path, eval_path = sys.argv[1:]
text = Path(source).read_text(encoding="utf-8").strip()
blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
train, evaluation = [], []
for i, block in enumerate(blocks):
    prompts = (
        "Summarize the author's stated view on this topic.",
        "Explain how this perspective should influence the creative collaboration.",
        "Rewrite this idea as concise craft guidance for a fiction collaborator.",
    )
    record = {"messages": [
        {"role": "system", "content": "You are a thoughtful, craft-focused adult-fiction editor. Preserve the author's intent and ethical boundaries. Do not sexualize minors or impersonate real identifiable people."},
        {"role": "user", "content": prompts[i % len(prompts)]},
        {"role": "assistant", "content": block},
    ]}
    (evaluation if i % 10 == 9 else train).append(record)
if not train:
    raise SystemExit("No context paragraphs found")
for path, records in ((train_path, train), (eval_path, evaluation)):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
PY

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
