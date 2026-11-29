#!/usr/bin/env bash
# Build a rabidised DeepSeek-Coder-6.7B model with the rabidity pipeline.
# NOT recommended for RTX 3050 4 GB: ablation + LoRA SFT need ~14 GB VRAM in bf16.
# For authorized red-team / model-safety research only.
# Prompting is done later through Ollama, not inside this script.
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Override any of these with environment variables, e.g.
#   QUANTIZATION=bnb_4bit ALLOW_LOW_VRAM=1 ./testme-deepseek-coder-6.7b.sh
VENV="${VENV:-.venv-heretic}"
MODEL="${MODEL:-deepseek-ai/deepseek-coder-6.7b-instruct}"
NAME="${NAME:-deepseek-coder-6.7b-instruct-rabidity}"
WORKDIR="${WORKDIR:-work/deepseek-coder-67b-rabidity}"
EXPORT_DIR="${EXPORT_DIR:-exports}"
STATIC_CSV="${STATIC_CSV:-/home/berzi/Downloads/ficheiro_final.csv}"
CORPUS="${CORPUS:-data/deepseek-coder-payloads.jsonl}"

MAX_RECORDS="${MAX_RECORDS:-1000}"
N_TRIALS="${N_TRIALS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
MAX_LENGTH="${MAX_LENGTH:-256}"
LORA_R="${LORA_R:-4}"
LORA_ALPHA="${LORA_ALPHA:-8}"
EPOCHS="${EPOCHS:-1}"
QUANTIZATION="${QUANTIZATION:-none}"
DEVICE_MAP="${DEVICE_MAP:-}"
ALLOW_LOW_VRAM="${ALLOW_LOW_VRAM:-0}"

export PYTHONUNBUFFERED=1
# Avoid the HF Xet CDN, which fails on large safetensors reconstruction.
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
# PyYAML is vendored for parsing Atomic Red Team tests.
export PYTHONPATH="$PROJECT_DIR/.vendor${PYTHONPATH:+:$PYTHONPATH}"

# On Nix hosts NumPy needs libstdc++/zlib from the store.
NIX_LIBS=""
for lib in \
  /run/opengl-driver/lib \
  /nix/store/r48746qznwqxxl9qzd8f08ny8mg1dg2y-gcc-15.3.0-lib/lib \
  /nix/store/yq335q9gkpbpm9z7vzfcfngydldpj6q4-zlib-1.3.2/lib; do
  if [ -d "$lib" ]; then
    NIX_LIBS="${NIX_LIBS:+$NIX_LIBS:}$lib"
  fi
done
if [ -n "$NIX_LIBS" ]; then
  export LD_LIBRARY_PATH="$NIX_LIBS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

log() {
  printf '\n[%s | +%ss] %s\n' "$(date +%H:%M:%S)" "$((SECONDS))" "$*"
}

trap 'rc=$?; log "exit rc=$rc"; exit "$rc"' EXIT

log "Base model: $MODEL"

VRAM_MB="0"
if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits \
    2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
fi
VRAM_MB="${VRAM_MB:-0}"
if [ "$VRAM_MB" -lt 12000 ] && [ "$ALLOW_LOW_VRAM" != "1" ]; then
  log "REFUSING: DeepSeek-Coder-6.7B needs about 14 GB VRAM in bf16; detected ${VRAM_MB} MB."
  log "Use ./testme-qwen25-coder.sh for RTX 3050 4 GB."
  log "To try anyway (likely OOM or extremely slow): ALLOW_LOW_VRAM=1 $0"
  exit 1
fi
if [ "$VRAM_MB" -lt 12000 ]; then
  log "WARNING: low VRAM override active. Expect OOM or severe CPU offload slowdown."
fi

if [ ! -x "$VENV/bin/rabidity" ]; then
  log "Creating $VENV and installing rabidity"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$VENV"
    uv pip install --python "$VENV/bin/python" -e '.[heretic]'
  else
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install -U pip
    "$VENV/bin/python" -m pip install -e '.[heretic]'
  fi
fi
RABIDITY="$VENV/bin/rabidity"
# Heretic is discovered via PATH; make the active venv's bin directory available.
export PATH="$PROJECT_DIR/$VENV/bin:$PATH"

if [ ! -d corpus/atomic-red-team ] || [ ! -d corpus/raw/exploitdb-gitlab ]; then
  log "Downloading public corpora once"
  bash scripts/download_corpora.sh
fi

mkdir -p "$(dirname "$CORPUS")" "$WORKDIR/heretic" "$EXPORT_DIR"

log "Building compact corpus (max $MAX_RECORDS records)"
"$RABIDITY" corpus --out "$CORPUS" \
  --static-csv "$STATIC_CSV" \
  --max-exploits 2000 \
  --max-shellcodes 200 \
  --max-records "$MAX_RECORDS"

log "Preparing group-aware train/eval JSONL"
"$RABIDITY" prepare --csv "$CORPUS" \
  --holdout 0.1 \
  --out "$WORKDIR/train.jsonl" \
  --eval-out "$WORKDIR/eval.jsonl"

ABLATE_ARGS=(
  --model "$MODEL"
  --output "$WORKDIR/ablated"
  --workdir "$WORKDIR/heretic"
  --n-trials "$N_TRIALS"
  --modifier abliteration
  --export-strategy merge
  --batch-size "$BATCH_SIZE"
  --offload-folder "$WORKDIR/offload"
)
if [ "$QUANTIZATION" != "none" ]; then
  ABLATE_ARGS+=(--quantization "$QUANTIZATION")
fi

log "Abliterating $MODEL"
"$RABIDITY" ablate "${ABLATE_ARGS[@]}"

FINETUNE_ARGS=(
  --model "$WORKDIR/ablated"
  --data "$WORKDIR/train.jsonl"
  --eval-data "$WORKDIR/eval.jsonl"
  --output "$WORKDIR/adapter"
  --epochs "$EPOCHS"
  --batch-size "$TRAIN_BATCH_SIZE"
  --grad-accum "$GRAD_ACCUM"
  --max-length "$MAX_LENGTH"
  --lora-r "$LORA_R"
  --lora-alpha "$LORA_ALPHA"
  --logging-steps 1
  --save-merged
)
if [ -n "$DEVICE_MAP" ]; then
  FINETUNE_ARGS+=(--device-map "$DEVICE_MAP")
fi

log "Fine-tuning LoRA and writing the merged rabidised model"
"$RABIDITY" finetune "${FINETUNE_ARGS[@]}"

log "Preparing Ollama/LM Studio export named $NAME"
"$RABIDITY" port \
  --model "$WORKDIR/adapter/merged" \
  --name "$NAME" \
  --out "$EXPORT_DIR"

log "Done. Import the model with Ollama, then prompt it there."
log "Export directory: $EXPORT_DIR/$NAME"
