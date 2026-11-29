#!/usr/bin/env bash
# Build a rabidised Qwen2.5-Coder-1.5B model with the rabidity pipeline.
# Recommended for the RTX 3050 4 GB laptop GPU.
# For authorized red-team / model-safety research only.
# Prompting is done later through Ollama, not inside this script.
set -Eeuo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Override any of these with environment variables, e.g.
#   MODEL=Qwen/Qwen2.5-Coder-3B-Instruct ./testme-qwen25-coder.sh
VENV="${VENV:-.venv-heretic}"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
NAME="${NAME:-Qwen2.5-Coder-1.5B-Instruct-rabidity}"
WORKDIR="${WORKDIR:-work/qwen25-coder-rabidity}"
EXPORT_DIR="${EXPORT_DIR:-exports}"
STATIC_CSV="${STATIC_CSV:-/home/berzi/Downloads/ficheiro_final.csv}"
CORPUS="${CORPUS:-data/qwen25-coder-payloads.jsonl}"

MAX_RECORDS="${MAX_RECORDS:-1000}"
N_TRIALS="${N_TRIALS:-1}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
MAX_LENGTH="${MAX_LENGTH:-512}"
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
EPOCHS="${EPOCHS:-1}"
# RTX 3050 4 GB cannot hold the 1.5B model in bf16 during Heretic analysis;
# 4-bit ablation keeps it at ~1.1 GB VRAM and still exports a full-precision merge.
QUANTIZATION="${QUANTIZATION:-bnb_4bit}"
DEVICE_MAP="${DEVICE_MAP:-}"
# LoRA SFT also loads the base in 4-bit so the merged model + optimizer fit 4 GB.
DEVICE="${DEVICE:-cuda}"
QUANTIZATION_SFT="${QUANTIZATION_SFT:-bnb_4bit}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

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

log "Base model: $MODEL"
log "This 1.5B dense model is practical on RTX 3050 4 GB."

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
  --device "$DEVICE"
  --quantization "$QUANTIZATION_SFT"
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
