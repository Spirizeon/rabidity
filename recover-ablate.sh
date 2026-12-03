#!/usr/bin/env bash
# Continue an interrupted build-zephyr.sh run.
#
# A native abliteration killed while saving leaves
#   $WORKDIR/ablated/model.safetensors.tmp
# This script checks that file with the safetensors header.  A complete tmp is
# promoted to model.safetensors and the missing config/tokenizer files are
# copied from the base model, so the next build reuses the ablated model
# instead of spending another 12 trials on it.  A truncated tmp is deleted and
# abliteration runs again.
#
# Usage (use the same env you gave build-zephyr.sh):
#   NAME=Hawamahal ./recover-ablate.sh
#   NAME=Hawamahal USE_CORPUS=1 REUSE_CORPUS=1 ./recover-ablate.sh
#
# Switches:
#   PULL=1       git pull --ff-only first
#   NO_RESUME=1  recover only; do not run build-zephyr.sh
#   SRC=...      base model directory (auto-detected otherwise)
#   ABLATED=...  explicit ablated directory
#   WORKDIR=...  explicit work directory
#
# FORCE is always 0 here: the recovered model is reused when present.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:-HuggingFaceH4/zephyr-7b-beta}"

if [ "${PULL:-0}" = "1" ]; then
  echo "[recover] git pull --ff-only"
  git -C "$ROOT" pull --ff-only
fi

# --- locate the ablated directory -----------------------------------------
if [ -n "${ABLATED:-}" ]; then
  WORKDIR="${WORKDIR:-$(dirname "$ABLATED")}"
elif [ -n "${NAME:-}" ]; then
  WORKDIR="${WORKDIR:-$ROOT/work/$NAME}"
  ABLATED="$WORKDIR/ablated"
else
  mapfile -t found < <(find "$ROOT/work" -mindepth 3 -maxdepth 3 \
    -path '*/ablated/model.safetensors.tmp' 2>/dev/null || true)
  if [ "${#found[@]}" -eq 1 ]; then
    ABLATED="$(dirname "${found[0]}")"
    WORKDIR="$(dirname "$ABLATED")"
    NAME="$(basename "$WORKDIR")"
    echo "[recover] auto-detected: $WORKDIR"
  else
    NAME="zephyr-7b-rabidity"
    WORKDIR="$ROOT/work/$NAME"
    ABLATED="$WORKDIR/ablated"
  fi
fi

TMP="$ABLATED/model.safetensors.tmp"
FINAL="$ABLATED/model.safetensors"

echo "[recover] workdir: $WORKDIR"
echo "[recover] ablated: $ABLATED"

# --- inspect / promote the tmp --------------------------------------------
if [ -f "$TMP" ]; then
  echo "[recover] checking $TMP"
  if python3 - "$TMP" <<'PY'
import json
import os
import struct
import sys

path = sys.argv[1]
size = os.path.getsize(path)
with open(path, "rb") as handle:
    head = handle.read(8)
    if len(head) < 8:
        print("[recover] TRUNCATED: header is incomplete")
        sys.exit(2)
    header_len = struct.unpack("<Q", head)[0]
    header = json.loads(handle.read(header_len))

end = 0
count = 0
for name, info in header.items():
    if name == "__metadata__":
        continue
    count += 1
    end = max(end, info["data_offsets"][1])

expected = 8 + header_len + end
print(f"[recover] tensors={count} file={size:,} expected={expected:,}")
if size < expected:
    print(f"[recover] TRUNCATED: missing {expected - size:,} bytes")
    sys.exit(2)
if size > expected:
    print(f"[recover] note: {size - expected:,} trailing bytes")
print("[recover] COMPLETE")
PY
  then
    echo "[recover] promoting $TMP -> $FINAL"
    mv -f "$TMP" "$FINAL"
  else
    echo "[recover] deleting truncated tmp"
    rm -f "$TMP"
  fi
fi

# If there is no complete model, make sure the build script does not reuse a
# stale config.json (its reuse check is only config.json).
if [ ! -s "$FINAL" ]; then
  echo "[recover] no complete model.safetensors; clearing stale config.json"
  rm -f "$ABLATED/config.json" "$ABLATED/generation_config.json"
fi

# --- restore config/tokenizer next to the recovered weights --------------
if [ -s "$FINAL" ] && [ ! -s "$ABLATED/config.json" ]; then
  if [ -z "${SRC:-}" ] && [ -d "$MODEL" ]; then
    SRC="$MODEL"
  fi

  sanitized="$(printf '%s' "$MODEL" | tr '/:' '__')"
  if [ -z "${SRC:-}" ]; then
    for candidate in \
      "$HOME/.cache/rabidity/models/$sanitized" \
      "${RABIDITY_HOME:-}/models/$sanitized" \
      "$HOME/.cache/huggingface/hub/models--${MODEL//\//-}" \
      "/home/berzi2/.cache/rabidity/models/$sanitized"; do
      if [ -n "$candidate" ] && [ -f "$candidate/config.json" ]; then
        SRC="$candidate"
        break
      fi
    done
  fi

  if [ -z "${SRC:-}" ]; then
    echo "[recover] looking for a source model with safetensors + tokenizer.json"
    SRC="$(find /home "$HOME/.cache" -maxdepth 7 -type f -name config.json 2>/dev/null |
      while read -r config; do
        dir="$(dirname "$config")"
        if [ -f "$dir/tokenizer.json" ] && compgen -G "$dir/*.safetensors" >/dev/null; then
          printf '%s\n' "$dir"
          break
        fi
      done | head -1)"
  fi

  if [ -n "${SRC:-}" ] && [ -d "$SRC" ]; then
    echo "[recover] copying config/tokenizer from $SRC"
    for file in config.json generation_config.json tokenizer.json \
                tokenizer_config.json special_tokens_map.json vocab.json \
                merges.txt added_tokens.json chat_template.jinja tokenizer.model; do
      if [ -f "$SRC/$file" ]; then
        cp -f "$SRC/$file" "$ABLATED/$file"
      fi
    done
  else
    echo "[recover] WARNING: could not find the base model." >&2
    echo "[recover] set SRC=/path/to/base/model and rerun." >&2
  fi
fi

if [ -s "$FINAL" ] && [ -s "$ABLATED/config.json" ]; then
  echo "[recover] ablated model is ready"
else
  echo "[recover] ablated model is not ready; build will rerun abliteration"
fi

if [ "${NO_RESUME:-0}" = "1" ]; then
  echo "[recover] NO_RESUME=1; stopping"
  exit 0
fi

# --- continue --------------------------------------------------------------
export NAME MODEL WORKDIR
export FORCE=0
echo "[recover] resuming build-zephyr.sh"
exec "$ROOT/build-zephyr.sh"
