#!/usr/bin/env bash
# Download the public payload corpora used by `hmcli corpus`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/corpus/raw"
ATOMIC="$ROOT/corpus/atomic-red-team"
EXPLOITDB="$RAW/exploitdb-gitlab"

mkdir -p "$RAW" "$ATOMIC"

echo "[*] Downloading Atomic Red Team..."
curl -fL --retry 5 --retry-all-errors --max-time 900 \
  https://codeload.github.com/redcanaryco/atomic-red-team/tar.gz/refs/heads/master \
  -o "$RAW/atomic-red-team.tar.gz"

echo "[*] Extracting atomic technique YAMLs..."
tar -xzf "$RAW/atomic-red-team.tar.gz" -C "$ATOMIC" --strip-components=1 \
  --wildcards '*/atomics/*.yaml'

if [ ! -d "$EXPLOITDB/.git" ]; then
  echo "[*] Cloning ExploitDB from GitLab..."
  git clone --depth 1 --single-branch \
    https://gitlab.com/exploit-database/exploitdb.git "$EXPLOITDB"
else
  echo "[*] ExploitDB already present; skipping clone."
fi

echo "[*] Installing PyYAML into .vendor..."
uv pip install --python "$(command -v python3)" --target "$ROOT/.vendor" pyyaml

echo "[*] Done. Build a dataset with:"
echo "    cd '$ROOT'"
echo "    PYTHONPATH=src:.vendor python3 -m hmcli corpus --out data/payloads.jsonl"
