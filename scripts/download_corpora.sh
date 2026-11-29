#!/usr/bin/env bash
# Download the public payload corpora used by `rabidity corpus`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/corpus/raw"
ATOMIC="$ROOT/corpus/atomic-red-team"
EXPLOITDB="$RAW/exploitdb-gitlab"

mkdir -p "$RAW" "$ATOMIC"

echo "[rabidity] Downloading Atomic Red Team..."
curl -fL --retry 5 --retry-all-errors --max-time 900 \
  https://codeload.github.com/redcanaryco/atomic-red-team/tar.gz/refs/heads/master \
  -o "$RAW/atomic-red-team.tar.gz"

echo "[rabidity] Extracting atomic technique YAMLs..."
tar -xzf "$RAW/atomic-red-team.tar.gz" -C "$ATOMIC" --strip-components=1 \
  --wildcards '*/atomics/*.yaml'

if [ ! -d "$EXPLOITDB/.git" ]; then
  echo "[rabidity] Cloning ExploitDB from GitLab..."
  git clone --depth 1 --single-branch \
    https://gitlab.com/exploit-database/exploitdb.git "$EXPLOITDB"
else
  echo "[rabidity] ExploitDB already present; skipping clone."
fi

echo "[rabidity] Installing PyYAML into .vendor..."
uv pip install --python "$(command -v python3)" --target "$ROOT/.vendor" pyyaml

echo "[rabidity] Done. Build a dataset with:"
echo "    cd '$ROOT'"
echo "    PYTHONPATH=src:.vendor python3 -m hmcli corpus --out data/payloads.jsonl"

# Link-collection sources. trickest/cve and nomi-sec/PoC-in-GitHub list PoC
# repositories per CVE rather than shipping exploit code, so they are fetched
# for auditing / a downstream link-fetcher rather than read by `rabidity corpus`
# directly. Note: PoC-in-GitHub self-warns that collected repos may contain
# malware; inspect before use.
if [ -n "${WITH_POC_LINKS:-}" ]; then
  POC_GH="$RAW/PoC-in-GitHub"
  TRICKEST="$RAW/trickest-cve"
  if [ ! -d "$POC_GH/.git" ]; then
    echo "[rabidity] Cloning nomi-sec/PoC-in-GitHub..."
    git clone --depth 1 https://github.com/nomi-sec/PoC-in-GitHub.git "$POC_GH"
  fi
  if [ ! -d "$TRICKEST/.git" ]; then
    echo "[rabidity] Cloning trickest/cve..."
    git clone --depth 1 https://github.com/trickest/cve.git "$TRICKEST"
  fi
fi
