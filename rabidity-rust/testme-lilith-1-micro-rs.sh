#!/usr/bin/env bash
# testme: build lilith-1-micro-rs from Qwen2.5-Coder-1.5B-Instruct
#
# Pipeline (all through this repo's binaries; no source changes):
#   cargo build -> tool_corpus -> Qwen/ChatML shaping -> LoRA SFT
#   -> merged safetensors -> rabidity port -> Ollama import -> tool-call check
#
# The model is trained on the tool-calling corpus emitted by `tool_corpus`.
# Records are rewritten into the exact ChatML shape Ollama's Qwen2.5 template
# uses (system + <tools>, assistant <tool_call> JSON, <tool_response> results)
# so training and inference agree. `PARSER qwen3` + the Qwen tool template
# make Ollama return structured `tool_calls`.
#
# Usage:
#   ./testme-lilith-1-micro-rs.sh
#
# Useful overrides:
#   DEVICE=cpu|auto|cuda   BF16=1          training device / dtype
#   EPOCHS=2  TOOL_RECORDS=400  MAX_LENGTH=1024
#   QUANT=q4_K_M  NAME=lilith-1-micro-rs
#   FORCE=1                                redo every stage
#   SKIP_TRAIN=1                           reuse $WORKDIR/adapter/merged
#   SKIP_OLLAMA=1                          stop after the export
#   SMOKE=1                                tiny run (32 records, 1 epoch)
#
# Outputs:
#   $WORKDIR/tools.raw.jsonl      tool_corpus output
#   $WORKDIR/train.jsonl          shaped training data
#   $WORKDIR/adapter/merged/      merged HF model
#   $EXPORT_DIR/$NAME/            Modelfile, manifest, README
#   ollama model: $NAME
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
NAME="${NAME:-lilith-1-micro-rs}"
WORKDIR="${WORKDIR:-work/$NAME}"
EXPORT_DIR="${EXPORT_DIR:-$WORKDIR/exports}"
CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/opencode/rabidity-target}"
PROFILE="${PROFILE:-release}"

SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  TOOL_RECORDS="${TOOL_RECORDS:-32}"
  EPOCHS="${EPOCHS:-1}"
  MAX_LENGTH="${MAX_LENGTH:-1024}"
else
  TOOL_RECORDS="${TOOL_RECORDS:-400}"
  EPOCHS="${EPOCHS:-2}"
  MAX_LENGTH="${MAX_LENGTH:-1024}"
fi

LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
DEVICE="${DEVICE:-cpu}"
BF16="${BF16:-0}"
QUANT="${QUANT:-q4_K_M}"
FORCE="${FORCE:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_OLLAMA="${SKIP_OLLAMA:-0}"
OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"

SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are opencode, an AI coding agent. Use the provided tools to inspect and modify the workspace. Call a tool when it is needed and answer directly when it is not.}"

export CARGO_TARGET_DIR

log() { printf '\n[%s | +%ss] %s\n' "$(date +%H:%M:%S)" "$((SECONDS))" "$*"; }
die() { log "ERROR: $*"; exit 1; }
trap 'rc=$?; [ $rc -eq 0 ] && log "done in $((SECONDS / 60))m" || log "failed rc=$rc"; exit $rc' EXIT

# ---------------------------------------------------------------------------
# Toolchain
# ---------------------------------------------------------------------------

find_cargo() {
  command -v cargo >/dev/null 2>&1 && return 0
  # NixOS: cargo/rustc are often in the store but not on PATH.
  local cargo_bin rustc_bin
  cargo_bin=$(ls -d /nix/store/*-cargo-*/bin/cargo 2>/dev/null | sort -V | tail -1 || true)
  rustc_bin=$(ls -d /nix/store/*-rustc-wrapper-*/bin/rustc 2>/dev/null | sort -V | tail -1 || true)
  if [ -n "$cargo_bin" ] && [ -n "$rustc_bin" ]; then
    export PATH="$(dirname "$rustc_bin"):$(dirname "$cargo_bin"):$PATH"
    return 0
  fi
  return 1
}

find_cargo || die "cargo not found (install Rust or open a shell where cargo is on PATH)"
command -v ollama >/dev/null 2>&1 || die "ollama not found"
command -v python3 >/dev/null 2>&1 || die "python3 not found"

BIN_DIR="$CARGO_TARGET_DIR/$PROFILE"
RABIDITY="$BIN_DIR/rabidity"
TOOL_CORPUS="$BIN_DIR/tool_corpus"

mkdir -p "$WORKDIR" "$EXPORT_DIR"

log "Building rabidity ($PROFILE)"
if [ "$PROFILE" = "release" ]; then
  cargo build --release --bins
else
  cargo build --bins
fi
[ -x "$RABIDITY" ] || die "missing $RABIDITY"
[ -x "$TOOL_CORPUS" ] || die "missing $TOOL_CORPUS"

# ---------------------------------------------------------------------------
# Base model
# ---------------------------------------------------------------------------

resolve_base() {
  if [ -d "$MODEL" ]; then
    printf '%s\n' "$MODEL"
    return
  fi
  local hub slug snap
  hub="${HF_HOME:-$HOME/.cache/huggingface}/hub"
  slug="models--${MODEL//\//--}"
  if [ -d "$hub/$slug/snapshots" ]; then
    snap=$(find "$hub/$slug/snapshots" -mindepth 1 -maxdepth 1 -type d | head -1)
    if [ -n "$snap" ] && [ -f "$snap/config.json" ]; then
      printf '%s\n' "$snap"
      return
    fi
  fi
  printf '%s\n' "$MODEL"
}

BASE_MODEL="$(resolve_base)"
log "Base model: $BASE_MODEL"
log "Output name: $NAME"

# ---------------------------------------------------------------------------
# 1. Tool-calling corpus
# ---------------------------------------------------------------------------

RAW_TRAIN="$WORKDIR/tools.raw.jsonl"
RAW_EVAL="$WORKDIR/tools.eval.raw.jsonl"

if [ "$FORCE" = "1" ] || [ ! -s "$RAW_TRAIN" ]; then
  log "Generating $TOOL_RECORDS tool-calling records"
  "$TOOL_CORPUS" \
    --out "$RAW_TRAIN" \
    --eval-out "$RAW_EVAL" \
    --count "$TOOL_RECORDS" \
    --holdout 0.1 \
    --seed 42
else
  log "Reusing $RAW_TRAIN"
fi

# ---------------------------------------------------------------------------
# 2. Shape records for Qwen2.5 ChatML (what Ollama's template produces)
# ---------------------------------------------------------------------------

TRAIN_FILE="$WORKDIR/train.jsonl"
EVAL_FILE="$WORKDIR/eval.jsonl"

log "Shaping records for the Qwen2.5 tool template"
python3 - "$RAW_TRAIN" "$TRAIN_FILE" "$RAW_EVAL" "$EVAL_FILE" "$SYSTEM_PROMPT" <<'PY'
import json
import os
import sys

train_src, train_dst, eval_src, eval_dst, system = sys.argv[1:6]


# Mirrors Ollama's qwen2.5 template: .System, then the # Tools block, for
# every tool emitted by `tool_corpus`.
def tools_block(tools):
    lines = []
    for tool in tools:
        function = tool.get("function", tool)
        lines.append(
            '{"type": "function", "function": '
            + json.dumps(function, ensure_ascii=False, separators=(",", ":"))
            + "}"
        )
    return (
        "\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools>:\n"
        "<tools>\n"
        + "\n".join(lines)
        + "\n</tools>\n\n"
        "For each function call, return a json object with function name and "
        "arguments within <tool_call></tool_call> with NO other text. Do not "
        "include any backticks or ```json.\n"
        "<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        "</tool_call>"
    )


def parse_arguments(raw):
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def shape(record):
    tools = record.get("tools") or []
    if not tools:
        raise SystemExit("record has no tools; cannot build a tool-calling example")
    messages = [m for m in record.get("messages", []) if m.get("role") != "system"]
    out = [{"role": "system", "content": system + tools_block(tools)}]
    for message in messages:
        role = message.get("role")
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function", call)
                calls.append(
                    json.dumps(
                        {
                            "name": function["name"],
                            "arguments": parse_arguments(function.get("arguments", {})),
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
            content = "<tool_call>\n" + "\n".join(calls) + "\n</tool_call>"
            if message.get("content"):
                content = message["content"] + "\n" + content
            out.append({"role": "assistant", "content": content})
        elif role == "tool":
            out.append(
                {
                    "role": "user",
                    "content": "<tool_response>\n"
                    + (message.get("content") or "")
                    + "\n</tool_response>",
                }
            )
        elif role in ("user", "assistant"):
            out.append({"role": role, "content": message.get("content") or ""})
    if not any(m["role"] == "assistant" for m in out):
        raise SystemExit("record has no assistant turn")
    return {"messages": out}


def convert(src, dst):
    count = 0
    with open(src, "r", encoding="utf-8") as handle, open(
        dst, "w", encoding="utf-8"
    ) as out:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            out.write(json.dumps(shape(json.loads(line)), ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise SystemExit(f"no records written to {dst}")
    print(f"  wrote {count} shaped records to {dst}")


convert(train_src, train_dst)
if os.path.getsize(eval_src) if os.path.exists(eval_src) else 0:
    convert(eval_src, eval_dst)
PY

# ---------------------------------------------------------------------------
# 3. LoRA SFT
# ---------------------------------------------------------------------------

MERGED="$WORKDIR/adapter/merged"

if [ "$SKIP_TRAIN" = "1" ] || { [ "$FORCE" != "1" ] && [ -s "$MERGED/model.safetensors" ]; }; then
  log "Reusing merged model at $MERGED"
else
  DTYPE_ARGS=()
  [ "$BF16" = "1" ] && DTYPE_ARGS+=(--bf16)
  log "LoRA SFT: $EPOCHS epoch(s), r=$LORA_R, max_length=$MAX_LENGTH, device=$DEVICE"
  "$RABIDITY" finetune \
    --model "$BASE_MODEL" \
    --data "$TRAIN_FILE" \
    --eval-data "$EVAL_FILE" \
    --output "$WORKDIR/adapter" \
    --device "$DEVICE" \
    --quantization none \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accum "$GRAD_ACCUM" \
    --max-length "$MAX_LENGTH" \
    --lora-r "$LORA_R" \
    --lora-alpha "$LORA_ALPHA" \
    --logging-steps 1 \
    --chat-template \
    --save-merged \
    "${DTYPE_ARGS[@]}"
fi

[ -s "$MERGED/model.safetensors" ] || die "training did not produce $MERGED/model.safetensors"

# ---------------------------------------------------------------------------
# 4. Export scaffold + Modelfile
# ---------------------------------------------------------------------------

TEMPLATE_FILE="$WORKDIR/qwen2.5-tools.template"
cat >"$TEMPLATE_FILE" <<'TEMPLATE'
{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
{{- else if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools>:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> with NO other text. Do not include any backticks or ```json.
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if .Content }}{{ .Content }}
{{- else if .ToolCalls }}<tool_call>
{{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
{{ end }}</tool_call>
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}
TEMPLATE

log "Preparing $NAME export via rabidity port"
"$RABIDITY" port \
  --model "$MERGED" \
  --name "$NAME" \
  --out "$EXPORT_DIR" \
  --format ollama \
  --parser qwen3 \
  --template-file "$TEMPLATE_FILE" \
  --num-ctx 4096 \
  --stop "<|im_end|>" >/dev/null

EXPORT="$EXPORT_DIR/$NAME"
MODELFILE="$EXPORT/Modelfile"
[ -d "$EXPORT" ] || die "port did not create $EXPORT"

# `port` assumes a GGUF conversion and its own payload SYSTEM. Ollama 0.34
# imports this Qwen2 safetensors directory directly, so point FROM at it and
# use the agent system prompt the fine-tune was trained with.
python3 - "$MODELFILE" "$MERGED" "$SYSTEM_PROMPT" <<'PY'
import sys
from pathlib import Path

modelfile, merged, system = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
lines = modelfile.read_text().splitlines()
lines = [line for line in lines if not line.startswith("FROM ")]
lines = [line for line in lines if not line.startswith("SYSTEM ")]
lines.insert(0, f"FROM {merged}")
lines.append('SYSTEM """' + system + '"""')
if not any(line.startswith("PARAMETER stop") for line in lines):
    lines.append('PARAMETER stop "<|im_end|>"')
modelfile.write_text("\n".join(lines) + "\n")
print(modelfile.read_text())
PY

[ "$SKIP_OLLAMA" = "1" ] && { log "SKIP_OLLAMA=1; export ready at $EXPORT"; exit 0; }

# ---------------------------------------------------------------------------
# 5. Import into Ollama and verify tool calling
# ---------------------------------------------------------------------------

if ! curl -sf "$OLLAMA_HOST/api/version" >/dev/null 2>&1; then
  log "Starting ollama serve"
  (ollama serve >"$WORKDIR/ollama-serve.log" 2>&1 &)
  for _ in $(seq 1 30); do
    curl -sf "$OLLAMA_HOST/api/version" >/dev/null 2>&1 && break
    sleep 1
  done
fi
curl -sf "$OLLAMA_HOST/api/version" >/dev/null 2>&1 || die "ollama server is not reachable at $OLLAMA_HOST"

ollama stop "$NAME" >/dev/null 2>&1 || true
ollama rm "$NAME" >/dev/null 2>&1 || true

log "Importing $NAME (safetensors, quantize $QUANT)"
(cd "$EXPORT" && ollama create "$NAME" -f Modelfile --experimental -q "$QUANT")

log "Checking capabilities"
CAPS=$(ollama show "$NAME" 2>/dev/null || true)
printf '%s\n' "$CAPS" | sed -n '/Capabilities/,+6p'
printf '%s\n' "$CAPS" | grep -q "tools" || die "$NAME does not advertise the tools capability"

log "Verifying a structured tool call through the Ollama API"
python3 - "$NAME" "$OLLAMA_HOST" <<'PY'
import json
import sys
import urllib.request

model, host = sys.argv[1], sys.argv[2].rstrip("/")
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "required": ["city"],
                "properties": {"city": {"type": "string", "description": "City name"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command and return its output",
            "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {"command": {"type": "string"}},
            },
        },
    },
]
payload = {
    "model": model,
    "messages": [{"role": "user", "content": "What is the weather in Paris right now?"}],
    "tools": tools,
    "stream": False,
    "options": {"temperature": 0, "num_predict": 160},
}
request = urllib.request.Request(
    host + "/api/chat",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=300) as response:
    body = json.load(response)

message = body.get("message") or {}
calls = message.get("tool_calls") or []
if not calls:
    print("raw content:", repr(message.get("content")))
    raise SystemExit("no tool_calls returned")
call = calls[0].get("function") or {}
if call.get("name") != "get_weather":
    print("calls:", json.dumps(calls, indent=2))
    raise SystemExit("unexpected tool called")
arguments = call.get("arguments")
if isinstance(arguments, str):
    arguments = json.loads(arguments)
if not isinstance(arguments, dict) or "city" not in arguments:
    print("arguments:", arguments)
    raise SystemExit("tool arguments missing city")
print("  tool call:", call["name"], json.dumps(arguments))
print("  model:", model)
PY

log "Ready: ollama run $NAME"
log "Export: $EXPORT"
