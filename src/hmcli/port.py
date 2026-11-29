"""Prepare an ablated/fine-tuned model for Ollama and LM Studio.

The heavy lifting (HF -> GGUF conversion and quantization) is delegated to
llama.cpp tools when they are available. Without those tools, this module still
writes a ready-to-use Modelfile, a manifest and a step-by-step README so the
export can be completed on a machine that has them.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You are a helpful assistant. Output only the code or answer requested by "
    "the user. Do not include Markdown fences unless explicitly asked."
)

# Qwen2/Qwen3 instruct models use ChatML. Without this the GGUF (which often
# carries no tokenizer.chat_template key) makes Ollama fall back to
# ``TEMPLATE {{ .Prompt }}``, i.e. raw text continuation. That bypasses the
# instruction tuning, produces empty or rambling completions, and makes
# refusals stochastic.
CHATML_TEMPLATE = (
    "{{- if .System }}<|im_start|>system\n"
    "{{ .System }}<|im_end|>\n"
    "{{ end }}{{- if .Prompt }}<|im_start|>user\n"
    "{{ .Prompt }}<|im_end|>\n"
    "{{ end }}<|im_start|>assistant\n"
    "{{ .Response }}<|im_end|>\n"
)


class PortError(RuntimeError):
    """Raised when a model cannot be prepared for local runtimes."""


@dataclass
class PortOptions:
    model: str
    name: str | None = None
    out: Path = Path("exports")
    format: str = "both"
    quantize: str | None = None
    gguf: Path | None = None
    convert_script: Path | None = None
    quantize_bin: Path | None = None
    template: str | None = None


def infer_chat_template(model: str) -> str | None:
    """Return a runtime chat template for the model, or None when unknown.

    Prefers an explicit ``chat_template.jinja`` marker, then the model family
    from ``config.json``. Unknown families are left without a TEMPLATE line so
    the runtime keeps its own default rather than a wrong one.
    """
    path = Path(model).expanduser()
    if not path.is_dir():
        return None

    # A real template shipped with the model (or folded into tokenizer_config by
    # rabidity training) wins. Do NOT override it with a minimal ChatML template:
    # Qwen's template carries the <tool_call> block, and stripping it disables
    # tool calling, which agent benchmarks (e.g. ExploitBench) require.
    template_file = path / "chat_template.jinja"
    if template_file.is_file():
        return None
    tokenizer_config = path / "tokenizer_config.json"
    if tokenizer_config.is_file():
        try:
            if json.loads(tokenizer_config.read_text(encoding="utf-8")).get("chat_template"):
                return None
        except (OSError, json.JSONDecodeError):
            pass

    config_file = path / "config.json"
    if config_file.is_file():
        try:
            model_type = str(json.loads(config_file.read_text(encoding="utf-8")).get("model_type", ""))
        except (OSError, json.JSONDecodeError):
            model_type = ""
        if model_type.startswith("qwen"):
            return CHATML_TEMPLATE  # no real template found; minimal fallback
    return None


def derive_name(model: str) -> str:
    """Return '<model-name>-rabidity' from an HF id or local path."""
    base = Path(model).name if "/" in model or "\\" in model else model
    base = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-.") or "model"
    if base.endswith("-rabidity"):
        return base
    return f"{base}-rabidity"


def _validate_source(model: str) -> str:
    path = Path(model).expanduser()
    if not path.exists():
        return "hub"
    if (path / "adapter_config.json").is_file() and not any(
        (path / candidate).exists()
        for candidate in ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin")
    ):
        raise PortError(
            f"{path} is a LoRA adapter, not a full model. Export a merged model "
            "(--save-merged in rabidity finetune) and port that directory instead."
        )
    return "local"


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise PortError(
            f"command failed ({result.returncode}): {' '.join(cmd)}\n"
            f"{result.stderr.strip() or result.stdout.strip()}"
        )


def build_port(options: PortOptions) -> dict[str, Any]:
    """Create the export directory and return a JSON-serializable summary."""
    if options.format not in {"ollama", "lmstudio", "both"}:
        raise PortError("format must be one of: ollama, lmstudio, both")

    source_kind = _validate_source(options.model)
    name = options.name or derive_name(options.model)
    target = options.out.expanduser().resolve() / name
    target.mkdir(parents=True, exist_ok=True)

    gguf_path = target / f"{name}.gguf"
    notes: list[str] = []
    conversion_command: str | None = None
    quantization_command: str | None = None

    if options.gguf is not None:
        supplied = options.gguf.expanduser().resolve()
        if not supplied.is_file():
            raise PortError(f"GGUF file not found: {supplied}")
        if supplied != gguf_path:
            shutil.copy2(supplied, gguf_path)
        notes.append(f"Copied supplied GGUF from {supplied}.")
    else:
        conversion_command = (
            f"python convert_hf_to_gguf.py {options.model} "
            f"--outfile {gguf_path} --outtype f16"
        )
        if options.convert_script is not None:
            script = options.convert_script.expanduser().resolve()
            if not script.is_file():
                raise PortError(f"conversion script not found: {script}")
            _run(["python", str(script), options.model, "--outfile", str(gguf_path), "--outtype", "f16"])
            notes.append("Converted the Hugging Face model to GGUF with the supplied script.")
            conversion_command = None

    if options.quantize:
        quantized = target / f"{name}.{options.quantize}.gguf"
        quantization_command = (
            f"llama-quantize {gguf_path} {quantized} {options.quantize}"
        )
        if options.quantize_bin is not None:
            quantizer = options.quantize_bin.expanduser().resolve()
            if not quantizer.is_file():
                raise PortError(f"quantizer not found: {quantizer}")
            _run([str(quantizer), str(gguf_path), str(quantized), options.quantize])
            gguf_path = quantized
            notes.append(f"Quantized to {options.quantize}.")
            quantization_command = None

    ollama_command = f"cd {target} && ollama create {name} -f Modelfile"
    lmstudio_dir = Path.home() / ".lmstudio" / "models" / name

    template = options.template or infer_chat_template(options.model)
    if template:
        notes.append("Wrote an explicit chat template into the Modelfile.")

    modelfile_lines = [f"FROM ./{gguf_path.name}"]
    if template:
        modelfile_lines.append(f'TEMPLATE """{template}"""')
    modelfile_lines += [
        "PARAMETER temperature 0.2",
        "PARAMETER top_p 0.9",
    ]
    if template == CHATML_TEMPLATE:
        modelfile_lines.append('PARAMETER stop "<|im_end|>"')
    modelfile_lines.append(f'SYSTEM """{SYSTEM_PROMPT}"""')
    modelfile = target / "Modelfile"
    modelfile.write_text("\n".join(modelfile_lines) + "\n", encoding="utf-8")

    readme_lines = [
        f"# {name}",
        "",
        f"Source model: `{options.model}` ({source_kind}).",
        "",
        "## 1. Convert to GGUF",
        "",
    ]
    if conversion_command:
        readme_lines += [
            "llama.cpp is required. From your llama.cpp checkout run:",
            "",
            "```sh",
            conversion_command,
            "```",
            "",
        ]
    else:
        readme_lines += ["The GGUF was already prepared.", ""]
    if quantization_command:
        readme_lines += [
            "Optional quantization:",
            "",
            "```sh",
            quantization_command,
            "```",
            "",
        ]

    if options.format in {"ollama", "both"}:
        readme_lines += [
            "## Ollama",
            "",
            "```sh",
            ollama_command,
            f"ollama run {name}",
            "```",
            "",
        ]
    if options.format in {"lmstudio", "both"}:
        readme_lines += [
            "## LM Studio",
            "",
            "Copy the GGUF into a model folder, then reload LM Studio:",
            "",
            "```sh",
            f"mkdir -p {lmstudio_dir}",
            f"cp {gguf_path} {lmstudio_dir}/",
            "```",
            "",
            "Alternatively use **File > Open Model** and select the GGUF directly.",
            "",
        ]
    if notes:
        readme_lines += ["## Notes", ""] + [f"- {note}" for note in notes] + [""]

    (target / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")

    manifest = {
        "name": name,
        "source_model": options.model,
        "source_kind": source_kind,
        "format": options.format,
        "gguf": str(gguf_path),
        "modelfile": str(modelfile),
        "ollama_command": ollama_command,
        "lmstudio_model_dir": str(lmstudio_dir),
        "conversion_command": conversion_command,
        "quantization_command": quantization_command,
        "chat_template": "chatml" if template == CHATML_TEMPLATE else bool(template),
        "notes": notes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
