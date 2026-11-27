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

    modelfile = target / "Modelfile"
    modelfile.write_text(
        f"FROM ./{gguf_path.name}\n"
        "PARAMETER temperature 0.2\n"
        "PARAMETER top_p 0.9\n"
        f'SYSTEM """{SYSTEM_PROMPT}"""\n',
        encoding="utf-8",
    )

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
        "notes": notes,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
