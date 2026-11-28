"""Headless driver around the Heretic (heretic-llm) abliteration tool."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

MODIFIER_ARA = "ara"
MODIFIER_ABLITERATION = "abliteration"

_MODIFIER_PLUGINS = {
    MODIFIER_ARA: "heretic.modifiers.ara.ARA",
    MODIFIER_ABLITERATION: "heretic.modifiers.abliteration.Abliteration",
}


class HereticError(RuntimeError):
    """Raised when Heretic is missing, fails, or produces no usable model."""


@dataclass
class AblationOptions:
    model: str
    output: Path
    workdir: Path = Path(".")
    n_trials: int = 30
    trial_index: int = 0
    modifier: str = MODIFIER_ABLITERATION
    export_strategy: str = "merge"  # merge | adapter
    quantization: str | None = None  # none | bnb_4bit
    checkpoint_action: str = "restart"  # restart | continue
    max_shard_size: str = "5GB"
    batch_size: int | None = None
    seed: int | None = None
    offload_folder: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.modifier not in _MODIFIER_PLUGINS:
            raise HereticError(
                f"unknown modifier {self.modifier!r}; expected one of "
                + ", ".join(_MODIFIER_PLUGINS)
            )
        if self.export_strategy not in {"merge", "adapter"}:
            raise HereticError("export_strategy must be 'merge' or 'adapter'")
        if self.n_trials < 1:
            raise HereticError("n_trials must be >= 1")
        if not 0 <= self.trial_index < self.n_trials:
            raise HereticError("trial_index must be within [0, n_trials)")
        if self.checkpoint_action not in {"restart", "continue"}:
            raise HereticError("checkpoint_action must be 'restart' or 'continue'")


def parse_overrides(expressions: Sequence[str]) -> dict[str, Any]:
    """Parse KEY=VALUE overrides, supporting dotted paths for nested tables."""
    overrides: dict[str, Any] = {}
    for expression in expressions:
        if "=" not in expression:
            raise HereticError(f"invalid override {expression!r}; expected KEY=VALUE")
        path, raw = expression.split("=", 1)
        keys = [part for part in path.strip().split(".") if part]
        if not keys:
            raise HereticError(f"invalid override key in {expression!r}")
        try:
            value: Any = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        target = overrides
        for key in keys[:-1]:
            child = target.setdefault(key, {})
            if not isinstance(child, dict):
                raise HereticError(f"override path {path!r} conflicts with scalar value")
            target = child
        target[keys[-1]] = value
    return overrides


def deep_merge(base: Mapping[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``updates`` into a copy of ``base``."""
    result = dict(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def build_config(options: AblationOptions, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the Heretic TOML settings object for a non-interactive run."""
    overrides: dict[str, Any] = {
        "model": options.model,
        "n_trials": options.n_trials,
        "trial_index": options.trial_index,
        "checkpoint_action": options.checkpoint_action,
        "export_strategy": options.export_strategy,
        "model_action": "save",
        "save_directory": str(options.output.resolve()),
        "max_shard_size": options.max_shard_size,
        "modified_model_type": "abliterated",
        "modifiers": [{"plugin": _MODIFIER_PLUGINS[options.modifier]}],
    }
    if options.quantization:
        overrides["quantization"] = options.quantization
    if options.batch_size is not None:
        overrides["batch_size"] = options.batch_size
    if options.seed is not None:
        overrides["seed"] = options.seed
    if options.extra:
        overrides = deep_merge(overrides, options.extra)
    return deep_merge(base or {}, overrides)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, Mapping):
        items = []
        for key, item in value.items():
            name = key if str(key).replace("_", "").isalnum() else json.dumps(str(key))
            items.append(f"{name} = {_toml_value(item)}")
        return "{ " + ", ".join(items) + " }" if items else "{}"
    raise HereticError(f"cannot serialize {type(value).__name__} to TOML")


def render_toml(config: Mapping[str, Any], prefix: str = "") -> str:
    """Render a nested mapping as TOML (scalars first, then tables)."""
    lines: list[str] = []
    tables: list[tuple[str, Mapping[str, Any]]] = []
    for key, value in config.items():
        name = str(key)
        if isinstance(value, Mapping):
            tables.append((name, value))
        else:
            lines.append(f"{name} = {_toml_value(value)}")
    for name, table in tables:
        section = f"{prefix}.{name}" if prefix else name
        safe = ".".join(
            part if part.replace("_", "").isalnum() else json.dumps(part)
            for part in section.split(".")
        )
        lines.append("")
        lines.append(f"[{safe}]")
        lines.append(render_toml(table, section).rstrip())
    return "\n".join(lines).rstrip() + "\n"


def write_config(config: Mapping[str, Any], path: Path) -> Path:
    """Write the generated Heretic config to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_toml(config), encoding="utf-8")
    return path


def find_heretic(explicit: str | None = None) -> str:
    """Locate the Heretic executable."""
    if explicit:
        # The subprocess runs from the Heretic workdir, so a relative path
        # given on the command line must be anchored to the invocation cwd.
        candidate = Path(explicit).expanduser()
        if candidate.exists():
            return str(candidate.resolve())
        return explicit
    from shutil import which

    found = which("heretic")
    if not found:
        raise HereticError(
            "heretic executable not found; install it with `pip install -U heretic-llm` "
            "or pass --heretic-bin"
        )
    return found


def verify_output(output: Path) -> Path:
    """Check that Heretic actually produced a loadable model directory."""
    if not output.is_dir():
        raise HereticError(f"Heretic did not create output directory: {output}")
    markers = ("config.json", "adapter_config.json", "model.safetensors.index.json")
    if not any((output / marker).exists() for marker in markers):
        raise HereticError(f"{output} does not look like a model directory")
    return output


def ablate(
    options: AblationOptions,
    *,
    heretic_bin: str | None = None,
    base_config: Path | None = None,
    dry_run: bool = False,
) -> tuple[Path, Path]:
    """Run Heretic and return (model_directory, generated_config_path)."""
    base: dict[str, Any] = {}
    if base_config is not None:
        if not base_config.is_file():
            raise HereticError(f"base config does not exist: {base_config}")
        try:
            import tomllib
        except ModuleNotFoundError as error:  # pragma: no cover - Python < 3.11
            raise HereticError("Python 3.11+ or the tomli package is required for --base-config") from error
        with base_config.open("rb") as handle:
            base = tomllib.load(handle)

    config = build_config(options, base)
    config_path = options.workdir / "heretic.toml"
    write_config(config, config_path)

    env = os.environ.copy()
    env["HERETIC_CONFIG_FILE"] = str(config_path.resolve())

    if options.offload_folder is not None:
        offload = options.offload_folder.expanduser().resolve()
        if not dry_run:
            offload.mkdir(parents=True, exist_ok=True)
        env["RABIDITY_OFFLOAD_FOLDER"] = str(offload)
        src_root = Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = os.pathsep.join(
            [str(src_root), env["PYTHONPATH"]] if env.get("PYTHONPATH") else [str(src_root)]
        )
        command = [sys.executable, "-m", "hmcli._heretic_launcher"]
    else:
        command = [find_heretic(heretic_bin) if not dry_run else (heretic_bin or "heretic")]

    if dry_run:
        print(f"[dry-run] cd {options.workdir}")
        print(f"[dry-run] HERETIC_CONFIG_FILE={config_path} " + " ".join(command))
        return options.output, config_path

    options.output.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(command, cwd=options.workdir, env=env, check=False)
    except OSError as error:
        raise HereticError(f"could not execute {command[0]}: {error}") from error
    if completed.returncode != 0:
        raise HereticError(f"Heretic exited with status {completed.returncode}")
    return verify_output(options.output), config_path
