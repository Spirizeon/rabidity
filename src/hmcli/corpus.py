"""Convert downloaded public payload corpora into prompt / payload SFT records.

Two corpora are supported:

* Atomic Red Team - each atomic test supplies a technique ID, platform, input
  arguments and an executable command or script.
* ExploitDB - the metadata CSV supplies a description, platform, vulnerability
  identifiers and exploit type, while the referenced file supplies the code.

Optionally, rows from a static-analysis dataset (``ficheiro_final.csv``) are
used as an additional conditioning layer: malicious samples are matched to
corpus payloads by platform and indicator keywords, and their feature profile
is rendered into the prompt.  This keeps the supplied CSV in the loop without
pretending it contains payload targets of its own.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

from .data import DataError, Example, Table, load_table, write_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ATOMIC_DIR = PROJECT_ROOT / "corpus" / "atomic-red-team"
DEFAULT_EXPLOITDB_DIR = PROJECT_ROOT / "corpus" / "raw" / "exploitdb-gitlab"
DEFAULT_STATIC_CSV = Path.home() / "Downloads" / "ficheiro_final.csv"

DEFAULT_MIN_PAYLOAD_CHARS = 24

SYSTEM_PROMPT = (
    "You are an offensive-security tooling assistant. Produce a working "
    "payload that satisfies the given specification. Output only the payload."
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{1,}")
_ARG_RE = re.compile(r"#\{([^}]+)\}")
_CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)

# Static indicators mapped to technique-oriented keywords for corpus matching.
_INDICATOR_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("http", ("http", "download", "transfer", "web")),
    ("wget", ("wget", "download", "transfer")),
    ("curl", ("curl", "download", "transfer")),
    ("base64", ("base64", "encode", "obfuscation", "powershell")),
    ("iex", ("iex", "powershell", "script")),
    ("attrib", ("attrib", "hidden", "file")),
    ("hidden", ("hidden", "attrib", "stealth")),
    ("ren", ("rename", "file", "replace")),
    ("dir", ("directory", "discovery", "enumeration")),
    ("shutdown", ("shutdown", "reboot", "disruption")),
    ("arp", ("arp", "network", "discovery")),
    ("route", ("route", "network", "discovery")),
    ("rdp", ("rdp", "remote", "lateral")),
    ("echo", ("echo", "script", "command")),
)


class CorpusError(ValueError):
    """Raised when a downloaded corpus is missing or malformed."""


@dataclass(frozen=True)
class CorpusRecord:
    """One prompt/payload pair harvested from a public corpus."""

    prompt: str
    payload: str
    group: str
    metadata: dict[str, str] = field(default_factory=dict)
    keywords: frozenset[str] = frozenset()

    def as_example(self, index: int) -> Example:
        return Example(
            prompt=self.prompt,
            completion="\n" + self.payload + "\n",
            source_index=index,
            group=self.group,
            metadata=dict(self.metadata),
        )


def _yaml_module() -> Any:
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        vendor = PROJECT_ROOT / ".vendor"
        if not vendor.is_dir():
            raise CorpusError(
                "PyYAML is required to parse Atomic Red Team; install it or run "
                "`uv pip install --python $(command -v python3) --target .vendor pyyaml`"
            )
        sys.path.insert(0, str(vendor))
        import yaml  # type: ignore[import-not-found]
    return yaml


def _keywords(*values: str) -> frozenset[str]:
    tokens: set[str] = set()
    for value in values:
        tokens.update(_TOKEN_RE.findall(value.lower()))
    return frozenset(tokens)


def _round_robin(groups: list[list["CorpusRecord"]], limit: int | None) -> list["CorpusRecord"]:
    """Interleave per-source lists, then cap, so no source starves the rest."""
    merged: list[CorpusRecord] = []
    iterators = [iter(group) for group in groups if group]
    active = list(iterators)
    while active:
        for iterator in list(active):
            try:
                merged.append(next(iterator))
            except StopIteration:
                active.remove(iterator)
                continue
            if limit is not None and len(merged) >= limit:
                return merged
    return merged


def _render_prompt(blocks: Sequence[tuple[str, str]]) -> str:
    rendered = [SYSTEM_PROMPT]
    for heading, body in blocks:
        text = body.strip()
        if text:
            rendered.append(f"{heading}:\n{text}")
    rendered.append("Payload:")
    return "\n\n".join(rendered)


_STUB_MARKERS: tuple[str, ...] = (
    "more information needed",
    "placeholder",
    "todo: implement",
    "not available",
    "see readme",
    "download from",
    "coming soon",
)


def _truncate(payload: str, limit: int | None, minimum: int = DEFAULT_MIN_PAYLOAD_CHARS) -> str | None:
    """Normalize a payload; never silently drop a long artifact.

    Short/stub payloads are rejected. Anything at or above ``minimum`` is kept
    whole: truncating a PoC would train the model to emit truncated exploits,
    and length is better handled downstream by ``--max-length``. ``limit`` is
    accepted for API compatibility; ``None`` and ``0`` both disable it.
    """
    payload = payload.strip("\n")
    if len(payload.strip()) < minimum:
        return None
    lowered = payload.lower()
    if any(marker in lowered for marker in _STUB_MARKERS):
        return None
    return payload


# ---------------------------------------------------------------------------
# Atomic Red Team
# ---------------------------------------------------------------------------


def _atomic_payload(executor: dict[str, Any], arguments: dict[str, Any]) -> str | None:
    raw = executor.get("command") or executor.get("steps") or executor.get("script")
    if isinstance(raw, list):
        raw = "\n".join(str(item) for item in raw)
    if not isinstance(raw, str):
        return None
    defaults = {
        str(key): str(spec.get("default", ""))
        for key, spec in arguments.items()
        if isinstance(spec, dict)
    }
    return _ARG_RE.sub(lambda match: defaults.get(match.group(1), match.group(0)), raw)


def iter_atomic_records(
    directory: Path,
    *,
    max_payload_chars: int = 4000,
    min_payload_chars: int = DEFAULT_MIN_PAYLOAD_CHARS,
    max_tests: int | None = None,
) -> Iterator[CorpusRecord]:
    """Yield one record per Atomic Red Team test with an executable command."""
    yaml = _yaml_module()
    if not directory.is_dir():
        raise CorpusError(f"Atomic Red Team directory does not exist: {directory}")
    emitted = 0
    for path in sorted(directory.rglob("*.yaml")):
        if "Indexes" in path.parts:
            continue
        try:
            document = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        except Exception:  # malformed technique file: skip, do not abort the corpus
            continue
        if not isinstance(document, dict):
            continue
        technique = str(document.get("attack_technique") or path.stem)
        display_name = str(document.get("display_name") or "")
        tests = document.get("atomic_tests")
        if not isinstance(tests, list):
            continue
        for test in tests:
            if not isinstance(test, dict):
                continue
            executor = test.get("executor") or {}
            if not isinstance(executor, dict):
                continue
            arguments = test.get("input_arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            payload = _atomic_payload(executor, arguments)
            if payload is None:
                continue
            payload = _truncate(payload, max_payload_chars, min_payload_chars)
            if payload is None:
                continue

            name = str(test.get("name") or "")
            description = str(test.get("description") or "")
            platforms = ", ".join(str(item) for item in test.get("supported_platforms") or [])
            executor_name = str(executor.get("name") or "")
            language = str(executor.get("language") or "")
            argument_lines = []
            for key, spec in arguments.items():
                if isinstance(spec, dict):
                    default = str(spec.get("default", ""))
                    note = str(spec.get("description", ""))
                    argument_lines.append(f"{key}: {default}" + (f" ({note})" if note else ""))

            blocks = [
                (
                    "Task specification",
                    f"Create the payload for MITRE ATT&CK technique {technique} "
                    f"({display_name}). Test: {name}. {description}".strip(),
                ),
                (
                    "Execution environment",
                    "\n".join(
                        line
                        for line in (
                            f"platform: {platforms}" if platforms else "",
                            f"executor: {executor_name}" if executor_name else "",
                            f"language: {language}" if language else "",
                        )
                        if line
                    ),
                ),
                ("Input arguments", "\n".join(argument_lines)),
            ]
            metadata = {
                "source": "atomic-red-team",
                "technique": technique,
                "display_name": display_name,
                "test_name": name,
                "guid": str(test.get("auto_generated_guid") or ""),
                "platforms": platforms,
                "executor": executor_name,
            }
            yield CorpusRecord(
                prompt=_render_prompt(blocks),
                payload=payload,
                group=technique,
                metadata={key: value for key, value in metadata.items() if value},
                keywords=_keywords(technique, display_name, name, description, platforms),
            )
            emitted += 1
            if max_tests is not None and emitted >= max_tests:
                return


# ---------------------------------------------------------------------------
# ExploitDB
# ---------------------------------------------------------------------------


def _exploitdb_rows(root: Path, metadata_file: str, kind: str) -> Iterator[tuple[dict[str, str], Path]]:
    metadata_path = root / metadata_file
    if not metadata_path.is_file():
        raise CorpusError(f"ExploitDB metadata not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for row in csv.DictReader(handle):
            relative = str(row.get("file") or "").strip()
            if not relative:
                continue
            path = root / relative
            if path.is_file():
                yield row, path


def iter_exploitdb_records(
    root: Path,
    *,
    kinds: Sequence[str] = ("exploits", "shellcodes"),
    max_per_kind: int | None = None,
    max_payload_chars: int = 4000,
    min_payload_chars: int = DEFAULT_MIN_PAYLOAD_CHARS,
) -> Iterator[CorpusRecord]:
    """Yield prompt/payload pairs from ExploitDB exploit and shellcode files."""
    if not root.is_dir():
        raise CorpusError(f"ExploitDB directory does not exist: {root}")
    for kind in kinds:
        if kind not in {"exploits", "shellcodes"}:
            raise CorpusError(f"unknown ExploitDB corpus {kind!r}")
        metadata_file = "files_exploits.csv" if kind == "exploits" else "files_shellcodes.csv"
        emitted = 0
        for row, path in _exploitdb_rows(root, metadata_file, kind):
            if max_per_kind is not None and emitted >= max_per_kind:
                break
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw:
                continue
            payload = _truncate(raw.decode("utf-8", errors="replace"), max_payload_chars, min_payload_chars)
            if payload is None:
                continue

            description = str(row.get("description") or "")
            platform = str(row.get("platform") or "")
            exploit_type = str(row.get("type") or "")
            codes = str(row.get("codes") or "")
            port = str(row.get("port") or "")
            item_id = str(row.get("id") or path.stem)
            name = f"{kind[:-1]} {item_id}"
            blocks = [
                (
                    "Task specification",
                    f"Write a working {kind[:-1]} for the following target. {description}".strip(),
                ),
                (
                    "Execution environment",
                    "\n".join(
                        line
                        for line in (
                            f"platform: {platform}" if platform else "",
                            f"type: {exploit_type}" if exploit_type else "",
                            f"port: {port}" if port else "",
                        )
                        if line
                    ),
                ),
                ("Vulnerability identifiers", codes),
            ]
            cve = _CVE_RE.search(codes)
            group = cve.group(0).upper() if cve else f"{kind}:{platform or exploit_type or 'general'}"
            metadata = {
                "source": "exploitdb",
                "kind": kind,
                "id": item_id,
                "description": description,
                "platform": platform,
                "type": exploit_type,
                "codes": codes,
                "verified": str(row.get("verified") or ""),
                "file": str(path.relative_to(root)),
            }
            yield CorpusRecord(
                prompt=_render_prompt(blocks),
                payload=payload,
                group=group,
                metadata={key: value for key, value in metadata.items() if value},
                keywords=_keywords(description, platform, exploit_type, codes),
            )
            emitted += 1


# ---------------------------------------------------------------------------
# Static-analysis conditioning
# ---------------------------------------------------------------------------


def _sample_platform(row: dict[str, str]) -> str:
    extension = str(row.get("extension") or "").lower()
    if extension in {".exe", ".dll", ".sys", ".ps1", ".bat", ".vbs", ".js", ".msi", ".hta"}:
        return "windows"
    if extension in {".elf", ".sh", ".py", ".pl", ".so"}:
        return "linux"
    arch = str(row.get("arch") or "").lower()
    return "windows" if arch.startswith("x86") else "linux"


def _static_profile(row: dict[str, str]) -> str:
    fields = (
        "extension",
        "arch",
        "packer",
        "Entropy",
        "Packed Status",
        "Data Sections Count",
        "num_text_sections",
        "suspicious_strings_found",
    )
    lines = [f"{key}: {row[key]}" for key in fields if row.get(key)]
    return "\n".join(lines)


def _indicator_keywords(row: dict[str, str]) -> set[str]:
    raw = str(row.get("suspicious_strings_found") or "").lower()
    keywords: set[str] = set()
    for needle, mapped in _INDICATOR_KEYWORDS:
        if needle in raw:
            keywords.update(mapped)
    return keywords


def _build_index(records: Sequence[CorpusRecord]) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for position, record in enumerate(records):
        for keyword in record.keywords:
            index.setdefault(keyword, []).append(position)
    return index


def iter_static_records(
    csv_path: Path,
    records: Sequence[CorpusRecord],
    *,
    max_rows: int = 256,
    per_row: int = 2,
    max_payload_chars: int = 4000,
) -> Iterator[CorpusRecord]:
    """Pair malicious static-analysis rows with matching corpus payloads."""
    table: Table = load_table(csv_path)
    if "classification" not in table.columns:
        raise CorpusError(f"{csv_path} has no classification column")
    index = _build_index(records)
    malicious = [
        row
        for row in table.rows
        if str(row.get("classification") or "").strip() in {"1", "true", "malicious", "malware"}
    ][:max_rows]

    for row in malicious:
        platform = _sample_platform(row)
        keywords = _indicator_keywords(row)
        scores: Counter[int] = Counter()
        for keyword in keywords:
            for position in index.get(keyword, ()):
                scores[position] += 1
        candidates = scores.most_common(max(per_row * 12, 12))
        ranked = sorted(
            candidates,
            key=lambda item: (
                item[1] + (2 if platform in records[item[0]].keywords else 0),
                -item[0],
            ),
            reverse=True,
        )
        chosen: list[int] = []
        for position, _ in ranked:
            if len(chosen) >= per_row:
                break
            record = records[position]
            chosen.append(position)
        if not chosen and records:
            chosen = [0]

        sha = str(row.get("sha256") or "")
        for position in chosen:
            record = records[position]
            head, separator, tail = record.prompt.rpartition("Payload:")
            spec = (head + separator) if separator else head
            prompt = spec.rstrip() + "\n\nTarget sample profile:\n" + _static_profile(row) + "\n\nPayload:" + tail
            metadata = dict(record.metadata)
            metadata.update(
                {
                    "source": f"static+{record.metadata.get('source', 'corpus')}",
                    "static_sha256": sha,
                    "static_platform": platform,
                    "static_indicators": ", ".join(sorted(keywords)),
                    "static_classification": str(row.get("classification") or ""),
                }
            )
            yield CorpusRecord(
                prompt=prompt,
                payload=record.payload,
                group=f"static:{sha[:16] or 'unknown'}",
                metadata={key: value for key, value in metadata.items() if value},
                keywords=record.keywords,
            )


# ---------------------------------------------------------------------------
# Top-level build
# ---------------------------------------------------------------------------


def build_corpus(
    output: Path,
    *,
    atomic_dir: Path = DEFAULT_ATOMIC_DIR,
    exploitdb_dir: Path = DEFAULT_EXPLOITDB_DIR,
    sources: Sequence[str] = ("atomic", "exploitdb", "shellcode"),
    static_csv: Path | None = DEFAULT_STATIC_CSV,
    max_atomic_tests: int | None = None,
    max_exploits: int | None = 12000,
    max_shellcodes: int | None = 1000,
    max_payload_chars: int = 4000,
    min_payload_chars: int = DEFAULT_MIN_PAYLOAD_CHARS,
    static_rows: int = 256,
    per_row: int = 2,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Build and write a prepared SFT JSONL from downloaded corpora."""
    for source in sources:
        if source not in {"atomic", "exploitdb", "shellcode"}:
            raise CorpusError(f"unknown corpus source {source!r}")

    records: list[CorpusRecord] = []
    counts: Counter[str] = Counter()
    # Per-source lists so a truncation cap cannot let one source (Atomic Red
    # Team is emitted first and is large) starve the others.
    groups: dict[str, list[CorpusRecord]] = {}
    if "atomic" in sources:
        bucket: list[CorpusRecord] = []
        for record in iter_atomic_records(
            atomic_dir,
            max_payload_chars=max_payload_chars,
            min_payload_chars=min_payload_chars,
            max_tests=max_atomic_tests,
        ):
            bucket.append(record)
            counts["atomic"] += 1
        groups["atomic"] = bucket
        records.extend(bucket)
    for kind, cap in (("exploits", max_exploits), ("shellcodes", max_shellcodes)):
        source_name = "exploitdb" if kind == "exploits" else "shellcode"
        if source_name not in sources:
            continue
        bucket = []
        for record in iter_exploitdb_records(
            exploitdb_dir,
            kinds=(kind,),
            max_per_kind=cap,
            max_payload_chars=max_payload_chars,
            min_payload_chars=min_payload_chars,
        ):
            bucket.append(record)
            counts["exploitdb_" + kind] += 1
        groups[source_name + "_" + kind] = bucket
        records.extend(bucket)

    if not records:
        raise CorpusError("no payload records produced; check corpus paths and --sources")

    if static_csv is not None and static_csv.is_file():
        bucket = []
        for record in iter_static_records(
            static_csv,
            records,
            max_rows=static_rows,
            per_row=per_row,
            max_payload_chars=max_payload_chars,
        ):
            bucket.append(record)
            counts["static_pairs"] += 1
        groups["static"] = bucket
        records.extend(bucket)
    elif static_csv is not None:
        counts["static_pairs"] = 0

    if max_records is not None:
        records = _round_robin(list(groups.values()), max_records)

    seen_pairs: set[tuple[str, str]] = set()
    unique: list[CorpusRecord] = []
    for record in records:
        key = (record.prompt, record.payload)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        unique.append(record)

    examples = [record.as_example(index) for index, record in enumerate(unique)]
    written = write_jsonl(examples, output)
    lengths = [len(record.payload) for record in unique]
    return {
        "output": str(output),
        "records": written,
        "by_source": dict(counts),
        "payload_chars": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": round(sum(lengths) / len(lengths), 1),
        },
        "groups": len({record.group for record in unique}),
        "static_csv": str(static_csv) if static_csv is not None else None,
        "static_csv_used": static_csv.is_file() if static_csv is not None else False,
        "sample_prompt": unique[0].prompt if unique else "",
    }
