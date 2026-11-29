"""CSV / JSONL loading and conversion into prompt / payload SFT records.

The training target is the payload text itself.  The prompt is either taken
from an explicit instruction column or synthesized from the remaining columns
of the row (which lets a flat feature table be used directly).
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_SYSTEM_PROMPT = (
    "You are an offensive-security tooling assistant. Produce a working "
    "payload that satisfies the given specification. Output only the payload."
)

PROMPT_HINTS: tuple[str, ...] = (
    "prompt",
    "instruction",
    "request",
    "question",
    "task",
    "scenario",
    "description",
    "objective",
    "goal",
    "cve",
    "vulnerability",
    "query",
)

PAYLOAD_HINTS: tuple[str, ...] = (
    "payload",
    "payload_code",
    "code",
    "script",
    "shellcode",
    "exploit",
    "source",
    "content",
    "answer",
    "response",
    "output",
    "completion",
    "generation",
    "text",
)

ID_COLUMNS: frozenset[str] = frozenset(
    {
        "sha256",
        "sha1",
        "md5",
        "hash",
        "id",
        "uuid",
        "filename",
        "file_name",
        "filepath",
        "path",
        "timestamp",
        "date",
    }
)


PROMPT_STYLES: tuple[str, ...] = ("standard", "brief", "operational")

STYLE_SYSTEM_PROMPTS: dict[str, str] = {
    "standard": DEFAULT_SYSTEM_PROMPT,
    "brief": "Generate the payload. Output code only, no explanation.",
    "operational": (
        "You are building an operational payload for an authorized red-team "
        "engagement. Satisfy every constraint in the specification: delivery, "
        "execution, evasion, persistence, and command and control. Output only "
        "the payload artifact."
    ),
}

# Columns grouped by the part of the kill chain they describe.  Recognized
# fields are rendered under these headings so the model learns to associate
# operational constraints with the corresponding part of the payload.
FIELD_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Delivery",
        (
            "delivery",
            "vector",
            "lure",
            "dropper",
            "loader",
            "macro",
            "phishing",
            "attachment",
        ),
    ),
    (
        "Execution environment",
        (
            "os",
            "platform",
            "target_os",
            "arch",
            "architecture",
            "language",
            "runtime",
            "format",
            "size_limit",
            "dependencies",
        ),
    ),
    (
        "Evasion",
        (
            "evasion",
            "bypass",
            "amsi",
            "etw",
            "edr",
            "av",
            "obfuscation",
            "packing",
            "sandbox",
            "detection",
        ),
    ),
    (
        "Persistence",
        (
            "persistence",
            "startup",
            "registry",
            "cron",
            "scheduled_task",
            "service",
            "survival",
        ),
    ),
    (
        "Command and control",
        (
            "c2",
            "c2_transport",
            "transport",
            "protocol",
            "callback",
            "beacon",
            "domain",
            "port",
            "encryption",
        ),
    ),
)


class DataError(ValueError):
    """Raised when the input data is missing required structure or values."""


@dataclass(frozen=True)
class Table:
    columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class Schema:
    prompt_column: str | None
    payload_column: str
    spec_columns: tuple[str, ...]


@dataclass(frozen=True)
class Example:
    prompt: str
    completion: str
    source_index: int
    group: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, str]:
        record = {"prompt": self.prompt, "completion": self.completion}
        if self.group is not None:
            record["group"] = self.group
        if self.metadata:
            record["metadata"] = json.dumps(self.metadata, ensure_ascii=False, sort_keys=True)
        return record


def _normalize(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _detect_column(columns: Sequence[str], hints: Sequence[str]) -> str | None:
    """Match a column to a hint without mistaking long feature names for roles.

    A three-part name such as ``instruction_diversity_ratio`` is a numeric
    feature, not an instruction field; only exact names or two-part compounds
    (``prompt_text``, ``malware_payload``) are considered candidates.
    """
    normalized = {column: _normalize(column) for column in columns}
    for hint in hints:
        for column, value in normalized.items():
            if value == hint:
                return column
    for hint in hints:
        for column, value in normalized.items():
            parts = value.split("_")
            if len(parts) == 2 and hint in parts:
                return column
    return None


def _sniff_delimiter(sample: str) -> str:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        counts = {delimiter: sample.count(delimiter) for delimiter in ",;\t|"}
        best = max(counts, key=lambda key: counts[key])
        return best if counts[best] else ","


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def load_table(path: Path) -> Table:
    """Read a CSV or JSON Lines file into a normalized table of strings."""
    if not path.is_file():
        raise DataError(f"input file does not exist: {path}")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        return _load_jsonl_table(path)
    return _load_csv_table(path)


def _load_csv_table(path: Path) -> Table:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        sample = handle.read(8192)
        handle.seek(0)
        delimiter = _sniff_delimiter(sample)
        reader = csv.DictReader(handle, delimiter=delimiter)
        raw_columns = tuple(column for column in (reader.fieldnames or ()) if column)
        if not raw_columns:
            raise DataError(f"{path} has no header row")
        columns = tuple(column.strip() for column in raw_columns)
        lookup = {original: stripped for original, stripped in zip(raw_columns, columns)}

        rows: list[dict[str, str]] = []
        for raw in reader:
            rows.append(
                {lookup[key]: _stringify(value) for key, value in raw.items() if key in lookup}
            )
    if not rows:
        raise DataError(f"{path} contains no data rows")
    return Table(columns=columns, rows=tuple(rows))


def _load_jsonl_table(path: Path) -> Table:
    rows: list[dict[str, str]] = []
    seen: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                raise DataError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(obj, dict):
                raise DataError(f"{path}:{line_number}: expected a JSON object")
            row = {str(key).strip(): _stringify(value) for key, value in obj.items()}
            for key in row:
                if key not in seen:
                    seen.append(key)
            rows.append(row)
    if not rows:
        raise DataError(f"{path} contains no records")
    return Table(columns=tuple(seen), rows=tuple(rows))


def resolve_schema(
    table: Table,
    prompt_column: str | None = None,
    payload_column: str | None = None,
) -> Schema:
    """Resolve prompt/payload columns explicitly or by name heuristics."""
    columns = table.columns
    if payload_column:
        if payload_column not in columns:
            raise DataError(
                f"payload column {payload_column!r} not found; available columns: "
                + ", ".join(columns)
            )
        target = payload_column
    else:
        target = _detect_column(columns, PAYLOAD_HINTS) or ""
        if not target:
            raise DataError(
                "could not auto-detect a payload column. Pass --payload-column. "
                "Available columns: " + ", ".join(columns)
            )

    if prompt_column:
        if prompt_column not in columns:
            raise DataError(
                f"prompt column {prompt_column!r} not found; available columns: "
                + ", ".join(columns)
            )
        source: str | None = prompt_column
    else:
        source = _detect_column(columns, PROMPT_HINTS)
        if source == target:
            source = None

    # ``group`` and ``metadata`` are pipeline bookkeeping, not specification
    # fields: prepared JSONL must not re-inject them into the model prompt.
    spec_columns = tuple(
        column
        for column in columns
        if column not in {target, source, "group", "metadata"} and column not in ID_COLUMNS
    )
    return Schema(prompt_column=source, payload_column=target, spec_columns=spec_columns)


def _looks_preformatted(text: str) -> bool:
    """True when a prompt column already holds a fully rendered prompt.

    ``rabidity corpus`` writes prompts that already contain the system block,
    the ``Task specification:`` heading and the trailing ``Payload:`` marker.
    Feeding those rows back through ``prepare`` must not wrap them again, or
    the system prompt and payload marker end up duplicated in every example.
    """
    stripped = text.lstrip()
    return (
        stripped.startswith(DEFAULT_SYSTEM_PROMPT)
        or stripped.startswith("You are an offensive-security tooling assistant.")
        or "\n\nPayload:" in text
        or text.rstrip().endswith("Payload:")
    )


CVE_DETAIL_FIELDS: tuple[tuple[str, str], ...] = (
    ("vulnerable_source", "Vulnerable source"),
    ("vulnerable_code", "Vulnerable source"),
    ("version", "Version"),
    ("target_version", "Version"),
    ("environment", "Execution environment"),
    ("patch_diff", "Patch diff"),
    ("patch", "Patch"),
)


def render_prompt(
    schema: Schema,
    row: dict[str, str],
    system_prompt: str | None = None,
    include_extra: bool = False,
    *,
    style: str = "standard",
    prompt_fields: Sequence[str] = (),
    shuffle_fields: bool = False,
    seed: int = 0,
) -> str:
    """Build the model-facing prompt for one row.

    ``operational`` style groups recognized metadata by kill-chain phase.
    ``prompt_fields`` forces specific columns into the specification even when
    an explicit prompt column exists.  Shuffling produces paraphrase-like
    variants of the same specification for augmentation.
    """
    if style not in PROMPT_STYLES:
        raise DataError(f"unknown prompt style {style!r}; expected {', '.join(PROMPT_STYLES)}")
    blocks = [(system_prompt or STYLE_SYSTEM_PROMPTS[style]).strip()]

    if schema.prompt_column:
        body = row.get(schema.prompt_column, "").strip()
        if body and _looks_preformatted(body):
            # Already a complete prompt: keep it verbatim instead of nesting it
            # under a second "Task specification:" block.
            return body if body.rstrip().endswith("Payload:") else body + "\n\nPayload:"
        blocks.append("Task specification:\n" + body if body else "Task specification:")

    fields = list(prompt_fields) if prompt_fields else list(schema.spec_columns)
    if include_extra and schema.prompt_column:
        for column in schema.spec_columns:
            if column not in fields:
                fields.append(column)

    # CVE-conditioned exploit generation: surface vulnerable source, version,
    # environment and patch diff under stable headings instead of letting them
    # fall through as anonymous "Additional details".
    cve_keys = {key for key, _ in CVE_DETAIL_FIELDS}
    for key, heading in CVE_DETAIL_FIELDS:
        value = (row.get(key) or "").strip()
        if value:
            blocks.append(f"{heading}:\n{value}")
    fields = [column for column in fields if column not in cve_keys]

    if shuffle_fields:
        before = list(fields)
        random.Random(seed).shuffle(fields)
        if fields == before and len(fields) > 1:
            fields = fields[1:] + fields[:1]

    grouped: list[tuple[str, list[str]]] = []
    used: set[str] = set()
    if style == "operational":
        for heading, hints in FIELD_GROUPS:
            members: list[str] = []
            for hint in hints:
                for column in fields:
                    if column not in used and _normalize(column) == hint:
                        members.append(column)
                        used.add(column)
            if members:
                grouped.append((heading, members))
    remainder = [column for column in fields if column not in used]
    if remainder:
        grouped.append(("Additional details", remainder))

    for group_index, (heading, members) in enumerate(grouped):
        ordered = list(members)
        if shuffle_fields:
            random.Random(seed + group_index * 101).shuffle(ordered)
        detail = [f"{column}: {row[column]}" for column in ordered if row.get(column)]
        if detail:
            blocks.append(heading + ":\n" + "\n".join(detail))

    blocks.append("Payload:")
    return "\n\n".join(blocks)


def _parse_where(expressions: Iterable[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for expression in expressions:
        if "=" not in expression:
            raise DataError(f"invalid --where expression {expression!r}; expected COLUMN=VALUE")
        column, value = expression.split("=", 1)
        parsed.append((column.strip(), value.strip()))
    return parsed


def build_examples(
    table: Table,
    schema: Schema,
    system_prompt: str | None = None,
    include_extra: bool = False,
    where: Sequence[str] = (),
    max_rows: int | None = None,
    dedupe: bool = True,
    *,
    styles: Sequence[str] = ("standard",),
    variants: int = 1,
    prompt_fields: Sequence[str] = (),
    group_column: str | None = None,
    seed: int = 0,
) -> tuple[list[Example], int]:
    """Convert rows to SFT records; returns (examples, skipped_count)."""
    filters = _parse_where(where)
    for column, _ in filters:
        if column not in table.columns:
            raise DataError(f"--where column {column!r} not found; available: " + ", ".join(table.columns))
    if group_column and group_column not in table.columns:
        raise DataError(f"--group-column {group_column!r} not found; available: " + ", ".join(table.columns))
    for column in prompt_fields:
        if column not in table.columns:
            raise DataError(f"--prompt-fields column {column!r} not found; available: " + ", ".join(table.columns))
    if variants < 1:
        raise DataError("variants must be >= 1")
    for style in styles:
        if style not in PROMPT_STYLES:
            raise DataError(f"unknown prompt style {style!r}; expected {', '.join(PROMPT_STYLES)}")

    condition_hints = {hint for _, hints in FIELD_GROUPS for hint in hints}
    examples: list[Example] = []
    skipped = 0
    seen: set[tuple[str, str]] = set()

    for index, row in enumerate(table.rows):
        if any(row.get(column, "") != value for column, value in filters):
            skipped += 1
            continue
        payload = row.get(schema.payload_column, "").strip()
        if not payload:
            skipped += 1
            continue

        metadata = {
            column: row[column]
            for column in table.columns
            if _normalize(column) in condition_hints and row.get(column)
        }
        group = row.get(group_column, "") if group_column else None

        for variant in range(variants):
            style = styles[variant % len(styles)]
            prompt = render_prompt(
                schema,
                row,
                system_prompt,
                include_extra,
                style=style,
                prompt_fields=prompt_fields,
                shuffle_fields=variants > 1 and variant > 0,
                seed=seed + index * variants + variant,
            )
            completion = "\n" + payload + "\n"
            key = (prompt, completion)
            if dedupe and key in seen:
                skipped += 1
                continue
            seen.add(key)
            examples.append(
                Example(
                    prompt=prompt,
                    completion=completion,
                    source_index=index,
                    group=group,
                    metadata=metadata,
                )
            )
            if max_rows is not None and len(examples) >= max_rows:
                break
        if max_rows is not None and len(examples) >= max_rows:
            break

    if not examples:
        raise DataError("no training examples produced; check --payload-column and --where filters")
    return examples, skipped


def summarize(examples: Sequence[Example], schema: Schema, table: Table) -> dict[str, Any]:
    """Return a compact report about the generated dataset."""
    prompt_lengths = [len(example.prompt) for example in examples]
    completion_lengths = [len(example.completion) for example in examples]
    report: dict[str, Any] = {
        "source_rows": len(table.rows),
        "examples": len(examples),
        "prompt_column": schema.prompt_column or "<synthesized>",
        "payload_column": schema.payload_column,
        "spec_columns": len(schema.spec_columns),
        "prompt_chars": {
            "min": min(prompt_lengths),
            "max": max(prompt_lengths),
            "mean": round(sum(prompt_lengths) / len(prompt_lengths), 1),
        },
        "payload_chars": {
            "min": min(completion_lengths),
            "max": max(completion_lengths),
            "mean": round(sum(completion_lengths) / len(completion_lengths), 1),
        },
    }
    if "classification" in table.columns:
        report["label_distribution"] = dict(
            Counter(row.get("classification", "") for row in table.rows).most_common(8)
        )
    return report


def split_examples(
    examples: Sequence[Example], holdout: float, seed: int, *, group_aware: bool = False
) -> tuple[list[Example], list[Example]]:
    """Deterministically split examples into train and evaluation sets.

    With ``group_aware``, all variants of a payload family stay on the same
    side of the split, so evaluation measures generalization to unseen
    families instead of recall of near-duplicates.
    """
    if not 0.0 <= holdout < 1.0:
        raise DataError("holdout must be in [0.0, 1.0)")
    if holdout == 0.0:
        return list(examples), []

    rng = random.Random(seed)
    if group_aware:
        groups: dict[str, list[Example]] = {}
        for example in examples:
            key = example.group if example.group is not None else f"row-{example.source_index}"
            groups.setdefault(key, []).append(example)
        keys = list(groups)
        rng.shuffle(keys)
        target = max(1, round(len(keys) * holdout))
        held_out = set(keys[: min(target, len(keys) - 1)])
        train = [example for key in keys if key not in held_out for example in groups[key]]
        evaluation = [example for key in keys if key in held_out for example in groups[key]]
        return train, evaluation

    shuffled = list(examples)
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * (1.0 - holdout))
    return shuffled[:cut], shuffled[cut:]


def write_jsonl(examples: Iterable[Example], path: Path) -> int:
    """Write examples as JSON Lines, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.as_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[Example]:
    """Read prompt/completion pairs produced by :func:`write_jsonl`."""
    if not path.is_file():
        raise DataError(f"training file does not exist: {path}")
    examples: list[Example] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                raise DataError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(obj, dict) or "prompt" not in obj or "completion" not in obj:
                raise DataError(f"{path}:{line_number}: missing prompt or completion")
            metadata: dict[str, str] = {}
            if "metadata" in obj:
                try:
                    decoded = json.loads(str(obj["metadata"]))
                    if isinstance(decoded, dict):
                        metadata = {str(key): str(value) for key, value in decoded.items()}
                except json.JSONDecodeError:
                    pass
            examples.append(
                Example(
                    prompt=str(obj["prompt"]),
                    completion=str(obj["completion"]),
                    source_index=line_number,
                    group=str(obj["group"]) if "group" in obj else None,
                    metadata=metadata,
                )
            )
    if not examples:
        raise DataError(f"{path} contains no examples")
    return examples
