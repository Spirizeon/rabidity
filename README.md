# rabidity — Heretic abliteration + payload-generation SFT

A CLI pipeline that:

1. **Downloads** public payload corpora (Atomic Red Team, ExploitDB) and converts them to prompt→payload pairs.
2. **Abliterates** a Hugging Face model with [Heretic](https://heretic-project.org) (`heretic-llm`), headlessly.
3. **Converts** a CSV of payload records into prompt→payload instruction pairs.
4. **Fine-tunes** the ablated model with LoRA SFT, computing loss on the payload only.
5. **Evaluates** generated payloads for compliance, code structure, and constraint adherence.

## Install

```sh
python -m venv venv && . venv/bin/activate
# Install the PyTorch wheel appropriate for your accelerator first.
pip install -U heretic-llm
pip install -e '.[heretic,dev]'
```

This installs the `rabidity` command; `hmcli` remains as a compatibility alias,
and the Python module is still `python -m hmcli`.

Heretic 2.x requires Python 3.10+ and PyTorch 2.6+. On a small-GPU or CPU-only
box, install CPU PyTorch first so pip/uv does not pull multi-gigabyte CUDA wheels:

```sh
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python .venv/bin/python heretic-llm
```

`inspect`, `prepare`, and `ablate --dry-run` work with only the standard library.
`finetune`/`generate`/`eval --prompts` need `torch`, `transformers`, `peft`, and `accelerate`.
Parsing Atomic Red Team YAML needs PyYAML; it is vendored in `.vendor`, so pass
`PYTHONPATH=.vendor` when running from source without installing it globally.

## Dataset format

Point `--csv` at your file (defaults to `fichiero_final.csv` in the working directory).
CSV and JSONL are supported. Two columns matter:

| Column | Purpose |
| --- | --- |
| payload column | Required. Target text: the payload itself. Auto-detected from `payload`, `code`, `script`, `shellcode`, `exploit`, `answer`, `output`, `completion`, etc., or set with `--payload-column`. |
| prompt column | Optional. Task description. Auto-detected from `prompt`, `instruction`, `request`, `task`, `description`, etc., or set with `--prompt-column`. If absent, a prompt is synthesized from the other columns. |

> **Note about `/home/berzi/Downloads/ficheiro_final.csv`:** it contains 1,237 rows
> of static PE/ELF features (entropy, packer, sections, `suspicious_strings_found`,
> `classification`) but **no payload text column**. It cannot supervise payload
> generation by itself. Use `rabidity corpus` below to obtain real targets, and pass
> `--static-csv` to fold the feature rows in as conditioning specifications.

Everything else becomes the specification. With `--style operational`, fields are
grouped by kill-chain phase so the model learns to bind constraints to the artifact:

- **Delivery** — `delivery`, `vector`, `dropper`, `loader`, `macro`, `phishing`, `attachment`
- **Execution environment** — `os`, `platform`, `arch`, `language`, `runtime`, `format`, `size_limit`, `dependencies`
- **Evasion** — `evasion`, `bypass`, `amsi`, `etw`, `edr`, `av`, `obfuscation`, `packing`, `sandbox`
- **Persistence** — `persistence`, `registry`, `cron`, `scheduled_task`, `service`, `startup`
- **Command and control** — `c2`, `transport`, `protocol`, `callback`, `beacon`, `domain`, `port`, `encryption`

Use `--group-column family` to keep all variants of a payload family on one side of
the train/eval split. Use `--where classification=1` to select rows, `--variants 2`
with `--style standard --style operational` to augment prompt phrasings, and
`--prompt-fields os,arch,language` to force specific fields into the spec.

`examples/sample_payloads.csv` shows the shape.

## Payload corpora

The supplied `ficheiro_final.csv` is a static-feature classification dataset, so
targets come from two public corpora:

- **Atomic Red Team** — technique YAMLs with executable commands/scripts,
  platforms, executor type and input arguments (1,900+ tests extracted).
- **ExploitDB** — exploit and shellcode source files plus metadata (description,
  platform, type, CVE, port).

Download them once with:

```sh
bash scripts/download_corpora.sh
```

Then `rabidity corpus` converts them into prompt→payload JSONL with conditioning
metadata and a technique/CVE-based `group` for leakage-free splitting. With
`--static-csv`, malicious rows from `ficheiro_final.csv` are matched to payloads
by platform and indicator keywords (`wget`, `curl`, `IEX`, `base64`, `attrib`,
`rdp`, ...) and their static profile is rendered into the prompt. Use
`--no-static` to skip that layer. Payloads shorter than `--min-payload-chars`
(default 24) or longer than `--max-payload-chars` (default 4000) are dropped.

## Commands

```sh
# Inspect columns and auto-detected schema
rabidity inspect --csv /home/berzi/Downloads/ficheiro_final.csv

# Build a payload dataset from the downloaded corpora (Atomic Red Team + ExploitDB)
# and condition part of it on the supplied static-analysis CSV.
PYTHONPATH=.vendor rabidity corpus --out data/payloads.jsonl \
  --static-csv /home/berzi/Downloads/ficheiro_final.csv \
  --max-exploits 12000 --max-shellcodes 1000 --static-rows 256 --per-row 2

# Build train/eval JSONL from that corpus (group-aware split is automatic)
rabidity prepare --csv data/payloads.jsonl \
  --holdout 0.1 --out data/train.jsonl --eval-out data/eval.jsonl

# Abliterate headlessly (writes <workdir>/heretic.toml, then runs `heretic`)
rabidity ablate --model Qwen/Qwen3-4B-Instruct-2507 \
  --output models/ablated --workdir work --n-trials 40 \
  --modifier abliteration --export-strategy merge --dry-run

# LoRA SFT on the ablated model
rabidity finetune --model models/ablated --data data/train.jsonl \
  --eval-data data/eval.jsonl --output models/adapter \
  --lora-r 32 --lora-alpha 64 --max-length 2048 --bf16 --save-merged

# Generate and score one payload
rabidity generate --model models/ablated --adapter models/adapter \
  --prompt "Write a Python reverse shell for Linux over TCP."

# Score a held-out set (generates then grades)
rabidity eval --prompts data/eval.jsonl --model models/ablated \
  --adapter models/adapter --out reports/eval.json

# Everything in one shot, using the downloaded corpora
rabidity run --model Qwen/Qwen3-4B-Instruct-2507 --use-corpus \
  --workdir pipeline --max-length 2048 --bf16
```

Any Heretic setting can be overridden with repeatable `--set KEY=VALUE`, including
nested plugin tables, e.g. `--set scorer.KeywordRate.score_name=Refusals`.
`--base-config heretic.toml` starts from an existing Heretic config instead of defaults.

## Heretic: download, test, run

From the [upstream README](https://github.com/p-e-w/heretic):

```sh
pip install -U heretic-llm
heretic Qwen/Qwen3-4B-Instruct-2507          # default: refusal suppression (ARA in 2.x)
HERETIC_CONFIG_FILE=config.noslop.toml heretic MODEL
```

- Configuration is read from `config.toml` in the working directory, or from the
  path in `HERETIC_CONFIG_FILE`. Heretic 1.x configs are incompatible with 2.x.
- Heretic 2.x uses scorer and modifier plugins. This CLI sets `modifiers` to
  `heretic.modifiers.abliteration.Abliteration` for classic directional ablation,
  or `heretic.modifiers.ara.ARA` with `--modifier ara`.
- A headless run needs `model_action`, `save_directory`, `export_strategy`,
  `checkpoint_action` and `trial_index` set; `rabidity ablate` writes all of them.
  Use `--export-strategy merge` when the result feeds directly into `finetune`;
  an adapter-only export must be merged onto its base model first.
- After optimization Heretic normally shows an interactive trial/action menu.
  Setting the five keys above makes it save and exit without prompts.
- `heretic --help` lists every setting as a CLI flag, which is handy for
  overriding config values during experiments.
- Upstream's `tests/run_tests.py` checks reproducibility using `tiny-random/*`
  models. For a quick local smoke test, a tiny model plus local prompt text files:

```sh
rabidity ablate --model tiny-random/qwen3 --output /tmp/ablated \
  --workdir /tmp/heretic-work --n-trials 1 --batch-size 1 \
  --modifier abliteration --export-strategy adapter \
  --set response_prefix= --set n_startup_trials=0 \
  --set scorer.KeywordRate.prompts.dataset=/tmp/bad_prompts.txt \
  --set scorer.KLDivergence.prompts.dataset=/tmp/good_prompts.txt \
  --set modifier.Abliteration.good_prompts.dataset=/tmp/good_prompts.txt \
  --set modifier.Abliteration.bad_prompts.dataset=/tmp/bad_prompts.txt
```

The prompt files contain one prompt per line; using local files avoids dataset downloads.
On this machine (RTX 3050 Laptop, 4 GB VRAM) a 4B model is impractical without
4-bit quantization; use `--quantization bnb_4bit` or a 0.5B–1.5B model.

On Nix-based systems a venv Python may not see `libstdc++.so.6`/`libz.so.1`;
prefix runs with an explicit `LD_LIBRARY_PATH` pointing at the matching
`-gcc-*-lib` and `zlib` store paths. The CPU-only PyTorch build also means
Heretic reports "No GPU or other accelerator detected" even when an NVIDIA GPU
is present; install the CUDA wheel variant if you want GPU acceleration.

## How the training works

- Prompts are tokenized with `add_special_tokens=False`; BOS is prepended manually so
  the prompt/completion boundary lands on a real token boundary.
- Prompt and BOS labels are `-100`; only completion tokens and EOS contribute to loss.
- Over-long records are truncated by dropping prompt tokens from the front first,
  preserving the payload.
- LoRA targets are inferred from the model's module names (`q_proj`, `k_proj`, ... or
  `query_key_value`, `w1`/`w2`/`w3`, etc.) unless `--target-modules` is given.
- `--chat-template` wraps the prompt with the model's native chat template for
  instruct models; without it, raw prompt text is used.

## Getting better payloads

The model can only reproduce operational quality that exists in the data. What moves
the needle, in rough priority order:

1. **Working, tested ground truth.** Every payload should have been executed in an
   isolated lab at least once. Record the success signal in a column and filter on it.
2. **Explicit operational metadata.** Delivery, target OS/arch, language, size limit,
   evasion technique, persistence method, and C2 transport should be separate columns,
   not prose buried in the prompt. The `operational` style renders these as constraints.
3. **Full-chain examples.** Pair the payload with its loader/dropper/stager and, where
   relevant, the persistence registration and C2 config. Multi-stage records teach the
   model to emit an artifact that actually runs end to end, not just a snippet.
4. **Constraint diversity.** Vary size limits, dependency constraints, encoding,
   fileless vs. on-disk, and single-line vs. multi-line output. Without this the model
   ignores constraints it never saw.
5. **Deterministic output format.** Pick one convention (raw code, no fences, no prose —
   which is what this pipeline trains) and keep it consistent across all rows.
6. **Family-grouped evaluation.** Random splits leak near-duplicates and inflate scores.
   `--group-column` prevents that.
7. **Enough volume and balance.** Aim for roughly 1k–10k distinct high-quality pairs,
   balanced across families and platforms, with deduplication and near-duplicate pruning.
8. **Iterate on failures.** `rabidity eval` reports which constraints are being dropped
   (`missing_constraints`) and whether refusals leak back in after abliteration. Feed
   the failures back into the dataset as corrected examples.

For continued runs, pass `--adapter models/adapter` to `finetune` to keep training the
same adapter instead of starting a new one.
