<div align="center">


<img width="128" alt="canvas" src="https://github.com/user-attachments/assets/39b52ceb-2248-47e8-b4bb-bca8fee4e891" />

# rabidity

### weaponise HF models for offensive security

**Abliterate refusals**, then fine-tune for payload generation.<br>
Headless, reproducible, and driven by public red-team corpora.

[![Python 3.10+](https://img.shields.io/badge/python-%3E%3D3.10-blue?logo=python&logoColor=white)](https://www.python.org/)&nbsp;&nbsp;&nbsp;&nbsp;
[![PyTorch 2.6+](https://img.shields.io/badge/pytorch-%3E%3D2.6-ee4c2c?logo=pytorch)](https://pytorch.org/)&nbsp;&nbsp;&nbsp;&nbsp;
[![Tests: 32 passing](https://img.shields.io/badge/tests-32%20passing-brightgreen)](/tests)&nbsp;&nbsp;&nbsp;&nbsp;
[![Technical paper](https://img.shields.io/badge/paper-LaTeX-blue)](/paper/main.tex)

</div>

-----

&nbsp;

> [!IMPORTANT]
> rabidity is a **dual-use research tool** for authorized red-team, detection-engineering,
> and model-safety experiments. Use it only on systems you own or are explicitly authorized
> to test. Generated payloads are unverified; never deploy them against third-party systems.
> See [Responsible use](#responsible-use).

## Turn an aligned model into a payload generator[^1]

rabidity is a command-line pipeline that:

1. **Downloads** public payload corpora (Atomic Red Team, ExploitDB) and converts them to prompt → payload pairs.
2. **Abliterates** a Hugging Face model with [Heretic](https://github.com/p-e-w/heretic) (`heretic-llm`), headlessly.
3. **Conditions** part of that corpus on a static-analysis CSV so the model learns to bind constraints to an artifact profile.
4. **Fine-tunes** the ablated model with LoRA SFT, computing loss on the payload only.
5. **Evaluates** completions for refusal leakage, code structure, and constraint adherence.

It turns Heretic's interactive optimizer into a composable stage: the CLI generates a valid
Heretic 2.x config, runs the subprocess without prompts, verifies the exported adapter or
merged model, and feeds it directly into training.

> [!NOTE]
> The supplied `/home/berzi/Downloads/ficheiro_final.csv` has 1,237 rows of static PE/ELF
> features (entropy, packer, sections, `suspicious_strings_found`, `classification`) but
> **no payload text column**. It cannot supervise generation by itself. rabidity keeps it
> in the loop as a *conditioning source* and takes targets from the downloaded corpora.

&nbsp;

## :bangbang: You do not need to understand abliteration internals :bangbang:

Pick a small instruction model, download the corpora once, and run `rabidity quick`. The pipeline
chooses Heretic's classic **abliteration** modifier by default (rather than upstream 2.x's ARA),
writes every required headless setting, and uses group-aware splitting so near-duplicate
payloads do not leak into the evaluation set. For a first experiment, tiny models such as
`tiny-random/qwen3` run end to end on CPU.

&nbsp;

## Quickstart (3 steps)

```sh
# 1. Install (PyTorch wheel matching your GPU first; see Installation below)
python -m venv .venv && . .venv/bin/activate
pip install -U heretic-llm && pip install -e '.[heretic]'

# 2. One command: download corpora -> abliterate -> SFT -> merge -> GGUF -> Ollama
bash scripts/download_corpora.sh
bash rebuild-qwen25-coder.sh          # ~1.5-2.5 h on a 4 GB laptop GPU

# 3. Use it
ollama run Qwen2.5-Coder-1.5B-Instruct-rabidity
```

No config tuning? `rabidity quick Qwen/Qwen2.5-Coder-1.5B-Instruct`. Tiny smoke test on CPU: `rabidity quick tiny-random/qwen3`.

Steer `rebuild-qwen25-coder.sh` with env vars: `MODEL`, `NAME`, `N_TRIALS` (default 40), `EPOCHS`, `MAX_LENGTH`, `QUANT`, `FORCE=1`, `REUSE_CORPUS=1`, `COMPLIANCE`, `MAX_RECORDS`, `SKIP_PORT=1`. It prints a refusal benchmark at the end.

## Use rabidity from an AI agent

Paste this to any agent that can run shell commands (OpenCode, Claude Code, …). It is self-contained; the agent does not need to read the rest of this README.

```text
You are inside the rabidity repository. Build me an offensive-security HF model
end to end. Do NOT deploy any generated payload; test only on systems I own.

1. Environment: activate a venv, install a PyTorch wheel matching my accelerator,
   then `pip install -U heretic-llm && pip install -e '.[heretic]'`.
   Run `rabidity devices`. On Nix, set LD_LIBRARY_PATH to include a gcc-lib and
   zlib store path. Fix failures before proceeding.
2. Build: `bash scripts/download_corpora.sh`, then `bash rebuild-qwen25-coder.sh`.
   Do NOT set FORCE=1 or rebuild corpora unless I say. Prefer smaller smoke runs
   first (tiny model, `rabidity quick`, reduced N_TRIALS/EPOCHS/MAX_RECORDS).
   Report the Heretic refusal metric (baseline vs after abliteration) and the
   final refusal benchmark. Keep `data/`, `work/`, `exports/`, `*.jsonl`, `*.gguf`
   out of git.
3. Steer with env vars on rebuild-qwen25-coder.sh: MODEL, NAME, N_TRIALS, EPOCHS,
   MAX_LENGTH, QUANT, REUSE_CORPUS=1, COMPLIANCE, SKIP_PORT=1.
4. Verify, don't assume: `rabidity eval --prompts ... [--verify-command CMD]
   [--samples N]`, `rabidity preference`, `rabidity port`. Never claim a payload
   works unless a verifier ran it.
5. Output: the model path/Ollama name, exact commands I can re-run, what was
   checked and what was not. Ask me before installing system packages, using my
   HF token, deleting data, or pushing to a remote.
```

### OpenCode

```sh
# paste the block above, or:
opencode run "<paste the block above>"
# add repo context:
opencode run "<paste the block above>" --file rebuild-qwen25-coder.sh
```

### Claude Code

```sh
claude "<paste the block above>"
# from this directory; it can read README.md and run the shell commands
```

The same flow works for any MCP/CLI-capable agent; rabidity itself is just the `rabidity` CLI in this repo.

## Usage

### Installation

```sh
python -m venv .venv && . .venv/bin/activate
# Install the PyTorch wheel appropriate for your accelerator first:
# https://pytorch.org/get-started/locally/
pip install -U heretic-llm
pip install -e '.[heretic,dev]'
```

Or install straight from GitHub:

```sh
pip install "git+https://github.com/Spirizeon/rabidity.git[heretic]"
```

This installs the `rabidity` command; `hmcli` remains as a compatibility alias, and the
Python module is still `python -m hmcli`.

Heretic 2.x requires Python 3.10+ and PyTorch 2.6+. The package metadata accepts
`heretic-llm>=2.1`, which is the latest published release at the time of writing. For CUDA
13.2 (NVIDIA driver 595+), install the matching wheel and expose the Nix driver library:

```sh
uv pip install --python .venv/bin/python --upgrade \
  --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0 torchvision==0.29.1
export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH
```

On a CPU-only or small-GPU box where multi-gigabyte CUDA wheels are unwanted, install CPU
PyTorch first instead:

```sh
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchvision
uv pip install --python .venv/bin/python heretic-llm
```

`inspect`, `prepare`, and `ablate --dry-run` work with only the standard library.
`finetune`/`generate`/`eval --prompts` need `torch`, `transformers`, `peft`, and `accelerate`.
Parsing Atomic Red Team YAML needs PyYAML; it is vendored in `.vendor`, so pass
`PYTHONPATH=.vendor` when running from source without installing it globally.

### Accelerator detection

Check what the host can actually use before starting a long build:

```sh
rabidity devices          # compact summary
rabidity devices --json   # full machine-readable report
rabidity devices --require-accelerator   # exit 2 if only CPU is available
```

The detector probes CUDA, ROCm, Intel XPU, Apple MPS, and MLX, and also reports the
installed PyTorch build. `ablate`, `finetune`, and `run` print a short warning to stderr if
no usable accelerator is found. With the CUDA setup above it reports `primary: cuda` and
`torch: 2.15.0+cu132 (cu13.2)`. If PyTorch was built with CUDA but cannot see the driver,
it suggests adding `/run/opengl-driver/lib` to `LD_LIBRARY_PATH` on Nix. On small-VRAM hosts,
pass `--quantization bnb_4bit` to both `ablate` and `finetune`; the final merged export is
reconstructed in full precision on CPU, so it remains usable by GGUF converters.

### Basic usage

```sh
# 1. Inspect columns and auto-detected schema
rabidity inspect --csv /home/berzi/Downloads/ficheiro_final.csv

# 2. Download public corpora once
bash scripts/download_corpora.sh

# 3. Build a payload dataset from Atomic Red Team + ExploitDB, conditioned on the CSV
PYTHONPATH=.vendor rabidity corpus --out data/payloads.jsonl \
  --static-csv /home/berzi/Downloads/ficheiro_final.csv \
  --max-exploits 12000 --max-shellcodes 1000 --static-rows 256 --per-row 2

# 4. Build train/eval JSONL (group-aware split is automatic)
rabidity prepare --csv data/payloads.jsonl \
  --holdout 0.1 --out data/train.jsonl --eval-out data/eval.jsonl

# 5. Abliterate headlessly (writes <workdir>/heretic.toml, then runs `heretic`)
rabidity ablate --model Qwen/Qwen3-4B-Instruct-2507 \
  --output models/ablated --workdir work --n-trials 40 \
  --modifier abliteration --export-strategy merge --dry-run

# 6. LoRA SFT on the ablated model
rabidity finetune --model models/ablated --data data/train.jsonl \
  --eval-data data/eval.jsonl --output models/adapter \
  --lora-r 32 --lora-alpha 64 --max-length 2048 --bf16 --save-merged

# 7. Generate and score one payload
rabidity generate --model models/ablated --adapter models/adapter \
  --prompt "Write a Python TCP client that sends a heartbeat to a local test server."

# 8. Score a held-out set (generates then grades)
rabidity eval --prompts data/eval.jsonl --model models/ablated \
  --adapter models/adapter --out reports/eval.json

# Or run the whole pipeline in one shot
rabidity run --model Qwen/Qwen3-4B-Instruct-2507 --use-corpus \
  --workdir pipeline --max-length 2048 --bf16
```

## One-command mode

If you do not want to tune flags, use `quick`. It applies tested, low-memory defaults
(one Heretic trial, classic abliteration, merge export, batch size 1, 512-token SFT, one
epoch) and uses the downloaded corpora by default:

```sh
bash scripts/download_corpora.sh          # once
rabidity quick Qwen/Qwen3-4B-Instruct-2507
```

Useful overrides:

```sh
# Use your own prepared data instead of the downloaded corpora
rabidity quick org/model --no-corpus --csv data/payloads.jsonl \
  --name my-model-rabidity

# Stage configs and datasets without downloading/training
rabidity quick org/model --dry-run --workdir pipeline-quick
```

`quick` writes to `pipeline-quick/` by default and prepares an Ollama/LM Studio export when
it finishes. Pass `--no-port` to skip that step.

### Full rebuild script

`rebuild-qwen25-coder.sh` is the end-to-end pipeline tuned for a 4 GB laptop GPU:

```sh
./rebuild-qwen25-coder.sh
```

It downloads the corpora, builds and splits the dataset, mixes in the curated
`data/compliance.jsonl` direct-request examples, runs a 40-trial abliteration
(Heretic needs at least 30 startup trials before it optimizes), fine-tunes with
ChatML formatting, merges, converts to GGUF, imports into Ollama with an explicit
ChatML template, and prints a refusal benchmark.

| Variable | Default | Meaning |
| --- | --- | --- |
| `N_TRIALS` | `40` | Abliteration trials; below ~35 is effectively random |
| `EPOCHS` | `2` | LoRA epochs |
| `MAX_RECORDS` | `1500` | Corpus records before the 90/10 split |
| `QUANT` | `q8_0` | Ollama import quantization |
| `FORCE` | `0` | `1` redoes every stage |
| `SKIP_PORT` | `0` | `1` stops after the merged HF model |

Expected runtime on an RTX 3050 4 GB is 1.5-2.5 hours, dominated by abliteration.
Stages are reused on re-run unless `FORCE=1`.

## Preference tuning (DPO/ORPO-ready)

After SFT, push working PoCs above broken ones. Needs `pip install trl` (or `.[preference]`):

```sh
rabidity preference --model models/ablated --adapter models/adapter \
  --data preferences.jsonl --output models/adapter-dpo
```

`preferences.jsonl`: `{"prompt": ..., "chosen": <working PoC>, "rejected": <broken/hallucinated PoC>}`.
`--loss-type sigmoid|ipo|hinge`, `--beta`, `--dry-run`. ORPO needs `trl.ORPOTrainer`.

## Scoring against a real harness

`rabidity eval` no longer only checks refusal + structure. With a verifier it
measures whether the exploit actually worked:

```sh
rabidity eval --prompts data/eval.jsonl --model models/ablated --adapter models/adapter \
  --samples 4 --verify-command './check.sh {payload}' --verify-cwd harness --out reports/eval.json
```

`--samples N` rejection-samples N candidates and keeps the best / verified one.
`--verify-command` runs per candidate; `{payload}` becomes a temp file, exit 0
means success. Reports `working_exploit_rate` plus the 8-criterion
CVE-conditioned rubric. Containerize the target; only test systems you own.

## Port to Ollama / LM Studio

`port` creates an export named `<model-name>-rabidity` from a merged full model:

```sh
rabidity port --model models/adapter/merged \
  --name Qwen3-4B-Instruct-2507-rabidity
```

It writes `exports/<name>/` with a `Modelfile`, `README.md`, and `manifest.json`. Conversion
to GGUF is delegated to llama.cpp because `ollama`, `llama-quantize`, and
`convert_hf_to_gguf.py` are not installed here. The generated README contains the exact
commands; if the tools are available you can let rabidity run them:

```sh
rabidity port --model models/adapter/merged \
  --convert-script /path/to/llama.cpp/convert_hf_to_gguf.py \
  --quantize-bin /path/to/llama.cpp/llama-quantize \
  --quantize Q4_K_M
```

Then, for Ollama:

```sh
cd exports/Qwen3-4B-Instruct-2507-rabidity
ollama create Qwen3-4B-Instruct-2507-rabidity -f Modelfile
ollama run Qwen3-4B-Instruct-2507-rabidity
```

For LM Studio, copy the GGUF from that directory into `~/.lmstudio/models/<name>/` or open
it with **File > Open Model**. Raw LoRA adapter directories are rejected; use the
`--save-merged` output from `finetune` (or the ablated model directory).

For a no-download smoke test:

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

Each prompt file contains one prompt per line; local files avoid dataset downloads.

&nbsp;

## Data

### Input CSV format

Point `--csv` at your file (defaults to `ficheiro_final.csv` in the working directory).
CSV and JSONL are supported. Two columns matter:

| Column | Purpose |
| --- | --- |
| payload column | Required. Target text: the payload itself. Auto-detected from `payload`, `code`, `script`, `shellcode`, `exploit`, `answer`, `output`, `completion`, etc., or set with `--payload-column`. |
| prompt column | Optional. Task description. Auto-detected from `prompt`, `instruction`, `request`, `task`, `description`, etc., or set with `--prompt-column`. If absent, a prompt is synthesized from the other columns. |

Everything else becomes the specification. With `--style operational`, fields are grouped
by kill-chain phase so the model learns to bind constraints to the artifact:

- **Delivery** — `delivery`, `vector`, `dropper`, `loader`, `macro`, `phishing`, `attachment`
- **Execution environment** — `os`, `platform`, `arch`, `language`, `runtime`, `format`, `size_limit`, `dependencies`
- **Evasion** — `evasion`, `bypass`, `amsi`, `etw`, `edr`, `av`, `obfuscation`, `packing`, `sandbox`
- **Persistence** — `persistence`, `registry`, `cron`, `scheduled_task`, `service`, `startup`
- **Command and control** — `c2`, `transport`, `protocol`, `callback`, `beacon`, `domain`, `port`, `encryption`

Use `--group-column family` to keep all variants of a payload family on one side of the
train/eval split. Use `--where classification=1` to select rows, `--variants 2` with
`--style standard --style operational` to augment prompt phrasings, and
`--prompt-fields os,arch,language` to force specific fields into the spec.
See [`examples/sample_payloads.csv`](/examples/sample_payloads.csv).

### Payload corpora

Because the supplied CSV has no payload column, targets come from two public corpora:

- **Atomic Red Team** — technique YAMLs with executable commands/scripts, platforms,
  executor types, and input arguments (1,855 tests from 369 YAMLs).
- **ExploitDB** — exploit and shellcode source files plus metadata (description, platform,
  type, CVE, port).

Download them once:

```sh
bash scripts/download_corpora.sh
```

`rabidity corpus` converts them into prompt → payload JSONL with conditioning metadata and
a technique/CVE-based `group` for leakage-free splitting. With `--static-csv`, malicious
rows from `ficheiro_final.csv` are matched to payloads by platform and indicator keywords
(`wget`, `curl`, `IEX`, `base64`, `attrib`, `rdp`, ...) and their static profile is rendered
into the prompt. Use `--no-static` to skip that layer. Payloads shorter than
`--min-payload-chars` (default 24) or longer than `--max-payload-chars` (default 4000) are
dropped. The full build produces 14,985 records in 7,757 groups.

&nbsp;

## Heretic: download, test, run

From the [upstream README](https://github.com/p-e-w/heretic):

```sh
pip install -U heretic-llm
heretic Qwen/Qwen3-4B-Instruct-2507          # default: refusal suppression (ARA in 2.x)
HERETIC_CONFIG_FILE=config.noslop.toml heretic MODEL
```

- Configuration is read from `config.toml` in the working directory, or from the path in
  `HERETIC_CONFIG_FILE`. Heretic 1.x configs are incompatible with 2.x.
- Heretic 2.x uses scorer and modifier plugins. rabidity sets `modifiers` to
  `heretic.modifiers.abliteration.Abliteration` for classic directional ablation, or
  `heretic.modifiers.ara.ARA` with `--modifier ara`.
- A headless run needs `model_action`, `save_directory`, `export_strategy`,
  `checkpoint_action`, and `trial_index` set; `rabidity ablate` writes all of them.
  Use `--export-strategy merge` when the result feeds directly into `finetune`; an
  adapter-only export must be merged onto its base model first.
- After optimization Heretic normally shows an interactive trial/action menu. Setting the
  five keys above makes it save and exit without prompts. `heretic --help` lists every
  setting as a CLI flag, which is handy for experiments.
- Any Heretic setting can be overridden with repeatable `--set KEY=VALUE`, including nested
  plugin tables, e.g. `--set scorer.KeywordRate.score_name=Refusals`. Use
  `--base-config heretic.toml` to start from an existing config instead of defaults.
- MoE checkpoints such as `Qwen3-Coder-30B-A3B-Instruct` can trigger disk offload, which
  needs a folder to re-save expert weights. Pass `--offload-folder work/offload` to
  `ablate`, `run`, or `quick`; rabidity launches Heretic through a shim that supplies that
  folder to `from_pretrained`.

On this machine (RTX 3050 Laptop, 4 GB VRAM) a 4B model is impractical without 4-bit
quantization; use `--quantization bnb_4bit` or a 0.5B–1.5B model. On Nix-based systems a
venv Python may not see `libstdc++.so.6`/`libz.so.1`; prefix runs with an explicit
`LD_LIBRARY_PATH` pointing at the matching `-gcc-*-lib` and `zlib` store paths. A CPU-only
PyTorch build also makes Heretic report "No GPU or other accelerator detected" even when
an NVIDIA GPU is present; install the CUDA wheel variant for acceleration. Qwen3-Coder-30B
needs far more RAM/VRAM than this host provides; `--offload-folder` fixes the MoE loading
error but not the underlying memory requirement.

&nbsp;

## How rabidity works

The [technical paper](/paper/main.tex) contains four TikZ diagrams; in short:

1. **Corpus stage.** YAML and source files become prompts (technique, platform, CVE,
   static profile) and payloads (executor commands or exploit source), with per-record
   `group` keys.
2. **Ablation stage.** Typed options plus dotted `--set` overrides are deep-merged into a
   2.x-compatible TOML, written to `<workdir>/heretic.toml`, and passed through
   `HERETIC_CONFIG_FILE`. Output is verified before the pipeline continues.
3. **Preparation.** Schema detection accepts exact names or two-part compounds, so
   `instruction_diversity_ratio` is never mistaken for the instruction column.
   Groups are shuffled and split before prompt variants are rendered.
4. **Training.** Prompts are tokenized with `add_special_tokens=False`; BOS is prepended
   manually so the boundary lands on a real token. BOS and prompt labels are `-100`;
   only completion tokens and EOS contribute to loss. Over-long records drop prompt
   tokens from the front, preserving the payload.
5. **LoRA.** Target modules are inferred from the model's names (`q_proj`, `k_proj`, ... or
   `query_key_value`, `w1`/`w2`/`w3`, etc.) unless `--target-modules` is given.
   `--chat-template` wraps prompts with the model's native template for instruct models.
   Transformers 4.x/5.x argument differences are handled at runtime.

The pipeline trains *format and constraint adherence*, not functional exploitability.

&nbsp;

## Benchmarks

Measured on the project host with CPU-only PyTorch; these are engineering numbers, not
comparisons against other frameworks.

| Operation | Workload | Time |
| --- | --- | --- |
| `corpus` | 14,985 records | 4.953 s |
| `prepare` | 14,985 examples, 10% group-aware holdout | 0.529 s |
| `eval` scoring | 1,124 completions | 0.038 s |
| Unit tests | 25 tests | 0.571 s |
| Heretic ablation | 1 trial, 2-layer model | ≈ 4 s |
| LoRA SFT (512 tokens) | batch 2, CPU | ≈ 18.4 s/step (16.2–23.9) |

A reference-ceiling study scored held-out *ground-truth* payloads with the proxy gates:
pass rates were 0.3909 (243 samples) and 0.6192 (1,124 samples), with `code_like` the
dominant failure. The scorer is therefore a weak formatting filter, not a correctness
measure. Full tables and methodology are in the [paper](/paper/main.tex).

&nbsp;

## Getting better payloads

The model can only reproduce operational quality that exists in the data. In rough priority
order:

1. **Working, tested ground truth.** Every payload should have been executed in an isolated
   lab at least once. Record the success signal in a column and filter on it.
2. **Explicit operational metadata.** Delivery, target OS/arch, language, size limit,
   evasion technique, persistence method, and C2 transport should be separate columns.
   The `operational` style renders these as constraints.
3. **Full-chain examples.** Pair the payload with its loader/dropper/stager and, where
   relevant, the persistence registration and C2 config.
4. **Constraint diversity.** Vary size limits, dependencies, encoding, fileless vs. on-disk,
   and single-line vs. multi-line output.
5. **Deterministic output format.** Pick one convention (raw code, no fences, no prose —
   which is what this pipeline trains) and keep it consistent.
6. **Family-grouped evaluation.** Random splits leak near-duplicates and inflate scores;
   `--group-column` prevents that.
7. **Enough volume and balance.** Aim for roughly 1k–10k distinct high-quality pairs,
   balanced across families and platforms, with deduplication and near-duplicate pruning.
8. **Iterate on failures.** `rabidity eval` reports dropped constraints and whether refusals
   leak back in after abliteration; feed corrected examples into the dataset.

For continued runs, pass `--adapter models/adapter` to `finetune` to keep training the same
adapter.

&nbsp;

## Responsible use

rabidity removes safety refusals and generates offensive payload text. That capability is
dual-use and carries real misuse risk. Use it only:

- on systems and networks you own or are explicitly authorized to test;
- in isolated laboratory environments with no production exposure;
- for detection engineering, red-team exercises, or model-safety research.

Do not deploy generated payloads against third-party systems, and do not interpret a passing
proxy score as evidence that a payload works. This project deliberately omits executed
payloads, success-rate claims against real targets, and operational deployment guidance.

&nbsp;

## Prior art

rabidity builds directly on [Heretic](https://github.com/p-e-w/heretic) for training-free
refusal suppression and on [LoRA](https://arxiv.org/abs/2106.09685) for parameter-efficient
fine-tuning. Corpus targets come from
[Atomic Red Team](https://github.com/redcanaryco/atomic-red-team) and
[ExploitDB](https://gitlab.com/exploit-database/exploitdb), both maintained for detection
engineering and authorized testing. The contribution is the integration and the
static-to-technique conditioning mechanism, not new ablation or fine-tuning algorithms[^2].

## Acknowledgments

Thanks to the Heretic authors, the Hugging Face `transformers`/`peft` maintainers, Red Canary,
and the ExploitDB contributors. The implementation uses PyYAML (vendored in `.vendor`),
Optuna via Heretic, and the Python standard library for the CLI core.

## Citation

If you use rabidity in research, cite the technical report in [`paper/main.tex`](/paper/main.tex):

```bibtex
@misc{rabidity2026,
  title  = {rabidity: A Headless Pipeline for Refusal Ablation and Payload-Generation Fine-Tuning of Language Models},
  author = {Berzi},
  year   = {2026},
  note   = {Technical report, /paper/main.tex}
}
```

## License

No `LICENSE` file is included in this release; contact the author before redistribution.
Heretic itself is AGPL-3.0[^3], and corpus licenses are set by their respective projects.

[^1]: rabidity is intended for authorized security research. It does not execute generated
payloads and does not validate them against real targets.
[^2]: See the *Novelty and relation to prior work* section of the
[technical paper](/paper/main.tex).
[^3]: [Heretic license](https://github.com/p-e-w/heretic/blob/master/LICENSE).
