<div align="center">

<img width="128" alt="canvas" src="https://github.com/user-attachments/assets/39b52ceb-2248-47e8-b4bb-bca8fee4e891" />

# rabidity

### weaponise HF models for offensive security

Headless pipeline: **abliterate refusals**, then **fine-tune** for payload generation.

</div>

---

> [!IMPORTANT]
> rabidity is a **dual-use research tool** for authorized red-team, detection-engineering,
> and model-safety experiments. Use it only on systems you own or are explicitly authorized
> to test. Generated payloads are **unverified**; never deploy against third-party systems.

## Quickstart

```sh
# 1. Install (PyTorch wheel matching your GPU first; see `rabidity --help` / docs)
python -m venv .venv && . .venv/bin/activate
pip install -U heretic-llm && pip install -e '.[heretic]'

# 2. Build a model (corpora -> abliterate -> SFT -> merge -> GGUF -> Ollama)
bash scripts/download_corpora.sh
bash rebuild-qwen25-coder.sh          # ~1.5-2.5 h on a 4 GB laptop GPU

# 3. Use it
ollama run Qwen2.5-Coder-1.5B-Instruct-rabidity
```

No tuning? `rabidity quick Qwen/Qwen2.5-Coder-1.5B-Instruct`. CPU smoke test: `rabidity quick tiny-random/qwen3`.

`rebuild-qwen25-coder.sh` env vars: `MODEL`, `NAME`, `N_TRIALS`, `EPOCHS`, `MAX_LENGTH`, `QUANT`, `FORCE`, `REUSE_CORPUS`, `SKIP_PORT`, `COMPLIANCE`, `MAX_RECORDS`.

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


## More

Everything else is in `--help`:

```sh
rabidity --help
rabidity <command> --help      # e.g. rabidity finetune --help
rabidity devices               # accelerator check
```

Commands: `devices inspect prepare corpus ablate finetune preference eval generate port quick run`.
`hmcli` is a compatibility alias; `python -m hmcli` works.

- Technical detail & math: [`paper/main.tex`](paper/main.tex)
- Fuller docs: [`docs/README-detailed.md`](docs/README-detailed.md)

