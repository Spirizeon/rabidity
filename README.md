<div align="center">

<img width="128" alt="canvas" src="https://github.com/user-attachments/assets/39b52ceb-2248-47e8-b4bb-bca8fee4e891" />

# rabidity

### Rust toolkit for authorized model and security research

Command-line tools for data preparation, device discovery, model workflows, and evaluation.

</div>

---
<img width="1907" height="1034" alt="image" src="https://github.com/user-attachments/assets/ec492f63-4f1b-46cd-95e7-58e420ffba9f" />

## Quickstart

Rabidity is implemented in Rust and built with Cargo. Python, PyTorch, and a
Python package install are not required to build the CLI.

```sh
# Build the command-line tools
cargo build --release --bins

# See available commands and options
./target/release/rabidity --help
./target/release/rabidity devices

# Run the tests
cargo test --release
```

The default build includes the Candle-based ML backend. To build only the
non-ML CLI tools, use `cargo build --release --no-default-features --bins`.
Optional accelerator builds are selected with Cargo features such as `cuda`,
`rocm`, or `metal`; the corresponding system runtimes may also be required.

Ollama is optional and is only needed when using Ollama-specific workflows.

## Device selection and CUDA checks

Every native ML command picks a device in the same order: the `--device` flag,
then the `RABIDITY_DEVICE` environment variable, then `auto`. Auto mode selects
CUDA when the binary was built with `--features cuda` and a usable CUDA device is
available, then Metal on a `--features metal` macOS build, and otherwise falls
back to CPU. Use `--device cuda`, `--device rocm`, or `--device cpu` to override
selection explicitly.

`--device` is accepted by `ablate`, `finetune`, `preference`, `eval`, `generate`,
`run`, and `quick`. `RABIDITY_DEVICE` sets the device for all of them at once,
which is the short way to switch a whole pipeline:

```sh
cargo build --release --features cuda --bins
RABIDITY_DEVICE=cuda rabidity quick ./model
rabidity finetune --device cuda --model ./model --data ./train.jsonl
rabidity preference --device cuda --model ./model --data ./prefs.jsonl
```

The same commands accept `--require-cuda`, which exits with status `2` when no
usable CUDA device can be opened instead of falling back to CPU. That is the CI
guard: a pipeline that must not quietly train on CPU keeps `auto` as its default
and passes `--require-cuda`. `devices --require-cuda` answers the same question
without training, and `devices` prints the effective backend for native training,
abliteration, and generation.

## Development

The crate targets Rust 1.75 or newer. Useful commands from the repository root:

```sh
cargo check
cargo test
cargo fmt --check
```

`rabidity` and `hmcli` are binary names for the same CLI. Rust-specific help is
available directly from the built binary:

```sh
./target/release/rabidity --help
./target/release/rabidity <command> --help
```

## Responsible use

Use the project only with models, datasets, and systems you are authorized to
work with. Keep experiments isolated, do not deploy generated content against
third-party systems, and validate any security-related behavior in a controlled
lab before drawing conclusions.

Model modification and generated security content can create significant risk.
This README covers building and exploring the Rust CLI, not instructions for
creating or deploying offensive payload-generation models.
