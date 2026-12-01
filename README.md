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
