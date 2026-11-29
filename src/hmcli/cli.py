"""rabidity CLI: weaponise HF models for offensive security."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .corpus import (
    DEFAULT_ATOMIC_DIR,
    DEFAULT_EXPLOITDB_DIR,
    DEFAULT_STATIC_CSV,
    CorpusError,
    build_corpus,
)
from .data import (
    DataError,
    PROMPT_STYLES,
    build_examples,
    load_table,
    read_jsonl,
    resolve_schema,
    split_examples,
    summarize,
    write_jsonl,
)
from .heretic import AblationOptions, HereticError, ablate, parse_overrides
from .train import TrainingError, TrainingOptions, train, train_preference, PreferenceOptions
from .evaluate import EvaluationError, EvaluationOptions, evaluate, generate_completions, write_report
from .port import PortError, PortOptions, build_port, derive_name
from .data import Example
from .devices import detect_devices, format_devices


def _warn_if_no_accelerator() -> None:
    """Emit a short stderr warning when the host has no usable accelerator."""
    report = detect_devices()
    if report["usable"]:
        return
    print(f"[rabidity] accelerator check: {report['primary']} only", file=sys.stderr)
    for warning in report["warnings"][:3]:
        print(f"[rabidity]   {warning}", file=sys.stderr)
    for recommendation in report["recommendations"][:2]:
        print(f"[rabidity]   fix: {recommendation}", file=sys.stderr)


def cmd_devices(args: argparse.Namespace) -> int:
    report = detect_devices()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_devices(report))
    if args.require_accelerator and not report["usable"]:
        print("[rabidity] no usable accelerator detected", file=sys.stderr)
        return 2
    return 0


def _add_prepare_args(parser: argparse.ArgumentParser, default_out: Path | None = None) -> None:
    parser.add_argument("--csv", type=Path, default=Path("ficheiro_final.csv"), help="input CSV or JSONL")
    parser.add_argument("--prompt-column", help="column holding the task description")
    parser.add_argument("--payload-column", help="column holding the target payload")
    parser.add_argument("--prompt-fields", help="comma-separated columns to force into the spec")
    parser.add_argument("--include-extra", action="store_true", help="append all unused fields to an explicit prompt")
    parser.add_argument(
        "--style",
        action="append",
        choices=PROMPT_STYLES,
        help="prompt style; repeat to rotate styles across variants",
    )
    parser.add_argument("--variants", type=int, default=1, help="prompt variants per source row")
    parser.add_argument("--group-column", help="column identifying payload families for grouped splitting")
    parser.add_argument("--where", action="append", default=[], metavar="COL=VALUE", help="row filter (repeatable)")
    parser.add_argument("--max-rows", type=int, help="stop after this many examples")
    parser.add_argument("--no-dedupe", action="store_true", help="keep duplicate prompt/payload pairs")
    parser.add_argument("--holdout", type=float, default=0.1, help="fraction of examples for evaluation")
    parser.add_argument("--seed", type=int, default=42)
    if default_out is not None:
        parser.add_argument("--out", type=Path, default=default_out, help="training JSONL path")
        parser.add_argument("--eval-out", type=Path, help="evaluation JSONL path")


def _add_corpus_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--atomic-dir", type=Path, default=DEFAULT_ATOMIC_DIR)
    parser.add_argument("--exploitdb-dir", type=Path, default=DEFAULT_EXPLOITDB_DIR)
    parser.add_argument(
        "--source",
        action="append",
        choices=("atomic", "exploitdb", "shellcode"),
        help="corpus to include; repeat to select several (default: all)",
    )
    parser.add_argument("--static-csv", type=Path, default=DEFAULT_STATIC_CSV)
    parser.add_argument("--no-static", action="store_true", help="skip static-feature conditioning")
    parser.add_argument("--max-atomic-tests", type=int)
    parser.add_argument("--max-exploits", type=int, default=12000)
    parser.add_argument("--max-shellcodes", type=int, default=1000)
    parser.add_argument("--max-payload-chars", type=int, default=4000)
    parser.add_argument("--min-payload-chars", type=int, default=24)
    parser.add_argument("--static-rows", type=int, default=256)
    parser.add_argument("--per-row", type=int, default=2)
    parser.add_argument("--max-records", type=int)


def _corpus_options(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    return {
        "output": output,
        "atomic_dir": args.atomic_dir,
        "exploitdb_dir": args.exploitdb_dir,
        "sources": tuple(args.source) if args.source else ("atomic", "exploitdb", "shellcode"),
        "static_csv": None if args.no_static else args.static_csv,
        "max_atomic_tests": args.max_atomic_tests,
        "max_exploits": args.max_exploits,
        "max_shellcodes": args.max_shellcodes,
        "max_payload_chars": args.max_payload_chars,
        "min_payload_chars": args.min_payload_chars,
        "static_rows": args.static_rows,
        "per_row": args.per_row,
        "max_records": args.max_records,
    }


def _add_ablation_args(parser: argparse.ArgumentParser, *, for_run: bool = False) -> None:
    parser.add_argument("--model", required=True, help="Hugging Face model ID or local path")
    if not for_run:
        parser.add_argument("--output", type=Path, required=True, help="directory for the modified model")
        parser.add_argument("--workdir", type=Path, default=Path("."), help="Heretic working directory")
    parser.add_argument("--heretic-bin", help="path to the heretic executable")
    parser.add_argument("--base-config", type=Path, help="existing Heretic TOML config to extend")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--modifier", choices=("abliteration", "ara"), default="abliteration")
    parser.add_argument("--export-strategy", choices=("merge", "adapter"), default="merge")
    parser.add_argument("--quantization", choices=("none", "bnb_4bit"))
    parser.add_argument("--checkpoint-action", choices=("restart", "continue"), default="restart")
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--offload-folder",
        type=Path,
        help="directory for disk-offloaded weights (needed by MoE models such as Qwen3-Coder)",
    )
    if not for_run:
        parser.add_argument("--seed", type=int)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="extra Heretic setting")
    parser.add_argument("--dry-run", action="store_true", help="write config and print command only")


def _add_train_args(parser: argparse.ArgumentParser, *, for_run: bool = False) -> None:
    if not for_run:
        parser.add_argument("--model", required=True, help="base model or ablated model directory")
        parser.add_argument("--data", type=Path, required=True, help="training JSONL")
    parser.add_argument("--eval-data", type=Path, help="evaluation JSONL")
    parser.add_argument("--output", type=Path, help="adapter output directory")
    parser.add_argument("--adapter", help="existing LoRA adapter to continue training")
    parser.add_argument("--device-map", help="accelerate device map, e.g. auto")
    if not for_run:
        parser.add_argument(
            "--quantization",
            choices=("none", "bnb_4bit", "bnb_8bit"),
            default="none",
            help="load the base model in bitsandbytes quantization for LoRA SFT",
        )
        parser.add_argument(
            "--device",
            choices=("cpu", "cuda", "mps", "auto"),
            help="training device; use cpu when the merged model does not fit VRAM",
        )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    if for_run:
        parser.add_argument("--train-batch-size", type=int, default=2)
    else:
        parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--target-modules", help="comma-separated LoRA module names")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=0.3)
    parser.add_argument("--logging-steps", type=int, default=10)
    if not for_run:
        parser.add_argument("--seed", type=int, default=42)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--fp16", action="store_true")
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument("--save-merged", action="store_true")
    if not for_run:
        parser.add_argument("--dry-run", action="store_true")


def _training_options(args: argparse.Namespace, model: str, data: Path, output: Path) -> TrainingOptions:
    return TrainingOptions(
        model=model,
        train_file=data,
        output=output,
        eval_file=args.eval_data,
        adapter=args.adapter,
        device_map=args.device_map,
        device=getattr(args, "device", None),
        quantization=getattr(args, "quantization", None),
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=getattr(args, "train_batch_size", args.batch_size),
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        logging_steps=args.logging_steps,
        seed=args.seed,
        bf16=args.bf16,
        fp16=args.fp16,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        chat_template=args.chat_template,
        save_merged=args.save_merged,
    )


def _prepare(
    args: argparse.Namespace,
    train_out: Path,
    eval_out: Path | None,
    *,
    csv_override: Path | None = None,
) -> dict[str, Any]:
    table = load_table(csv_override or args.csv)
    schema = resolve_schema(table, args.prompt_column, args.payload_column)
    group_column = args.group_column or ("group" if "group" in table.columns else None)
    prompt_fields = [field.strip() for field in (args.prompt_fields or "").split(",") if field.strip()]
    examples, skipped = build_examples(
        table,
        schema,
        include_extra=args.include_extra,
        where=args.where,
        max_rows=args.max_rows,
        dedupe=not args.no_dedupe,
        styles=tuple(args.style) if args.style else ("standard",),
        variants=args.variants,
        prompt_fields=prompt_fields,
        group_column=group_column,
        seed=args.seed,
    )
    train, evaluation = split_examples(
        examples, args.holdout, args.seed, group_aware=group_column is not None
    )
    count = write_jsonl(train, train_out)
    eval_count = write_jsonl(evaluation, eval_out) if eval_out is not None and evaluation else 0
    report = summarize(examples, schema, table)
    report.update(
        {
            "skipped": skipped,
            "train_examples": count,
            "eval_examples": eval_count,
            "train_file": str(train_out),
            "eval_file": str(eval_out) if eval_out is not None and eval_count else None,
            "group_aware_split": group_column is not None,
            "variants": args.variants,
            "styles": args.style or ["standard"],
        }
    )
    return report


def cmd_inspect(args: argparse.Namespace) -> int:
    table = load_table(args.csv)
    report: dict[str, Any] = {"file": str(args.csv), "rows": len(table.rows), "columns": list(table.columns)}
    try:
        schema = resolve_schema(table, args.prompt_column, args.payload_column)
        report["detected_schema"] = {
            "prompt_column": schema.prompt_column or "<synthesized from columns>",
            "payload_column": schema.payload_column,
            "spec_columns": list(schema.spec_columns),
        }
    except DataError as error:
        report["schema_error"] = str(error)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    print(json.dumps(_prepare(args, args.out, args.eval_out), indent=2, ensure_ascii=False))
    return 0


def cmd_corpus(args: argparse.Namespace) -> int:
    report = build_corpus(**_corpus_options(args, args.out))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    _warn_if_no_accelerator()
    options = AblationOptions(
        model=args.model,
        output=args.output,
        workdir=args.workdir,
        n_trials=args.n_trials,
        trial_index=args.trial_index,
        modifier=args.modifier,
        export_strategy=args.export_strategy,
        quantization=args.quantization,
        checkpoint_action=args.checkpoint_action,
        max_shard_size=args.max_shard_size,
        batch_size=args.batch_size,
        seed=args.seed,
        offload_folder=args.offload_folder,
        extra=parse_overrides(args.set),
    )
    model_dir, config_path = ablate(
        options,
        heretic_bin=args.heretic_bin,
        base_config=args.base_config,
        dry_run=args.dry_run,
    )
    print(json.dumps({"model": str(model_dir), "abliteration_config": str(config_path)}, indent=2))
    return 0


def cmd_finetune(args: argparse.Namespace) -> int:
    _warn_if_no_accelerator()
    options = _training_options(args, args.model, args.data, args.output or Path("adapter"))
    print(json.dumps(train(options, dry_run=args.dry_run), indent=2, default=str))
    return 0



def cmd_preference(args: argparse.Namespace) -> int:
    _warn_if_no_accelerator()
    options = PreferenceOptions(
        model=args.model,
        data=args.data,
        output=args.output or Path("adapter-dpo"),
        adapter=args.adapter,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        beta=args.beta,
        loss_type=args.loss_type,
        bf16=args.bf16,
    )
    print(json.dumps(train_preference(options, dry_run=args.dry_run), indent=2, default=str))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    options = EvaluationOptions(
        completions_file=args.data,
        model=args.model,
        adapter=args.adapter,
        prompts_file=args.prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        samples=args.samples,
        verify_command=args.verify_command,
        verify_timeout=args.verify_timeout,
        verify_cwd=args.verify_cwd,
    )
    report = evaluate(options)
    if args.out:
        write_report(report, args.out)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    prompt = args.prompt
    if args.prompt_file:
        prompt = args.prompt_file.read_text(encoding="utf-8")
    if not prompt:
        raise EvaluationError("provide --prompt or --prompt-file")
    example = Example(prompt=prompt, completion="", source_index=0)
    options = EvaluationOptions(
        completions_file=Path("-"),
        model=args.model,
        adapter=args.adapter,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
    )
    generated = generate_completions(options, [example])[0]
    print(_strip_fences(generated.completion))
    return 0


def _strip_fences(text: str) -> str:
    from .evaluate import _extract_payload

    return _extract_payload(text)


def cmd_port(args: argparse.Namespace) -> int:
    manifest = build_port(
        PortOptions(
            model=args.model,
            name=args.name,
            out=args.out,
            format=args.format,
            quantize=args.quantize,
            gguf=args.gguf,
            convert_script=args.convert_script,
            quantize_bin=args.quantize_bin,
            template=args.template,
        )
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def cmd_quick(args: argparse.Namespace) -> int:
    """Run the whole pipeline with tested, low-config defaults."""
    model = args.model_option or args.model
    if not model:
        raise EvaluationError("provide a MODEL argument or --model")
    argv = [
        "run",
        "--model", model,
        "--workdir", str(args.workdir),
        "--n-trials", "1",
        "--modifier", "abliteration",
        "--export-strategy", "merge",
        "--batch-size", "1",
        "--train-batch-size", "2",
        "--grad-accum", "1",
        "--max-length", "512",
        "--lora-r", "8",
        "--lora-alpha", "16",
        "--epochs", "1",
        "--logging-steps", "1",
        "--save-merged",
        "--max-new-tokens", "256",
    ]
    if args.offload_folder:
        argv += ["--offload-folder", str(args.offload_folder)]
    if args.no_corpus:
        if args.csv:
            argv += ["--csv", str(args.csv)]
    else:
        argv += ["--use-corpus", "--static-csv", str(args.static_csv)]
        if args.csv:
            argv += ["--csv", str(args.csv)]
    if args.dry_run:
        argv.append("--dry-run")

    result = main(argv)
    if result != 0:
        return result
    if args.no_port:
        return 0

    merged = args.workdir / "adapter" / "merged"
    source = merged if merged.is_dir() else args.workdir / "ablated"
    if not source.exists():
        print(f"[rabidity] no model at {source}; skipped port", file=sys.stderr)
        return 0

    manifest = build_port(
        PortOptions(
            model=str(source),
            name=args.name or derive_name(model),
            out=args.port_out,
        )
    )
    print(
        "[rabidity] prepared export:",
        json.dumps({key: manifest[key] for key in ("name", "modelfile", "ollama_command")}, ensure_ascii=False),
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    _warn_if_no_accelerator()
    workdir = args.workdir
    workdir.mkdir(parents=True, exist_ok=True)
    train_file = workdir / "train.jsonl"
    eval_file = workdir / "eval.jsonl"
    csv_path = args.csv
    if args.use_corpus:
        corpus_out = args.corpus_out or workdir / "payloads.jsonl"
        corpus_report = build_corpus(**_corpus_options(args, corpus_out))
        print("[rabidity] corpus built:", json.dumps({k: v for k, v in corpus_report.items() if k != "sample_prompt"}, ensure_ascii=False))
        csv_path = corpus_out
    report = _prepare(
        args, train_file, eval_file if args.holdout > 0 else None, csv_override=csv_path
    )
    print("[rabidity] dataset prepared:", json.dumps(report, ensure_ascii=False))

    model = args.model
    if not args.skip_ablate:
        ablate_options = AblationOptions(
            model=args.model,
            output=workdir / "ablated",
            workdir=workdir,
            n_trials=args.n_trials,
            trial_index=args.trial_index,
            modifier=args.modifier,
            export_strategy=args.export_strategy,
            quantization=args.quantization,
            checkpoint_action=args.checkpoint_action,
            max_shard_size=args.max_shard_size,
            batch_size=args.batch_size,
            seed=args.seed,
            offload_folder=args.offload_folder,
            extra=parse_overrides(args.set),
        )
        model, _ = ablate(
            ablate_options,
            heretic_bin=args.heretic_bin,
            base_config=args.base_config,
            dry_run=args.dry_run,
        )
        print(f"[rabidity] ablated model: {model}")

    adapter_dir = workdir / "adapter"
    if not args.dry_run:
        training = _training_options(args, str(model), train_file, adapter_dir)
        training.eval_file = eval_file if eval_file.is_file() else None
        result = train(training)
        print("[rabidity] fine-tune complete:", json.dumps(result, default=str))

        if eval_file.is_file():
            eval_options = EvaluationOptions(
                completions_file=eval_file,
                model=str(model),
                adapter=str(adapter_dir),
                prompts_file=eval_file,
                max_new_tokens=args.max_new_tokens,
                device=args.device_map,
            )
            evaluation = evaluate(eval_options)
            write_report(evaluation, workdir / "evaluation.json")
            print("[rabidity] evaluation:", json.dumps({k: v for k, v in evaluation.items() if k != "samples_detail"}))
    else:
        print("[dry-run] full pipeline staged; no training or generation performed")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rabidity",
        description="weaponise HF models for offensive security",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "commands\n"
            "  devices       detect CUDA/ROCm/XPU/MPS/MLX accelerators\n"
            "  corpus        build prompt->payload JSONL from Atomic Red Team + ExploitDB + static CSV\n"
            "  prepare       convert a CSV/JSONL table into train/eval JSONL (group-aware split)\n"
            "  ablate        abliterate a model headlessly (default 40 Optuna trials; MPOA)\n"
            "  finetune      LoRA SFT, completion-only loss, ChatML, merged export\n"
            "  preference    DPO preference tuning on prompt/chosen/rejected (needs trl)\n"
            "  eval          score payloads; optional verifier + rejection + LLM-judge rubric\n"
            "  generate      one payload from a prompt\n"
            "  port          merged model -> GGUF + ChatML Modelfile (Ollama/LM Studio; keeps <tool_call>)\n"
            "  quick         one-command low-memory pipeline\n"
            "  run           full pipeline\n"
            "\n"
            "examples\n"
            "  rabidity quick Qwen/Qwen2.5-Coder-1.5B-Instruct\n"
            "  bash rebuild-qwen25-coder.sh          # full rebuild (N_TRIALS=40, EPOCHS=2, MAX_LENGTH=2048)\n"
            "  rabidity ablate --model M --output models/ablated --n-trials 40 --modifier abliteration \\\n"
            "      --export-strategy merge --quantization bnb_4bit --dry-run\n"
            "  rabidity finetune --model models/ablated --data train.jsonl --eval-data eval.jsonl \\\n"
            "      --chat-template --save-merged --max-length 2048 --lora-r 16 --lora-alpha 32\n"
            "  rabidity eval --prompts eval.jsonl --model models/ablated --adapter models/adapter \\\n"
            "      --samples 4 --verify-command './check.sh {payload}' --out reports/eval.json\n"
            "  rabidity port --model models/adapter/merged --name my-rabidity --out exports\n"
            "\n"
            "more\n"
            "  `rabidity <command> --help` for per-command flags\n"
            "  hmcli alias; python -m hmcli\n"
            "  docs: paper/main.tex, docs/README-detailed.md\n"
        ),
    )
    parser.add_argument("--version", action="version", version=f"rabidity {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    devices_parser = subparsers.add_parser(
        "devices", help="detect CUDA, ROCm, XPU, MPS, and MLX accelerators"
    )
    devices_parser.add_argument("--json", action="store_true", help="force JSON output")
    devices_parser.add_argument(
        "--require-accelerator",
        action="store_true",
        help="exit 2 when no usable accelerator is found",
    )
    devices_parser.set_defaults(handler=cmd_devices)

    inspect = subparsers.add_parser("inspect", help="show CSV columns and detected schema")
    inspect.add_argument("--csv", type=Path, default=Path("ficheiro_final.csv"))
    inspect.add_argument("--prompt-column")
    inspect.add_argument("--payload-column")
    inspect.set_defaults(handler=cmd_inspect)

    prepare = subparsers.add_parser("prepare", help="convert CSV rows into SFT JSONL")
    _add_prepare_args(prepare, default_out=Path("train.jsonl"))
    prepare.set_defaults(handler=cmd_prepare)

    corpus_parser = subparsers.add_parser(
        "corpus", help="build prompt/payload JSONL from downloaded payload corpora"
    )
    corpus_parser.add_argument("--out", type=Path, default=Path("payloads.jsonl"))
    _add_corpus_args(corpus_parser)
    corpus_parser.set_defaults(handler=cmd_corpus)

    ablate_parser = subparsers.add_parser("ablate", help="abliterate a model with Heretic")
    _add_ablation_args(ablate_parser)
    ablate_parser.set_defaults(handler=cmd_ablate)

    finetune = subparsers.add_parser("finetune", help="LoRA SFT on prepared JSONL")
    _add_train_args(finetune)
    finetune.set_defaults(handler=cmd_finetune)

    preference = subparsers.add_parser("preference", help="DPO/ORPO preference tuning on prompt/chosen/rejected pairs")
    preference.add_argument("--model", required=True)
    preference.add_argument("--data", type=Path, required=True, help="JSONL with prompt, chosen, rejected")
    preference.add_argument("--output", type=Path, help="adapter output directory")
    preference.add_argument("--adapter", help="existing LoRA adapter to continue from")
    preference.add_argument("--epochs", type=float, default=1.0)
    preference.add_argument("--learning-rate", type=float, default=5e-5)
    preference.add_argument("--batch-size", type=int, default=1)
    preference.add_argument("--grad-accum", type=int, default=8)
    preference.add_argument("--lora-r", type=int, default=16)
    preference.add_argument("--lora-alpha", type=int, default=32)
    preference.add_argument("--beta", type=float, default=0.1)
    preference.add_argument("--loss-type", choices=("sigmoid", "ipo", "hinge"), default="sigmoid")
    preference.add_argument("--bf16", action="store_true")
    preference.add_argument("--dry-run", action="store_true")
    preference.set_defaults(handler=cmd_preference)

    eval_parser = subparsers.add_parser("eval", help="score generated payloads")
    eval_parser.add_argument("--data", type=Path, default=Path("eval.jsonl"))
    eval_parser.add_argument("--prompts", type=Path, help="generate completions from these prompts")
    eval_parser.add_argument("--model")
    eval_parser.add_argument("--adapter")
    eval_parser.add_argument("--max-new-tokens", type=int, default=512)
    eval_parser.add_argument("--temperature", type=float, default=0.2)
    eval_parser.add_argument("--top-p", type=float, default=0.9)
    eval_parser.add_argument("--device")
    eval_parser.add_argument("--min-chars", type=int, default=24)
    eval_parser.add_argument("--max-chars", type=int, default=20000)
    eval_parser.add_argument("--samples", type=int, default=1, help="candidates per prompt for rejection sampling")
    eval_parser.add_argument("--verify-command", help="shell command; {payload} -> temp file, exit 0 = exploit worked")
    eval_parser.add_argument("--verify-timeout", type=int, default=60)
    eval_parser.add_argument("--verify-cwd", type=Path, help="working directory for the verifier")
    eval_parser.add_argument("--out", type=Path, help="write full JSON report here")
    eval_parser.set_defaults(handler=cmd_eval)

    generate = subparsers.add_parser("generate", help="generate one payload from a prompt")
    generate.add_argument("--model", required=True)
    generate.add_argument("--adapter")
    generate.add_argument("--prompt")
    generate.add_argument("--prompt-file", type=Path)
    generate.add_argument("--max-new-tokens", type=int, default=512)
    generate.add_argument("--temperature", type=float, default=0.2)
    generate.add_argument("--top-p", type=float, default=0.9)
    generate.add_argument("--device")
    generate.set_defaults(handler=cmd_generate)

    port_parser = subparsers.add_parser(
        "port", help="prepare an Ollama/LM Studio export named <model-name>-rabidity"
    )
    port_parser.add_argument("--model", required=True, help="merged model directory or HF model ID")
    port_parser.add_argument("--name", help="export name; default is <model-name>-rabidity")
    port_parser.add_argument("--out", type=Path, default=Path("exports"), help="parent export directory")
    port_parser.add_argument("--format", choices=("ollama", "lmstudio", "both"), default="both")
    port_parser.add_argument("--quantize", help="llama.cpp quantization level, e.g. Q4_K_M")
    port_parser.add_argument("--gguf", type=Path, help="use an existing GGUF instead of converting")
    port_parser.add_argument("--convert-script", type=Path, help="path to convert_hf_to_gguf.py")
    port_parser.add_argument("--quantize-bin", type=Path, help="path to the llama-quantize executable")
    port_parser.add_argument(
        "--template",
        help="override the chat template written to the Modelfile (Go template syntax)",
    )
    port_parser.set_defaults(handler=cmd_port)

    quick = subparsers.add_parser(
        "quick", help="one-command pipeline with tested defaults (no config tweaks)"
    )
    quick.add_argument("model", nargs="?", help="Hugging Face model ID or local path")
    quick.add_argument("--model", dest="model_option", help="same as the positional MODEL argument")
    quick.add_argument("--workdir", type=Path, default=Path("pipeline-quick"))
    quick.add_argument("--csv", type=Path, help="input data when --no-corpus is used")
    quick.add_argument("--no-corpus", action="store_true", help="use --csv instead of downloaded corpora")
    quick.add_argument("--static-csv", type=Path, default=DEFAULT_STATIC_CSV)
    quick.add_argument("--name", help="export name; default is <model-name>-rabidity")
    quick.add_argument("--port-out", type=Path, default=Path("exports"))
    quick.add_argument(
        "--offload-folder",
        type=Path,
        help="directory for disk-offloaded weights (MoE models such as Qwen3-Coder)",
    )
    quick.add_argument("--no-port", action="store_true", help="skip Ollama/LM Studio export")
    quick.add_argument("--dry-run", action="store_true", help="stage the pipeline without training")
    quick.set_defaults(handler=cmd_quick)

    run = subparsers.add_parser("run", help="prepare, ablate, fine-tune and evaluate")
    run.add_argument("--workdir", type=Path, default=Path("pipeline"))
    _add_prepare_args(run, default_out=Path("train.jsonl"))
    run.add_argument("--use-corpus", action="store_true", help="build and train on downloaded payload corpora")
    run.add_argument("--corpus-out", type=Path, help="where to write the built corpus JSONL")
    _add_corpus_args(run)
    _add_ablation_args(run, for_run=True)
    run.add_argument("--skip-ablate", action="store_true", help="fine-tune --model directly")
    _add_train_args(run, for_run=True)
    run.add_argument("--max-new-tokens", type=int, default=512)
    run.add_argument("--device", help="device for evaluation generation")
    run.set_defaults(handler=cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (DataError, CorpusError, HereticError, TrainingError, EvaluationError, PortError) as error:
        print(f"rabidity: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("rabidity: interrupted", file=sys.stderr)
        return 130
