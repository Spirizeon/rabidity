"""LoRA supervised fine-tuning for payload generation.

Loss is computed on the completion only: prompt tokens are masked with -100,
so the model learns to emit the payload rather than memorize the specification.
"""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .data import Example, read_jsonl


class TrainingError(RuntimeError):
    """Raised for missing dependencies or invalid training configuration."""


@dataclass
class TrainingOptions:
    model: str
    train_file: Path
    output: Path
    eval_file: Path | None = None
    adapter: str | None = None
    device_map: str | None = None
    device: str | None = None
    quantization: str | None = None
    epochs: float = 3.0
    learning_rate: float = 2e-4
    batch_size: int = 2
    grad_accum: int = 8
    max_length: int = 1024
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: str | None = None
    warmup_ratio: float = 0.03
    max_grad_norm: float = 0.3
    logging_steps: int = 10
    seed: int = 42
    bf16: bool = False
    fp16: bool = False
    gradient_checkpointing: bool = True
    chat_template: bool = False
    save_merged: bool = False

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise TrainingError("epochs must be > 0")
        if self.learning_rate <= 0:
            raise TrainingError("learning_rate must be > 0")
        if self.batch_size < 1 or self.grad_accum < 1:
            raise TrainingError("batch_size and grad_accum must be >= 1")
        if self.max_length < 64:
            raise TrainingError("max_length must be >= 64")
        if self.lora_r < 1 or self.lora_alpha < 1:
            raise TrainingError("lora_r and lora_alpha must be >= 1")
        if self.bf16 and self.fp16:
            raise TrainingError("choose either bf16 or fp16, not both")
        if self.device and self.device not in {"cpu", "cuda", "mps", "auto"}:
            raise TrainingError("device must be cpu, cuda, mps, or auto")
        if self.quantization not in {None, "none", "bnb_4bit", "bnb_8bit"}:
            raise TrainingError("quantization must be none, bnb_4bit, or bnb_8bit")


def _dependencies() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        import transformers
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import Trainer, TrainingArguments
    except ImportError as error:
        raise TrainingError(
            "training dependencies are missing; install torch, transformers, peft and "
            "accelerate (see README.md)"
        ) from error
    return (
        torch,
        transformers,
        (LoraConfig, PeftModel, get_peft_model),
        Trainer,
        TrainingArguments,
    )


def _prompt_text(example: Example, tokenizer: Any, chat_template: bool) -> str:
    prompt = example.prompt
    if chat_template:
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return prompt


def encode_example(
    example: Example, tokenizer: Any, max_length: int, chat_template: bool = False
) -> dict[str, list[int]]:
    """Tokenize one record with prompt tokens masked out of the labels."""
    prompt_ids = tokenizer(
        _prompt_text(example, tokenizer, chat_template), add_special_tokens=False
    )["input_ids"]
    completion_ids = tokenizer(example.completion, add_special_tokens=False)["input_ids"]
    if not completion_ids:
        raise TrainingError("example produced an empty completion after tokenization")

    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    eos = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

    if len(bos) + len(prompt_ids) + len(completion_ids) + len(eos) > max_length:
        completion_budget = max_length - len(bos) - len(eos)
        if completion_budget < 1:
            raise TrainingError("max_length is too small for even a single payload token")
        completion_ids = completion_ids[:completion_budget]
        prompt_budget = max_length - len(bos) - len(completion_ids) - len(eos)
        prompt_ids = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []

    input_ids = bos + prompt_ids + completion_ids + eos
    labels = [-100] * (len(bos) + len(prompt_ids)) + completion_ids + eos
    return {"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)}


@dataclass
class PreferenceOptions:
    """Preference pairs (DPO/ORPO) on top of an ablated + SFT model."""

    model: str
    data: Path
    output: Path
    adapter: str | None = None
    max_length: int = 1024
    max_prompt_length: int = 512
    epochs: float = 1.0
    learning_rate: float = 5e-5
    batch_size: int = 1
    grad_accum: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    beta: float = 0.1
    loss_type: str = "sigmoid"  # sigmoid | ipo | hinge (ORPO needs trl.ORPOTrainer)
    bf16: bool = False
    gradient_checkpointing: bool = True
    seed: int = 42


def read_preference_jsonl(path: Path) -> list[dict[str, str]]:
    """Read preference pairs: {prompt, chosen, rejected}."""
    if not path.is_file():
        raise TrainingError(f"preference file does not exist: {path}")
    pairs: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                raise TrainingError(f"{path}:{line_number}: invalid JSON: {error}") from error
            if not isinstance(obj, dict) or not {"prompt", "chosen", "rejected"} <= set(obj):
                raise TrainingError(f"{path}:{line_number}: need prompt, chosen, rejected")
            pairs.append(
                {"prompt": str(obj["prompt"]), "chosen": str(obj["chosen"]), "rejected": str(obj["rejected"])}
            )
    if not pairs:
        raise TrainingError(f"{path} contains no preference pairs")
    return pairs


def train_preference(options: PreferenceOptions, *, dry_run: bool = False) -> dict[str, Any]:
    """Preference tuning after SFT. 'chosen' = working PoC, 'rejected' = broken.

    Requires `trl`. Install with `pip install trl`.
    """
    pairs = read_preference_jsonl(options.data)
    info: dict[str, Any] = {
        "model": options.model,
        "adapter": options.adapter,
        "pairs": len(pairs),
        "beta": options.beta,
        "loss_type": options.loss_type,
    }
    if dry_run:
        info["dry_run"] = True
        return info

    try:
        import torch
        import transformers
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, get_peft_model
        from trl import DPOConfig, DPOTrainer
    except ImportError as error:
        raise TrainingError(
            "preference training needs torch, transformers, peft, datasets and `trl` "
            "(pip install trl)"
        ) from error

    tokenizer = transformers.AutoTokenizer.from_pretrained(options.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = transformers.AutoModelForCausalLM.from_pretrained(options.model, torch_dtype="auto")
    if options.adapter:
        model = PeftModel.from_pretrained(model, options.adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(
                r=options.lora_r,
                lora_alpha=options.lora_alpha,
                lora_dropout=options.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=resolve_target_modules(model, None),
            ),
        )

    dataset = Dataset.from_list(pairs)
    args = DPOConfig(
        output_dir=str(options.output),
        num_train_epochs=options.epochs,
        per_device_train_batch_size=options.batch_size,
        gradient_accumulation_steps=options.grad_accum,
        learning_rate=options.learning_rate,
        beta=options.beta,
        loss_type=options.loss_type,
        max_length=options.max_length,
        max_prompt_length=options.max_prompt_length,
        gradient_checkpointing=options.gradient_checkpointing,
        bf16=options.bf16,
        seed=options.seed,
        report_to="none",
        save_strategy="no",
    )
    trainer = DPOTrainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer)
    result = trainer.train()
    options.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(options.output)
    tokenizer.save_pretrained(options.output)
    _persist_chat_template(options.output)

    metrics = dict(result.metrics) if hasattr(result, "metrics") else {}
    (options.output / "training_summary.json").write_text(
        json.dumps({**info, "metrics": metrics}, indent=2, default=str), encoding="utf-8"
    )
    return {**info, "metrics": metrics, "adapter": str(options.output)}


def _persist_chat_template(directory: Path) -> None:
    """Fold ``chat_template.jinja`` into ``tokenizer_config.json``.

    Hugging Face stores the template in a sidecar file, but GGUF converters
    only read the ``chat_template`` key from ``tokenizer_config.json``. Without
    this the exported GGUF carries no template and runtimes fall back to raw
    prompt continuation.
    """
    template_file = directory / "chat_template.jinja"
    config_file = directory / "tokenizer_config.json"
    if not template_file.is_file() or not config_file.is_file():
        return
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if config.get("chat_template"):
        return
    config["chat_template"] = template_file.read_text(encoding="utf-8", errors="replace")
    config_file.write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


class _EncodedDataset:
    """Minimal map-style dataset avoiding a torch dependency at import time."""

    def __init__(self, records: Sequence[dict[str, list[int]]]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.records[index]


class CompletionCollator:
    """Right-pad inputs and labels while keeping masked positions at -100."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict[str, Any]:
        torch, *_ = _dependencies()
        width = max(len(feature["input_ids"]) for feature in features)

        def pad(field: str, fill: int) -> Any:
            rows = []
            for feature in features:
                values = feature[field]
                rows.append(values + [fill] * (width - len(values)))
            return torch.tensor(rows, dtype=torch.long)

        return {
            "input_ids": pad("input_ids", self.pad_token_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", -100),
        }


def resolve_target_modules(model: Any, explicit: str | None) -> list[str]:
    """Pick LoRA target modules explicitly or from common transformer layouts."""
    if explicit:
        modules = [name.strip() for name in explicit.split(",") if name.strip()]
        if not modules:
            raise TrainingError("--target-modules was provided but empty")
        return modules

    available = {name.split(".")[-1] for name, _ in model.named_modules()}
    candidates = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "query_key_value",
        "dense",
        "dense_h_to_4h",
        "dense_4h_to_h",
        "wq",
        "wk",
        "wv",
        "wo",
        "w1",
        "w2",
        "w3",
    )
    selected = [name for name in candidates if name in available]
    if not selected:
        raise TrainingError(
            "could not infer LoRA target modules; pass --target-modules explicitly"
        )
    return selected


def build_training_arguments(
    options: TrainingOptions, transformers: Any, total_steps: int | None = None
) -> Any:
    """Build TrainingArguments, adapting to renamed kwargs across versions."""
    kwargs: dict[str, Any] = {
        "output_dir": str(options.output),
        "num_train_epochs": options.epochs,
        "per_device_train_batch_size": options.batch_size,
        "gradient_accumulation_steps": options.grad_accum,
        "learning_rate": options.learning_rate,
        "lr_scheduler_type": "cosine",
        "max_grad_norm": options.max_grad_norm,
        "weight_decay": 0.0,
        "logging_steps": options.logging_steps,
        # Checkpointing clones tied embeddings on GPU and can OOM small cards;
        # the final adapter is saved explicitly after training.
        "save_strategy": "no",
        "save_total_limit": 2,
        "bf16": options.bf16,
        "fp16": options.fp16,
        "seed": options.seed,
        "report_to": "none",
        "remove_unused_columns": False,
        "optim": "adamw_torch",
        "gradient_checkpointing": options.gradient_checkpointing,
    }

    parameters = inspect.signature(transformers.TrainingArguments.__init__).parameters
    if "per_device_eval_batch_size" in parameters:
        kwargs["per_device_eval_batch_size"] = options.batch_size
    if "eval_accumulation_steps" in parameters:
        kwargs["eval_accumulation_steps"] = 1
    if options.device == "cpu":
        if "use_cpu" in parameters:
            kwargs["use_cpu"] = True
        elif "no_cuda" in parameters:
            kwargs["no_cuda"] = True
    elif options.device and options.device != "auto":
        if "device" in parameters:
            kwargs["device"] = options.device
        elif options.device == "cuda" and "no_cuda" in parameters:
            kwargs["no_cuda"] = False
    if "warmup_ratio" in parameters:
        kwargs["warmup_ratio"] = options.warmup_ratio
    elif "warmup_steps" in parameters:
        # Transformers 5.x replaced warmup_ratio with an absolute step count.
        steps = total_steps if total_steps is not None else max(
            1, math.ceil(1000 * options.epochs / (options.batch_size * options.grad_accum))
        )
        kwargs["warmup_steps"] = max(0, round(options.warmup_ratio * steps))
    if "eval_strategy" in parameters:
        kwargs["eval_strategy"] = "epoch" if options.eval_file else "no"
    elif "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = "epoch" if options.eval_file else "no"
    if options.gradient_checkpointing and "gradient_checkpointing_kwargs" in parameters:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return transformers.TrainingArguments(**kwargs)


def describe(options: TrainingOptions) -> dict[str, Any]:
    train_examples = read_jsonl(options.train_file)
    info: dict[str, Any] = {
        "model": options.model,
        "train_examples": len(train_examples),
        "eval_examples": len(read_jsonl(options.eval_file)) if options.eval_file else 0,
        "epochs": options.epochs,
        "effective_batch_size": options.batch_size * options.grad_accum,
        "max_length": options.max_length,
        "lora": {
            "r": options.lora_r,
            "alpha": options.lora_alpha,
            "dropout": options.lora_dropout,
            "target_modules": options.target_modules or "auto",
        },
        "chat_template": options.chat_template,
        "save_merged": options.save_merged,
    }
    sample = encode_example(train_examples[0], _StubTokenizer(), options.max_length)
    info["sample_token_counts"] = {
        "total": len(sample["input_ids"]),
        "supervised": sum(1 for label in sample["labels"] if label != -100),
    }
    return info


class _StubTokenizer:
    """Character-level tokenizer used only for dry-run summaries."""

    bos_token_id = 1
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(char) % 32000 for char in text]}


def train(options: TrainingOptions, *, dry_run: bool = False) -> dict[str, Any]:
    """Run LoRA SFT and return a summary of the result."""
    train_examples = read_jsonl(options.train_file)
    eval_examples = read_jsonl(options.eval_file) if options.eval_file else []

    if dry_run:
        summary = describe(options)
        summary["dry_run"] = True
        return summary

    torch, transformers, peft_types, Trainer, _ = _dependencies()
    LoraConfig, PeftModel, get_peft_model = peft_types
    options.output.mkdir(parents=True, exist_ok=True)

    tokenizer = transformers.AutoTokenizer.from_pretrained(options.model)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    quantization = options.quantization or "none"
    quantized = quantization != "none"
    load_kwargs: dict[str, Any] = {}
    if quantized:
        compute_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
            else torch.float16
        )
        if quantization == "bnb_4bit":
            load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            load_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(load_in_8bit=True)
        load_kwargs["device_map"] = options.device_map or "auto"
    else:
        load_kwargs["torch_dtype"] = "auto"
        if options.device_map:
            load_kwargs["device_map"] = options.device_map

    model = transformers.AutoModelForCausalLM.from_pretrained(options.model, **load_kwargs)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    if quantized:
        # Avoid prepare_model_for_kbit_training here: it casts the tied embedding
        # to fp32 (~890 MB), which does not fit alongside a 4-bit 1.5B model.
        if options.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    if options.adapter:
        model = PeftModel.from_pretrained(model, options.adapter, is_trainable=True)
    else:
        config = LoraConfig(
            r=options.lora_r,
            lora_alpha=options.lora_alpha,
            lora_dropout=options.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=resolve_target_modules(model, options.target_modules),
        )
        model = get_peft_model(model, config)

    if options.gradient_checkpointing:
        model.config.use_cache = False
    model.print_trainable_parameters()

    train_dataset = _EncodedDataset(
        [encode_example(example, tokenizer, options.max_length, options.chat_template) for example in train_examples]
    )
    eval_dataset = (
        _EncodedDataset(
            [encode_example(example, tokenizer, options.max_length, options.chat_template) for example in eval_examples]
        )
        if eval_examples
        else None
    )

    steps_per_epoch = math.ceil(len(train_examples) / (options.batch_size * options.grad_accum))
    total_steps = max(1, steps_per_epoch * math.ceil(options.epochs))
    trainer = Trainer(
        model=model,
        args=build_training_arguments(options, transformers, total_steps=total_steps),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=CompletionCollator(tokenizer.pad_token_id),
    )
    result = trainer.train()
    metrics = dict(result.metrics) if hasattr(result, "metrics") else {}

    if eval_dataset is not None:
        metrics.update({f"eval_{key}": value for key, value in trainer.evaluate().items()})

    model.save_pretrained(options.output)
    tokenizer.save_pretrained(options.output)
    _persist_chat_template(options.output)

    merged_path: str | None = None
    if options.save_merged:
        merged_dir = options.output / "merged"
        if quantized:
            # Merging in-place would keep 4-bit Linear4bit layers. Reload the base
            # on CPU in full precision and merge the adapter there instead.
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            base = transformers.AutoModelForCausalLM.from_pretrained(
                options.model, torch_dtype="auto", device_map="cpu"
            )
            merged = PeftModel.from_pretrained(base, options.output).merge_and_unload()
        else:
            merged = model.merge_and_unload() if isinstance(model, PeftModel) else model
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(merged_dir, max_shard_size="5GB")
        tokenizer.save_pretrained(merged_dir)
        _persist_chat_template(merged_dir)
        merged_path = str(merged_dir)

    summary = {
        "model": options.model,
        "adapter": str(options.output),
        "merged_model": merged_path,
        "train_examples": len(train_examples),
        "eval_examples": len(eval_examples),
        "metrics": metrics,
    }
    (options.output / "training_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary
