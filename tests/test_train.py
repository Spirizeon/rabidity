"""Compatibility tests for TrainingArguments across transformers versions."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hmcli.train import TrainingOptions, build_training_arguments  # noqa: E402


class FakeTrainingArguments:
    """Mirrors transformers 5.x, which replaced warmup_ratio with warmup_steps."""

    def __init__(
        self,
        output_dir,
        num_train_epochs,
        per_device_train_batch_size,
        gradient_accumulation_steps,
        learning_rate,
        lr_scheduler_type,
        max_grad_norm,
        weight_decay,
        logging_steps,
        save_strategy,
        save_total_limit,
        bf16,
        fp16,
        seed,
        report_to,
        remove_unused_columns,
        optim,
        gradient_checkpointing,
        eval_strategy,
        gradient_checkpointing_kwargs,
        warmup_steps,
    ):
        self.warmup_steps = warmup_steps
        self.eval_strategy = eval_strategy
        self.gradient_checkpointing_kwargs = gradient_checkpointing_kwargs


class FakeTransformers:
    TrainingArguments = FakeTrainingArguments


class TrainTests(unittest.TestCase):
    def test_warmup_ratio_is_converted_for_transformers_5(self):
        with tempfile.TemporaryDirectory() as tmp:
            options = TrainingOptions(
                model="org/model",
                train_file=Path(tmp) / "train.jsonl",
                output=Path(tmp) / "adapter",
            )
            result = build_training_arguments(options, FakeTransformers, total_steps=1000)
            self.assertEqual(result.warmup_steps, 30)
            self.assertEqual(result.eval_strategy, "no")
            self.assertIsInstance(result.gradient_checkpointing_kwargs, dict)


if __name__ == "__main__":
    unittest.main()
