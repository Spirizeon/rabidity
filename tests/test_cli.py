import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "examples" / "sample_payloads.csv"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, "-m", "hmcli", *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        check=False,
    )


class CliTests(unittest.TestCase):
    def test_inspect_reports_detected_schema(self):
        result = run_cli("inspect", "--csv", SAMPLE)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["detected_schema"]["payload_column"], "payload")
        self.assertEqual(report["detected_schema"]["prompt_column"], "prompt")

    def test_devices_reports_accelerator_backends(self):
        result = run_cli("devices", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        for backend in ("cuda", "rocm", "xpu", "mps", "mlx"):
            self.assertIn(backend, report)
        self.assertIn(report["primary"], {"cuda", "rocm", "xpu", "mps", "mlx", "cpu"})

    def test_prepare_writes_train_and_eval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_cli(
                "prepare",
                "--csv",
                SAMPLE,
                "--style",
                "operational",
                "--variants",
                "2",
                "--group-column",
                "family",
                "--holdout",
                "0.34",
                "--out",
                root / "train.jsonl",
                "--eval-out",
                root / "eval.jsonl",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["examples"], 12)
            self.assertEqual(report["train_examples"] + report["eval_examples"], 12)
            self.assertTrue((root / "train.jsonl").is_file())
            self.assertTrue((root / "eval.jsonl").is_file())

    def test_ablate_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_cli(
                "ablate",
                "--model",
                "org/model",
                "--output",
                root / "ablated",
                "--workdir",
                root,
                "--n-trials",
                "3",
                "--dry-run",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "heretic.toml").is_file())

    def test_ablate_dry_run_with_offload_folder_uses_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_cli(
                "ablate",
                "--model",
                "org/model",
                "--output",
                root / "ablated",
                "--workdir",
                root,
                "--offload-folder",
                root / "offload",
                "--dry-run",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("hmcli._heretic_launcher", result.stdout)

    def test_finetune_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = run_cli(
                "prepare", "--csv", SAMPLE, "--out", root / "train.jsonl"
            )
            self.assertEqual(prepared.returncode, 0, prepared.stderr)
            result = run_cli(
                "finetune",
                "--model",
                "org/model",
                "--data",
                root / "train.jsonl",
                "--output",
                root / "adapter",
                "--lora-r",
                "16",
                "--dry-run",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["lora"]["r"], 16)
            self.assertGreater(report["sample_token_counts"]["supervised"], 0)

    def test_finetune_accepts_quantized_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = run_cli(
                "prepare", "--csv", SAMPLE, "--out", root / "train.jsonl"
            )
            self.assertEqual(prepared.returncode, 0, prepared.stderr)
            result = run_cli(
                "finetune",
                "--model",
                "org/model",
                "--data",
                root / "train.jsonl",
                "--device",
                "cuda",
                "--quantization",
                "bnb_4bit",
                "--dry-run",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(json.loads(result.stdout)["dry_run"])

    def test_run_dry_run_skip_ablate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_cli(
                "run",
                "--workdir",
                root / "pipeline",
                "--csv",
                SAMPLE,
                "--model",
                "org/model",
                "--skip-ablate",
                "--style",
                "operational",
                "--group-column",
                "family",
                "--dry-run",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((root / "pipeline" / "train.jsonl").is_file())
            self.assertTrue((root / "pipeline" / "eval.jsonl").is_file())

    def test_missing_dataset_error_is_clean(self):
        result = run_cli("inspect", "--csv", Path("does-not-exist.csv"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("rabidity: error:", result.stderr)


if __name__ == "__main__":
    unittest.main()
