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


class PortTests(unittest.TestCase):
    def test_derive_name_from_hf_id_and_local_path(self):
        sys.path.insert(0, str(ROOT / "src"))
        from hmcli.port import derive_name

        self.assertEqual(derive_name("Qwen/Qwen3-4B-Instruct-2507"), "Qwen3-4B-Instruct-2507-rabidity")
        self.assertEqual(derive_name("models/ablated"), "ablated-rabidity")
        self.assertEqual(derive_name("my-model-rabidity"), "my-model-rabidity")

    def test_port_writes_modelfile_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "exports"
            result = run_cli("port", "--model", "Qwen/Qwen3-4B", "--out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads(result.stdout)
            self.assertEqual(manifest["name"], "Qwen3-4B-rabidity")

            target = out / "Qwen3-4B-rabidity"
            modelfile = (target / "Modelfile").read_text(encoding="utf-8")
            self.assertIn("FROM ./Qwen3-4B-rabidity.gguf", modelfile)
            self.assertIn("PARAMETER temperature 0.2", modelfile)
            self.assertIn("SYSTEM", modelfile)
            self.assertTrue((target / "README.md").is_file())
            self.assertTrue((target / "manifest.json").is_file())

    def test_port_rejects_lora_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            result = run_cli("port", "--model", adapter, "--out", Path(tmp) / "exports")
            self.assertEqual(result.returncode, 1)
            self.assertIn("LoRA adapter", result.stderr)
            self.assertIn("merged", result.stderr)

    def test_quick_dry_run_uses_sample_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_cli(
                "quick",
                "--model", "org/model",
                "--no-corpus",
                "--csv", SAMPLE,
                "--workdir", Path(tmp) / "quick",
                "--dry-run",
                "--no-port",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("full pipeline staged", result.stdout)
            workdir = Path(tmp) / "quick"
            self.assertTrue((workdir / "heretic.toml").is_file())


if __name__ == "__main__":
    unittest.main()
