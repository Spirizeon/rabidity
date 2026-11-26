import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hmcli.heretic import (  # noqa: E402
    AblationOptions,
    ablate,
    build_config,
    find_heretic,
    parse_overrides,
    render_toml,
    verify_output,
)


class HereticTests(unittest.TestCase):
    def test_build_config_sets_headless_fields(self):
        options = AblationOptions(
            model="org/model",
            output=Path("/tmp/model-out"),
            n_trials=12,
            trial_index=3,
            modifier="abliteration",
            export_strategy="adapter",
        )
        config = build_config(options)
        self.assertEqual(config["model"], "org/model")
        self.assertEqual(config["model_action"], "save")
        self.assertEqual(config["trial_index"], 3)
        self.assertEqual(config["export_strategy"], "adapter")
        self.assertEqual(
            config["modifiers"], [{"plugin": "heretic.modifiers.abliteration.Abliteration"}]
        )

    def test_toml_render_roundtrip(self):
        options = AblationOptions(model="org/model", output=Path("/tmp/out"), extra={"n_trials": 9})
        config = build_config(options)
        text = render_toml(config)
        decoded = tomllib.loads(text)
        self.assertEqual(decoded["model"], "org/model")
        self.assertEqual(decoded["n_trials"], 9)
        self.assertEqual(decoded["save_directory"], str(Path("/tmp/out").resolve()))
        self.assertEqual(decoded["modifiers"][0]["plugin"], "heretic.modifiers.abliteration.Abliteration")

    def test_nested_overrides(self):
        overrides = parse_overrides(
            ["n_trials=5", "scorer.KeywordRate.score_name=Refusals", "print_debug_information=true"]
        )
        self.assertEqual(overrides["n_trials"], 5)
        self.assertEqual(overrides["scorer"]["KeywordRate"]["score_name"], "Refusals")
        self.assertIs(overrides["print_debug_information"], True)

    def test_dry_run_writes_config_without_heretic_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            options = AblationOptions(
                model="org/model",
                output=root / "ablated",
                workdir=root,
                n_trials=4,
                extra={"quantization": "bnb_4bit"},
            )
            model_dir, config_path = ablate(options, heretic_bin="definitely-not-installed", dry_run=True)
            self.assertEqual(model_dir, root / "ablated")
            self.assertTrue(config_path.is_file())
            config = tomllib.loads(config_path.read_text())
            self.assertEqual(config["quantization"], "bnb_4bit")
            self.assertEqual(config["n_trials"], 4)

    def test_relative_binary_path_is_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "heretic-bin"
            binary.write_text("#!/bin/sh\n", encoding="utf-8")
            previous = Path.cwd()
            try:
                import os

                os.chdir(root)
                self.assertEqual(find_heretic("heretic-bin"), str(binary.resolve()))
            finally:
                os.chdir(previous)

    def test_verify_output_requires_model_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            with self.assertRaises(Exception):
                verify_output(empty)
            (empty / "config.json").write_text("{}")
            self.assertEqual(verify_output(empty), empty)


if __name__ == "__main__":
    unittest.main()
