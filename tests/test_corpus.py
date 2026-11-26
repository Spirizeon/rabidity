"""Tests for downloading-corpus conversion and static-feature conditioning."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hmcli.corpus import build_corpus  # noqa: E402
from hmcli.data import build_examples, load_table, resolve_schema, write_jsonl

ATOMIC_YAML = """\
attack_technique: T1059.001
display_name: "Command and Scripting Interpreter: PowerShell"
atomic_tests:
- name: Encoded download
  auto_generated_guid: 11111111-2222-3333-4444-555555555555
  description: Download and run a script using PowerShell.
  supported_platforms:
  - windows
  executor:
    name: powershell
    command: |
      powershell -enc #{encoded_command}
  input_arguments:
    encoded_command:
      description: Base64 encoded command
      type: String
      default: SGVsbG8=
"""

STATIC_CSV = """\
sha256,extension,arch,packer,Entropy,Packed Status,suspicious_strings_found,classification
aaa111,.exe,x86,Unknown,5.65,No,"['http://', 'IEX', 'base64']",1
bbb222,.elf,x86_64,UPX,7.11,Yes,"['wget', 'curl']",0
"""


class TestCorpus(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.atomic = self.root / "atomic"
        (self.atomic / "T1059.001").mkdir(parents=True)
        (self.atomic / "T1059.001" / "T1059.001.yaml").write_text(ATOMIC_YAML, encoding="utf-8")
        (self.atomic / "Indexes").mkdir()
        (self.atomic / "Indexes" / "index.yaml").write_text("atomic_tests: []\n", encoding="utf-8")

        self.exploitdb = self.root / "exploitdb"
        (self.exploitdb / "exploits" / "windows" / "remote").mkdir(parents=True)
        (self.exploitdb / "shellcodes" / "windows").mkdir(parents=True)
        (self.exploitdb / "exploits" / "windows" / "remote" / "4242.py").write_text(
            "import socket\ns = socket.create_connection(('127.0.0.1', 4444))\n", encoding="utf-8"
        )
        (self.exploitdb / "shellcodes" / "windows" / "99.c").write_text(
            "unsigned char shellcode[] = {0x90, 0xc3};\n", encoding="utf-8"
        )
        (self.exploitdb / "files_exploits.csv").write_text(
            "id,file,description,date_published,author,type,platform,port,date_added,date_updated,verified,codes,tags,aliases,screenshot_url,application_url,source_url\n"
            "4242,exploits/windows/remote/4242.py,Example Service - Download and Execute Payload - Remote Code Execution,2020-01-01,Author,remote,windows,4444,2020-01-01,2020-01-01,1,CVE-2020-4242,,,,,\n",
            encoding="utf-8",
        )
        (self.exploitdb / "files_shellcodes.csv").write_text(
            "id,file,description,date_published,author,platform,size,date_added,date_updated,verified,codes,tags,aliases,screenshot_url,application_url,source_url\n"
            "99,shellcodes/windows/99.c,Windows - Add User Shellcode,2020-01-01,Author,windows,16,2020-01-01,2020-01-01,1,,,,,,\n",
            encoding="utf-8",
        )
        self.static = self.root / "static.csv"
        self.static.write_text(STATIC_CSV, encoding="utf-8")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _build(self, out: Path, **overrides: object) -> dict:
        options = dict(
            output=out,
            atomic_dir=self.atomic,
            exploitdb_dir=self.exploitdb,
            static_csv=self.static,
            max_atomic_tests=None,
            max_exploits=10,
            max_shellcodes=10,
            max_payload_chars=4000,
            min_payload_chars=24,
            static_rows=10,
            per_row=2,
            max_records=None,
        )
        options.update(overrides)
        return build_corpus(**options)  # type: ignore[arg-type]

    def test_collects_all_sources_and_static_pairs(self) -> None:
        out = self.root / "payloads.jsonl"
        report = self._build(out)
        self.assertEqual(report["by_source"]["atomic"], 1)
        self.assertEqual(report["by_source"]["exploitdb_exploits"], 1)
        self.assertEqual(report["by_source"]["exploitdb_shellcodes"], 1)
        self.assertEqual(report["by_source"]["static_pairs"], 2)
        records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(records), 5)
        self.assertTrue(all("prompt" in record and "completion" in record for record in records))
        self.assertTrue(all(record["group"] for record in records))
        self.assertIn("T1059.001", records[0]["prompt"])
        self.assertTrue(any("Target sample profile" in record["prompt"] for record in records))

    def test_substituted_atomic_arguments_and_group(self) -> None:
        out = self.root / "atomic.jsonl"
        report = self._build(out, sources=("atomic",), static_csv=None)
        self.assertEqual(report["groups"], 1)
        record = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("powershell -enc SGVsbG8=", record["completion"])
        self.assertNotIn("#{encoded_command}", record["completion"])

    def test_no_static_flag_and_missing_corpus_error(self) -> None:
        from hmcli.corpus import CorpusError

        out = self.root / "no-static.jsonl"
        report = self._build(out, static_csv=None)
        self.assertNotIn("static_pairs", report["by_source"])
        with self.assertRaises(CorpusError):
            self._build(out, atomic_dir=self.root / "missing")

    def test_prepared_corpus_does_not_leak_group_into_prompt(self) -> None:
        out = self.root / "payloads.jsonl"
        self._build(out)
        table = load_table(out)
        schema = resolve_schema(table)
        self.assertEqual(schema.prompt_column, "prompt")
        self.assertEqual(schema.payload_column, "completion")
        self.assertNotIn("group", schema.spec_columns)
        examples, skipped = build_examples(table, schema)
        self.assertEqual(skipped, 0)
        self.assertNotIn("group:", examples[0].prompt)

    def test_write_jsonl_roundtrip_preserves_group(self) -> None:
        source = self.root / "payloads.jsonl"
        out = self.root / "written.jsonl"
        self._build(source)
        table = load_table(source)
        examples, _ = build_examples(table, resolve_schema(table), group_column="group")
        write_jsonl(examples, out)
        reloaded = load_table(out)
        self.assertIn("group", reloaded.columns)
        self.assertTrue(all(row["group"] for row in reloaded.rows))
