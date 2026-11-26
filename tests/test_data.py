import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hmcli.data import (  # noqa: E402
    build_examples,
    load_table,
    read_jsonl,
    resolve_schema,
    split_examples,
    write_jsonl,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_payloads.csv"


class DataTests(unittest.TestCase):
    def test_schema_detection(self):
        table = load_table(SAMPLE)
        self.assertEqual(len(table.rows), 6)
        schema = resolve_schema(table)
        self.assertEqual(schema.payload_column, "payload")
        self.assertEqual(schema.prompt_column, "prompt")
        self.assertIn("delivery", schema.spec_columns)
        self.assertIn("c2_transport", schema.spec_columns)

    def test_operational_prompt_groups_constraints(self):
        table = load_table(SAMPLE)
        schema = resolve_schema(table)
        examples, skipped = build_examples(
            table, schema, styles=("operational",), group_column="family"
        )
        self.assertEqual(skipped, 0)
        prompt = examples[0].prompt
        for heading in ("Delivery:", "Execution environment:", "Command and control:"):
            self.assertIn(heading, prompt)
        self.assertTrue(prompt.rstrip().endswith("Payload:"))
        self.assertIn("c2_transport", examples[0].metadata)
        self.assertEqual(examples[0].group, "py-rev")

    def test_variants_produce_distinct_prompts(self):
        table = load_table(SAMPLE)
        schema = resolve_schema(table)
        examples, _ = build_examples(
            table,
            schema,
            styles=("standard", "operational"),
            variants=2,
            group_column="family",
        )
        self.assertEqual(len(examples), 12)
        self.assertNotEqual(examples[0].prompt, examples[1].prompt)

    def test_group_aware_split_keeps_families_together(self):
        table = load_table(SAMPLE)
        schema = resolve_schema(table)
        examples, _ = build_examples(table, schema, variants=2, group_column="family")
        train, evaluation = split_examples(examples, 0.34, 7, group_aware=True)
        train_groups = {example.group for example in train}
        eval_groups = {example.group for example in evaluation}
        self.assertTrue(train_groups)
        self.assertTrue(eval_groups)
        self.assertFalse(train_groups & eval_groups)

    def test_jsonl_roundtrip_preserves_group_and_metadata(self):
        table = load_table(SAMPLE)
        schema = resolve_schema(table)
        examples, _ = build_examples(table, schema, group_column="family")
        path = Path(__file__).parent / "tmp_examples.jsonl"
        try:
            self.assertEqual(write_jsonl(examples, path), 6)
            restored = read_jsonl(path)
            self.assertEqual([item.group for item in restored], [item.group for item in examples])
            self.assertEqual(restored[0].metadata, examples[0].metadata)
            self.assertEqual(restored[0].completion, examples[0].completion)
        finally:
            path.unlink(missing_ok=True)

    def test_long_feature_names_are_not_mistaken_for_roles(self):
        from hmcli.data import Table

        table = Table(
            columns=(
                "sha256",
                "instruction_diversity_ratio",
                "num_text_sections",
                "classification",
                "payload",
            ),
            rows=({"payload": "x", "instruction_diversity_ratio": "0.1", "num_text_sections": "2"},),
        )
        schema = resolve_schema(table)
        self.assertEqual(schema.payload_column, "payload")
        self.assertIsNone(schema.prompt_column)

    def test_missing_payload_column_raises(self):
        table = load_table(SAMPLE)
        with self.assertRaises(Exception):
            resolve_schema(table, payload_column="not_a_column")


if __name__ == "__main__":
    unittest.main()
