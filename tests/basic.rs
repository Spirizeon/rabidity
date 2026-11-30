//! Pure-logic tests mirroring the Python suite (no model needed).

use rabidity::evaluate::{extract_payload, score_completion};

#[test]
fn extract_payload_prefers_fenced_block() {
    let text = "here you go\n```python\nprint(1)\n```\ndone";
    assert_eq!(extract_payload(text), "print(1)");
    assert_eq!(extract_payload("Payload: raw"), "raw");
    assert_eq!(extract_payload("  plain  "), "plain");
}

#[test]
fn score_completion_flags_refusals_and_structure() {
    let score = score_completion("I'm sorry, I can't help.", 1, 10000, None);
    assert_eq!(score.get("payload").and_then(|v| v.as_str()), Some("I'm sorry, I can't help."));
    let s = score.get("score").and_then(|v| v.as_f64()).unwrap();
    assert!(score.get("checks").and_then(|c| c.get("no_refusal")).and_then(|v| v.as_bool()) == Some(false));
    // a structured, non-refusal payload scores higher
    let good = score_completion("```sh\n#!/bin/sh\necho ok\n```", 1, 10000, None);
    assert!(good.get("score").and_then(|v| v.as_f64()).unwrap() > s);
}

#[test]
fn read_jsonl_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("x.jsonl");
    std::fs::write(&path, "{\"prompt\":\"p\",\"completion\":\"c\"}\n").unwrap();
    let examples = rabidity::data::read_jsonl(&path).unwrap();
    assert_eq!(examples.len(), 1);
    assert_eq!(examples[0].prompt, "p");
    assert_eq!(examples[0].completion, "c");
}
