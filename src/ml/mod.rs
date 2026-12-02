//! Tensor backend for rabidity.
//!
//! The pure-Rust pipeline (corpus, prepare, ablate config, port, eval scoring)
//! is always available.  This module implements LoRA SFT, DPO preference
//! tuning and generation with Candle when the `ml` feature is enabled.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::data::Example;
use crate::error::Result;
#[cfg(not(feature = "ml"))]
use crate::error::RabidityError;
#[cfg(not(feature = "ml"))]
use crate::evaluate::EvaluationOptions;
use crate::train::{PreferenceOptions, TrainingOptions};

#[cfg(feature = "ml")]
pub mod abliterate;
#[cfg(feature = "ml")]
pub mod backend;
#[cfg(feature = "ml")]
mod engine;
#[cfg(feature = "ml")]
pub mod model;
#[cfg(feature = "ml")]
mod tokenizer;
#[cfg(feature = "ml")]
mod trainer;

#[cfg(feature = "ml")]
pub use abliterate::{run as native_ablate, NativeAblationOptions};

#[cfg(feature = "ml")]
pub use engine::generate_completions;

#[cfg(not(feature = "ml"))]
pub fn generate_completions(
    _options: &EvaluationOptions,
    _prompts: &[Example],
) -> Result<Vec<Example>> {
    Err(RabidityError::evaluation(
        "generation requires the Rust `ml` feature (build without --no-default-features)",
    ))
}

#[cfg(feature = "ml")]
pub fn train_sft(
    options: &TrainingOptions,
    train_examples: &[Example],
    eval_examples: &[Example],
) -> Result<Value> {
    trainer::train_sft(options, train_examples, eval_examples)
}

#[cfg(not(feature = "ml"))]
pub fn train_sft(
    _options: &TrainingOptions,
    _train_examples: &[Example],
    _eval_examples: &[Example],
) -> Result<Value> {
    Err(RabidityError::training(
        "training requires the Rust `ml` feature (build without --no-default-features)",
    ))
}

#[cfg(feature = "ml")]
pub fn train_preference(
    options: &PreferenceOptions,
    pairs: &[BTreeMap<String, String>],
    info: serde_json::Map<String, Value>,
) -> Result<Value> {
    trainer::train_preference(options, pairs, info)
}

#[cfg(not(feature = "ml"))]
pub fn train_preference(
    _options: &PreferenceOptions,
    _pairs: &[BTreeMap<String, String>],
    _info: serde_json::Map<String, Value>,
) -> Result<Value> {
    Err(RabidityError::training(
        "preference training requires the Rust `ml` feature",
    ))
}
