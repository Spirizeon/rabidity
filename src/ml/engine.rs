//! Generation engine: KV-cache decoding, temperature/top-p sampling and
//! rejection sampling with an optional external verifier.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::data::Example;
use crate::error::{RabidityError, Result};
use crate::evaluate::{
    extract_payload, score_completion, verify_payload, EvaluationOptions,
};
use crate::ml::backend::{DType, Device, Tensor};
use crate::ml::model::CausalLM;
use crate::ml::tokenizer::ChatTokenizer;
use crate::ml::trainer::{select_device, select_dtype};

pub fn generate_completions(options: &EvaluationOptions, prompts: &[Example]) -> Result<Vec<Example>> {
    let model_ref = options.model.clone().ok_or_else(|| {
        RabidityError::evaluation("--model is required when generating completions")
    })?;
    let device = select_device(options.device.as_deref())?;
    eprintln!(
        "[rabidity] generation device: {}",
        super::trainer::describe_device(&device)
    );
    let dtype = select_dtype(&device, false, false);

    let model_dir = crate::ml::model::resolve_model_dir(&model_ref)?;
    let tokenizer = ChatTokenizer::load(&model_dir)?;
    let mut model = CausalLM::load_dir(&model_dir, &device, dtype)?;
    if let Some(adapter) = &options.adapter {
        model.load_adapter(adapter)?;
    }

    let samples = options.samples.max(1);
    let pad_token = tokenizer.pad_token.or(tokenizer.eos_token).unwrap_or(0);
    let eos_ids = tokenizer.eos_ids();

    let mut results = Vec::with_capacity(prompts.len());
    let mut rng = StdRng::seed_from_u64(0xC0FFEE);

    for example in prompts {
        let prompt_ids = tokenizer
            .encode(&example.prompt, true)
            .map_err(|error| RabidityError::evaluation(format!("tokenization failed: {error}")))?;
        let mut candidates = Vec::with_capacity(samples);
        for sample_index in 0..samples {
            let text = generate_one(
                &model,
                &prompt_ids,
                &eos_ids,
                options,
                &device,
                pad_token,
                &mut rng,
                sample_index,
            )?;
            candidates.push(text);
        }

        // Rejection sampling: prefer a candidate that passes the verifier,
        // otherwise keep the highest-scoring draft.
        let mut scored: Vec<(String, f64)> = candidates
            .into_iter()
            .map(|text| {
                let score = score_completion(
                    &text,
                    options.min_chars,
                    options.max_chars,
                    Some(&example.metadata),
                );
                let value = score.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                (text, value)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut chosen = scored.first().map(|(t, _)| t.clone()).unwrap_or_default();
        if let Some(verify) = &options.verify_command {
            for (text, _) in &scored {
                let payload = extract_payload(text);
                let (ok, _detail) = verify_payload(
                    &payload,
                    verify,
                    options.verify_cwd.as_deref(),
                    options.verify_timeout,
                );
                if ok {
                    chosen = text.clone();
                    break;
                }
            }
        }

        results.push(Example {
            prompt: example.prompt.clone(),
            completion: chosen,
            source_index: example.source_index,
            group: example.group.clone(),
            metadata: example.metadata.clone(),
            messages: example.messages.clone(),
            tools: example.tools.clone(),
        });
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn generate_one(
    model: &CausalLM,
    prompt_ids: &[u32],
    eos_ids: &[u32],
    options: &EvaluationOptions,
    device: &Device,
    _pad_token: u32,
    rng: &mut StdRng,
    _sample_index: usize,
) -> Result<String> {
    let mut cache = model.empty_cache();
    let mut generated: Vec<u32> = Vec::new();

    // Prompt pass.
    let prompt_tensor = Tensor::from_vec(
        prompt_ids.iter().map(|id| *id as i64).collect::<Vec<_>>(),
        (1usize, prompt_ids.len().max(1)),
        device,
    )?;
    let mut logits = model
        .forward(&prompt_tensor, Some(&mut cache), true, false, None)
        .map_err(|error| RabidityError::evaluation(error.to_string()))?;

    let max_new = options.max_new_tokens;
    let temperature = options.temperature;
    let do_sample = temperature > 0.0 || options.samples > 1;

    for _ in 0..max_new {
        let last = last_logits(&logits)?;
        let next = sample_token(&last, temperature, options.top_p, do_sample, rng);
        if eos_ids.contains(&next) {
            break;
        }
        generated.push(next);
        let step = Tensor::from_vec(vec![next as i64], (1usize, 1usize), device)?;
        logits = model
            .forward(&step, Some(&mut cache), true, false, None)
            .map_err(|error| RabidityError::evaluation(error.to_string()))?;
    }

    tokenizer_decode(&model, &generated)
}

fn tokenizer_decode(_model: &CausalLM, ids: &[u32]) -> Result<String> {
    // Decode is tokenizer-specific; reconstruct via a fresh tokenizer on the
    // model directory.
    let tok = ChatTokenizer::load(&_model.model_dir)?;
    tok.decode(ids, true).map_err(|error| RabidityError::evaluation(error.to_string()))
}

fn last_logits(logits: &Tensor) -> Result<Vec<f32>> {
    let (_batch, seq_len, vocab) = logits
        .dims3()
        .map_err(|error| RabidityError::evaluation(error.to_string()))?;
    let last = logits
        .narrow(1, seq_len - 1, 1)
        .and_then(|t| t.reshape((vocab,)))
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.to_vec1::<f32>())
        .map_err(|error| RabidityError::evaluation(error.to_string()))?;
    Ok(last)
}

fn sample_token(logits: &[f32], temperature: f64, top_p: f64, do_sample: bool, rng: &mut StdRng) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if !do_sample || temperature <= 1e-9 {
        return argmax(logits);
    }
    let temp = temperature.max(1e-5);
    let scaled: Vec<f32> = logits.iter().map(|v| v / temp as f32).collect();
    let max = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = scaled
        .iter()
        .enumerate()
        .map(|(i, v)| (i, (v - max).exp()))
        .collect();
    let total: f32 = probs.iter().map(|(_, p)| p).sum();
    if total <= 0.0 || !total.is_finite() {
        return argmax(logits);
    }
    for (_, p) in probs.iter_mut() {
        *p /= total;
    }
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    // nucleus (top-p)
    let cutoff = top_p.clamp(0.0, 1.0) as f32;
    let mut cumulative = 0f32;
    let mut keep = probs.len();
    if cutoff < 1.0 {
        for (index, (_, p)) in probs.iter().enumerate() {
            cumulative += p;
            if cumulative >= cutoff {
                keep = index + 1;
                break;
            }
        }
    }
    let kept = &probs[..keep.max(1)];
    let kept_total: f32 = kept.iter().map(|(_, p)| p).sum();
    let threshold = rng.gen::<f32>() * kept_total;
    let mut acc = 0f32;
    for (index, p) in kept {
        acc += p;
        if acc >= threshold {
            return *index as u32;
        }
    }
    kept.last().map(|(i, _)| *i as u32).unwrap_or(0)
}

fn argmax(values: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, value) in values.iter().enumerate() {
        if *value > best_value {
            best_value = *value;
            best = index;
        }
    }
    best as u32
}
