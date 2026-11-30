//! Synthetic end-to-end smoke test for the native Candle backend.
#![cfg(feature = "ml")]

use std::collections::HashMap;
use std::fs;

use rabidity::ml::backend::{DType, Device, Tensor};
use rabidity::ml::model::{CausalLM, LoraSpec};

fn tiny_model_dir(dir: &std::path::Path) {
    fs::create_dir_all(dir).unwrap();
    let hidden = 8usize;
    let vocab = 16usize;
    let inter = 16usize;
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": hidden / 2,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": false
    });
    fs::write(dir.join("config.json"), serde_json::to_string_pretty(&config).unwrap()).unwrap();

    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    let dev = Device::Cpu;
    let mk = |rows: usize, cols: usize, seed: f32| -> Tensor {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 + seed) % 7.0) * 0.01)
            .collect();
        Tensor::from_vec(data, (rows, cols), &dev).unwrap()
    };
    let h = hidden;
    let kv = hidden / 2; // num_key_value_heads(1) * head_dim(4)
    tensors.insert("model.embed_tokens.weight".into(), mk(vocab, h, 0.0));
    tensors.insert("model.norm.weight".into(), Tensor::ones(h, DType::F32, &dev).unwrap());
    tensors.insert("lm_head.weight".into(), mk(vocab, h, 1.0));
    let p = "model.layers.0";
    tensors.insert(format!("{p}.input_layernorm.weight"), Tensor::ones(h, DType::F32, &dev).unwrap());
    tensors.insert(format!("{p}.post_attention_layernorm.weight"), Tensor::ones(h, DType::F32, &dev).unwrap());
    tensors.insert(format!("{p}.self_attn.q_proj.weight"), mk(h, h, 0.3));
    tensors.insert(format!("{p}.self_attn.k_proj.weight"), mk(kv, h, 0.5));
    tensors.insert(format!("{p}.self_attn.v_proj.weight"), mk(kv, h, 0.7));
    tensors.insert(format!("{p}.self_attn.o_proj.weight"), mk(h, h, 0.9));
    tensors.insert(format!("{p}.mlp.gate_proj.weight"), mk(inter, h, 0.2));
    tensors.insert(format!("{p}.mlp.up_proj.weight"), mk(inter, h, 0.4));
    tensors.insert(format!("{p}.mlp.down_proj.weight"), mk(h, inter, 0.6));
    rabidity::ml::backend::safetensors::save(&tensors, dir.join("model.safetensors")).unwrap();
}

#[test]
fn synthetic_model_forward_and_lora_backward() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("model");
    tiny_model_dir(&dir);

    let device = Device::Cpu;
    let mut model = CausalLM::load_dir(&dir, &device, DType::F32).expect("load model");
    assert_eq!(model.config.num_hidden_layers, 1);

    let ids = Tensor::from_vec(vec![1i64, 2, 3, 4], (1usize, 4usize), &device).unwrap();
    let logits = model.forward(&ids, None, false, false, None).expect("forward");
    println!("first {:?}", logits.dims3().unwrap());
    assert_eq!(logits.dims3().unwrap(), (1, 4, 16));

    // attach LoRA and verify gradients flow to adapter params
    let spec = LoraSpec::new(4, 8, 0.0, None);
    let n = model.add_lora(&spec).expect("add lora");
    assert!(n >= 1);
    assert!(!model.lora_parameters().is_empty());

    let logits = model.forward(&ids, None, true, true, None).expect("forward lora");
    let loss = logits.sum_all().unwrap();
    let grads = loss.backward().unwrap();
    let mut any_grad = false;
    for (_name, var) in model.lora_parameters() {
        if let Some(g) = grads.get(var.as_tensor()) {
            // gradient tensor has same shape as param
            assert_eq!(g.dims(), var.dims());
            any_grad = true;
        }
    }
    assert!(any_grad, "expected at least one adapter gradient");
}
