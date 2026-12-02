//! Runtime accelerator detection for rabidity.
//!
//! This module is deliberately dependency-light: it inspects the host with
//! cheap probes and only calls Python for the *optional* PyTorch/MLX status, so
//! `rabidity devices` still works when no Python ML stack is installed.
//!
//! rabidity's own training/generation uses the native Candle backend:
//! CPU by default, `--features cuda` for NVIDIA, `--features rocm` for AMD
//! (HIP), and `--features metal` on macOS. PyTorch is neither required nor
//! used by the Rust pipeline; it is only reported here as extra context.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Map, Value};

static CUDA_VERSION_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"CUDA Version:\s*([0-9.]+)").expect("valid CUDA regex"));

fn run_with_timeout(program: &str, args: &[&str], timeout: Duration) -> Option<std::process::Output> {
    let mut child = Command::new(program)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let start = Instant::now();
    loop {
        match child.try_wait().ok()? {
            Some(_) => {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                if let Some(mut pipe) = child.stdout.take() {
                    let _ = pipe.read_to_end(&mut stdout);
                }
                if let Some(mut pipe) = child.stderr.take() {
                    let _ = pipe.read_to_end(&mut stderr);
                }
                let status = child.wait().ok()?;
                return Some(std::process::Output {
                    status,
                    stdout,
                    stderr,
                });
            }
            None => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        }
    }
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    if which::which(program).is_err() {
        return None;
    }
    let output = run_with_timeout(program, args, Duration::from_secs(8))?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

#[cfg(feature = "ml")]
fn native_cuda_available() -> bool {
    crate::ml::backend::Device::cuda_if_available(0)
        .map(|device| !device.is_cpu())
        .unwrap_or(false)
}

#[cfg(not(feature = "ml"))]
fn native_cuda_available() -> bool {
    false
}

fn cuda_feature_enabled() -> bool {
    cfg!(all(feature = "ml", feature = "cuda"))
}

fn cuda_toolkit_detected() -> bool {
    if std::env::var_os("CUDA_TOOLKIT_ROOT_DIR").is_some()
        || std::env::var_os("CUDA_HOME").is_some()
    {
        return true;
    }
    command_output("nvcc", &["--version"]).is_some()
}

#[cfg(all(feature = "ml", feature = "rocm"))]
fn native_rocm_available() -> bool {
    crate::ml::backend::Device::new_rocm(0)
        .map(|device| !device.is_cpu())
        .unwrap_or(false)
}

#[cfg(not(all(feature = "ml", feature = "rocm")))]
fn native_rocm_available() -> bool {
    false
}

fn nvidia_report() -> Value {
    let mut devices: Vec<Value> = Vec::new();
    let mut driver_detected = false;
    if let Some(query) = command_output(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
    ) {
        driver_detected = true;
        for line in query.lines() {
            let parts: Vec<&str> = line.split(',').map(|part| part.trim()).collect();
            if parts.is_empty() {
                continue;
            }
            let vram = parts
                .get(1)
                .filter(|value| value.chars().all(|c| c.is_ascii_digit()))
                .and_then(|value| value.parse::<u64>().ok());
            devices.push(json!({ "name": parts[0], "vram_mb": vram }));
        }
    }
    let mut driver_cuda: Option<String> = None;
    if let Some(full) = command_output("nvidia-smi", &[]) {
        if let Some(capture) = CUDA_VERSION_RE.captures(&full) {
            driver_cuda = capture.get(1).map(|m| m.as_str().to_string());
        }
    }
    json!({
        "driver_detected": driver_detected,
        "driver_cuda": driver_cuda,
        "devices": devices,
    })
}

fn rocm_report() -> Value {
    let detected = which::which("rocminfo").is_ok() || which::which("rocm-smi").is_ok();
    let mut devices: Vec<String> = Vec::new();
    if let Some(output) = command_output("rocm-smi", &["--showproductname"]) {
        for line in output.lines() {
            if line.contains("Card") && line.contains(':') {
                if let Some((_, value)) = line.split_once(':') {
                    devices.push(value.trim().to_string());
                }
            }
        }
    }
    json!({ "driver_detected": detected, "devices": devices })
}

fn mps_report() -> bool {
    if !cfg!(target_os = "macos") {
        return false;
    }
    command_output("system_profiler", &["SPDisplaysDataType"])
        .map(|output| output.contains("Metal"))
        .unwrap_or(false)
}

fn env_contains(needle: &str) -> bool {
    std::env::var("LD_LIBRARY_PATH")
        .map(|value| value.contains(needle))
        .unwrap_or(false)
}

/// Return a JSON-serializable report of available runtime accelerators.
///
/// This is a native report: it uses `nvidia-smi`/`rocminfo` for hardware
/// discovery and the Candle backend for build-time availability.  It never
/// shells out to Python.
pub fn detect_devices() -> Value {
    let nvidia = nvidia_report();
    let rocm = rocm_report();

    let cuda_usable = native_cuda_available();
    let rocm_usable = native_rocm_available();
    let xpu_usable = false;
    let mps_usable = mps_report();
    let mlx_usable = false;

    let primary = if cuda_usable {
        "cuda"
    } else if rocm_usable {
        "rocm"
    } else if mps_usable {
        "mps"
    } else {
        "cpu"
    };

    let nvidia_detected = nvidia
        .get("driver_detected")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    let rocm_detected = rocm
        .get("driver_detected")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);

    let mut warnings: Vec<String> = Vec::new();
    let mut recommendations: Vec<String> = Vec::new();
    if !(cuda_usable || rocm_usable || xpu_usable || mps_usable || mlx_usable) {
        warnings.push(
            "No usable native GPU accelerator detected; rabidity will use CPU. Rebuild with `--features cuda` or `--features rocm` for native acceleration."
                .to_string(),
        );
    }
    if nvidia_detected && !cuda_usable {
        let driver_cuda = nvidia
            .get("driver_cuda")
            .and_then(|value| value.as_str())
            .unwrap_or("unknown");
        warnings.push(format!(
            "NVIDIA driver detected (CUDA {}) but no usable CUDA runtime; rebuild with `--features cuda`.",
            driver_cuda
        ));
        if !cuda_feature_enabled() {
            recommendations.push(
                "Rebuild rabidity with `--features cuda` (cargo build --release --features cuda)."
                    .to_string(),
            );
        }
        if !cuda_toolkit_detected() {
            recommendations.push(
                "Install the CUDA toolkit (nvcc) or set CUDA_TOOLKIT_ROOT_DIR / CUDA_HOME."
                    .to_string(),
            );
        }
        if std::path::Path::new("/run/opengl-driver/lib/libcuda.so").exists()
            && !env_contains("/run/opengl-driver/lib")
        {
            recommendations.push(
                "Add /run/opengl-driver/lib to LD_LIBRARY_PATH so the CUDA runtime can load libcuda.so on Nix."
                    .to_string(),
            );
        } else {
            recommendations.push(
                "Check the NVIDIA driver runtime and CUDA_VISIBLE_DEVICES.".to_string(),
            );
        }
    }
    if rocm_detected && !rocm_usable {
        warnings.push(
            "ROCm driver tooling detected; rebuild with `--features rocm` for native HIP support."
                .to_string(),
        );
    }

    let cuda_devices = nvidia.get("devices").cloned().unwrap_or(json!([]));
    let native_device = if cuda_usable || rocm_usable {
        "cuda"
    } else if mps_usable {
        "mps"
    } else {
        "cpu"
    };

    let mut report = Map::new();
    report.insert("backend".into(), Value::String("native-candle".into()));
    report.insert("primary".into(), Value::String(primary.to_string()));
    report.insert("usable".into(), Value::Bool(primary != "cpu"));
    report.insert(
        "pytorch_device".into(),
        Value::String(native_device.to_string()),
    );
    report.insert(
        "cuda".into(),
        json!({
            "usable": cuda_usable,
            "driver_detected": nvidia_detected,
            "toolkit_detected": cuda_toolkit_detected(),
            "cuda_feature": cuda_feature_enabled(),
            "driver_cuda": nvidia.get("driver_cuda").cloned().unwrap_or(Value::Null),
            "torch_build": Value::Null,
            "torch_available": false,
            "devices": cuda_devices,
            "error": Value::Null,
        }),
    );
    report.insert(
        "rocm".into(),
        json!({
            "usable": rocm_usable,
            "driver_detected": rocm_detected,
            "torch_build": Value::Null,
            "devices": rocm.get("devices").cloned().unwrap_or(json!([])),
        }),
    );
    report.insert(
        "xpu".into(),
        json!({
            "usable": xpu_usable,
            "torch_build": Value::Null,
        }),
    );
    report.insert("mps".into(), json!({ "usable": mps_usable }));
    report.insert(
        "mlx".into(),
        json!({
            "usable": mlx_usable,
            "error": "MLX is not used by the native Candle backend",
        }),
    );
    report.insert(
        "torch".into(),
        json!({
            "imported": false,
            "version": Value::Null,
            "build_backend": Value::Null,
            "error": "PyTorch is not used; rabidity runs on native Candle",
        }),
    );
    report.insert(
        "warnings".into(),
        Value::Array(warnings.iter().cloned().map(Value::String).collect()),
    );
    report.insert(
        "recommendations".into(),
        Value::Array(recommendations.iter().cloned().map(Value::String).collect()),
    );
    Value::Object(report)
}

/// Render a detector report as a compact human-readable block.
pub fn format_devices(report: &Value) -> String {
    let primary = report
        .get("primary")
        .and_then(|value| value.as_str())
        .unwrap_or("cpu");
    let usable = report
        .get("usable")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    let mut lines = vec![
        format!("primary: {}", primary),
        format!("usable: {}", usable),
    ];
    for name in ["cuda", "rocm", "xpu", "mps", "mlx"] {
        let status = report
            .get(name)
            .and_then(|value| value.get("usable"))
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        lines.push(format!("  {}: {}", name, if status { "yes" } else { "no" }));
    }
    if let Some(version) = report
        .get("torch")
        .and_then(|value| value.get("version"))
        .and_then(|value| value.as_str())
    {
        let backend = report
            .get("torch")
            .and_then(|value| value.get("build_backend"))
            .and_then(|value| value.as_str())
            .unwrap_or("unknown");
        lines.push(format!("  torch: {} ({})", version, backend));
    }
    if let Some(warnings) = report.get("warnings").and_then(|value| value.as_array()) {
        for warning in warnings {
            if let Some(warning) = warning.as_str() {
                lines.push(format!("  warning: {}", warning));
            }
        }
    }
    if let Some(recommendations) = report
        .get("recommendations")
        .and_then(|value| value.as_array())
    {
        for recommendation in recommendations {
            if let Some(recommendation) = recommendation.as_str() {
                lines.push(format!("  fix: {}", recommendation));
            }
        }
    }
    lines.join("\n")
}

/// Print a short stderr warning when the host has no usable accelerator.
pub fn warn_if_no_accelerator() {
    let report = detect_devices();
    let usable = report
        .get("usable")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    if usable {
        return;
    }
    let primary = report
        .get("primary")
        .and_then(|value| value.as_str())
        .unwrap_or("cpu");
    eprintln!("[rabidity] accelerator check: {} only", primary);
    if let Some(warnings) = report.get("warnings").and_then(|value| value.as_array()) {
        for warning in warnings.iter().take(3).filter_map(|value| value.as_str()) {
            eprintln!("[rabidity]   {}", warning);
        }
    }
    if let Some(recommendations) = report
        .get("recommendations")
        .and_then(|value| value.as_array())
    {
        for recommendation in recommendations
            .iter()
            .take(2)
            .filter_map(|value| value.as_str())
        {
            eprintln!("[rabidity]   fix: {}", recommendation);
        }
    }
}
