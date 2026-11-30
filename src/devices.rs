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

fn python_json(script: &str) -> Option<Value> {
    let python = if cfg!(windows) { "python" } else { "python3" };
    let output = run_with_timeout(python, &["-c", script], Duration::from_secs(10))?;
    if !output.status.success() {
        return None;
    }
    serde_json::from_slice::<Value>(&output.stdout).ok()
}

const TORCH_PROBE: &str = r#"
import json
report = {
    "imported": False, "error": None, "version": None, "build_backend": None,
    "cuda_available": False, "cuda_devices": [], "mps_available": False,
    "xpu_available": False, "error_cuda": None, "cuda_build": None,
    "hip_build": None, "xpu_build": None,
}
try:
    import torch
    report["imported"] = True
    report["version"] = getattr(torch, "__version__", None)
    info = getattr(torch, "version", None)
    cuda = getattr(info, "cuda", None) if info else None
    hip = getattr(info, "hip", None) if info else None
    xpu = getattr(info, "xpu", None) if info else None
    report["cuda_build"] = cuda
    report["hip_build"] = hip
    report["xpu_build"] = xpu
    report["build_backend"] = (
        f"hip{hip}" if hip else f"cu{cuda}" if cuda else f"xpu{xpu}" if xpu else "cpu"
    )
    try:
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            report["cuda_devices"] = [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ]
    except Exception as error:
        report["error_cuda"] = str(error)
    try:
        report["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:
        pass
    try:
        report["xpu_available"] = bool(torch.xpu.is_available())
    except Exception:
        pass
except Exception as error:
    report["error"] = str(error)
print(json.dumps(report))
"#;

const MLX_PROBE: &str = r#"
import json
info = {"available": False, "error": None}
try:
    import mlx.core as mx
    metal = getattr(getattr(mx, "metal", None), "is_available", None)
    info["available"] = bool(metal()) if callable(metal) else True
except Exception as error:
    info["error"] = str(error)
print(json.dumps(info))
"#;

fn torch_report() -> Value {
    match python_json(TORCH_PROBE) {
        Some(value) => value,
        None => json!({
            "imported": false,
            "error": "PyTorch probe failed (python3 not available or import error)",
            "version": null,
            "build_backend": null,
            "cuda_available": false,
            "cuda_devices": [],
            "mps_available": false,
            "xpu_available": false,
            "error_cuda": null,
            "cuda_build": null,
            "hip_build": null,
            "xpu_build": null,
        }),
    }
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

fn mlx_report() -> Value {
    python_json(MLX_PROBE).unwrap_or_else(|| json!({ "available": false, "error": "MLX probe failed" }))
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
pub fn detect_devices() -> Value {
    let torch = torch_report();
    let nvidia = nvidia_report();
    let rocm = rocm_report();
    let mlx = mlx_report();

    let hip_build = torch.get("hip_build").and_then(|value| value.as_str());
    let cuda_build = torch.get("cuda_build").and_then(|value| value.as_str());
    let xpu_build = torch.get("xpu_build").and_then(|value| value.as_str());
    let cuda_available = torch
        .get("cuda_available")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    let xpu_available = torch
        .get("xpu_available")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    let mps_available = torch
        .get("mps_available")
        .and_then(|value| value.as_bool())
        .unwrap_or(false)
        || mps_report();
    let mlx_available = mlx
        .get("available")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);

    let cuda_usable = cuda_available && cuda_build.is_some() && hip_build.is_none();
    let rocm_usable = (cuda_available && hip_build.is_some())
        || rocm.get("driver_detected").and_then(|value| value.as_bool()).unwrap_or(false);
    let xpu_usable = xpu_available;
    let mps_usable = mps_available;
    let mlx_usable = mlx_available;

    let primary = if cuda_usable {
        "cuda"
    } else if rocm_usable {
        "rocm"
    } else if xpu_usable {
        "xpu"
    } else if mps_usable {
        "mps"
    } else if mlx_usable {
        "mlx"
    } else {
        "cpu"
    };

    let mut warnings: Vec<String> = Vec::new();
    let mut recommendations: Vec<String> = Vec::new();
    let torch_error = torch.get("error").and_then(|value| value.as_str());
    if let Some(error) = torch_error {
        warnings.push(format!("PyTorch import failed: {}", error));
        if env_contains("/nix/store") {
            recommendations.push(
                "Ensure the venv LD_LIBRARY_PATH includes a gcc-lib and zlib store path."
                    .to_string(),
            );
        }
    }
    if !(cuda_usable || rocm_usable || xpu_usable || mps_usable || mlx_usable) {
        warnings.push(
            "No usable CUDA, ROCm, XPU, MPS, or MLX accelerator detected; rabidity will use CPU. Native CUDA/ROCm need `--features cuda` / `--features rocm`."
                .to_string(),
        );
    }
    let nvidia_detected = nvidia
        .get("driver_detected")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    if nvidia_detected && !cuda_usable {
        let driver_cuda = nvidia
            .get("driver_cuda")
            .and_then(|value| value.as_str())
            .unwrap_or("unknown");
        warnings.push(format!(
            "NVIDIA driver detected (CUDA {}) but no usable CUDA runtime; rebuild with `--features cuda`.",
            driver_cuda
        ));
        let torch_imported = torch
            .get("imported")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        if torch_imported && cuda_build.is_none() {
            recommendations.push(
                "Install a CUDA-enabled PyTorch wheel matching the driver (for CUDA 13.2: torch==2.15.0+cu132)."
                    .to_string(),
            );
        } else if cuda_build.is_some() {
            if std::path::Path::new("/run/opengl-driver/lib/libcuda.so").exists()
                && !env_contains("/run/opengl-driver/lib")
            {
                recommendations.push(
                    "Add /run/opengl-driver/lib to LD_LIBRARY_PATH so PyTorch can load libcuda.so on Nix."
                        .to_string(),
                );
            } else {
                recommendations.push(
                    "Check the NVIDIA driver runtime and CUDA_VISIBLE_DEVICES.".to_string(),
                );
            }
        }
    }
    let rocm_detected = rocm
        .get("driver_detected")
        .and_then(|value| value.as_bool())
        .unwrap_or(false);
    if rocm_detected && !rocm_usable {
        warnings.push(
            "ROCm driver tooling detected; rebuild with `--features rocm` for native HIP support.".to_string(),
        );
        let torch_imported = torch
            .get("imported")
            .and_then(|value| value.as_bool())
            .unwrap_or(false);
        if torch_imported && hip_build.is_none() {
            recommendations.push(
                "Install a ROCm-enabled PyTorch wheel and matching HIP runtime.".to_string(),
            );
        }
    }

    let cuda_devices = torch
        .get("cuda_devices")
        .cloned()
        .filter(|value| value.as_array().map(|a| !a.is_empty()).unwrap_or(false))
        .unwrap_or_else(|| nvidia.get("devices").cloned().unwrap_or(json!([])));
    let pytorch_device = if cuda_usable || rocm_usable || xpu_usable {
        "cuda"
    } else if mps_usable {
        "mps"
    } else {
        "cpu"
    };

    let mut report = Map::new();
    report.insert("primary".into(), Value::String(primary.to_string()));
    report.insert("usable".into(), Value::Bool(primary != "cpu"));
    report.insert(
        "pytorch_device".into(),
        Value::String(pytorch_device.to_string()),
    );
    report.insert(
        "cuda".into(),
        json!({
            "usable": cuda_usable,
            "driver_detected": nvidia_detected,
            "driver_cuda": nvidia.get("driver_cuda").cloned().unwrap_or(Value::Null),
            "torch_build": cuda_build,
            "torch_available": cuda_available,
            "devices": cuda_devices,
            "error": torch.get("error_cuda").cloned().unwrap_or(Value::Null),
        }),
    );
    report.insert(
        "rocm".into(),
        json!({
            "usable": rocm_usable,
            "driver_detected": rocm_detected,
            "torch_build": hip_build,
            "devices": rocm.get("devices").cloned().unwrap_or(json!([])),
        }),
    );
    report.insert(
        "xpu".into(),
        json!({
            "usable": xpu_usable,
            "torch_build": if torch.get("imported").and_then(|v| v.as_bool()).unwrap_or(false) {
                xpu_build.map(|s| Value::String(s.to_string())).unwrap_or(Value::Null)
            } else {
                Value::Null
            },
        }),
    );
    report.insert("mps".into(), json!({ "usable": mps_usable }));
    report.insert(
        "mlx".into(),
        json!({
            "usable": mlx_usable,
            "error": mlx.get("error").cloned().unwrap_or(Value::Null),
        }),
    );
    report.insert(
        "torch".into(),
        json!({
            "imported": torch.get("imported").cloned().unwrap_or(Value::Bool(false)),
            "version": torch.get("version").cloned().unwrap_or(Value::Null),
            "build_backend": if torch.get("imported").and_then(|v| v.as_bool()).unwrap_or(false) {
                torch.get("build_backend").cloned().unwrap_or(Value::Null)
            } else {
                Value::Null
            },
            "error": torch.get("error").cloned().unwrap_or(Value::Null),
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
