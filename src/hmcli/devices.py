"""Runtime accelerator detection for rabidity.

This module is deliberately dependency-free: it inspects the host with cheap
probes and only imports PyTorch/MLX lazily, so ``rabidity devices`` works even
when a broken or CPU-only wheel is installed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from typing import Any, Sequence


def _command_output(program: str, args: Sequence[str]) -> str | None:
    if shutil.which(program) is None:
        return None
    try:
        result = subprocess.run(
            [program, *args],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _torch_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "imported": False,
        "error": None,
        "version": None,
        "build_backend": None,
        "cuda_available": False,
        "cuda_devices": [],
        "mps_available": False,
        "xpu_available": False,
        "error_cuda": None,
    }
    try:
        import torch
    except Exception as error:  # pragma: no cover - depends on local wheel/Nix libs
        report["error"] = str(error)
        return report

    report["imported"] = True
    report["version"] = getattr(torch, "__version__", None)
    version_info = getattr(torch, "version", None)
    cuda_build = getattr(version_info, "cuda", None) if version_info else None
    hip_build = getattr(version_info, "hip", None) if version_info else None
    xpu_build = getattr(version_info, "xpu", None) if version_info else None
    report["build_backend"] = (
        f"hip{hip_build}" if hip_build else f"cu{cuda_build}" if cuda_build else f"xpu{xpu_build}" if xpu_build else "cpu"
    )
    report["cuda_build"] = cuda_build
    report["hip_build"] = hip_build
    report["xpu_build"] = xpu_build

    try:
        report["cuda_available"] = bool(torch.cuda.is_available())
        if report["cuda_available"]:
            report["cuda_devices"] = [
                torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
            ]
    except Exception as error:  # pragma: no cover - driver/runtime dependent
        report["error_cuda"] = str(error)

    try:
        report["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:  # pragma: no cover - non-Apple platforms
        pass

    try:
        report["xpu_available"] = bool(torch.xpu.is_available())
    except Exception:  # pragma: no cover - depends on IPEX build
        pass

    return report


def _nvidia_report() -> dict[str, Any]:
    info: dict[str, Any] = {"driver_detected": False, "driver_cuda": None, "devices": []}
    query = _command_output(
        "nvidia-smi", ["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    )
    if query:
        info["driver_detected"] = True
        for line in query.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if parts:
                info["devices"].append({"name": parts[0], "vram_mb": int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None})

    full = _command_output("nvidia-smi", [])
    if full:
        match = re.search(r"CUDA Version:\s*([0-9.]+)", full)
        if match:
            info["driver_cuda"] = match.group(1)
    return info


def _rocm_report() -> dict[str, Any]:
    # /dev/kfd can exist without a ROCm stack, so require the userland tools.
    detected = shutil.which("rocminfo") is not None or shutil.which("rocm-smi") is not None
    devices: list[str] = []
    output = _command_output("rocm-smi", ["--showproductname"])
    if output:
        for line in output.splitlines():
            if "Card" in line and ":" in line:
                devices.append(line.split(":", 1)[1].strip())
    return {"driver_detected": detected, "devices": devices}


def _mlx_report() -> dict[str, Any]:
    info: dict[str, Any] = {"available": False, "error": None}
    try:
        import mlx.core as mx
    except Exception as error:  # pragma: no cover - only installed on Apple silicon
        info["error"] = str(error)
        return info
    metal = getattr(getattr(mx, "metal", None), "is_available", None)
    info["available"] = bool(metal()) if callable(metal) else True
    return info


def detect_devices() -> dict[str, Any]:
    """Return a JSON-serializable report of available runtime accelerators."""
    torch_info = _torch_report()
    nvidia = _nvidia_report()
    rocm = _rocm_report()
    mlx = _mlx_report()

    hip_build = torch_info.get("hip_build")
    cuda_build = torch_info.get("cuda_build")
    xpu_build = torch_info.get("xpu_build")
    cuda_usable = bool(torch_info["cuda_available"] and cuda_build and not hip_build)
    rocm_usable = bool(torch_info["cuda_available"] and hip_build)
    xpu_usable = bool(torch_info["xpu_available"])
    mps_usable = bool(torch_info["mps_available"])
    mlx_usable = bool(mlx["available"])

    if cuda_usable:
        primary = "cuda"
    elif rocm_usable:
        primary = "rocm"
    elif xpu_usable:
        primary = "xpu"
    elif mps_usable:
        primary = "mps"
    elif mlx_usable:
        primary = "mlx"
    else:
        primary = "cpu"

    warnings: list[str] = []
    recommendations: list[str] = []

    if torch_info["error"]:
        warnings.append(f"PyTorch import failed: {torch_info['error']}")
        if "/nix/store" in (os.environ.get("LD_LIBRARY_PATH") or ""):
            recommendations.append("Ensure the venv LD_LIBRARY_PATH includes a gcc-lib and zlib store path.")
    if not any((cuda_usable, rocm_usable, xpu_usable, mps_usable, mlx_usable)):
        warnings.append("No usable CUDA, ROCm, XPU, MPS, or MLX accelerator detected; rabidity will use CPU.")
    if nvidia["driver_detected"] and not cuda_usable:
        warnings.append(
            f"NVIDIA driver detected (CUDA {nvidia['driver_cuda'] or 'unknown'}) but PyTorch cannot use CUDA."
        )
        if torch_info["imported"] and not cuda_build:
            recommendations.append(
                "Install a CUDA-enabled PyTorch wheel matching the driver (for CUDA 13.2: torch==2.15.0+cu132)."
            )
        elif cuda_build:
            if (
                os.path.exists("/run/opengl-driver/lib/libcuda.so")
                and "/run/opengl-driver/lib" not in (os.environ.get("LD_LIBRARY_PATH") or "").split(":")
            ):
                recommendations.append(
                    "Add /run/opengl-driver/lib to LD_LIBRARY_PATH so PyTorch can load libcuda.so on Nix."
                )
            else:
                recommendations.append("Check the NVIDIA driver runtime and CUDA_VISIBLE_DEVICES.")
    if rocm["driver_detected"] and not rocm_usable:
        warnings.append("ROCm driver tooling detected but PyTorch reports no ROCm/HIP device.")
        if torch_info["imported"] and not hip_build:
            recommendations.append("Install a ROCm-enabled PyTorch wheel and matching HIP runtime.")
    if mlx["error"] and primary != "cpu":
        pass  # MLX is optional and not required by the PyTorch pipeline.

    return {
        "primary": primary,
        "usable": primary != "cpu",
        "pytorch_device": "cuda" if (cuda_usable or rocm_usable or xpu_usable) else "mps" if mps_usable else "cpu",
        "cuda": {
            "usable": cuda_usable,
            "driver_detected": nvidia["driver_detected"],
            "driver_cuda": nvidia["driver_cuda"],
            "torch_build": cuda_build,
            "torch_available": torch_info["cuda_available"],
            "devices": torch_info["cuda_devices"] or nvidia["devices"],
            "error": torch_info["error_cuda"],
        },
        "rocm": {
            "usable": rocm_usable,
            "driver_detected": rocm["driver_detected"],
            "torch_build": hip_build,
            "devices": rocm["devices"],
        },
        "xpu": {"usable": xpu_usable, "torch_build": xpu_build if torch_info["imported"] else None},
        "mps": {"usable": mps_usable},
        "mlx": {"usable": mlx_usable, "error": mlx["error"]},
        "torch": {
            "imported": torch_info["imported"],
            "version": torch_info["version"],
            "build_backend": torch_info["build_backend"] if torch_info["imported"] else None,
            "error": torch_info["error"],
        },
        "warnings": warnings,
        "recommendations": recommendations,
    }


def format_devices(report: dict[str, Any]) -> str:
    """Render a detector report as a compact human-readable block."""
    lines = [f"primary: {report['primary']}", f"usable: {report['usable']}"]
    for name in ("cuda", "rocm", "xpu", "mps", "mlx"):
        status = report[name]["usable"]
        lines.append(f"  {name}: {'yes' if status else 'no'}")
    if report["torch"]["version"]:
        lines.append(f"  torch: {report['torch']['version']} ({report['torch']['build_backend']})")
    for warning in report["warnings"]:
        lines.append(f"  warning: {warning}")
    for recommendation in report["recommendations"]:
        lines.append(f"  fix: {recommendation}")
    return "\n".join(lines)
