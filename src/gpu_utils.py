"""Hardware Acceleration Utilities for NVIDIA GeForce RTX 3050 Laptop GPU.

Provides:
1. Real-time hardware telemetry (GPU name, VRAM, temperature, utilization, driver version).
2. DirectML GPU execution provider session targeting the RTX 3050 via DirectX 12.
3. High-throughput GPU inference with automatic fallback to CPU.
"""

import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)

# Cached session
_ORT_SESSION = None
_CACHED_GPU_INFO: Optional[Dict[str, Any]] = None
_LAST_GPU_QUERY_TIME: float = 0.0


def query_nvidia_smi() -> Dict[str, Any]:
    """Query real-time hardware status of the NVIDIA GPU via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return {
            "available": False,
            "name": "N/A",
            "reason": "nvidia-smi not found in system PATH",
        }

    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=3,
        )
        line = res.stdout.strip()
        if not line:
            return {"available": False, "name": "N/A", "reason": "Empty nvidia-smi output"}

        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "memory_total_mb": int(float(parts[1])),
            "memory_used_mb": int(float(parts[2])),
            "memory_free_mb": int(float(parts[3])),
            "gpu_util_pct": int(float(parts[4])),
            "temperature_c": round(float(parts[5]), 1),
            "driver_version": parts[6],
            "vram_gb": round(float(parts[1]) / 1024, 1),
        }
    except Exception as exc:
        logger.warning(f"Failed to query nvidia-smi: {exc}")
        return {"available": False, "name": "N/A", "reason": str(exc)}


def get_gpu_telemetry(cache_ttl_sec: float = 1.0) -> Dict[str, Any]:
    """Retrieve GPU information with a small cache window to prevent repeated process spawns."""
    global _CACHED_GPU_INFO, _LAST_GPU_QUERY_TIME
    now = time.time()
    if _CACHED_GPU_INFO is None or (now - _LAST_GPU_QUERY_TIME) > cache_ttl_sec:
        _CACHED_GPU_INFO = query_nvidia_smi()
        _LAST_GPU_QUERY_TIME = now
    return _CACHED_GPU_INFO


def is_directml_available() -> bool:
    """Check if onnxruntime-directml is installed and DmlExecutionProvider is ready."""
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        return "DmlExecutionProvider" in providers
    except Exception:
        return False


def get_gpu_inference_session(onnx_path: Optional[Path] = None):
    """Retrieve or initialize an ONNX Runtime DirectML GPU inference session."""
    global _ORT_SESSION
    if _ORT_SESSION is not None:
        return _ORT_SESSION

    if onnx_path is None:
        onnx_path = getattr(config, "ONNX_MODEL_PATH", config.MODELS_DIR / "model.onnx")

    if not onnx_path.exists():
        logger.warning(f"ONNX model file not found at {onnx_path}")
        return None

    try:
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
        preferred_providers = []
        if "DmlExecutionProvider" in available_providers:
            # Device ID 0 = NVIDIA GeForce RTX 3050 Laptop GPU
            preferred_providers.append(("DmlExecutionProvider", {"device_id": 0}))
        preferred_providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=preferred_providers,
        )
        logger.info(f"Loaded GPU-accelerated ONNX session with providers: {session.get_providers()}")

        # Warmup DirectML shader pipelines so subsequent inferences run in ~5ms
        try:
            dummy_input = np.zeros((1, config.N_MELS, config.TIME_STEPS, 1), dtype=np.float32)
            input_name = session.get_inputs()[0].name
            output_name = session.get_outputs()[0].name
            session.run([output_name], {input_name: dummy_input})
        except Exception:
            pass

        _ORT_SESSION = session
        return _ORT_SESSION
    except Exception as exc:
        logger.warning(f"Could not initialize DirectML session: {exc}")
        return None


def run_accelerated_inference(
    feature_tensor: np.ndarray,
    onnx_path: Optional[Path] = None,
) -> Tuple[np.ndarray, float, str]:
    """Execute forward pass on GPU via DirectML with latency measurement.

    Args:
        feature_tensor: Spectrogram array of shape (64, 216, 1) or (1, 64, 216, 1).
        onnx_path: Path to model.onnx.

    Returns:
        (probabilities, latency_ms, compute_device_name)
    """
    if feature_tensor.ndim == 3:
        batch_input = np.expand_dims(feature_tensor, axis=0).astype(np.float32)
    else:
        batch_input = feature_tensor.astype(np.float32)

    session = get_gpu_inference_session(onnx_path)
    if session is not None:
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        start_time = time.perf_counter()
        outputs = session.run([output_name], {input_name: batch_input})
        latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

        active_providers = session.get_providers()
        if "DmlExecutionProvider" in active_providers:
            gpu_info = get_gpu_telemetry()
            device_str = (
                f"{gpu_info.get('name', 'NVIDIA GeForce RTX 3050')} (GPU DirectML)"
                if gpu_info.get("available")
                else "NVIDIA RTX 3050 (DirectML)"
            )
        else:
            device_str = "CPU (DirectML Fallback)"

        return outputs[0][0], latency_ms, device_str

    # If ONNX session could not be established, return None to trigger fallback
    return None, 0.0, "CPU"
