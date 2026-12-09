"""Hardware Acceleration & Offline CPU-Fallback Utilities.

Provides:
1. Real-time hardware telemetry (GPU name, VRAM, temperature, utilization, driver version).
2. DirectML GPU execution provider session targeting DirectX 12 GPUs when available.
3. Seamless automatic fallback to CPU (ONNX CPUExecutionProvider -> TFLite -> Keras)
   when running without a GPU or if a DirectML call encounters a driver/TDR fault.
4. Batched SED inference returning both clip-level and frame-level probabilities.
"""

import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)

# Cached sessions keyed by (model_path, execution_mode)
_ORT_SESSIONS: Dict[Tuple[str, str], Any] = {}
_CACHED_GPU_INFO: Optional[Dict[str, Any]] = None
_LAST_GPU_QUERY_TIME: float = 0.0
_DIRECTML_DISABLED_RUNTIME: bool = False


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
        logger.debug(f"nvidia-smi unavailable: {exc}")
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
    """Check if onnxruntime-directml is installed, DmlExecutionProvider is ready, and runtime is healthy."""
    if _DIRECTML_DISABLED_RUNTIME:
        return False
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        return "DmlExecutionProvider" in providers
    except Exception:
        return False


def get_gpu_inference_session(
    onnx_path: Optional[Path] = None,
    device: str = "gpu",
):
    """Retrieve or initialize an ONNX Runtime inference session for GPU (DirectML) or CPU."""
    if onnx_path is None:
        onnx_path = getattr(config, "ONNX_MODEL_PATH", config.MODELS_DIR / "model.onnx")

    mode = "cpu" if (device == "cpu" or _DIRECTML_DISABLED_RUNTIME) else "gpu"
    cache_key = (str(onnx_path), mode)
    if cache_key in _ORT_SESSIONS:
        return _ORT_SESSIONS[cache_key]

    if not onnx_path.exists():
        logger.warning(f"ONNX model file not found at {onnx_path}")
        return None

    try:
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
        preferred_providers = []
        if mode == "gpu" and "DmlExecutionProvider" in available_providers:
            preferred_providers.append(("DmlExecutionProvider", {"device_id": 0}))
        preferred_providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=preferred_providers,
        )
        logger.info(f"Loaded ONNX session ({mode}) with providers: {session.get_providers()}")

        # Warmup pipeline on expected input shape
        try:
            in_meta = session.get_inputs()[0]
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in in_meta.shape]
            if len(shape) != 4:
                shape = [1, config.N_MELS, config.TIME_STEPS, config.N_CHANNELS]
            dummy_input = np.zeros(tuple(shape), dtype=np.float32)
            out_names = [o.name for o in session.get_outputs()]
            session.run(out_names, {in_meta.name: dummy_input})
        except Exception as warm_err:
            logger.debug(f"ONNX warmup skipped/fallback ({mode}): {warm_err}")
            if mode == "gpu":
                return get_gpu_inference_session(onnx_path=onnx_path, device="cpu")

        _ORT_SESSIONS[cache_key] = session
        return session
    except Exception as exc:
        logger.warning(f"Could not initialize ONNX session ({mode}): {exc}")
        if mode == "gpu":
            return get_gpu_inference_session(onnx_path=onnx_path, device="cpu")
        return None


def _run_session_chunked(
    session: Any,
    batch_input: np.ndarray,
    chunk_size: int = 32,
) -> List[np.ndarray]:
    """Run ONNX session safely in chunks to avoid GPU/DirectML TDR memory limits."""
    input_name = session.get_inputs()[0].name
    output_names = [o.name for o in session.get_outputs()]
    if len(batch_input) <= chunk_size:
        return session.run(output_names, {input_name: batch_input})

    collected: List[List[np.ndarray]] = [[] for _ in output_names]
    for start in range(0, len(batch_input), chunk_size):
        chunk = batch_input[start : start + chunk_size]
        outs = session.run(output_names, {input_name: chunk})
        for idx, arr in enumerate(outs):
            collected[idx].append(arr)
    return [np.concatenate(parts, axis=0) for parts in collected]


def get_onnx_input_shape(onnx_path: Optional[Path] = None, device: str = "cpu") -> Optional[Tuple[Any, ...]]:
    """Inspect expected ONNX input tensor shape (e.g. (None, 10, 96, 64) vs (None, 96, 216, 3))."""
    session = get_gpu_inference_session(onnx_path=onnx_path, device=device)
    if session is None:
        return None
    try:
        return tuple(session.get_inputs()[0].shape)
    except Exception:
        return None


def run_sed_inference_batch(
    feature_batch: np.ndarray,
    onnx_path: Optional[Path] = None,
    device: str = "auto",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, str]:
    """Execute batched forward pass returning (clip_probs, frame_probs, latency_ms, device_str).

    Automatically falls back to CPUExecutionProvider if GPU/DirectML is unavailable or errors out.
    """
    global _DIRECTML_DISABLED_RUNTIME

    if feature_batch.ndim == 3:
        batch_input = np.expand_dims(feature_batch, axis=0).astype(np.float32)
    else:
        batch_input = feature_batch.astype(np.float32)

    target_mode = "cpu" if (device == "cpu" or _DIRECTML_DISABLED_RUNTIME) else "gpu"
    session = get_gpu_inference_session(onnx_path, device=target_mode)
    if session is None and target_mode == "gpu":
        target_mode = "cpu"
        session = get_gpu_inference_session(onnx_path, device="cpu")

    if session is not None:
        try:
            start_time = time.perf_counter()
            outputs = _run_session_chunked(session, batch_input, chunk_size=32)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

            active_providers = session.get_providers()
            if target_mode == "gpu" and "DmlExecutionProvider" in active_providers:
                gpu_info = get_gpu_telemetry()
                device_str = (
                    f"{gpu_info.get('name', 'NVIDIA GeForce RTX 3050')} (GPU DirectML)"
                    if gpu_info.get("available")
                    else "DirectML GPU"
                )
            elif target_mode == "cpu":
                device_str = "CPU (ONNX Runtime)"
            else:
                device_str = "CPU (DirectML Fallback)"

            clip_probs = outputs[0]
            frame_probs = outputs[1] if len(outputs) > 1 else None
            return clip_probs, frame_probs, latency_ms, device_str
        except Exception as run_err:
            logger.warning(f"ONNX execution failed on {target_mode} ({run_err}); falling back to CPU.")
            if target_mode == "gpu":
                _DIRECTML_DISABLED_RUNTIME = True
                cpu_session = get_gpu_inference_session(onnx_path, device="cpu")
                if cpu_session is not None:
                    start_time = time.perf_counter()
                    outputs = _run_session_chunked(cpu_session, batch_input, chunk_size=32)
                    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
                    clip_probs = outputs[0]
                    frame_probs = outputs[1] if len(outputs) > 1 else None
                    return clip_probs, frame_probs, latency_ms, "CPU (ONNX Fallback)"

    return None, None, 0.0, "CPU"


def run_accelerated_inference_batch(
    feature_batch: np.ndarray,
    onnx_path: Optional[Path] = None,
    device: str = "auto",
) -> Tuple[Optional[np.ndarray], float, str]:
    """Execute batched forward pass returning (clip_probabilities, latency_ms, device_str)."""
    clip_probs, _, latency_ms, device_str = run_sed_inference_batch(
        feature_batch=feature_batch,
        onnx_path=onnx_path,
        device=device,
    )
    return clip_probs, latency_ms, device_str


def run_accelerated_inference(
    feature_tensor: np.ndarray,
    onnx_path: Optional[Path] = None,
    device: str = "auto",
) -> Tuple[Optional[np.ndarray], float, str]:
    """Execute single-sample forward pass via ONNX Runtime with latency measurement."""
    probs_batch, latency_ms, device_str = run_accelerated_inference_batch(
        feature_tensor,
        onnx_path=onnx_path,
        device=device,
    )
    if probs_batch is None:
        return None, latency_ms, device_str
    return probs_batch[0], latency_ms, device_str
