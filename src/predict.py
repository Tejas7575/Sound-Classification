"""Prediction pipeline for 51-class Noise-Robust Multi-Label Sound Intelligence."""

from datetime import datetime
import io
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

import config
from src.audio_enhancement import (
    extract_overlapping_long_windows,
    prepare_audio_variants,
    scan_temporal_segments,
)
from src.audio_pretrained import extract_yamnet_patches
from src.explainability import analyze_explanation_regions, generate_gradcam_heatmap
from src.feature_extraction import compute_mel_spectrogram, extract_features
from src.gpu_utils import (
    get_gpu_telemetry,
    get_onnx_input_shape,
    run_accelerated_inference_batch,
    run_sed_inference_batch,
)
from src.preprocessing import is_audio_silent, load_audio
from src.tflite_utils import run_tflite_inference_batch

logger = logging.getLogger(__name__)

_LOADED_MODEL: Optional[Any] = None
_CLASS_MAPPING: Optional[Dict[str, Any]] = None
_CLASS_THRESHOLDS: Optional[Dict[str, Any]] = None
_METRICS_CACHE: Optional[Dict[str, Any]] = None


def get_model_size_mb(model_path: Path = config.BEST_MODEL_PATH) -> float:
    """Return size of saved model file in Megabytes (MB)."""
    if model_path.exists():
        return round(model_path.stat().st_size / (1024 * 1024), 2)
    return 0.0


def load_classification_model(model_path: Path = config.BEST_MODEL_PATH) -> Any:
    """Load or return cached Keras model (lazy-importing TensorFlow)."""
    global _LOADED_MODEL
    if _LOADED_MODEL is None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}. Train model first!")
        try:
            from tensorflow import keras
        except (ImportError, OSError, AttributeError, RuntimeError) as exc:
            raise RuntimeError(
                f"TensorFlow/Keras could not be loaded ({exc}). Use ONNX/TFLite inference instead."
            ) from exc
        logger.info(f"Loading trained model from {model_path}...")
        _LOADED_MODEL = keras.models.load_model(str(model_path), compile=False)
    return _LOADED_MODEL


def load_class_mapping(mapping_path: Path = config.CLASS_MAPPING_PATH) -> Dict[str, Any]:
    """Load class mapping JSON with dynamic fallback to config.TARGET_CATEGORIES."""
    global _CLASS_MAPPING
    if _CLASS_MAPPING is None:
        expected_n = len(config.TARGET_CATEGORIES)
        loaded = None
        if mapping_path.exists():
            try:
                with open(mapping_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if len(data.get("classes", [])) == expected_n:
                    loaded = data
            except Exception:
                loaded = None

        if loaded is None:
            sorted_classes = sorted(config.TARGET_CATEGORIES)
            loaded = {
                "class_to_idx": {cls: i for i, cls in enumerate(sorted_classes)},
                "idx_to_class": {str(i): cls for i, cls in enumerate(sorted_classes)},
                "classes": sorted_classes,
                "core_16_classes": config.CORE_16_CATEGORIES,
                "category_groups": config.CATEGORY_GROUPS,
                "animal_classes": config.ANIMAL_CATEGORIES,
                "environmental_classes": config.ENVIRONMENTAL_CATEGORIES,
                "display_metadata": config.CATEGORY_METADATA,
            }
        _CLASS_MAPPING = loaded
    return _CLASS_MAPPING


def load_thresholds_and_f1(
    thresholds_path: Path = config.CLASS_THRESHOLDS_PATH,
    metrics_path: Path = config.METRICS_PATH,
) -> Tuple[float, Dict[str, float], Dict[str, float], Optional[float]]:
    """Load calibrated detection thresholds and per-class F1 scores."""
    global _CLASS_THRESHOLDS, _METRICS_CACHE
    if _CLASS_THRESHOLDS is None:
        if thresholds_path.exists():
            try:
                _CLASS_THRESHOLDS = json.loads(thresholds_path.read_text(encoding="utf-8"))
            except Exception:
                _CLASS_THRESHOLDS = {}
        else:
            _CLASS_THRESHOLDS = {}

    if _METRICS_CACHE is None:
        if metrics_path.exists():
            try:
                _METRICS_CACHE = json.loads(metrics_path.read_text(encoding="utf-8"))
            except Exception:
                _METRICS_CACHE = {}
        else:
            _METRICS_CACHE = {}

    global_thresh = float(_CLASS_THRESHOLDS.get("global_threshold", config.DETECTION_THRESHOLD))
    per_class_thresh = {
        k: float(v) for k, v in _CLASS_THRESHOLDS.get("per_class_thresholds", {}).items()
    }

    # Prefer Fold 5 test F1 per class when available, otherwise Fold 4 validation F1
    f1_map: Dict[str, float] = {}
    val_f1 = _CLASS_THRESHOLDS.get("per_class_val_f1", {})
    for cls_name, score in val_f1.items():
        f1_map[cls_name] = round(float(score) * 100.0, 1)

    per_class_test = _METRICS_CACHE.get("per_class", {})
    for cls_name, info in per_class_test.items():
        if "f1_score" in info:
            f1_map[cls_name] = round(float(info["f1_score"]) * 100.0, 1)

    macro_f1_pct = None
    if "macro_f1" in _METRICS_CACHE:
        macro_f1_pct = round(float(_METRICS_CACHE["macro_f1"]) * 100.0, 2)
    elif "val_combined_macro_f1" in _CLASS_THRESHOLDS:
        macro_f1_pct = round(float(_CLASS_THRESHOLDS["val_combined_macro_f1"]) * 100.0, 2)

    return global_thresh, per_class_thresh, f1_map, macro_f1_pct


def save_prediction_to_history(record: Dict[str, Any], history_path: Path = config.PREDICTION_HISTORY_PATH) -> None:
    """Persist prediction metadata without raw audio bytes."""
    history = get_prediction_history(history_path)
    clean_record = {
        "timestamp": record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "source_name": record.get("source_name", "Unknown Source"),
        "predicted_class": record.get("predicted_class"),
        "predicted_label": record.get("predicted_label"),
        "predicted_icon": record.get("predicted_icon"),
        "confidence_percentage": record.get("confidence_percentage"),
        "predicted_class_f1_pct": record.get("predicted_class_f1_pct"),
        "match_status": record.get("match_status", "Exact Match"),
        "detected_count": len(record.get("detected_sounds", [])),
        "is_uncertain": record.get("is_uncertain", False),
        "inference_time_ms": record.get("inference_time_ms"),
        "compute_device": record.get("compute_device", "CPU"),
        "noise_mode": record.get("noise_mode", "auto"),
        "estimated_snr_db": record.get("environment_metrics", {}).get("estimated_snr_db"),
        "top_5": record.get("top_5", []),
    }
    history.insert(0, clean_record)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history[:100], f, indent=2)


def get_prediction_history(history_path: Path = config.PREDICTION_HISTORY_PATH) -> List[Dict[str, Any]]:
    """Retrieve saved prediction history list."""
    if history_path.exists():
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def clear_prediction_history(history_path: Path = config.PREDICTION_HISTORY_PATH) -> bool:
    """Clear all saved prediction history."""
    if history_path.exists():
        try:
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump([], f)
            return True
        except Exception:
            return False
    return True


def _decode_optional_noise_profile(
    noise_profile_audio: Optional[Union[str, Path, bytes, io.BytesIO, np.ndarray]],
) -> Optional[np.ndarray]:
    """Decode an optional ambient noise sample into a float32 waveform."""
    if noise_profile_audio is None:
        return None
    if isinstance(noise_profile_audio, np.ndarray):
        return np.asarray(noise_profile_audio, dtype=np.float32)
    try:
        prof_wave, _ = load_audio(noise_profile_audio, target_sr=config.SAMPLE_RATE)
        return prof_wave
    except Exception as exc:
        logger.warning(f"Could not decode noise profile audio: {exc}")
        return None


def get_calibrated_unknown_threshold(thresholds_path: Path = config.CLASS_THRESHOLDS_PATH) -> float:
    """Return calibrated unknown/uncertain probability threshold in [0, 1]."""
    global _CLASS_THRESHOLDS
    if _CLASS_THRESHOLDS is None:
        load_thresholds_and_f1(thresholds_path=thresholds_path)
    if _CLASS_THRESHOLDS and "unknown_threshold" in _CLASS_THRESHOLDS:
        return float(_CLASS_THRESHOLDS["unknown_threshold"])
    return float(config.LOW_CONFIDENCE_THRESHOLD / 100.0)


def _resolve_active_onnx_path(model_arch: str = "auto") -> Optional[Path]:
    """Resolve active ONNX model path with explicit YAMNet / MobileNet fallback selection."""
    req = (model_arch or "auto").lower()
    if req in ("mobilenet", "mobilenet_fallback", "mobilenet_v2_sed", "mobilenet_v2_sed_lite"):
        cand = config.MODELS_DIR / "mobilenet_sed.onnx"
        if cand.exists():
            return cand
    elif req in ("yamnet", "yamnet_sed", "yamnet_sed_finetuned", "yamnet_sed_frozen"):
        cand = config.MODELS_DIR / "yamnet_sed.onnx"
        if cand.exists():
            return cand
    if config.ONNX_MODEL_PATH.exists():
        return config.ONNX_MODEL_PATH
    for fallback in (config.MODELS_DIR / "yamnet_sed.onnx", config.MODELS_DIR / "mobilenet_sed.onnx"):
        if fallback.exists():
            return fallback
    return None


def _summarize_long_windows(
    long_probs: np.ndarray,
    long_windows: List[Dict[str, Any]],
    class_idx: int,
    min_prob: float = 0.25,
) -> Optional[str]:
    """Return active timestamp span for class_idx across full >5s overlapping windows."""
    if long_probs is None or len(long_probs) == 0 or class_idx >= long_probs.shape[1]:
        return None
    curve = long_probs[:, class_idx]
    peak = float(np.max(curve))
    if peak < min_prob:
        return None
    cutoff = max(min_prob, 0.55 * peak)
    active = [i for i, v in enumerate(curve) if float(v) >= cutoff]
    if not active:
        return None
    return f"{long_windows[active[0]]['start_sec']:.1f}s - {long_windows[active[-1]]['end_sec']:.1f}s"


def _summarize_class_time_windows(
    frame_probs: Optional[np.ndarray],
    class_idx: int,
    duration: float = config.DURATION,
) -> Optional[str]:
    """Summarize which seconds in the 5s clip activated a given class from frame_probs."""
    if frame_probs is None or frame_probs.ndim != 2 or class_idx >= frame_probs.shape[1]:
        return None
    curve = frame_probs[:, class_idx]
    peak = float(np.max(curve))
    if peak < 0.25:
        return None
    n_frames = len(curve)
    active = np.where(curve >= max(0.30, 0.55 * peak))[0]
    if len(active) == 0:
        return None
    start_s = round((active[0] / n_frames) * duration, 1)
    end_s = round(((active[-1] + 1) / n_frames) * duration, 1)
    return f"{start_s:.1f}s - {end_s:.1f}s"


def predict_sound(
    audio_source: Union[str, Path, bytes, io.BytesIO, np.ndarray],
    model: Optional[Any] = None,
    with_explanation: bool = True,
    source_name: str = "Audio Source",
    device: str = "auto",
    noise_mode: str = "auto",
    noise_profile_audio: Optional[Union[str, Path, bytes, io.BytesIO, np.ndarray]] = None,
    model_arch: str = "auto",
) -> Dict[str, Any]:
    """Perform end-to-end 51-class multi-label, noise-robust classification & full-duration analysis."""
    mapping_info = load_class_mapping()
    idx_to_class = {int(k): v for k, v in mapping_info["idx_to_class"].items()}
    global_thresh, per_class_thresh, f1_map, macro_f1_pct = load_thresholds_and_f1()
    unknown_thresh = get_calibrated_unknown_threshold()

    if isinstance(audio_source, np.ndarray):
        raw_audio = np.asarray(audio_source, dtype=np.float32)
        sr = config.SAMPLE_RATE
    else:
        raw_audio, sr = load_audio(audio_source, target_sr=config.SAMPLE_RATE)

    silent = is_audio_silent(raw_audio)
    noise_profile_wave = _decode_optional_noise_profile(noise_profile_audio)
    effective_mode = noise_mode if noise_mode in ("auto", "noisy", "clean") else "auto"

    # Detect active architecture (YAMNet 16kHz patches vs MobileNetV2 22.05kHz 3-ch spectrogram)
    active_onnx_path = None if model is not None else _resolve_active_onnx_path(model_arch)
    in_shape = None
    if model is not None:
        in_shape = getattr(model, "input_shape", None)
    elif active_onnx_path is not None:
        in_shape = get_onnx_input_shape(active_onnx_path, device="cpu")

    is_yamnet_arch = bool(
        in_shape is not None and len(in_shape) == 4 and tuple(in_shape[1:]) == (10, 96, 64)
    )
    active_arch_name = "YAMNet-SED (16 kHz AudioSet)" if is_yamnet_arch else "MobileNetV2-SED (22.05 kHz 3-ch)"
    # Keep thresholds consistent when explicit fallback architecture differs from primary config
    if _CLASS_THRESHOLDS and is_yamnet_arch != ("yamnet" in str(_CLASS_THRESHOLDS.get("active_architecture", "")).lower()):
        alt_key = "mobilenet_fallback" if not is_yamnet_arch else "yamnet_sed"
        alt_meta = (_CLASS_THRESHOLDS or {}).get("arch_calibrations", {}).get(alt_key)
        if alt_meta:
            global_thresh = float(alt_meta.get("global_threshold", global_thresh))
            per_class_thresh = {k: float(v) for k, v in alt_meta.get("per_class_thresholds", per_class_thresh).items()}
            unknown_thresh = float(alt_meta.get("unknown_threshold", unknown_thresh))
        else:
            global_thresh = config.DETECTION_THRESHOLD
            per_class_thresh = {}
            unknown_thresh = config.LOW_CONFIDENCE_THRESHOLD / 100.0

    def _ext_fn(wave_22k: np.ndarray) -> np.ndarray:
        if is_yamnet_arch:
            return extract_yamnet_patches(wave_22k, orig_sr=sr, num_patches=10)
        return extract_features(wave_22k, add_channel_dim=True)

    prep = prepare_audio_variants(
        raw_audio,
        sr=sr,
        noise_mode=effective_mode,
        noise_profile_audio=noise_profile_wave,
        is_silent=silent,
    )
    original_waveform = prep["raw_standardized"]
    audio_waveform = prep["primary_waveform"]
    env_metrics = prep["environment_metrics"]

    is_long_audio = bool(len(raw_audio) > config.TARGET_SAMPLES and not silent)
    long_windows: List[Dict[str, Any]] = []
    if is_long_audio:
        long_windows = extract_overlapping_long_windows(
            raw_audio, sr=sr, window_sec=config.DURATION, hop_sec=2.5, max_windows=24
        )

    audio_meta = {
        "sample_rate": sr,
        "original_duration_seconds": round(float(len(raw_audio) / sr), 2),
        "standardized_duration_seconds": round(float(len(audio_waveform) / sr), 2),
        "total_samples": len(audio_waveform),
        "is_silent": silent,
        "max_amplitude": round(float(np.max(np.abs(audio_waveform))) if len(audio_waveform) else 0.0, 4),
        "active_window_start_sec": env_metrics.get("active_window_start_sec", 0.0),
        "short_clip_tiled": env_metrics.get("short_clip_tiled", False),
        "windows_analyzed": len(long_windows) if is_long_audio else 1,
        "full_coverage_long_audio": is_long_audio,
        "coverage_end_sec": long_windows[-1]["end_sec"] if is_long_audio else round(float(len(raw_audio) / sr), 2),
        "model_architecture": active_arch_name,
    }

    original_mel_db = compute_mel_spectrogram(original_waveform)
    raw_mel_db = compute_mel_spectrogram(audio_waveform)
    feature_tensor = extract_features(audio_waveform, add_channel_dim=True)

    probabilities: Optional[np.ndarray] = None
    frame_probs: Optional[np.ndarray] = None
    long_probs: Optional[np.ndarray] = None
    inference_time_ms = 0.0
    compute_device = "CPU"
    segment_predictions: List[Dict[str, Any]] = []

    variant_tensors = np.stack([_ext_fn(v) for v in prep["variants"]], axis=0).astype(np.float32)
    weights = prep["weights"][:, np.newaxis]

    def _run_batch_unified(batch_arr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, str]:
        if model is None and active_onnx_path is not None and active_onnx_path.exists():
            try:
                p_b, f_b, lat, dev = run_sed_inference_batch(batch_arr, onnx_path=active_onnx_path, device=device)
                if p_b is not None:
                    return p_b, f_b, lat, dev
            except Exception as onnx_err:
                logger.warning(f"ONNX execution failed, trying TFLite/Keras fallback: {onnx_err}")

        if model is None and not is_yamnet_arch and config.TFLITE_MODEL_PATH.exists():
            t_p, t_lat, t_dev = run_tflite_inference_batch(batch_arr)
            if t_p is not None:
                return t_p, None, t_lat, t_dev

        k_model = model if model is not None else load_classification_model()
        t0 = time.perf_counter()
        k_out = k_model.predict(batch_arr, verbose=0)
        lat = round((time.perf_counter() - t0) * 1000, 2)
        if isinstance(k_out, (list, tuple)):
            return k_out[0], k_out[1], lat, "CPU (Keras / oneDNN)"
        return k_out, None, lat, "CPU (Keras / oneDNN)"

    probs_batch, frames_batch, inference_time_ms, compute_device = _run_batch_unified(variant_tensors)
    if probs_batch is not None:
        probabilities = np.sum(probs_batch * weights, axis=0)
        if frames_batch is not None:
            frame_probs = frames_batch[0]

    if is_long_audio and long_windows:
        win_batch = np.stack([_ext_fn(w["waveform"]) for w in long_windows], axis=0).astype(np.float32)
        w_probs, w_frames, w_lat, w_dev = _run_batch_unified(win_batch)
        inference_time_ms = round(inference_time_ms + w_lat, 2)
        if w_probs is not None:
            long_probs = np.clip(np.asarray(w_probs, dtype=np.float32), 0.0, 1.0)
            overall_rms = float(np.sqrt(np.mean(raw_audio ** 2))) + 1e-8
            for w_meta, wp in zip(long_windows, long_probs):
                top_i = int(np.argmax(wp))
                cls_n = idx_to_class[top_i]
                c_meta = config.CATEGORY_METADATA.get(cls_n, {})
                segment_predictions.append({
                    "start_sec": w_meta["start_sec"],
                    "end_sec": w_meta["end_sec"],
                    "time_range": w_meta["time_range"],
                    "category": cls_n,
                    "label": c_meta.get("label", cls_n),
                    "icon": c_meta.get("icon", "🔊"),
                    "confidence_percentage": round(float(wp[top_i]) * 100.0, 1),
                    "relative_energy": round(w_meta["rms"] / overall_rms, 2),
                    "probs": wp.astype(np.float32),
                })

            # Pick peak acoustic window so visuals/Grad-CAM reflect the strongest event even after 5s
            best_w_idx = int(np.argmax(np.max(long_probs, axis=1)))
            audio_waveform = long_windows[best_w_idx]["waveform"]
            audio_meta["active_window_start_sec"] = long_windows[best_w_idx]["start_sec"]
            raw_mel_db = compute_mel_spectrogram(audio_waveform)
            feature_tensor = extract_features(audio_waveform, add_channel_dim=True)
            if w_frames is not None:
                frame_probs = w_frames[best_w_idx]
    elif not silent:
        segment_predictions = scan_temporal_segments(
            audio_waveform,
            sr=sr,
            batch_infer_fn=lambda b: _run_batch_unified(b)[0],
            idx_to_class=idx_to_class,
            feature_extractor_fn=_ext_fn,
        )

    probabilities = np.clip(np.asarray(probabilities, dtype=np.float32), 0.0, 1.0)

    # Fuse variant predictions with multi-window / 2s segment peaks
    if long_probs is not None:
        win_max_probs = np.max(long_probs, axis=0)
        fused_probs = np.maximum(probabilities, win_max_probs)
    elif segment_predictions and not silent:
        seg_probs_matrix = np.stack([s["probs"] for s in segment_predictions], axis=0)
        seg_max_probs = np.max(seg_probs_matrix, axis=0)
        fused_probs = np.maximum(probabilities, 0.55 * probabilities + 0.45 * seg_max_probs)
    else:
        fused_probs = probabilities

    clean_segments = [{k: v for k, v in seg.items() if k != "probs"} for seg in segment_predictions]

    def _window_for_class(c_idx: int) -> Optional[str]:
        if is_long_audio and long_probs is not None:
            return _summarize_long_windows(long_probs, long_windows, c_idx)
        return _summarize_class_time_windows(frame_probs, c_idx)

    # Multi-label active sound detection using calibrated per-class thresholds
    detected_sounds: List[Dict[str, Any]] = []
    for idx, prob in enumerate(fused_probs):
        cls_name = idx_to_class[idx]
        cls_thresh = per_class_thresh.get(cls_name, global_thresh)
        if not silent and float(prob) >= cls_thresh:
            meta = config.CATEGORY_METADATA.get(cls_name, {})
            win_str = _window_for_class(idx)
            detected_sounds.append({
                "category": cls_name,
                "label": meta.get("label", cls_name),
                "group": meta.get("group", "Unknown"),
                "icon": meta.get("icon", "🔊"),
                "probability": round(float(prob), 4),
                "percentage": round(float(prob) * 100.0, 2),
                "threshold_pct": round(cls_thresh * 100.0, 1),
                "class_f1_pct": f1_map.get(cls_name),
                "active_time_window": win_str,
            })
    detected_sounds.sort(key=lambda d: d["probability"], reverse=True)

    predicted_idx = int(np.argmax(fused_probs))
    predicted_class = idx_to_class[predicted_idx]
    confidence_pct = round(float(fused_probs[predicted_idx]) * 100.0, 2)
    pred_class_f1 = f1_map.get(predicted_class)

    top5_indices = np.argsort(fused_probs)[::-1][:5]
    top_5 = []
    for idx in top5_indices:
        cls_name = idx_to_class[idx]
        meta = config.CATEGORY_METADATA.get(cls_name, {})
        top_5.append({
            "category": cls_name,
            "label": meta.get("label", cls_name),
            "group": meta.get("group", "Unknown"),
            "icon": meta.get("icon", "🔊"),
            "probability": round(float(fused_probs[idx]), 4),
            "percentage": round(float(fused_probs[idx]) * 100.0, 2),
            "class_f1_pct": f1_map.get(cls_name),
            "active_time_window": _window_for_class(int(idx)),
        })

    top_3_alternatives = top_5[1:4] if len(top_5) > 1 else []

    class_probs = {}
    for idx, prob in enumerate(fused_probs):
        cls_name = idx_to_class[idx]
        meta = config.CATEGORY_METADATA.get(cls_name, {})
        class_probs[cls_name] = {
            "category": cls_name,
            "label": meta.get("label", cls_name),
            "group": meta.get("group", "Unknown"),
            "icon": meta.get("icon", "🔊"),
            "probability": round(float(prob), 4),
            "percentage": round(float(prob) * 100.0, 2),
            "class_f1_pct": f1_map.get(cls_name),
        }

    pred_meta = config.CATEGORY_METADATA.get(predicted_class, {})
    pred_label = pred_meta.get("label", predicted_class)
    pred_group = pred_meta.get("group", "General")

    unk_cutoff_pct = round(unknown_thresh * 100.0, 1)
    is_background_noise = bool(silent or (len(detected_sounds) == 0 and confidence_pct < config.BACKGROUND_CONFIDENCE_CAP))
    is_uncertain = bool(silent or len(detected_sounds) == 0 or confidence_pct < unk_cutoff_pct)

    if silent:
        match_status = "Silent"
    elif is_background_noise:
        match_status = "Background Noise / Unmatched"
    elif is_uncertain:
        match_status = "Uncertain / Unknown Sound"
    elif len(detected_sounds) >= 2:
        match_status = "Multi-Label Match"
    else:
        match_status = "Exact Match"

    strong_segment = None
    if clean_segments:
        best_seg = max(
            clean_segments,
            key=lambda s: s["confidence_percentage"] * min(s["relative_energy"], 1.5),
        )
        if best_seg["confidence_percentage"] >= 35.0:
            strong_segment = best_seg

    f1_suffix = f" (Class F1: {pred_class_f1}%)" if pred_class_f1 is not None else ""
    if silent:
        interpretation = (
            "Silent or near-silent audio detected. Please check your microphone or record closer to the sound source."
        )
    elif match_status == "Uncertain / Unknown Sound" or is_background_noise:
        alt_str = (
            f" Next closest: {top_3_alternatives[0]['icon']} {top_3_alternatives[0]['label']} ({top_3_alternatives[0]['percentage']}%)"
            if top_3_alternatives
            else ""
        )
        seg_tip = (
            f" Strongest window [{strong_segment['time_range']}]: "
            f"{strong_segment['icon']} {strong_segment['label']} ({strong_segment['confidence_percentage']}%)."
            if strong_segment is not None
            else ""
        )
        interpretation = (
            f"Uncertain / Unknown Sound — peak score ({confidence_pct}%) fell below the calibrated unknown rejection "
            f"threshold ({unk_cutoff_pct}%). Closest acoustic match: {pred_meta.get('icon', '🔊')} "
            f"{pred_label} ({confidence_pct}%{f1_suffix}).{alt_str}.{seg_tip}"
        )
    elif len(detected_sounds) >= 2:
        hits_str = ", ".join(
            f"{d['icon']} {d['label']} ({d['percentage']}%"
            + (f", F1 {d['class_f1_pct']}%" if d.get("class_f1_pct") is not None else "")
            + (f" @ {d['active_time_window']}" if d.get("active_time_window") else "")
            + ")"
            for d in detected_sounds[:3]
        )
        interpretation = f"Simultaneous overlapping sounds detected: {hits_str}."
    elif confidence_pct >= 65.0:
        win_note = _window_for_class(predicted_idx)
        win_txt = f" Active during [{win_note}]." if win_note else ""
        interpretation = (
            f"Confident detection: {pred_label} ({pred_group}) at {confidence_pct}%{f1_suffix}.{win_txt} "
            f"Acoustic profile: {pred_meta.get('acoustic_profile', 'distinct spectral signature')}."
        )
    else:
        alt_str = (
            f", closest alternative {top_3_alternatives[0]['label']} ({top_3_alternatives[0]['percentage']}%)"
            if top_3_alternatives
            else ""
        )
        interpretation = f"Detected {pred_label} ({confidence_pct}%{f1_suffix}){alt_str}."

    out_of_domain_notice = (
        f"Trained across {len(idx_to_class)} sound classes (50 ESC-50 environmental classes + Human Talking) "
        f"using {active_arch_name}. Unknown sounds below the calibrated threshold ({unk_cutoff_pct}%) "
        "are flagged as Uncertain / Unknown Sound while displaying closest acoustic candidates."
    )

    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_name": source_name,
        "predicted_class": predicted_class,
        "predicted_label": pred_label,
        "predicted_group": pred_group,
        "predicted_icon": pred_meta.get("icon", "🔊"),
        "confidence_percentage": confidence_pct,
        "predicted_class_f1_pct": pred_class_f1,
        "overall_macro_f1_pct": macro_f1_pct,
        "detection_threshold_pct": round(per_class_thresh.get(predicted_class, global_thresh) * 100.0, 1),
        "calibrated_unknown_threshold_pct": unk_cutoff_pct,
        "match_status": match_status,
        "is_background_noise": is_background_noise,
        "detected_sounds": detected_sounds,
        "is_uncertain": is_uncertain,
        "uncertainty_message": (
            f"Uncertain / Unknown Sound ({confidence_pct}% < {unk_cutoff_pct}% threshold). Closest match: {pred_label}{f1_suffix}."
            if is_uncertain
            else None
        ),
        "interpretation": interpretation,
        "out_of_domain_notice": out_of_domain_notice,
        "top_5": top_5,
        "top5_predictions": top_5,
        "top_3_alternatives": top_3_alternatives,
        "probabilities": class_probs,
        "inference_time_ms": inference_time_ms,
        "compute_device": compute_device,
        "model_architecture": active_arch_name,
        "noise_mode": effective_mode,
        "environment_metrics": env_metrics,
        "segment_predictions": clean_segments,
        "frame_probs": frame_probs,
        "gpu_telemetry": get_gpu_telemetry(),
        "model_size_mb": get_model_size_mb(active_onnx_path) if active_onnx_path is not None else get_model_size_mb(),
        "audio_waveform": audio_waveform,
        "original_waveform": original_waveform,
        "raw_mel_db": raw_mel_db,
        "original_mel_db": original_mel_db,
        "normalized_mel": feature_tensor[:, :, 0],
        "pcen_mel": feature_tensor[:, :, 1],
        "delta_mel": feature_tensor[:, :, 2],
        "audio_metadata": audio_meta,
    }

    if with_explanation:
        try:
            xai_model = model
            if xai_model is None and active_onnx_path is None:
                xai_model = load_classification_model()
            heatmap = generate_gradcam_heatmap(
                model=xai_model,
                spectrogram=feature_tensor,
                class_index=predicted_idx,
                onnx_path=active_onnx_path,
                frame_probs=frame_probs,
            )
            explanation_info = analyze_explanation_regions(heatmap)
            result["gradcam_heatmap"] = heatmap
            result["explanation"] = explanation_info
        except Exception as xai_err:
            logger.warning(f"Grad-CAM explanation generation failed: {xai_err}")
            result["gradcam_heatmap"] = np.zeros_like(raw_mel_db)
            result["explanation"] = {
                "explanation_summary": "Explanation could not be generated for this input.",
                "influential_time_window": "N/A",
                "dominant_frequency_band": "N/A",
            }

    save_prediction_to_history(result)
    return result
