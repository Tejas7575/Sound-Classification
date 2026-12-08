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
from src.audio_enhancement import prepare_audio_variants, scan_temporal_segments
from src.explainability import analyze_explanation_regions, generate_gradcam_heatmap
from src.feature_extraction import compute_mel_spectrogram, extract_features
from src.gpu_utils import (
    get_gpu_telemetry,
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
) -> Dict[str, Any]:
    """Perform end-to-end 51-class multi-label, noise-robust classification & localization."""
    mapping_info = load_class_mapping()
    idx_to_class = {int(k): v for k, v in mapping_info["idx_to_class"].items()}
    global_thresh, per_class_thresh, f1_map, macro_f1_pct = load_thresholds_and_f1()

    if isinstance(audio_source, np.ndarray):
        raw_audio = np.asarray(audio_source, dtype=np.float32)
        sr = config.SAMPLE_RATE
    else:
        raw_audio, sr = load_audio(audio_source, target_sr=config.SAMPLE_RATE)

    silent = is_audio_silent(raw_audio)
    noise_profile_wave = _decode_optional_noise_profile(noise_profile_audio)

    effective_mode = noise_mode if noise_mode in ("auto", "noisy", "clean") else "auto"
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

    audio_meta = {
        "sample_rate": sr,
        "original_duration_seconds": round(float(len(raw_audio) / sr), 2),
        "standardized_duration_seconds": round(float(len(audio_waveform) / sr), 2),
        "total_samples": len(audio_waveform),
        "is_silent": silent,
        "max_amplitude": round(float(np.max(np.abs(audio_waveform))) if len(audio_waveform) else 0.0, 4),
        "active_window_start_sec": env_metrics.get("active_window_start_sec", 0.0),
        "short_clip_tiled": env_metrics.get("short_clip_tiled", False),
    }

    original_mel_db = compute_mel_spectrogram(original_waveform)
    raw_mel_db = compute_mel_spectrogram(audio_waveform)
    feature_tensor = extract_features(audio_waveform, add_channel_dim=True)
    batch_input = np.expand_dims(feature_tensor, axis=0)

    probabilities: Optional[np.ndarray] = None
    frame_probs: Optional[np.ndarray] = None
    inference_time_ms = 0.0
    compute_device = "CPU"
    segment_predictions: List[Dict[str, Any]] = []

    variant_tensors = np.stack(
        [extract_features(v, add_channel_dim=True) for v in prep["variants"]],
        axis=0,
    ).astype(np.float32)
    weights = prep["weights"][:, np.newaxis]

    # 1. Primary path: ONNX Runtime (DirectML GPU if available -> automatic CPU fallback)
    if model is None and config.ONNX_MODEL_PATH.exists():
        try:
            probs_batch, frames_batch, onnx_lat, onnx_dev = run_sed_inference_batch(
                variant_tensors, device=device
            )
            if probs_batch is not None:
                probabilities = np.sum(probs_batch * weights, axis=0)
                if frames_batch is not None:
                    frame_probs = frames_batch[0]
                inference_time_ms = onnx_lat
                compute_device = onnx_dev

                if not silent:
                    segment_predictions = scan_temporal_segments(
                        audio_waveform,
                        sr=sr,
                        batch_infer_fn=lambda batch: run_accelerated_inference_batch(batch, device=device)[0],
                        idx_to_class=idx_to_class,
                    )
        except Exception as onnx_err:
            logger.warning(f"ONNX execution failed, trying TFLite/Keras fallback: {onnx_err}")

    # 2. Offline Edge Fallback: TFLite Interpreter (zero-GPU, lightweight)
    if probabilities is None and model is None and config.TFLITE_MODEL_PATH.exists():
        tfl_probs, tfl_lat, tfl_dev = run_tflite_inference_batch(variant_tensors)
        if tfl_probs is not None:
            probabilities = np.sum(tfl_probs * weights, axis=0)
            inference_time_ms = tfl_lat
            compute_device = tfl_dev
            if not silent:
                segment_predictions = scan_temporal_segments(
                    audio_waveform,
                    sr=sr,
                    batch_infer_fn=lambda batch: run_tflite_inference_batch(batch)[0],
                    idx_to_class=idx_to_class,
                )

    # 3. Keras / CPU Fallback (or custom passed model)
    if probabilities is None:
        if model is None:
            model = load_classification_model()
        start_time = time.perf_counter()
        keras_batch = model.predict(variant_tensors, verbose=0)
        if isinstance(keras_batch, (list, tuple)):
            probs_batch, frames_batch = keras_batch[0], keras_batch[1]
            frame_probs = frames_batch[0]
        else:
            probs_batch = keras_batch
        probabilities = np.sum(probs_batch * weights, axis=0)
        inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        compute_device = "CPU (Keras / oneDNN)"
        if not silent:
            def _keras_seg_fn(b: np.ndarray) -> np.ndarray:
                out = model.predict(b, verbose=0)
                return out[0] if isinstance(out, (list, tuple)) else out

            segment_predictions = scan_temporal_segments(
                audio_waveform,
                sr=sr,
                batch_infer_fn=_keras_seg_fn,
                idx_to_class=idx_to_class,
            )

    probabilities = np.clip(np.asarray(probabilities, dtype=np.float32), 0.0, 1.0)

    # Fuse full-clip SED prediction with strongest 2s localized segments so short sounds
    # buried in the middle of long background noise are recovered cleanly
    if segment_predictions and not silent:
        seg_probs_matrix = np.stack([s["probs"] for s in segment_predictions], axis=0)
        seg_max_probs = np.max(seg_probs_matrix, axis=0)
        fused_probs = np.maximum(probabilities, 0.55 * probabilities + 0.45 * seg_max_probs)
    else:
        fused_probs = probabilities

    # Normalize segment dicts before exposing to callers/UI (keep JSON-safe clean summary)
    clean_segments = []
    for seg in segment_predictions:
        seg_clean = {k: v for k, v in seg.items() if k != "probs"}
        clean_segments.append(seg_clean)

    # Multi-label active sound detection using calibrated per-class thresholds
    detected_sounds: List[Dict[str, Any]] = []
    for idx, prob in enumerate(fused_probs):
        cls_name = idx_to_class[idx]
        cls_thresh = per_class_thresh.get(cls_name, global_thresh)
        if not silent and float(prob) >= cls_thresh:
            meta = config.CATEGORY_METADATA.get(cls_name, {})
            win_str = _summarize_class_time_windows(frame_probs, idx)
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

    # Top 5 Closest / Candidate Matches (always populated, even when unmatched or noisy)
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
            "active_time_window": _summarize_class_time_windows(frame_probs, int(idx)),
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

    is_background_noise = bool(silent or (len(detected_sounds) == 0 and confidence_pct < config.BACKGROUND_CONFIDENCE_CAP))
    is_uncertain = bool(silent or len(detected_sounds) == 0 or confidence_pct < config.LOW_CONFIDENCE_THRESHOLD)

    if silent:
        match_status = "Silent"
    elif len(detected_sounds) >= 2:
        match_status = "Multi-Label Match"
    elif len(detected_sounds) == 1 and not is_uncertain:
        match_status = "Exact Match"
    elif is_background_noise:
        match_status = "Background Noise / Unmatched"
    else:
        match_status = "Closest Acoustic Match"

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
    elif len(detected_sounds) >= 2:
        hits_str = ", ".join(
            f"{d['icon']} {d['label']} ({d['percentage']}%"
            + (f", F1 {d['class_f1_pct']}%" if d.get("class_f1_pct") is not None else "")
            + (f" @ {d['active_time_window']}" if d.get("active_time_window") else "")
            + ")"
            for d in detected_sounds[:3]
        )
        interpretation = f"Simultaneous overlapping sounds detected: {hits_str}."
    elif is_background_noise or len(detected_sounds) == 0:
        alt_str = (
            f" Next closest: {top_3_alternatives[0]['icon']} {top_3_alternatives[0]['label']} ({top_3_alternatives[0]['percentage']}%)"
            if top_3_alternatives
            else ""
        )
        seg_tip = (
            f" Strongest burst window [{strong_segment['time_range']}]: "
            f"{strong_segment['icon']} {strong_segment['label']} ({strong_segment['confidence_percentage']}%)."
            if strong_segment is not None
            else ""
        )
        interpretation = (
            f"Unmatched / Background Noise dominant — no category crossed the calibrated threshold "
            f"({round(global_thresh * 100, 1)}%). Closest acoustic match: {pred_meta.get('icon', '🔊')} "
            f"{pred_label} ({confidence_pct}%{f1_suffix}).{alt_str}.{seg_tip}"
        )
    elif confidence_pct >= 65.0:
        win_note = _summarize_class_time_windows(frame_probs, predicted_idx)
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
        interpretation = (
            f"Detected {pred_label} ({confidence_pct}%{f1_suffix}){alt_str}."
        )

    out_of_domain_notice = (
        f"Trained across {len(idx_to_class)} sound classes (50 ESC-50 environmental classes + Human Talking) with multi-label noise mixing. "
        "When an unfamiliar sound or pure background noise occurs, the system flags it and displays the closest acoustic matches with F1 scores."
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
        "match_status": match_status,
        "is_background_noise": is_background_noise,
        "detected_sounds": detected_sounds,
        "is_uncertain": is_uncertain,
        "uncertainty_message": (
            f"Low confidence or background noise ({confidence_pct}%). Closest match: {pred_label}{f1_suffix}."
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
        "noise_mode": effective_mode,
        "environment_metrics": env_metrics,
        "segment_predictions": clean_segments,
        "frame_probs": frame_probs,
        "gpu_telemetry": get_gpu_telemetry(),
        "model_size_mb": get_model_size_mb(),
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
            if xai_model is None and not config.ONNX_MODEL_PATH.exists():
                xai_model = load_classification_model()
            heatmap = generate_gradcam_heatmap(
                model=xai_model,
                spectrogram=feature_tensor,
                class_index=predicted_idx,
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
