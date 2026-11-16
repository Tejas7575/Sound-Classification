"""Prediction pipeline for 16-class Environmental Sound Intelligence."""

from datetime import datetime
import io
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
from tensorflow import keras

import config
from src.preprocessing import preprocess_audio
from src.feature_extraction import extract_features, compute_mel_spectrogram
from src.explainability import generate_gradcam_heatmap, analyze_explanation_regions
from src.gpu_utils import get_gpu_telemetry, is_directml_available, run_accelerated_inference

logger = logging.getLogger(__name__)

# Cache loaded model & mapping
_LOADED_MODEL: Optional[keras.Model] = None
_CLASS_MAPPING: Optional[Dict[str, Any]] = None


def get_model_size_mb(model_path: Path = config.BEST_MODEL_PATH) -> float:
    """Return size of saved model file in Megabytes (MB)."""
    if model_path.exists():
        return round(model_path.stat().st_size / (1024 * 1024), 2)
    return 0.0


def load_classification_model(model_path: Path = config.BEST_MODEL_PATH) -> keras.Model:
    """Load or return cached Keras model."""
    global _LOADED_MODEL
    if _LOADED_MODEL is None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}. Train model first!")
        logger.info(f"Loading trained 16-class CNN model from {model_path}...")
        _LOADED_MODEL = keras.models.load_model(str(model_path))
    return _LOADED_MODEL


def load_class_mapping(mapping_path: Path = config.CLASS_MAPPING_PATH) -> Dict[str, Any]:
    """Load class mapping JSON."""
    global _CLASS_MAPPING
    if _CLASS_MAPPING is None:
        if not mapping_path.exists():
            sorted_classes = sorted(config.TARGET_CATEGORIES)
            _CLASS_MAPPING = {
                "class_to_idx": {cls: i for i, cls in enumerate(sorted_classes)},
                "idx_to_class": {str(i): cls for i, cls in enumerate(sorted_classes)},
                "classes": sorted_classes,
                "animal_classes": config.ANIMAL_CATEGORIES,
                "environmental_classes": config.ENVIRONMENTAL_CATEGORIES,
                "display_metadata": config.CATEGORY_METADATA,
            }
        else:
            with open(mapping_path, "r") as f:
                _CLASS_MAPPING = json.load(f)
    return _CLASS_MAPPING


# Prediction History Utilities
def save_prediction_to_history(record: Dict[str, Any], history_path: Path = config.PREDICTION_HISTORY_PATH) -> None:
    """Persist prediction metadata (timestamp, label, confidence) without raw audio bytes."""
    history = get_prediction_history(history_path)
    # Exclude non-serializable objects (arrays, figures)
    clean_record = {
        "timestamp": record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "source_name": record.get("source_name", "Unknown Source"),
        "predicted_class": record.get("predicted_class"),
        "predicted_label": record.get("predicted_label"),
        "predicted_icon": record.get("predicted_icon"),
        "confidence_percentage": record.get("confidence_percentage"),
        "is_uncertain": record.get("is_uncertain", False),
        "inference_time_ms": record.get("inference_time_ms"),
        "compute_device": record.get("compute_device", "CPU"),
        "top_5": record.get("top_5", []),
    }
    history.insert(0, clean_record)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(history[:100], f, indent=2)  # retain last 100 entries


def get_prediction_history(history_path: Path = config.PREDICTION_HISTORY_PATH) -> List[Dict[str, Any]]:
    """Retrieve saved prediction history list."""
    if history_path.exists():
        try:
            with open(history_path, "r") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def clear_prediction_history(history_path: Path = config.PREDICTION_HISTORY_PATH) -> bool:
    """Clear all saved prediction history."""
    if history_path.exists():
        try:
            with open(history_path, "w") as f:
                json.dump([], f)
            return True
        except Exception:
            return False
    return True


def predict_sound(
    audio_source: Union[str, Path, bytes, io.BytesIO, np.ndarray],
    model: Optional[keras.Model] = None,
    with_explanation: bool = True,
    source_name: str = "Audio Source",
    device: str = "auto",
) -> Dict[str, Any]:
    """Perform end-to-end classification on audio input for 16 categories.

    Args:
        audio_source: File path, bytes, BytesIO buffer, or preprocessed waveform.
        model: Optional pre-loaded Keras model.
        with_explanation: Whether to compute Grad-CAM heatmap & explanations.
        source_name: Human-readable label describing the input.
        device: 'auto' (use RTX 3050 GPU if available), 'gpu' (DirectML), or 'cpu'.

    Returns:
        Structured prediction result dictionary with top 5 probabilities and XAI.
    """
    mapping_info = load_class_mapping()
    idx_to_class = {int(k): v for k, v in mapping_info["idx_to_class"].items()}

    # Preprocessing
    if isinstance(audio_source, np.ndarray):
        audio_waveform = audio_source
        audio_meta = {
            "sample_rate": config.SAMPLE_RATE,
            "original_duration_seconds": round(len(audio_waveform) / config.SAMPLE_RATE, 2),
            "standardized_duration_seconds": config.DURATION,
            "is_silent": False,
        }
    else:
        audio_waveform, audio_meta = preprocess_audio(audio_source)

    # Feature extraction (Spectrogram)
    raw_mel_db = compute_mel_spectrogram(audio_waveform)
    feature_tensor = extract_features(audio_waveform, add_channel_dim=True)
    batch_input = np.expand_dims(feature_tensor, axis=0)  # Shape: (1, 64, 216, 1)

    # Inference with device selection
    probabilities = None
    inference_time_ms = 0.0
    compute_device = "Intel Core i5 (CPU - oneDNN)"

    # Attempt GPU acceleration if requested
    if device in ("auto", "gpu"):
        try:
            gpu_probs, gpu_lat, gpu_dev = run_accelerated_inference(feature_tensor)
            if gpu_probs is not None:
                probabilities = gpu_probs
                inference_time_ms = gpu_lat
                compute_device = gpu_dev
        except Exception as gpu_err:
            logger.warning(f"GPU DirectML execution failed, falling back to CPU: {gpu_err}")

    # Fallback to Keras / CPU inference if GPU not used or failed
    if probabilities is None:
        if model is None:
            model = load_classification_model()
        start_time = time.perf_counter()
        probabilities = model.predict(batch_input, verbose=0)[0]
        inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)
        compute_device = "Intel Core i5 (CPU - oneDNN)"

    predicted_idx = int(np.argmax(probabilities))
    predicted_class = idx_to_class[predicted_idx]
    confidence_pct = round(float(probabilities[predicted_idx]) * 100, 2)

    # Top 5 Predictions
    top5_indices = np.argsort(probabilities)[::-1][:5]
    top_5 = []
    for idx in top5_indices:
        cls_name = idx_to_class[idx]
        meta = config.CATEGORY_METADATA.get(cls_name, {})
        top_5.append({
            "category": cls_name,
            "label": meta.get("label", cls_name),
            "group": meta.get("group", "Unknown"),
            "icon": meta.get("icon", "🔊"),
            "probability": round(float(probabilities[idx]), 4),
            "percentage": round(float(probabilities[idx]) * 100, 2),
        })

    # Top 3 Alternative Predictions (excluding the top prediction)
    top_3_alternatives = top_5[1:4] if len(top_5) > 1 else []

    # Full class probability breakdown
    class_probs = {}
    for idx, prob in enumerate(probabilities):
        cls_name = idx_to_class[idx]
        meta = config.CATEGORY_METADATA.get(cls_name, {})
        class_probs[cls_name] = {
            "category": cls_name,
            "label": meta.get("label", cls_name),
            "group": meta.get("group", "Unknown"),
            "icon": meta.get("icon", "🔊"),
            "probability": round(float(prob), 4),
            "percentage": round(float(prob) * 100, 2),
        }

    # Uncertainty check
    is_uncertain = confidence_pct < config.LOW_CONFIDENCE_THRESHOLD

    # Simple human interpretation of the result
    pred_meta = config.CATEGORY_METADATA.get(predicted_class, {})
    pred_label = pred_meta.get("label", predicted_class)
    pred_group = pred_meta.get("group", "General")
    pred_desc = pred_meta.get("desc", "")

    if audio_meta.get("is_silent"):
        interpretation = (
            "Silent or near-silent audio detected. The model cannot identify distinct acoustic patterns "
            "from silence. Please ensure your microphone is working and record closer to the sound source."
        )
        is_uncertain = True
    elif is_uncertain:
        alt_text = f" Closest candidate was {top_3_alternatives[0]['label']} ({top_3_alternatives[0]['percentage']}%)." if top_3_alternatives else ""
        interpretation = (
            f"Uncertain prediction: detected '{pred_label}' at only {confidence_pct}% confidence.{alt_text} "
            "Ambient background noise, quiet recording, or an unfamiliar sound outside the 16 supported classes may be present. "
            "Use the Retry button to record again."
        )
    elif confidence_pct >= 75.0:
        interpretation = (
            f"High confidence detection: {pred_label} ({pred_group}) identified with {confidence_pct}% certainty. "
            f"The acoustic spectrogram matches expected characteristics ({pred_meta.get('acoustic_profile', 'distinct acoustic cues')})."
        )
    else:
        alt_str = f", with {top_3_alternatives[0]['label']} ({top_3_alternatives[0]['percentage']}%) as the closest alternative" if top_3_alternatives else ""
        interpretation = (
            f"Moderate confidence detection: classified as {pred_label} ({confidence_pct}%){alt_str}."
        )

    out_of_domain_notice = (
        "Notice: The system is trained exclusively on 16 environmental sound categories. "
        "Unfamiliar sounds (human speech, music, arbitrary noises) will be mapped to the closest trained category."
    )

    # Model file size
    model_size_mb = get_model_size_mb()

    result = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_name": source_name,
        "predicted_class": predicted_class,
        "predicted_label": pred_label,
        "predicted_group": pred_group,
        "predicted_icon": pred_meta.get("icon", "🔊"),
        "confidence_percentage": confidence_pct,
        "is_uncertain": is_uncertain,
        "uncertainty_message": (
            f"Low confidence ({confidence_pct}% < {config.LOW_CONFIDENCE_THRESHOLD}%). "
            "Ambient noise, quiet recording, or overlapping sounds may be present."
            if is_uncertain else None
        ),
        "interpretation": interpretation,
        "out_of_domain_notice": out_of_domain_notice,
        "top_5": top_5,
        "top5_predictions": top_5,
        "top_3_alternatives": top_3_alternatives,
        "probabilities": class_probs,
        "inference_time_ms": inference_time_ms,
        "compute_device": compute_device,
        "gpu_telemetry": get_gpu_telemetry(),
        "model_size_mb": model_size_mb,
        "audio_waveform": audio_waveform,
        "raw_mel_db": raw_mel_db,
        "normalized_mel": feature_tensor[:, :, 0],
        "audio_metadata": audio_meta,
    }

    # Grad-CAM Explainability
    if with_explanation:
        try:
            if model is None:
                model = load_classification_model()
            heatmap = generate_gradcam_heatmap(
                model=model,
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

    # Automatically save non-sensitive metadata to history
    save_prediction_to_history(result)

    return result
