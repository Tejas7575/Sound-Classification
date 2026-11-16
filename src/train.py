"""Model training and multi-architecture comparison pipeline for 16-class Environmental Sound Intelligence.

Trains and evaluates 5 candidate edge architectures:
1. Baseline CNN
2. Improved SE-CNN (Residual Squeeze-and-Excitation CNN)
3. Depthwise Separable CNN
4. MobileNetV2 Spectrogram Adapter
5. Lightweight CRNN (Conv2D + Bidirectional GRU)

Features:
- Dual-domain augmentation (waveform time-shift/gain/noise + SpecAugment freq/time masking)
- Controlled fold split: Folds 1-3 for training, Fold 4 for validation, Fold 5 strictly for final testing
- Validation macro F1-score and accuracy comparison
- Edge latency and parameter footprint benchmarking
- Automatic selection and export of the best model to Keras and TFLite
"""

import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import tensorflow as tf
from tensorflow import keras

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.download_data import download_and_extract_esc50, validate_and_filter_dataset
from src.feature_extraction import extract_features
from src.model import MODEL_REGISTRY, build_lightweight_cnn
from src.preprocessing import load_audio, normalize_audio, preprocess_audio, standardize_duration
from src.tflite_utils import convert_model_to_tflite

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = config.RANDOM_SEED):
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def augment_waveform(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Apply waveform-domain augmentation: gain scaling, time shift, and subtle background noise.

    Args:
        y: 1D audio waveform of target length (110,250 samples).
        sr: Sample rate.

    Returns:
        Augmented and normalized waveform.
    """
    y_aug = y.copy()

    # 1. Random amplitude gain scaling (0.8x to 1.2x)
    gain = np.random.uniform(0.8, 1.2)
    y_aug = y_aug * gain

    # 2. Random time shift with zero padding (shifts up to ±6% of audio duration)
    max_shift = int(0.06 * len(y_aug))
    shift = np.random.randint(-max_shift, max_shift)
    if shift > 0:
        y_aug = np.pad(y_aug[:-shift], (shift, 0), mode="constant")
    elif shift < 0:
        y_aug = np.pad(y_aug[-shift:], (0, -shift), mode="constant")

    # 3. Subtle background Gaussian noise injection (25-35 dB SNR) with 50% probability
    if np.random.rand() > 0.5:
        p_sig = np.mean(y_aug ** 2)
        if p_sig > 1e-8:
            target_snr = np.random.uniform(25.0, 35.0)
            p_noise = p_sig / (10.0 ** (target_snr / 10.0))
            noise = np.random.normal(0, np.sqrt(p_noise), size=len(y_aug))
            y_aug = y_aug + noise

    # Peak normalize
    return normalize_audio(y_aug)


def augment_spectrogram(spec: np.ndarray) -> np.ndarray:
    """Apply SpecAugment (frequency and time masking) to 2D Mel-spectrogram tensor.

    spec shape: (64, 216, 1)
    """
    augmented = spec.copy()

    # 1. Frequency masking (1 to 2 stripes of width 2-8 Mel bins)
    num_f_masks = np.random.randint(1, 3)
    for _ in range(num_f_masks):
        f_len = np.random.randint(2, 9)
        f0 = np.random.randint(0, max(1, config.N_MELS - f_len))
        augmented[f0 : f0 + f_len, :, :] = 0.0

    # 2. Time masking (1 to 2 stripes of width 4-16 time frames)
    num_t_masks = np.random.randint(1, 3)
    for _ in range(num_t_masks):
        t_len = np.random.randint(4, 17)
        t0 = np.random.randint(0, max(1, config.TIME_STEPS - t_len))
        augmented[:, t0 : t0 + t_len, :] = 0.0

    return augmented


def load_dataset_split(
    df: pd.DataFrame,
    folds: list,
    augment: bool = False,
    augment_factor: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load and preprocess audio files for given folds with dual-domain augmentation."""
    split_df = df[df["fold"].isin(folds)].reset_index(drop=True)
    logger.info(f"Loading {len(split_df)} files for folds {folds} (augment={augment})...")

    X_list = []
    y_list = []

    for _, row in split_df.iterrows():
        audio_file = config.ESC50_AUDIO_DIR / row["filename"]
        try:
            waveform, _ = preprocess_audio(audio_file)
            class_idx = int(row["class_idx"])

            # 1. Clean feature
            clean_feat = extract_features(waveform, add_channel_dim=True)
            X_list.append(clean_feat)
            y_list.append(class_idx)

            # 2. Augmented copies (Training only)
            if augment:
                for aug_i in range(augment_factor):
                    # Waveform augmentation
                    aug_wave = augment_waveform(waveform)
                    aug_feat = extract_features(aug_wave, add_channel_dim=True)

                    # SpecAugment masking for 2 out of 3 copies
                    if aug_i > 0:
                        aug_feat = augment_spectrogram(aug_feat)

                    X_list.append(aug_feat)
                    y_list.append(class_idx)

        except Exception as e:
            logger.warning(f"Error processing {audio_file}: {e}")

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    logger.info(f"Folds {folds} loaded: X shape = {X.shape}, y shape = {y.shape}")
    return X, y


def train_single_architecture(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 40,
    batch_size: int = config.BATCH_SIZE,
) -> Dict[str, Any]:
    """Train a single candidate architecture and benchmark its validation performance."""
    logger.info(f"\n{'='*70}\n[TRAINING CANDIDATE] {model_name}\n{'='*70}")
    set_seed(config.RANDOM_SEED)

    builder = MODEL_REGISTRY[model_name]
    model = builder(
        input_shape=config.INPUT_SHAPE,
        num_classes=len(config.TARGET_CATEGORIES),
        learning_rate=config.LEARNING_RATE,
    )

    param_count = model.count_params()

    temp_save_path = config.MODELS_DIR / f"temp_{model_name}.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=12,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(temp_save_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )
    training_time_s = round(time.perf_counter() - t0, 2)

    # Load best checkpointed weights
    if temp_save_path.exists():
        model = keras.models.load_model(str(temp_save_path))
        model_size_mb = round(temp_save_path.stat().st_size / (1024 * 1024), 2)
    else:
        model_size_mb = round(param_count * 4 / (1024 * 1024), 2)

    # Compute validation metrics
    val_preds = model.predict(X_val, verbose=0)
    val_pred_labels = np.argmax(val_preds, axis=-1)

    val_acc = float(accuracy_score(y_val, val_pred_labels))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_val, val_pred_labels, average="macro", zero_division=0
    )

    # Measure CPU inference latency (average over 20 single-sample forward passes)
    dummy_input = np.expand_dims(X_val[0], axis=0)
    latencies = []
    for _ in range(20):
        t_start = time.perf_counter()
        _ = model.predict(dummy_input, verbose=0)
        latencies.append((time.perf_counter() - t_start) * 1000.0)
    avg_latency_ms = round(float(np.mean(latencies)), 2)

    result = {
        "model_name": model_name,
        "display_name": model_name.replace("_", " ").title(),
        "val_accuracy": round(val_acc, 4),
        "val_accuracy_pct": round(val_acc * 100, 2),
        "val_macro_precision": round(float(p_macro), 4),
        "val_macro_recall": round(float(r_macro), 4),
        "val_macro_f1": round(float(f1_macro), 4),
        "val_macro_f1_pct": round(float(f1_macro * 100), 2),
        "training_time_seconds": training_time_s,
        "param_count": param_count,
        "model_size_mb": model_size_mb,
        "avg_latency_ms": avg_latency_ms,
        "epochs_trained": len(history.history["loss"]),
        "history": {
            "accuracy": [float(x) for x in history.history["accuracy"]],
            "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
            "loss": [float(x) for x in history.history["loss"]],
            "val_loss": [float(x) for x in history.history["val_loss"]],
        },
        "model_instance": model,
        "temp_path": temp_save_path,
    }

    logger.info(
        f"Result for {model_name}: Val Acc = {val_acc*100:.2f}%, "
        f"Val F1 = {f1_macro*100:.2f}%, Latency = {avg_latency_ms:.1f}ms, "
        f"Params = {param_count:,}"
    )
    return result


def train_and_compare_models() -> Tuple[keras.Model, Dict[str, Any]]:
    """Execute complete multi-model training, benchmark on validation fold, and select the best."""
    set_seed(config.RANDOM_SEED)

    # 1. Dataset Verification
    download_and_extract_esc50()
    df = validate_and_filter_dataset()

    # 2. Load Shared Training and Validation Arrays
    logger.info("Extracting training features (Folds 1, 2, 3 with dual-domain augmentation)...")
    X_train, y_train = load_dataset_split(df, config.TRAIN_FOLDS, augment=True, augment_factor=3)

    # Shuffle training set
    perm = np.random.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    logger.info("Extracting validation features (Fold 4 - Strictly clean)...")
    X_val, y_val = load_dataset_split(df, config.VAL_FOLDS, augment=False)

    # 3. Train Candidate Models
    candidate_names = [
        "baseline_cnn",
        "improved_se_cnn",
        "separable_cnn",
        "mobilenet_v2_spec",
        "lightweight_crnn",
    ]

    all_results = []
    models_dict = {}

    for name in candidate_names:
        res = train_single_architecture(
            model_name=name,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=config.EPOCHS,
        )
        models_dict[name] = res["model_instance"]
        # Save temp copy info without model instance in JSON
        res_copy = {k: v for k, v in res.items() if k not in ["model_instance", "temp_path"]}
        all_results.append(res_copy)

    # 4. Rank Candidates by Validation Macro F1-Score (Primary Metric)
    all_results.sort(key=lambda r: (r["val_macro_f1"], r["val_accuracy"]), reverse=True)
    best_candidate_name = all_results[0]["model_name"]
    best_model = models_dict[best_candidate_name]

    logger.info("\n" + "=" * 80)
    logger.info("CANDIDATE MODEL COMPARISON SUMMARY (Validation Fold 4):")
    logger.info("=" * 80)
    for r in all_results:
        star = " ★ [BEST SELECTED]" if r["model_name"] == best_candidate_name else ""
        logger.info(
            f"{r['display_name']:<25} | Val Acc: {r['val_accuracy_pct']:6.2f}% | "
            f"Val Macro F1: {r['val_macro_f1_pct']:6.2f}% | "
            f"Params: {r['param_count']:>7,} | Latency: {r['avg_latency_ms']:5.1f}ms{star}"
        )
    logger.info("=" * 80)

    # 5. Save Winning Model to best_model.keras
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model.save(str(config.BEST_MODEL_PATH))
    logger.info(f"Selected best model ({best_candidate_name}) saved to {config.BEST_MODEL_PATH}")

    # Convert to TFLite
    try:
        convert_model_to_tflite(config.BEST_MODEL_PATH, config.TFLITE_MODEL_PATH)
        logger.info(f"TFLite model exported to {config.TFLITE_MODEL_PATH}")
    except Exception as e:
        logger.warning(f"TFLite conversion failed: {e}")

    # Convert to ONNX for GPU DirectML acceleration
    try:
        import tf2onnx
        best_loaded = keras.models.load_model(str(config.BEST_MODEL_PATH))
        spec = (tf.TensorSpec((None, config.N_MELS, config.TIME_STEPS, 1), tf.float32, name="spectrogram_input"),)
        tf2onnx.convert.from_keras(best_loaded, input_signature=spec, output_path=str(config.ONNX_MODEL_PATH))
        logger.info(f"ONNX GPU model exported to {config.ONNX_MODEL_PATH}")
    except Exception as e:
        logger.warning(f"ONNX GPU conversion failed: {e}")

    # 6. Save Model Comparison JSON
    comparison_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selection_criteria": "Highest Validation Macro F1-Score and overall edge reliability on Fold 4",
        "selected_best_model": best_candidate_name,
        "candidates": all_results,
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_file = config.RESULTS_DIR / "model_comparison.json"
    with open(comparison_file, "w") as f:
        json.dump(comparison_summary, f, indent=4)
    logger.info(f"Model comparison saved to {comparison_file}")

    # 7. Plot Training Curves for Selected Model
    winner_history = next(r["history"] for r in all_results if r["model_name"] == best_candidate_name)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(winner_history["accuracy"], label="Train Accuracy", color="#3498db", lw=2)
    ax1.plot(winner_history["val_accuracy"], label="Val Accuracy", color="#e74c3c", lw=2)
    ax1.set_title(f"Accuracy: {best_candidate_name.replace('_', ' ').title()}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(winner_history["loss"], label="Train Loss", color="#3498db", lw=2)
    ax2.plot(winner_history["val_loss"], label="Val Loss", color="#e74c3c", lw=2)
    ax2.set_title(f"Loss: {best_candidate_name.replace('_', ' ').title()}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(config.TRAINING_CURVES_PATH, dpi=200)
    plt.close()
    logger.info(f"Training curves saved to {config.TRAINING_CURVES_PATH}")

    # Clean up temporary keras files
    for name in candidate_names:
        tmp = config.MODELS_DIR / f"temp_{name}.keras"
        if tmp.exists():
            try:
                tmp.unlink()
            except Exception:
                pass

    return best_model, comparison_summary


def train_model() -> keras.Model:
    """Wrapper for backward compatibility."""
    model, _ = train_and_compare_models()
    return model


if __name__ == "__main__":
    train_and_compare_models()
