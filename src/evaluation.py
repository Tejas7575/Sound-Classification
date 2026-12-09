"""Comprehensive 51-class (ESC-50 + Human Talking), 16-class subset, multi-label, and noise-rejection evaluation (Fold 5)."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import config
from src.audio_pretrained import YAMNET_SAMPLE_RATE, YAMNET_TARGET_SAMPLES, extract_yamnet_patches
from src.download_data import resolve_audio_path, validate_and_filter_dataset
from src.feature_extraction import extract_features
from src.gpu_utils import get_onnx_input_shape, run_accelerated_inference_batch
from src.preprocessing import load_audio, normalize_audio, preprocess_audio, standardize_duration

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _predict_batch_offline(features: np.ndarray, model_path: Path) -> tuple[np.ndarray, float, str]:
    """Run offline inference via ONNX (CPU/GPU) with fallback to Keras."""
    if config.ONNX_MODEL_PATH.exists():
        probs, lat, dev = run_accelerated_inference_batch(features, device="cpu")
        if probs is not None:
            return probs, lat, dev

    from tensorflow import keras
    model = keras.models.load_model(str(model_path), compile=False)
    t0 = time.perf_counter()
    probs = model.predict(features, batch_size=32, verbose=0)
    lat = round((time.perf_counter() - t0) * 1000.0, 2)
    return probs, lat, "CPU (Keras)"


def _top_k_accuracy(y_true: np.ndarray, y_probs: np.ndarray, k: int) -> float:
    """Compute top-k classification accuracy."""
    topk = np.argsort(y_probs, axis=1)[:, -k:]
    hits = [int(t in row) for t, row in zip(y_true, topk)]
    return float(np.mean(hits))


def _detect_active_yamnet_onnx() -> bool:
    """Detect whether the active exported ONNX model expects 16 kHz YAMNet patches."""
    if not config.ONNX_MODEL_PATH.exists():
        return False
    shape = get_onnx_input_shape(config.ONNX_MODEL_PATH, device="cpu")
    return bool(shape and len(shape) >= 3 and tuple(shape[-3:]) == (10, 96, 64))


def evaluate_model(model_path: Path = config.BEST_MODEL_PATH) -> Dict[str, Any]:
    """Run full evaluation on the unseen Fold 5 test split across all target categories."""
    if not model_path.exists() and not config.ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"Neither {model_path} nor {config.ONNX_MODEL_PATH} exists. Train model first!")

    df = validate_and_filter_dataset()
    test_df = df[df["fold"].isin(config.TEST_FOLDS)].reset_index(drop=True)
    num_classes = len(config.TARGET_CATEGORIES)
    logger.info(f"Evaluating on {len(test_df)} unseen Fold 5 samples across {num_classes} classes...")

    unique_classes = sorted(config.TARGET_CATEGORIES)
    class_to_idx = {c: i for i, c in enumerate(unique_classes)}
    class_labels = [config.CATEGORY_METADATA.get(c, {}).get("label", c) for c in unique_classes]

    is_yamnet = _detect_active_yamnet_onnx()
    eval_sr = YAMNET_SAMPLE_RATE if is_yamnet else config.SAMPLE_RATE
    eval_samples = YAMNET_TARGET_SAMPLES if is_yamnet else config.TARGET_SAMPLES
    active_arch = "yamnet_sed" if is_yamnet else "mobilenet_v2_sed"

    def _feat_from_wave(wave: np.ndarray) -> np.ndarray:
        return extract_yamnet_patches(wave) if is_yamnet else extract_features(wave, add_channel_dim=True)

    waves: List[np.ndarray] = []
    features_list: List[np.ndarray] = []
    y_true_list: List[int] = []
    cat_list: List[str] = []

    for _, row in test_df.iterrows():
        audio_path = resolve_audio_path(row["filename"])
        if audio_path is None:
            raise FileNotFoundError(f"Test audio file missing: {row['filename']}")
        if is_yamnet:
            waveform = load_audio(audio_path, sr=eval_sr)
            waveform = normalize_audio(standardize_duration(waveform, target_samples=eval_samples))
        else:
            waveform, _ = preprocess_audio(audio_path)
        waves.append(waveform)
        features_list.append(_feat_from_wave(waveform))
        y_true_list.append(int(row["class_idx"]))
        cat_list.append(str(row["category"]))

    X_test = np.stack(features_list, axis=0).astype(np.float32)
    y_true = np.array(y_true_list, dtype=np.int32)

    # Measure single-sample ONNX CPU & GPU latency + batch predictions
    y_probs, _, eval_dev = _predict_batch_offline(X_test, model_path)
    y_pred = np.argmax(y_probs, axis=1)

    inference_times_ms = []
    for i in range(min(30, len(X_test))):
        _, dt_ms, _ = _predict_batch_offline(X_test[i : i + 1], model_path)
        inference_times_ms.append(dt_ms)
    avg_latency = float(np.mean(inference_times_ms))
    std_latency = float(np.std(inference_times_ms))

    # 1. Overall 50-class single-label metrics
    acc = float(accuracy_score(y_true, y_pred))
    top3_acc = _top_k_accuracy(y_true, y_probs, k=3)
    top5_acc = _top_k_accuracy(y_true, y_probs, k=5)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    p_per_class, r_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    report_str = classification_report(y_true, y_pred, target_names=class_labels, zero_division=0)
    conf_mat = confusion_matrix(y_true, y_pred)

    # 2. Core 16-class subset comparison (direct comparison vs baseline 79.69%)
    core_indices = [class_to_idx[c] for c in config.CORE_16_CATEGORIES]
    core_mask = np.isin(y_true, core_indices)
    core_y_true = y_true[core_mask]
    core_y_pred_50 = y_pred[core_mask]
    core_50way_acc = float(accuracy_score(core_y_true, core_y_pred_50))
    # 16-way restricted accuracy (argmax restricted to the 16 baseline classes)
    core_sub_probs = y_probs[core_mask][:, core_indices]
    core_sub_true = np.array([core_indices.index(int(t)) for t in core_y_true])
    core_sub_pred = np.argmax(core_sub_probs, axis=1)
    core_16way_acc = float(accuracy_score(core_sub_true, core_sub_pred))
    core_16way_f1 = float(f1_score(core_sub_true, core_sub_pred, average="macro", zero_division=0))

    # 3. Multi-label 2-sound overlap evaluation on unseen Fold 5
    rng = np.random.default_rng(config.RANDOM_SEED)
    n_test = len(waves)
    ov_features = []
    ov_targets = np.zeros((200, len(unique_classes)), dtype=np.int32)
    for k in range(200):
        i = (k * 2) % n_test
        j = (i + 73) % n_test
        while y_true[j] == y_true[i]:
            j = (j + 1) % n_test
        snr_ov = float(rng.uniform(-2.0, 5.0))
        p_i = float(np.mean(waves[i] ** 2)) + 1e-10
        p_j = float(np.mean(waves[j] ** 2)) + 1e-10
        sc = float(np.sqrt(p_i / (p_j * (10.0 ** (snr_ov / 10.0)))))
        ov_wave = normalize_audio((waves[i] + waves[j] * sc).astype(np.float32))
        ov_features.append(_feat_from_wave(ov_wave))
        ov_targets[k, y_true[i]] = 1
        ov_targets[k, y_true[j]] = 1

    ov_probs, _, _ = _predict_batch_offline(np.stack(ov_features, axis=0).astype(np.float32), model_path)
    threshold = config.DETECTION_THRESHOLD
    if config.CLASS_THRESHOLDS_PATH.exists():
        try:
            th_data = json.loads(config.CLASS_THRESHOLDS_PATH.read_text(encoding="utf-8"))
            threshold = float(th_data.get("global_threshold", threshold))
        except Exception:
            pass
    ov_preds_bin = (ov_probs >= threshold).astype(np.int32)
    ov_micro_f1 = float(f1_score(ov_targets, ov_preds_bin, average="micro", zero_division=0))
    ov_macro_f1 = float(f1_score(ov_targets, ov_preds_bin, average="macro", zero_division=0))
    both_in_top3 = float(
        np.mean([
            set(np.where(ov_targets[k] == 1)[0]).issubset(set(np.argsort(ov_probs[k])[-3:]))
            for k in range(200)
        ])
    )

    # 4. Pure background noise rejection test (50 synthetic noise clips)
    neg_features = []
    for n_i in range(50):
        white = rng.normal(0.0, 1.0, size=eval_samples).astype(np.float32)
        if n_i % 2 == 0:
            freqs = np.fft.rfftfreq(len(white), 1.0 / eval_sr)
            n_wave = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=len(white)).astype(np.float32)
        else:
            n_wave = white
        neg_features.append(_feat_from_wave(normalize_audio(n_wave)))
    neg_probs, _, _ = _predict_batch_offline(np.stack(neg_features, axis=0).astype(np.float32), model_path)
    noise_rejection_rate = float(np.mean(np.max(neg_probs, axis=1) < threshold))

    onnx_size_bytes = config.ONNX_MODEL_PATH.stat().st_size if config.ONNX_MODEL_PATH.exists() else (
        model_path.stat().st_size if model_path.exists() else 0
    )
    model_size_mb = round(onnx_size_bytes / (1024 * 1024), 2)
    model_size_kb = round(onnx_size_bytes / 1024, 1)

    # Save classification report
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"ENVIRONMENTAL SOUND INTELLIGENCE - {num_classes}-CLASS TEST EVALUATION REPORT\n")
        f.write(f"Evaluated on ESC-50 + Human Talking Test Split (Fold 5) - {len(test_df)} samples\n")
        f.write("=" * 75 + "\n\n")
        f.write(report_str)
        f.write("\n" + "=" * 75 + "\n")
        f.write(f"{num_classes}-Class Top-1 Accuracy:    {acc * 100:.2f}%\n")
        f.write(f"{num_classes}-Class Top-3 Accuracy:    {top3_acc * 100:.2f}%\n")
        f.write(f"{num_classes}-Class Top-5 Accuracy:    {top5_acc * 100:.2f}%\n")
        f.write(f"{num_classes}-Class Macro Precision:   {p_macro * 100:.2f}%\n")
        f.write(f"{num_classes}-Class Macro Recall:      {r_macro * 100:.2f}%\n")
        f.write(f"{num_classes}-Class Macro F1-Score:    {f1_macro * 100:.2f}%\n")
        f.write(f"Core 16-Class Acc (16-way): {core_16way_acc * 100:.2f}% ({num_classes}-way: {core_50way_acc * 100:.2f}%)\n")
        f.write(f"Core 16-Class Macro F1:     {core_16way_f1 * 100:.2f}%\n")
        f.write(f"Multi-Label Overlap MicroF1:{ov_micro_f1 * 100:.2f}% (Both-in-Top3: {both_in_top3 * 100:.2f}%)\n")
        f.write(f"Pure Noise Rejection Rate:  {noise_rejection_rate * 100:.2f}% (threshold={threshold})\n")
        f.write(f"Average ONNX CPU Latency:   {avg_latency:.2f} ms (+/- {std_latency:.2f} ms)\n")

    # Save Confusion Matrix
    plt.figure(figsize=(21, 18))
    sns.heatmap(
        conf_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar=True,
        annot_kws={"size": 7},
    )
    plt.title(f"{num_classes}-Class Confusion Matrix - Fold 5 Test Split", fontsize=16, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.xticks(rotation=65, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=180)
    plt.close()

    # Save Per-Class F1 Chart (horizontal sorted bar chart for clean readability)
    order = np.argsort(f1_per_class)
    plt.figure(figsize=(11, 14.5))
    y_pos = np.arange(len(unique_classes))
    colors = ["#2ecc71" if f1_per_class[i] >= 0.8 else ("#3498db" if f1_per_class[i] >= 0.6 else "#e67e22") for i in order]
    plt.barh(y_pos, f1_per_class[order] * 100, color=colors)
    plt.yticks(y_pos, [class_labels[i] for i in order], fontsize=8)
    plt.xlabel("F1-Score (%)", fontsize=11)
    plt.title(f"{num_classes}-Class Per-Category Test F1-Score (Fold 5)", fontsize=13, fontweight="bold")
    plt.xlim([0, 108])
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(config.PERFORMANCE_CHART_PATH, dpi=180)
    plt.close()

    per_class_metrics = {}
    for i, cls in enumerate(unique_classes):
        meta = config.CATEGORY_METADATA.get(cls, {})
        per_class_metrics[cls] = {
            "label": meta.get("label", cls),
            "group": meta.get("group", "Unknown"),
            "icon": meta.get("icon", "🔊"),
            "precision": round(float(p_per_class[i]), 4),
            "recall": round(float(r_per_class[i]), 4),
            "f1_score": round(float(f1_per_class[i]), 4),
            "f1_percentage": round(float(f1_per_class[i]) * 100.0, 1),
            "support": int(support[i]),
        }

    # Per-group summary across ESC-50's 5 acoustic domains
    group_summary = {}
    for grp, grp_cats in config.CATEGORY_GROUPS.items():
        grp_f1s = [per_class_metrics[c]["f1_score"] for c in grp_cats if c in per_class_metrics]
        group_summary[grp] = {
            "macro_f1": round(float(np.mean(grp_f1s)), 4),
            "macro_f1_percentage": round(float(np.mean(grp_f1s)) * 100.0, 2),
        }

    preserved: Dict[str, Any] = {}
    if config.METRICS_PATH.exists():
        try:
            existing = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
            for k in (
                "fold5_model_comparison",
                "noise_suites",
                "unknown_calibrated_threshold",
                "unknown_calibrated_far_pct",
                "unknown_calibrated_rejection_pct",
                "known_calibrated_mdr_pct",
                "unknown_default_far_pct",
                "unknown_default_rejection_pct",
                "unknown_test_count",
                "fallback_architecture",
            ):
                if k in existing:
                    preserved[k] = existing[k]
        except Exception:
            pass

    metrics_dict = {
        **preserved,
        "dataset": f"ESC-50 + Human Talking (Fold 5 Test Split - All {num_classes} Categories)",
        "active_architecture": active_arch,
        "num_test_samples": len(test_df),
        "total_classes": len(unique_classes),
        "accuracy": round(acc, 4),
        "accuracy_percentage": round(acc * 100, 2),
        "top3_accuracy_percentage": round(top3_acc * 100, 2),
        "top5_accuracy_percentage": round(top5_acc * 100, 2),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "macro_f1_percentage": round(float(f1_macro) * 100, 2),
        "weighted_f1": round(float(f1_weighted), 4),
        "core_16_accuracy_percentage": round(core_16way_acc * 100, 2),
        "core_16_50way_accuracy_percentage": round(core_50way_acc * 100, 2),
        "core_16_macro_f1_percentage": round(core_16way_f1 * 100, 2),
        "multilabel_overlap_micro_f1_pct": round(ov_micro_f1 * 100, 2),
        "multilabel_overlap_macro_f1_pct": round(ov_macro_f1 * 100, 2),
        "multilabel_both_in_top3_pct": round(both_in_top3 * 100, 2),
        "pure_noise_rejection_pct": round(noise_rejection_rate * 100, 2),
        "detection_threshold": threshold,
        "avg_inference_latency_ms": round(avg_latency, 2),
        "std_inference_latency_ms": round(std_latency, 2),
        "inference_device": eval_dev,
        "model_size_mb": model_size_mb,
        "model_size_kb": model_size_kb,
        "group_summary": group_summary,
        "per_class": per_class_metrics,
        "confusion_matrix": conf_mat.tolist(),
        "classes": unique_classes,
    }

    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)

    logger.info(
        f"Fold 5 Complete -> {num_classes}-Class Acc: {acc*100:.2f}% (Top-3: {top3_acc*100:.2f}%), "
        f"Macro F1: {f1_macro*100:.2f}% | Core-16 Acc: {core_16way_acc*100:.2f}% | "
        f"Multi-Label Micro-F1: {ov_micro_f1*100:.2f}% | Noise Rejection: {noise_rejection_rate*100:.1f}%"
    )
    return metrics_dict


if __name__ == "__main__":
    evaluate_model()
