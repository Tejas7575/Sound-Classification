"""Evaluation module for 16-class Environmental Sound Intelligence."""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, accuracy_score
import tensorflow as tf
from tensorflow import keras

import config
from src.download_data import validate_and_filter_dataset
from src.feature_extraction import extract_features
from src.preprocessing import preprocess_audio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(model_path: Path = config.BEST_MODEL_PATH) -> Dict[str, Any]:
    """Run full evaluation on the independent test dataset (Fold 5) across 16 categories."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Train model first!")

    logger.info(f"Loading model from {model_path} for 16-class test evaluation...")
    model = keras.models.load_model(str(model_path))

    # Load dataset metadata
    df = validate_and_filter_dataset()
    test_df = df[df["fold"].isin(config.TEST_FOLDS)].reset_index(drop=True)
    logger.info(f"Loaded {len(test_df)} test samples from fold(s) {config.TEST_FOLDS}")

    unique_classes = sorted(config.TARGET_CATEGORIES)
    class_labels = [config.CATEGORY_METADATA.get(c, {}).get("label", c) for c in unique_classes]

    y_true = []
    y_pred = []
    y_probs = []
    inference_times_ms = []

    for idx, row in test_df.iterrows():
        audio_path = config.ESC50_AUDIO_DIR / row["filename"]
        waveform, _ = preprocess_audio(audio_path)
        feature = extract_features(waveform, add_channel_dim=True)
        batch = np.expand_dims(feature, axis=0)

        t0 = time.perf_counter()
        prob = model.predict(batch, verbose=0)[0]
        dt = (time.perf_counter() - t0) * 1000.0

        inference_times_ms.append(dt)
        y_true.append(int(row["class_idx"]))
        y_pred.append(int(np.argmax(prob)))
        y_probs.append(prob.tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Compute Metrics
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    p_per_class, r_per_class, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    report_str = classification_report(y_true, y_pred, target_names=class_labels, zero_division=0)
    conf_mat = confusion_matrix(y_true, y_pred)

    avg_latency = float(np.mean(inference_times_ms))
    std_latency = float(np.std(inference_times_ms))
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    model_size_kb = round(model_path.stat().st_size / 1024, 1)

    # Save Classification Report text
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.CLASSIFICATION_REPORT_PATH, "w") as f:
        f.write("ENVIRONMENTAL SOUND INTELLIGENCE - 16-CLASS TEST EVALUATION REPORT\n")
        f.write(f"Evaluated on ESC-50 Test Split (Fold 5) - {len(test_df)} samples\n")
        f.write("=" * 70 + "\n\n")
        f.write(report_str)
        f.write("\n" + "=" * 70 + "\n")
        f.write(f"Overall Accuracy:       {acc * 100:.2f}%\n")
        f.write(f"Macro Precision:        {p_macro * 100:.2f}%\n")
        f.write(f"Macro Recall:           {r_macro * 100:.2f}%\n")
        f.write(f"Macro F1-Score:         {f1_macro * 100:.2f}%\n")
        f.write(f"Average Inference Time: {avg_latency:.2f} ms (+/- {std_latency:.2f} ms)\n")
        f.write(f"Model File Size:        {model_size_mb} MB ({model_size_kb} KB)\n")

    # Plot Confusion Matrix (16x16)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        conf_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar=True,
    )
    plt.title("16-Class Confusion Matrix - Test Fold 5", fontsize=14, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.ylabel("True Label", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(config.CONFUSION_MATRIX_PATH, dpi=200)
    plt.close()

    # Plot Per-Class Performance Comparison Chart
    x = np.arange(len(unique_classes))
    width = 0.28

    plt.figure(figsize=(14, 6))
    plt.bar(x - width, p_per_class * 100, width, label="Precision", color="#3498db")
    plt.bar(x, r_per_class * 100, width, label="Recall", color="#2ecc71")
    plt.bar(x + width, f1_per_class * 100, width, label="F1-Score", color="#e67e22")

    plt.ylabel("Score (%)", fontsize=11)
    plt.title("16-Class Per-Category Performance Metrics (Test Set)", fontsize=13, fontweight="bold")
    plt.xticks(x, class_labels, rotation=45, ha="right", fontsize=9)
    plt.ylim([0, 105])
    plt.legend(loc="lower right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(config.PERFORMANCE_CHART_PATH, dpi=200)
    plt.close()

    # Per-class summary dict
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
            "support": int(support[i]),
        }

    metrics_dict = {
        "dataset": "ESC-50 (Fold 5 Test Split)",
        "num_test_samples": len(test_df),
        "total_classes": len(unique_classes),
        "accuracy": round(acc, 4),
        "accuracy_percentage": round(acc * 100, 2),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "avg_inference_latency_ms": round(avg_latency, 2),
        "std_inference_latency_ms": round(std_latency, 2),
        "model_size_mb": model_size_mb,
        "model_size_kb": model_size_kb,
        "per_class": per_class_metrics,
        "confusion_matrix": conf_mat.tolist(),
        "classes": unique_classes,
    }

    with open(config.METRICS_PATH, "w") as f:
        json.dump(metrics_dict, f, indent=4)

    logger.info("Evaluation complete:")
    logger.info(f"Accuracy: {acc*100:.2f}%, Macro F1: {f1_macro*100:.2f}%, Latency: {avg_latency:.2f}ms")
    return metrics_dict


if __name__ == "__main__":
    evaluate_model()
