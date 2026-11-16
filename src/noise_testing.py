"""Background Noise Robustness Experiment (Research Requirement 7).

Applies controlled synthetic Gaussian noise at specified SNRs (Clean, 20 dB, 10 dB, 5 dB)
to benchmark model performance degradation across 16 acoustic classes.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from tensorflow import keras

import config
from src.feature_extraction import extract_features
from src.preprocessing import normalize_audio, preprocess_audio

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def add_gaussian_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
    """Add Gaussian white noise to an audio waveform at a target SNR (in dB).

    Formula:
        SNR_dB = 10 * log10(P_signal / P_noise)
        P_noise = P_signal / 10^(SNR_dB / 10)
    """
    signal_power = np.mean(np.square(audio))
    if signal_power < 1e-10:
        return audio

    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0, np.sqrt(noise_power), size=len(audio))

    noisy_audio = audio + noise
    return normalize_audio(noisy_audio)


def evaluate_noise_robustness(
    model_path: Path = config.BEST_MODEL_PATH,
    snr_levels: List[float] = [float("inf"), 20.0, 10.0, 5.0],
) -> Dict[str, Any]:
    """Benchmark test dataset across SNR conditions (Clean, 20dB, 10dB, 5dB) and plot curves."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}.")

    logger.info("Running 16-class noise robustness benchmarking...")
    from src.download_data import validate_and_filter_dataset

    model = keras.models.load_model(str(model_path))
    df = validate_and_filter_dataset()
    test_df = df[df["fold"].isin(config.TEST_FOLDS)].reset_index(drop=True)

    results = []

    for snr in snr_levels:
        y_true = []
        y_pred = []

        is_clean = snr == float("inf")
        snr_label = "Clean (No Noise)" if is_clean else f"{int(snr)} dB SNR"

        for _, row in test_df.iterrows():
            audio_path = config.ESC50_AUDIO_DIR / row["filename"]
            waveform, _ = preprocess_audio(audio_path)

            if not is_clean:
                noisy_waveform = add_gaussian_noise(waveform, snr_db=snr)
            else:
                noisy_waveform = waveform

            features = extract_features(noisy_waveform, add_channel_dim=True)
            batch = np.expand_dims(features, axis=0)
            preds = model.predict(batch, verbose=0)[0]

            y_true.append(int(row["class_idx"]))
            y_pred.append(int(np.argmax(preds)))

        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        results.append({
            "snr_db": "Clean" if is_clean else float(snr),
            "label": snr_label,
            "accuracy": round(acc, 4),
            "accuracy_percentage": round(acc * 100, 2),
            "macro_f1": round(f1, 4),
            "macro_f1_percentage": round(f1 * 100, 2),
        })
        logger.info(f"SNR: {snr_label:18s} | Accuracy: {acc*100:6.2f}% | Macro F1: {f1*100:6.2f}%")

    # Plot Noise Degradation Chart
    plot_labels = [r["label"] for r in results]
    accuracies = [r["accuracy_percentage"] for r in results]
    f1_scores = [r["macro_f1_percentage"] for r in results]

    plt.figure(figsize=(9, 5))
    x = np.arange(len(plot_labels))
    plt.plot(x, accuracies, marker="o", color="#2980b9", lw=2.5, markersize=8, label="Test Accuracy (%)")
    plt.plot(x, f1_scores, marker="s", color="#e74c3c", lw=2.5, markersize=8, label="Macro F1-Score (%)")

    plt.fill_between(x, accuracies, alpha=0.15, color="#2980b9")

    for i, (acc_val, f1_val) in enumerate(zip(accuracies, f1_scores)):
        plt.annotate(f"{acc_val:.1f}%", (i, acc_val), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold")

    plt.title("16-Class Model Robustness Under Decreasing SNR", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Acoustic Noise Condition", fontsize=11)
    plt.ylabel("Performance (%)", fontsize=11)
    plt.xticks(x, plot_labels, fontsize=10)
    plt.ylim([0, 110])
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(config.NOISE_COMPARISON_PATH, dpi=200)
    plt.close()
    logger.info(f"Noise comparison chart saved to {config.NOISE_COMPARISON_PATH}")

    # Save JSON summary
    noise_summary = {
        "description": "Controlled synthetic Gaussian noise injection across 16 classes (Test Fold 5, 128 samples)",
        "results": results,
    }
    with open(config.NOISE_METRICS_PATH, "w") as f:
        json.dump(noise_summary, f, indent=4)

    return noise_summary


if __name__ == "__main__":
    evaluate_noise_robustness()
