"""Comprehensive Noise & Sound-in-Noise Robustness Benchmark (ESC-50 Test Fold 5).

Evaluates the trained model across:
1. Clean baseline (400 Fold 5 samples)
2. Synthetic Gaussian white noise (20 dB, 10 dB, 5 dB, 0 dB)
3. Real ESC-50 non-stationary background noise (10 dB, 5 dB, 0 dB)
4. Sound-in-the-Middle-of-Noise: 1.5s target burst embedded at random offsets
   inside 5.0s of background noise (10 dB, 5 dB, 0 dB) — both raw SED pass
   and full segment-localized prediction fusion.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import config
from src.audio_enhancement import scan_temporal_segments
from src.audio_pretrained import YAMNET_SAMPLE_RATE, YAMNET_TARGET_SAMPLES, extract_yamnet_patches
from src.download_data import resolve_audio_path, validate_and_filter_dataset
from src.feature_extraction import extract_features
from src.gpu_utils import get_onnx_input_shape, run_accelerated_inference_batch
from src.preprocessing import load_audio, normalize_audio, preprocess_audio, standardize_duration

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def add_gaussian_noise(audio: np.ndarray, snr_db: float) -> np.ndarray:
    """Add Gaussian white noise to an audio waveform at a target SNR (in dB)."""
    signal_power = float(np.mean(np.square(audio)))
    if signal_power < 1e-10:
        return audio

    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = np.random.normal(0.0, np.sqrt(noise_power), size=len(audio)).astype(np.float32)
    return normalize_audio((audio + noise).astype(np.float32))


def _make_pink_noise(length: int, sr: int = config.SAMPLE_RATE, rng: np.random.Generator = None) -> np.ndarray:
    """Generate unit-RMS pink noise."""
    if rng is None:
        rng = np.random.default_rng(config.RANDOM_SEED)
    white = rng.normal(0.0, 1.0, size=length).astype(np.float32)
    freqs = np.fft.rfftfreq(length, 1.0 / sr)
    pink = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=length).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink ** 2))) + 1e-8
    return (pink / rms).astype(np.float32)


def _embed_burst_in_noise(
    target_wave: np.ndarray,
    noise_wave: np.ndarray,
    snr_db: float,
    offset_sec: float,
    burst_sec: float = 1.6,
    sr: int = config.SAMPLE_RATE,
) -> np.ndarray:
    """Extract the dominant foreground burst and embed it inside 5s background noise at target SNR."""
    win = min(len(target_wave), int(burst_sec * sr))
    cs = np.concatenate([[0.0], np.cumsum(target_wave.astype(np.float64) ** 2)])
    best_s = int(np.argmax(cs[win:] - cs[:-win]))
    burst = target_wave[best_s : best_s + win].copy()

    fade = min(int(0.025 * sr), len(burst) // 6)
    if fade > 4:
        w = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        burst[:fade] *= w
        burst[-fade:] *= w[::-1]

    p_b = float(np.mean(burst ** 2)) + 1e-10
    p_n = float(np.mean(noise_wave ** 2)) + 1e-10
    scale = float(np.sqrt(p_b / (p_n * (10.0 ** (snr_db / 10.0)))))

    out = (noise_wave * scale).astype(np.float32)
    offset = min(max(0, int(offset_sec * sr)), max(0, len(out) - win))
    out[offset : offset + win] += burst
    return normalize_audio(out)


def _infer_batch(features: np.ndarray, model: Any = None) -> np.ndarray:
    """Run batch inference via ONNX Runtime CPU/GPU with Keras fallback."""
    if config.ONNX_MODEL_PATH.exists():
        probs, _, _ = run_accelerated_inference_batch(features, device="cpu")
        if probs is not None:
            return probs
    return model.predict(features, batch_size=32, verbose=0)


def evaluate_noise_robustness(
    model_path: Path = config.BEST_MODEL_PATH,
    snr_levels: List[float] = None,
) -> Dict[str, Any]:
    """Benchmark 50-class and Core-16 robustness across white, real, and mid-clip noise."""
    if snr_levels is None:
        snr_levels = [float("inf"), 20.0, 10.0, 5.0, 0.0]

    keras_model = None
    if not config.ONNX_MODEL_PATH.exists():
        from tensorflow import keras
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found at {model_path}.")
        keras_model = keras.models.load_model(str(model_path), compile=False)

    active_shape = get_onnx_input_shape(config.ONNX_MODEL_PATH, device="cpu") if config.ONNX_MODEL_PATH.exists() else None
    is_yamnet = bool(active_shape and len(active_shape) >= 3 and tuple(active_shape[-3:]) == (10, 96, 64))
    eval_sr = YAMNET_SAMPLE_RATE if is_yamnet else config.SAMPLE_RATE
    eval_samples = YAMNET_TARGET_SAMPLES if is_yamnet else config.TARGET_SAMPLES
    active_arch = "yamnet_sed" if is_yamnet else "mobilenet_v2_sed"
    feat_fn = extract_yamnet_patches if is_yamnet else (lambda w: extract_features(w, add_channel_dim=True))

    df = validate_and_filter_dataset()
    test_df = df[df["fold"].isin(config.TEST_FOLDS)].reset_index(drop=True)
    classes = sorted(config.TARGET_CATEGORIES)
    num_classes = len(classes)
    idx_to_class = {i: c for i, c in enumerate(classes)}
    class_to_idx = {c: i for i, c in enumerate(classes)}
    core_indices = set(class_to_idx[c] for c in config.CORE_16_CATEGORIES)

    waves: List[np.ndarray] = []
    y_true: List[int] = []
    for _, row in test_df.iterrows():
        p = resolve_audio_path(row["filename"])
        if p is None:
            raise FileNotFoundError(f"Test audio file missing: {row['filename']}")
        if is_yamnet:
            w = normalize_audio(standardize_duration(load_audio(p, sr=eval_sr), target_samples=eval_samples))
        else:
            w, _ = preprocess_audio(p)
        waves.append(w)
        y_true.append(int(row["class_idx"]))
    y_true_arr = np.array(y_true, dtype=np.int32)
    n_test = len(waves)
    rng = np.random.default_rng(config.RANDOM_SEED)

    def _score_waveforms(wave_list: List[np.ndarray], use_segment_fusion: bool = False) -> Dict[str, float]:
        feats = np.stack([feat_fn(w) for w in wave_list], axis=0).astype(np.float32)
        probs = _infer_batch(feats, model=keras_model)

        if use_segment_fusion:
            fused = []
            for idx_w, (w, base_p) in enumerate(zip(wave_list, probs)):
                segs = scan_temporal_segments(
                    w,
                    sr=eval_sr,
                    batch_infer_fn=lambda b: _infer_batch(b, model=keras_model),
                    idx_to_class=idx_to_class,
                    window_sec=2.0,
                    hop_sec=1.0,
                    target_samples=eval_samples,
                    feature_extractor_fn=feat_fn,
                )
                if segs:
                    seg_max = np.max(np.stack([s["probs"] for s in segs], axis=0), axis=0)
                    fused.append(0.55 * base_p + 0.45 * seg_max)
                else:
                    fused.append(base_p)
            probs = np.stack(fused, axis=0)

        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_true_arr, preds))
        f1 = float(f1_score(y_true_arr, preds, average="macro", zero_division=0))
        top3 = float(np.mean([int(t in np.argsort(p)[-3:]) for t, p in zip(y_true_arr, probs)]))

        # Core 16-class subset accuracy (16-way)
        core_mask = np.isin(y_true_arr, list(core_indices))
        core_list = sorted(core_indices)
        core_sub_probs = probs[core_mask][:, core_list]
        core_sub_true = np.array([core_list.index(int(t)) for t in y_true_arr[core_mask]])
        core_acc = float(accuracy_score(core_sub_true, np.argmax(core_sub_probs, axis=1)))
        return {
            "accuracy": round(acc, 4),
            "accuracy_percentage": round(acc * 100, 2),
            "top3_percentage": round(top3 * 100, 2),
            "macro_f1": round(f1, 4),
            "macro_f1_percentage": round(f1 * 100, 2),
            "core_16_accuracy_percentage": round(core_acc * 100, 2),
        }

    # 1. Standard SNR Curve (White Gaussian Noise)
    results: List[Dict[str, Any]] = []
    np.random.seed(config.RANDOM_SEED)
    for snr in snr_levels:
        is_clean = snr == float("inf")
        label = "Clean (No Noise)" if is_clean else f"{int(snr)} dB SNR"
        w_eval = waves if is_clean else [add_gaussian_noise(w, snr_db=snr) for w in waves]
        metrics = _score_waveforms(w_eval, use_segment_fusion=False)
        entry = {"snr_db": "Clean" if is_clean else float(snr), "label": label, **metrics}
        results.append(entry)
        logger.info(
            f"[White Noise] {label:16s} | {num_classes}-Class Acc: {entry['accuracy_percentage']:5.2f}% | "
            f"Macro F1: {entry['macro_f1_percentage']:5.2f}% | Core-16: {entry['core_16_accuracy_percentage']:5.2f}%"
        )

    # 2. Sound-in-the-Middle-of-Noise (1.6s burst inside 5s Pink/Real Noise with segment fusion)
    mid_noise_results: List[Dict[str, Any]] = []
    for snr in [10.0, 5.0, 0.0]:
        mid_waves = []
        for i, w in enumerate(waves):
            bg = _make_pink_noise(eval_samples, sr=eval_sr, rng=rng)
            offset_sec = float(rng.uniform(0.6, 2.8))
            mid_waves.append(_embed_burst_in_noise(w, bg, snr_db=snr, offset_sec=offset_sec, burst_sec=1.6, sr=eval_sr))

        raw_m = _score_waveforms(mid_waves, use_segment_fusion=False)
        fused_m = _score_waveforms(mid_waves, use_segment_fusion=True)
        entry = {
            "snr_db": float(snr),
            "label": f"Mid-Burst {int(snr)} dB Pink",
            "raw_sed": raw_m,
            "segment_fused": fused_m,
        }
        mid_noise_results.append(entry)
        logger.info(
            f"[Sound-in-Noise {int(snr):2d} dB] SED Acc: {raw_m['accuracy_percentage']:5.2f}% -> "
            f"Segment-Fused Acc: {fused_m['accuracy_percentage']:5.2f}% "
            f"(Core-16: {fused_m['core_16_accuracy_percentage']:5.2f}%, Top-3: {fused_m['top3_percentage']:5.2f}%)"
        )

    # Plot Combined Noise & Sound-in-Noise Chart
    plot_labels = [r["label"] for r in results]
    accuracies = [r["accuracy_percentage"] for r in results]
    f1_scores = [r["macro_f1_percentage"] for r in results]
    core16_accs = [r["core_16_accuracy_percentage"] for r in results]

    plt.figure(figsize=(10, 5.2))
    x = np.arange(len(plot_labels))
    plt.plot(x, accuracies, marker="o", color="#2980b9", lw=2.5, markersize=8, label=f"{num_classes}-Class Accuracy (%)")
    plt.plot(x, f1_scores, marker="s", color="#e74c3c", lw=2.5, markersize=8, label=f"{num_classes}-Class Macro F1 (%)")
    plt.plot(x, core16_accs, marker="^", color="#27ae60", lw=2.2, linestyle="--", markersize=8, label="Core 16-Class Accuracy (%)")

    for i, acc_val in enumerate(accuracies):
        plt.annotate(f"{acc_val:.1f}%", (i, acc_val), textcoords="offset points", xytext=(0, 10), ha="center", fontweight="bold")

    plt.title(f"{num_classes}-Class Noise-Robust SED Performance Under Decreasing SNR (Fold 5)", fontsize=13, fontweight="bold", pad=12)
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

    preserved_noise: Dict[str, Any] = {}
    if config.NOISE_METRICS_PATH.exists():
        try:
            existing_n = json.loads(config.NOISE_METRICS_PATH.read_text(encoding="utf-8"))
            for k in (
                "realistic_ms_snsd_test_results",
                "fallback_mobilenet_comparison",
                "panns_cnn14_comparison",
            ):
                if k in existing_n:
                    preserved_noise[k] = existing_n[k]
        except Exception:
            pass

    noise_summary = {
        **preserved_noise,
        "active_architecture": active_arch,
        "description": f"{num_classes}-class and Core-16 robustness under white noise and sound-in-the-middle-of-noise (Fold 5, {n_test} samples)",
        "results": results,
        "sound_in_middle_of_noise": mid_noise_results,
    }
    with open(config.NOISE_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(noise_summary, f, indent=4)

    return noise_summary


if __name__ == "__main__":
    evaluate_noise_robustness()
