"""Noise-robust multi-label training pipeline for 51-class Environmental Sound Intelligence.

Trains and benchmarks candidate architectures using strict fold isolation (50 ESC-50 classes + Human Talking):
  - Folds 1, 2, 3: Training (multi-scenario augmentation: clean jitter, mic/pitch variation,
    2-sound multi-label mixtures, target bursts embedded inside real & synthetic noise, SpecAugment, pure noise negatives)
  - Fold 4: Validation & calibrated F1 threshold tuning
  - Fold 5: Strictly withheld for final evaluation and noise robustness testing (including unseen speakers)

Saves offline-ready artifacts:
  - models/best_model.keras (Keras training/inference model)
  - models/best_sed_model.keras (Dual-output [clip_probs, frame_probs] SED model)
  - models/model.onnx (ONNX Runtime GPU DirectML + CPU inference graph)
  - models/model.tflite (Quantized edge TensorFlow Lite model)
  - models/class_thresholds.json (Calibrated F1 detection thresholds)
"""

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
import soxr
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import tensorflow as tf
from tensorflow import keras

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.audio_enhancement import tile_short_audio
from src.download_data import (
    download_and_extract_esc50,
    download_and_prepare_human_talking,
    resolve_audio_path,
    validate_and_filter_dataset,
)
from src.feature_extraction import extract_features
from src.model import MODEL_REGISTRY, WeightedMultilabelBCE, build_sed_export_model
from src.preprocessing import normalize_audio, preprocess_audio, standardize_duration
from src.tflite_utils import convert_model_to_tflite

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _generate_colored_noise(length: int, sr: int = config.SAMPLE_RATE, kind: str = "pink") -> np.ndarray:
    """Generate synthetic background noise (white, pink, brown, hum, or modulated street noise)."""
    white = np.random.normal(0.0, 1.0, size=length).astype(np.float32)
    if kind == "white":
        noise = white
    elif kind == "brown":
        freqs = np.fft.rfftfreq(length, 1.0 / sr)
        spec = np.fft.rfft(white) / np.maximum(freqs, 25.0)
        noise = np.fft.irfft(spec, n=length).astype(np.float32)
    elif kind == "hum":
        t = np.linspace(0.0, length / sr, length, endpoint=False, dtype=np.float32)
        f0 = np.random.choice([50.0, 60.0, 100.0, 120.0])
        hum = 0.6 * np.sin(2.0 * np.pi * f0 * t) + 0.3 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
        freqs = np.fft.rfftfreq(length, 1.0 / sr)
        pink = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=length)
        noise = (hum + 0.7 * pink).astype(np.float32)
    else:
        # Pink or fluctuating traffic-like envelope noise
        freqs = np.fft.rfftfreq(length, 1.0 / sr)
        noise = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=length).astype(np.float32)
        if kind == "traffic":
            t = np.linspace(0.0, length / sr, length, endpoint=False, dtype=np.float32)
            env = 0.55 + 0.45 * np.sin(2.0 * np.pi * np.random.uniform(0.25, 0.9) * t + np.random.uniform(0, 6.28))
            noise = (noise * env).astype(np.float32)

    rms = float(np.sqrt(np.mean(noise ** 2))) + 1e-8
    return (noise / rms).astype(np.float32)


def _extract_active_burst(waveform: np.ndarray, sr: int, min_sec: float = 1.2, max_sec: float = 2.6) -> np.ndarray:
    """Locate and crop the highest-energy foreground segment with smooth edge fades."""
    win_sec = float(np.random.uniform(min_sec, max_sec))
    win = min(len(waveform), max(int(0.8 * sr), int(win_sec * sr)))
    if win >= len(waveform):
        return waveform.copy()

    cs = np.concatenate([[0.0], np.cumsum(waveform.astype(np.float64) ** 2)])
    best_start = int(np.argmax(cs[win:] - cs[:-win]))
    burst = waveform[best_start : best_start + win].copy()

    fade = min(int(0.025 * sr), len(burst) // 6)
    if fade > 4:
        win_fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        burst[:fade] *= win_fade
        burst[-fade:] *= win_fade[::-1]
    return burst


def _random_time_shift(y: np.ndarray, max_frac: float = 0.25) -> np.ndarray:
    """Shift waveform in time with zero or roll wrap."""
    max_shift = int(max_frac * len(y))
    if max_shift < 2:
        return y
    shift = np.random.randint(-max_shift, max_shift)
    if shift == 0:
        return y
    if np.random.rand() < 0.5:
        return np.roll(y, shift)
    if shift > 0:
        return np.pad(y[:-shift], (shift, 0), mode="constant")
    return np.pad(y[-shift:], (0, -shift), mode="constant")


def _mix_at_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix signal and noise waveforms at an exact target SNR (dB)."""
    p_sig = float(np.mean(sig ** 2)) + 1e-10
    p_noise = float(np.mean(noise ** 2)) + 1e-10
    scale = float(np.sqrt(p_sig / (p_noise * (10.0 ** (snr_db / 10.0)))))
    return normalize_audio((sig + noise * scale).astype(np.float32))


def augment_spectrogram(spec: np.ndarray) -> np.ndarray:
    """Apply SpecAugment masking consistently across all 3 channels."""
    aug = spec.copy()
    n_mels, time_steps, _ = aug.shape
    for _ in range(np.random.randint(1, 3)):
        f_len = np.random.randint(4, 14)
        f0 = np.random.randint(0, max(1, n_mels - f_len))
        aug[f0 : f0 + f_len, :, :] = 0.0
    for _ in range(np.random.randint(1, 3)):
        t_len = np.random.randint(6, 22)
        t0 = np.random.randint(0, max(1, time_steps - t_len))
        aug[:, t0 : t0 + t_len, :] = 0.0
    return aug


def _apply_mic_eq_jitter(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Apply subtle laptop-microphone frequency shaping (high-pass / low-pass) to prevent sample-rate shortcuts."""
    out = np.asarray(y, dtype=np.float32)
    nyq = 0.5 * sr
    if np.random.rand() < 0.6:
        hp_hz = float(np.random.uniform(90.0, 220.0))
        sos_hp = butter(2, min(max(hp_hz / nyq, 1e-3), 0.95), btype="highpass", output="sos")
        out = sosfilt(sos_hp, out).astype(np.float32)
    if np.random.rand() < 0.6:
        lp_hz = float(np.random.uniform(6500.0, 8200.0))
        sos_lp = butter(3, min(max(lp_hz / nyq, 1e-3), 0.95), btype="lowpass", output="sos")
        out = sosfilt(sos_lp, out).astype(np.float32)
    return normalize_audio(out)


def _apply_speed_pitch_jitter(y: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Resample slightly to simulate natural vocal pitch and speaking-rate diversity."""
    factor = float(np.random.uniform(0.89, 1.12))
    if abs(factor - 1.0) < 0.02:
        return y
    stretched = soxr.resample(y, int(round(sr * factor)), sr).astype(np.float32)
    return standardize_duration(normalize_audio(stretched), config.TARGET_SAMPLES)


def _load_clean_waveforms(df: pd.DataFrame, folds: List[int]) -> Tuple[List[np.ndarray], np.ndarray]:
    """Load preprocessed waveforms and class indices for a given fold split."""
    split_df = df[df["fold"].isin(folds)].reset_index(drop=True)
    waves: List[np.ndarray] = []
    labels: List[int] = []
    for _, row in split_df.iterrows():
        audio_file = resolve_audio_path(row["filename"])
        if audio_file is None:
            raise FileNotFoundError(f"Audio file not found for training/validation: {row['filename']}")
        w, _ = preprocess_audio(audio_file)
        waves.append(w)
        labels.append(int(row["class_idx"]))
    return waves, np.array(labels, dtype=np.int32)


def build_multilabel_training_set(
    df: pd.DataFrame,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct noise-robust, multi-label, burst-in-noise training tensors from Folds 1-3."""
    waves, labels = _load_clean_waveforms(df, config.TRAIN_FOLDS)
    n_base = len(waves)
    n_negatives = 180
    total_samples = n_base * 4 + n_negatives

    class_to_idx = (
        df[["category", "class_idx"]].drop_duplicates().set_index("category")["class_idx"].to_dict()
    )
    speech_idx = int(class_to_idx.get("human_talking", -1))
    vocal_indices = {
        int(class_to_idx[c])
        for c in ("human_talking", "laughing", "coughing", "crying_baby")
        if c in class_to_idx
    }

    X = np.empty((total_samples, *config.INPUT_SHAPE), dtype=np.float16)
    y = np.zeros((total_samples, num_classes), dtype=np.float32)

    logger.info(
        f"Building {total_samples} multi-scenario training tensors from {n_base} Folds 1-3 recordings..."
    )
    t0 = time.perf_counter()
    write_idx = 0

    for i in range(n_base):
        w_i = waves[i]
        c_i = int(labels[i])

        # Scenario 0: Clean + waveform shift/gain/polarity + speech/mic diversity + mild room floor
        w0_src = w_i
        if c_i == speech_idx:
            if np.random.rand() < 0.45:
                w0_src = _apply_speed_pitch_jitter(w0_src, sr=config.SAMPLE_RATE)
            if np.random.rand() < 0.25:
                # Match short-clip tiling performed at inference time for <3.5s mic utterances
                short_speech = _extract_active_burst(w0_src, config.SAMPLE_RATE, min_sec=1.4, max_sec=2.6)
                w0_src = tile_short_audio(short_speech, config.TARGET_SAMPLES)
        w0 = _random_time_shift(w0_src, max_frac=0.25) * float(np.random.uniform(0.75, 1.25))
        if np.random.rand() < 0.5:
            w0 = -w0
        if np.random.rand() < 0.18:
            w0 = _apply_mic_eq_jitter(w0, sr=config.SAMPLE_RATE)
        if np.random.rand() < 0.45:
            # Subtle background room floor (20-32 dB SNR)
            bg0 = _generate_colored_noise(len(w0), kind=np.random.choice(["pink", "brown"]))
            w0 = _mix_at_snr(w0, bg0, snr_db=float(np.random.uniform(20.0, 32.0)))
        else:
            w0 = normalize_audio(w0)
        X[write_idx] = extract_features(w0, add_channel_dim=True).astype(np.float16)
        y[write_idx, c_i] = 1.0
        write_idx += 1

        # Scenario 1: 2-Sound Overlapping Multi-Label Mixture
        j = np.random.randint(0, n_base)
        while labels[j] == c_i:
            j = np.random.randint(0, n_base)
        w_j = _random_time_shift(waves[j], max_frac=0.25)
        c_j = int(labels[j])
        mix_snr = float(np.random.uniform(-3.0, 6.0))
        w1 = _mix_at_snr(_random_time_shift(w_i, 0.20), w_j, snr_db=mix_snr)
        feat1 = extract_features(w1, add_channel_dim=True)
        if np.random.rand() < 0.35:
            feat1 = augment_spectrogram(feat1)
        X[write_idx] = feat1.astype(np.float16)
        y[write_idx, c_i] = 1.0
        y[write_idx, c_j] = 1.0
        write_idx += 1

        # Scenario 2: Short Target Burst Embedded at Random Offset Inside Heavy Noise
        burst = _extract_active_burst(w_i, config.SAMPLE_RATE)
        burst_len = len(burst)
        p_burst = float(np.mean(burst ** 2)) + 1e-10
        burst_snr = float(np.random.uniform(-2.0, 10.0))

        use_real_bg = np.random.rand() < 0.5
        if use_real_bg:
            k = np.random.randint(0, n_base)
            while labels[k] == c_i or (burst_snr > 5.5 and c_i in vocal_indices and int(labels[k]) in vocal_indices):
                k = np.random.randint(0, n_base)
            bg_wave = _random_time_shift(waves[k], max_frac=0.4)
            c_k = int(labels[k])
        else:
            bg_kind = np.random.choice(["pink", "white", "brown", "hum", "traffic"])
            bg_wave = _generate_colored_noise(config.TARGET_SAMPLES, kind=bg_kind)
            c_k = -1

        p_bg = float(np.mean(bg_wave ** 2)) + 1e-10
        bg_scale = float(np.sqrt(p_burst / (p_bg * (10.0 ** (burst_snr / 10.0)))))
        composite = (bg_wave * bg_scale).copy()
        max_offset = max(1, config.TARGET_SAMPLES - burst_len)
        offset = np.random.randint(0, max_offset)
        composite[offset : offset + burst_len] += burst
        composite = normalize_audio(composite)

        X[write_idx] = extract_features(composite, add_channel_dim=True).astype(np.float16)
        y[write_idx, c_i] = 1.0
        # If real background clip is clearly audible alongside the burst, tag it multi-label too
        if use_real_bg and burst_snr <= 6.0:
            y[write_idx, c_k] = 1.0
        write_idx += 1

        # Scenario 3: Full-Clip Colored Noise + SpecAugment (+ pitch/mic diversity for speech)
        w3_src = _apply_speed_pitch_jitter(w_i, sr=config.SAMPLE_RATE) if (c_i == speech_idx and np.random.rand() < 0.4) else w_i
        if np.random.rand() < 0.18:
            w3_src = _apply_mic_eq_jitter(w3_src, sr=config.SAMPLE_RATE)
        bg3 = _generate_colored_noise(
            config.TARGET_SAMPLES,
            kind=np.random.choice(["pink", "white", "brown", "hum", "traffic"]),
        )
        w3 = _mix_at_snr(_random_time_shift(w3_src, 0.25), bg3, snr_db=float(np.random.uniform(0.0, 14.0)))
        feat3 = extract_features(w3, add_channel_dim=True)
        feat3 = augment_spectrogram(feat3)
        X[write_idx] = feat3.astype(np.float16)
        y[write_idx, c_i] = 1.0
        write_idx += 1

        if (i + 1) % 300 == 0:
            logger.info(f"  Generated features for {i + 1}/{n_base} base clips ({time.perf_counter() - t0:.1f}s)...")

    # Scenario 4: Pure Background Noise Negatives (all-zero targets for out-of-domain / silence rejection)
    for neg_i in range(n_negatives):
        if neg_i % 6 == 0:
            neg_wave = np.random.normal(0.0, 1e-5, size=config.TARGET_SAMPLES).astype(np.float32)
        else:
            kind = np.random.choice(["pink", "white", "brown", "hum", "traffic"])
            neg_wave = normalize_audio(_generate_colored_noise(config.TARGET_SAMPLES, kind=kind))
        X[write_idx] = extract_features(neg_wave, add_channel_dim=True).astype(np.float16)
        # y[write_idx] stays all zeros
        write_idx += 1

    logger.info(f"Training tensor generation complete in {time.perf_counter() - t0:.1f}s: X={X.shape}")
    return X, y


def build_validation_benchmarks(
    df: pd.DataFrame,
    num_classes: int,
) -> Dict[str, Any]:
    """Build deterministic Fold 4 clean, burst-in-noise, and 2-sound multi-label validation sets."""
    waves, labels = _load_clean_waveforms(df, config.VAL_FOLDS)
    n_val = len(waves)
    rng = np.random.default_rng(config.RANDOM_SEED)

    X_clean = np.stack([extract_features(w, add_channel_dim=True) for w in waves], axis=0).astype(np.float32)
    y_clean = np.zeros((n_val, num_classes), dtype=np.float32)
    y_clean[np.arange(n_val), labels] = 1.0

    # Fold 4 Burst-in-Noise (5 dB SNR) + Multi-Label overlaps
    X_mid_list = []
    X_multi_list = []
    y_multi = np.zeros((n_val, num_classes), dtype=np.float32)

    for i in range(n_val):
        w = waves[i]
        c_i = int(labels[i])
        # Deterministic 1.6s active burst placed in the middle (1.7s) of 5 dB pink noise
        win = int(1.6 * config.SAMPLE_RATE)
        cs = np.concatenate([[0.0], np.cumsum(w.astype(np.float64) ** 2)])
        best_s = int(np.argmax(cs[win:] - cs[:-win]))
        burst = w[best_s : best_s + win]
        p_b = float(np.mean(burst ** 2)) + 1e-10

        white = rng.normal(0.0, 1.0, size=config.TARGET_SAMPLES).astype(np.float32)
        freqs = np.fft.rfftfreq(len(white), 1.0 / config.SAMPLE_RATE)
        pink = np.fft.irfft(np.fft.rfft(white) / (np.maximum(freqs, 20.0) ** 0.5), n=len(white)).astype(np.float32)
        p_n = float(np.mean(pink ** 2)) + 1e-10
        scale = float(np.sqrt(p_b / (p_n * (10.0 ** (5.0 / 10.0)))))
        mid = (pink * scale).copy()
        offset = int(1.7 * config.SAMPLE_RATE)
        mid[offset : offset + win] += burst
        X_mid_list.append(extract_features(normalize_audio(mid), add_channel_dim=True))

        # 2-sound overlap with another Fold 4 class
        j = (i + 47) % n_val
        while labels[j] == c_i:
            j = (j + 1) % n_val
        c_j = int(labels[j])
        p_i = float(np.mean(w ** 2)) + 1e-10
        p_j = float(np.mean(waves[j] ** 2)) + 1e-10
        ov_scale = float(np.sqrt(p_i / (p_j * (10.0 ** (2.0 / 10.0)))))
        ov = normalize_audio((w + waves[j] * ov_scale).astype(np.float32))
        X_multi_list.append(extract_features(ov, add_channel_dim=True))
        y_multi[i, c_i] = 1.0
        y_multi[i, c_j] = 1.0

    return {
        "X_clean": X_clean,
        "y_clean": y_clean,
        "y_clean_idx": labels,
        "X_mid": np.array(X_mid_list, dtype=np.float32),
        "X_multi": np.array(X_multi_list, dtype=np.float32),
        "y_multi": y_multi,
    }


class MixupSequence(keras.utils.PyDataset):
    """Memory-efficient batch generator casting float16 features -> float32 with optional Mixup."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int = config.BATCH_SIZE,
        mixup_prob: float = 0.4,
        mixup_alpha: float = 0.3,
        shuffle: bool = True,
    ):
        super().__init__()
        self.X = X
        self.y = y
        self.batch_size = batch_size
        self.mixup_prob = mixup_prob
        self.mixup_alpha = mixup_alpha
        self.shuffle = shuffle
        self.indices = np.arange(len(X))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self) -> int:
        return int(np.ceil(len(self.X) / self.batch_size))

    def on_epoch_end(self) -> None:
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        batch_ids = self.indices[idx * self.batch_size : (idx + 1) * self.batch_size]
        bx = self.X[batch_ids].astype(np.float32)
        by = self.y[batch_ids].astype(np.float32)

        if self.mixup_prob > 0.0 and len(bx) > 1 and np.random.rand() < self.mixup_prob:
            perm = np.random.permutation(len(bx))
            lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
            bx = (lam * bx + (1.0 - lam) * bx[perm]).astype(np.float32)
            # Soft multi-label target blending
            by = np.clip(lam * by + (1.0 - lam) * by[perm], 0.0, 1.0).astype(np.float32)

        return bx, by


def _freeze_backbone_for_stage1(model: keras.Model) -> bool:
    """Freeze nested backbone submodel for Stage 1 head warmup; returns True if backbone exists."""
    for layer in model.layers:
        if hasattr(layer, "layers") and "mobilenet" in layer.name.lower():
            layer.trainable = False
            logger.info(f"Stage 1 frozen backbone: {layer.name} ({len(layer.layers)} sublayers)")
            return True
    return False


def _unfreeze_top_backbone_for_stage2(model: keras.Model, fine_tune_from: int = 70) -> None:
    """Unfreeze top inverted residual blocks while keeping BatchNorm layers frozen for stability."""
    for layer in model.layers:
        if hasattr(layer, "layers") and "mobilenet" in layer.name.lower():
            layer.trainable = True
            unfrozen = 0
            for sub_idx, sub_layer in enumerate(layer.layers):
                if isinstance(sub_layer, keras.layers.BatchNormalization):
                    sub_layer.trainable = False
                else:
                    is_open = sub_idx >= fine_tune_from
                    sub_layer.trainable = is_open
                    if is_open:
                        unfrozen += 1
            logger.info(f"Stage 2 unfroze {unfrozen} top conv/dense sublayers from idx {fine_tune_from} (BN frozen).")


def calibrate_thresholds_on_fold4(
    model: keras.Model,
    val_bench: Dict[str, Any],
    classes: List[str],
) -> Dict[str, Any]:
    """Calibrate multi-label detection thresholds and per-class F1 scores on Fold 4."""
    p_clean = model.predict(val_bench["X_clean"], batch_size=32, verbose=0)
    p_mid = model.predict(val_bench["X_mid"], batch_size=32, verbose=0)
    p_multi = model.predict(val_bench["X_multi"], batch_size=32, verbose=0)

    y_all = np.vstack([val_bench["y_clean"], val_bench["y_clean"], val_bench["y_multi"]])
    p_all = np.vstack([p_clean, p_mid, p_multi])

    best_global_t = config.DETECTION_THRESHOLD
    best_macro_f1 = -1.0
    for t in np.linspace(0.20, 0.55, 15):
        preds_bin = (p_all >= t).astype(np.int32)
        score = float(f1_score(y_all, preds_bin, average="macro", zero_division=0))
        if score > best_macro_f1:
            best_macro_f1 = score
            best_global_t = float(round(t, 3))

    per_class_thresholds: Dict[str, float] = {}
    per_class_val_f1: Dict[str, float] = {}
    for idx, cls_name in enumerate(classes):
        best_c_t = best_global_t
        best_c_f1 = -1.0
        low_t = max(0.18, best_global_t - 0.12)
        high_t = min(0.62, best_global_t + 0.12)
        for t in np.linspace(low_t, high_t, 9):
            c_pred = (p_all[:, idx] >= t).astype(np.int32)
            c_f1 = float(f1_score(y_all[:, idx], c_pred, zero_division=0))
            if c_f1 > best_c_f1:
                best_c_f1 = c_f1
                best_c_t = float(round(t, 3))
        per_class_thresholds[cls_name] = best_c_t
        clean_c_f1 = float(
            f1_score(val_bench["y_clean"][:, idx], (p_clean[:, idx] >= best_c_t).astype(np.int32), zero_division=0)
        )
        per_class_val_f1[cls_name] = round(clean_c_f1, 4)

    return {
        "global_threshold": best_global_t,
        "val_combined_macro_f1": round(best_macro_f1, 4),
        "per_class_thresholds": per_class_thresholds,
        "per_class_val_f1": per_class_val_f1,
    }


def train_single_architecture(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    val_bench: Dict[str, Any],
    epochs_stage1: int = 8,
    epochs_stage2: int = 16,
    batch_size: int = config.BATCH_SIZE,
) -> Dict[str, Any]:
    """Train one candidate architecture (2-stage fine-tuning for pretrained backbones)."""
    logger.info(f"\n{'='*70}\n[TRAINING CANDIDATE] {model_name}\n{'='*70}")
    set_seed(config.RANDOM_SEED)

    num_classes = len(config.TARGET_CATEGORIES)
    builder = MODEL_REGISTRY[model_name]
    has_backbone = "mobilenet" in model_name
    init_lr = 1.5e-3 if has_backbone else config.LEARNING_RATE
    model = builder(
        input_shape=config.INPUT_SHAPE,
        num_classes=num_classes,
        learning_rate=init_lr,
    )
    param_count = model.count_params()
    temp_save_path = config.MODELS_DIR / f"temp_{model_name}.keras"

    train_seq = MixupSequence(X_train, y_train, batch_size=batch_size, mixup_prob=0.45, mixup_alpha=0.3)
    X_val_clean = val_bench["X_clean"]
    y_val_clean = val_bench["y_clean"]

    history_acc: List[float] = []
    history_val_acc: List[float] = []
    history_loss: List[float] = []
    history_val_loss: List[float] = []

    t0 = time.perf_counter()
    if has_backbone:
        _freeze_backbone_for_stage1(model)
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=init_lr, weight_decay=1e-4, clipnorm=1.0),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
            metrics=[keras.metrics.CategoricalAccuracy(name="top1_acc")],
        )
        cb_stage1 = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(temp_save_path),
                monitor="val_top1_acc",
                mode="max",
                save_best_only=True,
                verbose=0,
            ),
        ]
        logger.info(f"[{model_name}] Stage 1: Training SED head (backbone frozen) for {epochs_stage1} epochs...")
        h1 = model.fit(
            train_seq,
            validation_data=(X_val_clean, y_val_clean),
            epochs=epochs_stage1,
            callbacks=cb_stage1,
            verbose=1,
        )
        s1_val_accs = [float(v) for v in h1.history.get("val_top1_acc", [])]
        stage1_best = max(s1_val_accs) if s1_val_accs else 0.0
        if temp_save_path.exists():
            model.load_weights(str(temp_save_path))
        history_acc.extend([float(v) for v in h1.history.get("top1_acc", [])])
        history_val_acc.extend(s1_val_accs)
        history_loss.extend([float(v) for v in h1.history.get("loss", [])])
        history_val_loss.extend([float(v) for v in h1.history.get("val_loss", [])])

        # Stage 2: Fine-tune top backbone layers with gentle linear warmup + CosineDecay
        _unfreeze_top_backbone_for_stage2(model, fine_tune_from=85)
        steps_total = len(train_seq) * epochs_stage2
        target_lr = 2.0e-4 if "lite" not in model_name else 3.0e-4
        lr_schedule = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=1.0e-5,
            decay_steps=max(1, steps_total),
            alpha=0.04,
            warmup_target=target_lr,
            warmup_steps=max(1, len(train_seq)),
        )
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=1e-4, clipnorm=1.0),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
            metrics=[keras.metrics.CategoricalAccuracy(name="top1_acc")],
        )
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(temp_save_path),
                monitor="val_top1_acc",
                mode="max",
                save_best_only=True,
                initial_value_threshold=stage1_best,
                verbose=0,
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_top1_acc",
                mode="max",
                patience=7,
                restore_best_weights=True,
                verbose=1,
            ),
        ]
        logger.info(f"[{model_name}] Stage 2: Fine-tuning top backbone + SED head for up to {epochs_stage2} epochs...")
        h2 = model.fit(
            train_seq,
            validation_data=(X_val_clean, y_val_clean),
            epochs=epochs_stage2,
            callbacks=callbacks,
            verbose=1,
        )
        history_acc.extend([float(v) for v in h2.history.get("top1_acc", [])])
        history_val_acc.extend([float(v) for v in h2.history.get("val_top1_acc", [])])
        history_loss.extend([float(v) for v in h2.history.get("loss", [])])
        history_val_loss.extend([float(v) for v in h2.history.get("val_loss", [])])
    else:
        total_epochs = epochs_stage1 + epochs_stage2
        model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=init_lr, weight_decay=1e-4, clipnorm=1.0),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
            metrics=[keras.metrics.CategoricalAccuracy(name="top1_acc")],
        )
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                filepath=str(temp_save_path),
                monitor="val_top1_acc",
                mode="max",
                save_best_only=True,
                verbose=0,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_top1_acc", mode="max", patience=8, restore_best_weights=True, verbose=1
            ),
        ]
        h = model.fit(
            train_seq,
            validation_data=(X_val_clean, y_val_clean),
            epochs=total_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        history_acc.extend([float(v) for v in h.history.get("top1_acc", [])])
        history_val_acc.extend([float(v) for v in h.history.get("val_top1_acc", [])])
        history_loss.extend([float(v) for v in h.history.get("loss", [])])
        history_val_loss.extend([float(v) for v in h.history.get("val_loss", [])])

    training_time_s = round(time.perf_counter() - t0, 2)

    if temp_save_path.exists():
        model = keras.models.load_model(str(temp_save_path), compile=False)
        model_size_mb = round(temp_save_path.stat().st_size / (1024 * 1024), 2)
    else:
        model_size_mb = round(param_count * 4 / (1024 * 1024), 2)

    # Evaluate on Fold 4 Clean, Burst-in-Noise (5 dB), and Multi-Label Overlap
    p_clean = model.predict(X_val_clean, batch_size=32, verbose=0)
    p_mid = model.predict(val_bench["X_mid"], batch_size=32, verbose=0)
    p_multi = model.predict(val_bench["X_multi"], batch_size=32, verbose=0)

    y_idx = val_bench["y_clean_idx"]
    clean_pred_idx = np.argmax(p_clean, axis=-1)
    mid_pred_idx = np.argmax(p_mid, axis=-1)

    val_clean_acc = float(accuracy_score(y_idx, clean_pred_idx))
    val_mid_acc = float(accuracy_score(y_idx, mid_pred_idx))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_idx, clean_pred_idx, average="macro", zero_division=0
    )
    multi_f1 = float(
        f1_score(val_bench["y_multi"], (p_multi >= config.DETECTION_THRESHOLD).astype(np.int32), average="macro", zero_division=0)
    )

    dummy_input = np.expand_dims(X_val_clean[0], axis=0)
    latencies = []
    for _ in range(15):
        t_s = time.perf_counter()
        _ = model.predict(dummy_input, verbose=0)
        latencies.append((time.perf_counter() - t_s) * 1000.0)
    avg_latency_ms = round(float(np.mean(latencies)), 2)

    composite_score = 0.45 * float(f1_macro) + 0.35 * val_mid_acc + 0.20 * multi_f1

    result = {
        "model_name": model_name,
        "display_name": model_name.replace("_", " ").title(),
        "val_accuracy": round(val_clean_acc, 4),
        "val_accuracy_pct": round(val_clean_acc * 100, 2),
        "val_mid_noise_acc": round(val_mid_acc, 4),
        "val_mid_noise_acc_pct": round(val_mid_acc * 100, 2),
        "val_multilabel_f1": round(multi_f1, 4),
        "val_multilabel_f1_pct": round(multi_f1 * 100, 2),
        "val_macro_precision": round(float(p_macro), 4),
        "val_macro_recall": round(float(r_macro), 4),
        "val_macro_f1": round(float(f1_macro), 4),
        "val_macro_f1_pct": round(float(f1_macro * 100), 2),
        "composite_selection_score": round(composite_score, 4),
        "training_time_seconds": training_time_s,
        "param_count": int(param_count),
        "model_size_mb": model_size_mb,
        "avg_latency_ms": avg_latency_ms,
        "epochs_trained": len(history_loss),
        "history": {
            "accuracy": history_acc,
            "val_accuracy": history_val_acc,
            "loss": history_loss,
            "val_loss": history_val_loss,
        },
        "model_instance": model,
    }

    logger.info(
        f"[{model_name}] Clean Val Acc={val_clean_acc*100:.2f}%, Val F1={f1_macro*100:.2f}%, "
        f"Mid-Noise(5dB) Acc={val_mid_acc*100:.2f}%, Multi-Label F1={multi_f1*100:.2f}%, "
        f"Params={param_count:,}"
    )
    return result


def train_and_compare_models(
    candidate_names: List[str] = None,
    epochs_stage1: int = 8,
    epochs_stage2: int = 16,
) -> Tuple[keras.Model, Dict[str, Any]]:
    """Execute complete noise-robust multi-label training, comparison, threshold calibration, and export."""
    set_seed(config.RANDOM_SEED)
    download_and_extract_esc50()
    download_and_prepare_human_talking()
    df = validate_and_filter_dataset()
    classes = sorted(config.TARGET_CATEGORIES)
    num_classes = len(classes)

    X_train, y_train = build_multilabel_training_set(df, num_classes=num_classes)
    perm = np.random.permutation(len(X_train))
    X_train, y_train = X_train[perm], y_train[perm]

    logger.info("Building deterministic Fold 4 validation benchmarks (Clean, Mid-Noise 5dB, Multi-Label)...")
    val_bench = build_validation_benchmarks(df, num_classes=num_classes)

    if candidate_names is None:
        candidate_names = [
            "mobilenet_v2_sed",
            "mobilenet_v2_sed_lite",
            "separable_cnn",
        ]

    all_results = []
    models_dict: Dict[str, keras.Model] = {}

    for name in candidate_names:
        res = train_single_architecture(
            model_name=name,
            X_train=X_train,
            y_train=y_train,
            val_bench=val_bench,
            epochs_stage1=epochs_stage1,
            epochs_stage2=epochs_stage2,
        )
        models_dict[name] = res["model_instance"]
        res_copy = {k: v for k, v in res.items() if k != "model_instance"}
        all_results.append(res_copy)

    all_results.sort(key=lambda r: (r["composite_selection_score"], r["val_macro_f1"]), reverse=True)
    best_candidate_name = all_results[0]["model_name"]
    best_model = models_dict[best_candidate_name]

    logger.info("\n" + "=" * 95)
    logger.info(f"CANDIDATE MODEL COMPARISON SUMMARY ({num_classes}-Class Fold 4 Validation):")
    logger.info("=" * 95)
    for r in all_results:
        star = " ★ [BEST SELECTED]" if r["model_name"] == best_candidate_name else ""
        logger.info(
            f"{r['display_name']:<24} | Clean Acc: {r['val_accuracy_pct']:5.2f}% | "
            f"Macro F1: {r['val_macro_f1_pct']:5.2f}% | Mid-Noise: {r['val_mid_noise_acc_pct']:5.2f}% | "
            f"Multi F1: {r['val_multilabel_f1_pct']:5.2f}%{star}"
        )
    logger.info("=" * 95)

    # Save Keras model + SED dual-output export model
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model.save(str(config.BEST_MODEL_PATH))
    logger.info(f"Saved best model ({best_candidate_name}) to {config.BEST_MODEL_PATH}")

    sed_export_model = build_sed_export_model(best_model)
    sed_export_model.save(str(config.SED_EXPORT_MODEL_PATH))

    # Calibrate Fold 4 detection thresholds & per-class F1 scores
    thresholds_info = calibrate_thresholds_on_fold4(best_model, val_bench, classes)
    thresholds_info["selected_model"] = best_candidate_name
    with open(config.CLASS_THRESHOLDS_PATH, "w", encoding="utf-8") as f:
        json.dump(thresholds_info, f, indent=4)
    logger.info(
        f"Calibrated detection threshold={thresholds_info['global_threshold']} "
        f"(Val Combined Macro F1={thresholds_info['val_combined_macro_f1']*100:.2f}%)"
    )

    # Export quantized TFLite model for offline edge CPU execution
    try:
        convert_model_to_tflite(config.BEST_MODEL_PATH, config.TFLITE_MODEL_PATH, quantize=True)
    except Exception as e:
        logger.warning(f"TFLite conversion failed: {e}")

    # Export ONNX model (dual-output [clip_probs, frame_probs] when SED head present)
    try:
        import tf2onnx
        spec = (tf.TensorSpec((None, *config.INPUT_SHAPE), tf.float32, name="spectrogram_input"),)
        tf2onnx.convert.from_keras(
            sed_export_model,
            input_signature=spec,
            opset=13,
            output_path=str(config.ONNX_MODEL_PATH),
        )
        logger.info(f"ONNX SED model exported to {config.ONNX_MODEL_PATH}")
    except Exception as e:
        logger.warning(f"ONNX conversion failed: {e}")

    comparison_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_classes": num_classes,
        "selection_criteria": "Composite score across Fold 4 Clean Macro F1, Burst-in-Noise (5 dB), and Multi-Label Overlap F1",
        "selected_best_model": best_candidate_name,
        "candidates": all_results,
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RESULTS_DIR / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_summary, f, indent=4)

    # Plot training curves
    winner_history = next(r["history"] for r in all_results if r["model_name"] == best_candidate_name)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(winner_history["accuracy"], label="Train Top-1", color="#3498db", lw=2)
    ax1.plot(winner_history["val_accuracy"], label="Val Top-1", color="#e74c3c", lw=2)
    ax1.set_title(f"Top-1 Accuracy: {best_candidate_name.replace('_', ' ').title()}", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.plot(winner_history["loss"], label="Train BCE Loss", color="#3498db", lw=2)
    ax2.plot(winner_history["val_loss"], label="Val BCE Loss", color="#e74c3c", lw=2)
    ax2.set_title(f"Loss: {best_candidate_name.replace('_', ' ').title()}", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(config.TRAINING_CURVES_PATH, dpi=200)
    plt.close()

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
    parser = argparse.ArgumentParser(description="Train noise-robust 51-class ESC-50 + Human Talking SED models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional candidate model names from MODEL_REGISTRY",
    )
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=16)
    args = parser.parse_args()
    train_and_compare_models(
        candidate_names=args.models,
        epochs_stage1=args.stage1_epochs,
        epochs_stage2=args.stage2_epochs,
    )
