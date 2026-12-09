"""Rigorous leak-free 4-Fold Cross-Validation & Model Comparison Benchmark (Folds 1-4 ONLY).

Compares on identical Folds 1-4 splits (with ESC-50 Fold 5 kept completely untouched):
  1. MobileNetV2-SED Lite (22.05 kHz, Log-Mel + PCEN + Delta) — current baseline family
  2. YAMNet-SED Frozen (16 kHz AudioSet embeddings + Temporal Attention SED head)
  3. YAMNet-SED Fine-Tuned (Stage-1 frozen head + Stage-2 top blocks layer11..14)
  4. PANNs CNN14 Frozen (32 kHz AudioSet Cnn14 2048-D frame embeddings + SED head)

Supports two stages:
  - Stage A (`core`): Baseline fair comparison on original core Folds 1-4 dataset.
  - Stage B (`augmented`): Adds Folds 1-3 curated weak-class extra clips targeted from
    Stage A Folds 1-4 per-class F1 + realistic MS-SNSD background noise (noise_train only).

Measures mean +/- std across Folds 1-4 for:
  - Clean Top-1 Accuracy, Top-3 Accuracy, Macro F1, Mean Average Precision (mAP)
  - 2-Sound Within-Fold Overlap Micro-F1 & Macro-F1 (threshold=0.35)
  - Synthetic Noise Accuracy (White/Pink @ 10 dB, 5 dB, 0 dB)
  - Realistic Background Noise Accuracy (unseen MS-SNSD val_noise @ 10 dB, 5 dB)
  - Held-Out Unknown Rejection Rate, False Accept Rate (FAR), and Known Missed Detection Rate
  - Per-class F1 breakdown across Folds 1-4 (for principled weak-class targeting)
"""

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import soxr
from sklearn.metrics import accuracy_score, average_precision_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.audio_pretrained import (
    PANNS_SAMPLE_RATE,
    YAMNET_EMBEDDING_DIM,
    YAMNET_NUM_PATCHES,
    YAMNET_SAMPLE_RATE,
    build_panns_cnn14_backbone,
    build_panns_head_model,
    build_yamnet_backbone,
    build_yamnet_head_model,
    build_yamnet_sed_model,
    copy_yamnet_head_weights,
    extract_panns_embeddings_batch,
    extract_yamnet_patches,
    prepare_waveform_for_sr,
)
from src.download_data import resolve_audio_path
from src.feature_extraction import extract_features
from src.model import WeightedMultilabelBCE, build_mobilenet_v2_sed_lite

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CV_RESULTS_PATH = config.RESULTS_DIR / "cv_comparison.json"


# ---------------------------------------------------------------------------
# Compact PCM16 Waveform Storage & On-the-Fly Feature Converters
# ---------------------------------------------------------------------------

def _to_pcm16(wave: np.ndarray) -> np.ndarray:
    """Quantize float32 [-1, 1] waveform to int16 to halve benchmark RAM without WAV loss."""
    return np.clip(np.round(wave * 32767.0), -32768, 32767).astype(np.int16)


def _from_pcm16(arr: np.ndarray) -> np.ndarray:
    return (arr.astype(np.float32) / 32767.0)


def _load_wav_mono(path: Path, target_sr: int = PANNS_SAMPLE_RATE) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    return prepare_waveform_for_sr(y, orig_sr=sr, target_sr=target_sr, target_duration=config.DURATION)


def _resample_32k(wav_32k: np.ndarray, target_sr: int, duration: float = config.DURATION) -> np.ndarray:
    return prepare_waveform_for_sr(wav_32k, orig_sr=PANNS_SAMPLE_RATE, target_sr=target_sr, target_duration=duration)


def _batch_compute_mobilenet_specs(waves_pcm16: np.ndarray) -> np.ndarray:
    n = len(waves_pcm16)
    specs = np.zeros((n, config.N_MELS, config.TIME_STEPS, config.N_CHANNELS), dtype=np.float32)
    for i in range(n):
        w22 = _resample_32k(_from_pcm16(waves_pcm16[i]), config.SAMPLE_RATE)
        specs[i] = extract_features(w22, add_channel_dim=True)
    return specs


def _batch_compute_yamnet_patches(waves_pcm16: np.ndarray) -> np.ndarray:
    n = len(waves_pcm16)
    patches = np.zeros((n, YAMNET_NUM_PATCHES, 96, 64), dtype=np.float32)
    for i in range(n):
        w16 = _resample_32k(_from_pcm16(waves_pcm16[i]), YAMNET_SAMPLE_RATE)
        patches[i] = extract_yamnet_patches(w16, orig_sr=YAMNET_SAMPLE_RATE, num_patches=YAMNET_NUM_PATCHES)
    return patches


def _batch_compute_yamnet_embeddings(patches: np.ndarray, backbone: Any, batch_size: int = 16) -> np.ndarray:
    n = len(patches)
    if n == 0:
        return np.zeros((0, YAMNET_NUM_PATCHES, YAMNET_EMBEDDING_DIM), dtype=np.float32)
    flat = patches.reshape((-1, 96, 64))
    embs_flat = backbone.predict(flat, batch_size=batch_size * YAMNET_NUM_PATCHES, verbose=0)
    return embs_flat.reshape((n, YAMNET_NUM_PATCHES, YAMNET_EMBEDDING_DIM)).astype(np.float32)


def _batch_compute_panns_embeddings(waves_pcm16: np.ndarray, cnn14: Any, batch_size: int = 16) -> np.ndarray:
    if len(waves_pcm16) == 0:
        return np.zeros((0, 15, 2048), dtype=np.float32)
    fmaps = []
    for start in range(0, len(waves_pcm16), batch_size * 4):
        chunk = _from_pcm16(waves_pcm16[start : start + batch_size * 4])
        _, fm = extract_panns_embeddings_batch(chunk, cnn14, batch_size=batch_size)
        fmaps.append(fm)
    return np.concatenate(fmaps, axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# Noise Mixing Helpers
# ---------------------------------------------------------------------------

def _mix_with_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    n_len = len(clean)
    if len(noise) < n_len:
        reps = int(np.ceil(n_len / max(len(noise), 1)))
        noise_tile = np.tile(noise, reps)[:n_len]
    elif len(noise) > n_len:
        start = int(rng.integers(0, len(noise) - n_len + 1))
        noise_tile = noise[start : start + n_len]
    else:
        noise_tile = noise

    sig_rms = float(np.sqrt(np.mean(clean ** 2)) + 1e-8)
    noise_rms = float(np.sqrt(np.mean(noise_tile ** 2)) + 1e-8)
    scale = sig_rms / (noise_rms * (10.0 ** (snr_db / 20.0)))
    mixed = clean + scale * noise_tile
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed / peak * 0.95
    return mixed.astype(np.float32)


def _make_synth_noise(length: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length).astype(np.float32)
    if kind == "white":
        return white
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / PANNS_SAMPLE_RATE)
    freqs[0] = 1.0
    pink = np.fft.irfft(spec / np.sqrt(np.maximum(freqs, 1.0)), n=length).astype(np.float32)
    pink /= (np.std(pink) + 1e-8)
    return pink


def _filter_nonspeech_noises(paths: List[str]) -> List[np.ndarray]:
    """Load MS-SNSD noise WAVs excluding unannotated speech/babble/cafe/restaurant to keep labels clean."""
    exclude_tokens = ("Babble", "Neighbor", "Cafe", "Restaurant", "AirportAnnouncements")
    out = []
    for p_str in paths:
        p = Path(p_str)
        if not p.exists() or any(tok.lower() in p.name.lower() for tok in exclude_tokens):
            continue
        y, sr = sf.read(str(p), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1, dtype=np.float32)
        if sr != PANNS_SAMPLE_RATE:
            y = soxr.resample(y, sr, PANNS_SAMPLE_RATE).astype(np.float32)
        out.append(y)
    return out


# ---------------------------------------------------------------------------
# Leak-Free Dataset Loading (Folds 1-4 Only, Fold 5 Explicitly Excluded)
# ---------------------------------------------------------------------------

def load_cv_dataset_and_assets() -> Dict[str, Any]:
    """Load core Folds 1-4 clips, verify zero Fold-5 leakage, and load external manifest."""
    meta_csv = config.DATA_DIR / "target_esc50.csv"
    df_all = pd.read_csv(meta_csv)
    mapping = json.loads((config.MODELS_DIR / "class_mapping.json").read_text(encoding="utf-8"))
    class_to_idx = mapping["class_to_idx"]
    num_classes = len(class_to_idx)
    assert num_classes == len(config.TARGET_CATEGORIES), "Class count mismatch"

    max_folds_per_src = int(df_all.groupby(["category", "src_file"])["fold"].nunique().max())
    assert max_folds_per_src == 1, f"LEAKAGE DETECTED: (category, src_file) spans {max_folds_per_src} folds"
    sp_df = df_all[df_all["category"] == "human_talking"]
    max_folds_per_speaker = int(sp_df.groupby("src_file")["fold"].nunique().max())
    assert max_folds_per_speaker == 1, f"SPEAKER LEAKAGE DETECTED across folds"
    cv_df = df_all[df_all["fold"].isin([1, 2, 3, 4])].copy().reset_index(drop=True)

    logger.info(
        "Loading %d core Folds 1-4 clips at 32 kHz (Fold 5 [%d clips] untouched)...",
        len(cv_df), int((df_all["fold"] == 5).sum()),
    )

    n_len = PANNS_SAMPLE_RATE * int(config.DURATION)
    waves_pcm16 = np.zeros((len(cv_df), n_len), dtype=np.int16)
    labels_onehot = np.zeros((len(cv_df), num_classes), dtype=np.float32)
    class_indices = np.zeros((len(cv_df),), dtype=np.int32)
    folds = cv_df["fold"].to_numpy(dtype=np.int32)

    for i, row in cv_df.iterrows():
        path = resolve_audio_path(row["filename"])
        if path is None or not path.exists():
            raise FileNotFoundError(f"Missing core audio file: {row['filename']}")
        waves_pcm16[i] = _to_pcm16(_load_wav_mono(path, target_sr=PANNS_SAMPLE_RATE))
        cidx = int(class_to_idx[row["category"]])
        class_indices[i] = cidx
        labels_onehot[i, cidx] = 1.0

    manifest_path = config.DATA_DIR / "external_curated_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    ms_train = _filter_nonspeech_noises(manifest.get("ms_snsd_noises", {}).get("train_noise", []))
    ms_val = _filter_nonspeech_noises(manifest.get("ms_snsd_noises", {}).get("val_noise", []))

    unk_val_list: List[np.ndarray] = []
    for rec in manifest.get("unknown_val_clips", []):
        p = Path(rec["path"])
        if p.exists() and not any(tok in p.name for tok in ("Babble", "Neighbor")):
            unk_val_list.append(_to_pcm16(_load_wav_mono(p, target_sr=PANNS_SAMPLE_RATE)))

    weak_recs = []
    for rec in manifest.get("weak_class_clips", []):
        p = Path(rec["path"])
        cls_name = rec["category"]
        if p.exists() and cls_name in class_to_idx:
            weak_recs.append({
                "category": cls_name,
                "class_idx": int(class_to_idx[cls_name]),
                "fold": int(rec["fold"]),
                "wave_pcm16": _to_pcm16(_load_wav_mono(p, target_sr=PANNS_SAMPLE_RATE)),
            })

    logger.info(
        "Loaded CV core=%d | extra_weak=%d | unk_val=%d | ms_train=%d | ms_val=%d",
        len(cv_df), len(weak_recs), len(unk_val_list), len(ms_train), len(ms_val),
    )

    return {
        "df": cv_df,
        "class_to_idx": class_to_idx,
        "idx_to_class": {int(v): k for k, v in class_to_idx.items()},
        "num_classes": num_classes,
        "waves_pcm16": waves_pcm16,
        "labels_onehot": labels_onehot,
        "class_indices": class_indices,
        "folds": folds,
        "weak_recs": weak_recs,
        "unk_val_pcm16": np.stack(unk_val_list, axis=0) if unk_val_list else np.zeros((0, n_len), np.int16),
        "ms_train": ms_train,
        "ms_val": ms_val,
    }


def build_within_fold_eval_suites(data: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    """Build identical deterministic within-fold noisy/overlap validation waveforms per fold."""
    suites: Dict[int, Dict[str, Any]] = {}
    waves_pcm16 = data["waves_pcm16"]
    cidx = data["class_indices"]
    folds = data["folds"]
    num_classes = data["num_classes"]
    n_len = waves_pcm16.shape[1]

    for val_f in (1, 2, 3, 4):
        rng = np.random.default_rng(7000 + val_f)
        f_idx = np.where(folds == val_f)[0]

        strat_idx: List[int] = []
        for c in range(num_classes):
            c_matches = f_idx[cidx[f_idx] == c]
            strat_idx.extend(c_matches[:2].tolist())
        strat_arr = np.array(strat_idx, dtype=np.int32)

        synth_waves: Dict[int, np.ndarray] = {}
        for snr in (10, 5, 0):
            noisy = np.zeros((len(strat_arr), n_len), dtype=np.int16)
            for j, idx in enumerate(strat_arr):
                kind = "white" if j % 2 == 0 else "pink"
                n_wav = _make_synth_noise(n_len, kind, rng)
                noisy[j] = _to_pcm16(_mix_with_snr(_from_pcm16(waves_pcm16[idx]), n_wav, snr_db=float(snr), rng=rng))
            synth_waves[snr] = noisy

        real_waves: Dict[int, np.ndarray] = {}
        if data["ms_val"]:
            ms_list = data["ms_val"]
            for snr in (10, 5):
                noisy = np.zeros((len(strat_arr), n_len), dtype=np.int16)
                for j, idx in enumerate(strat_arr):
                    n_wav = ms_list[(j + val_f) % len(ms_list)]
                    noisy[j] = _to_pcm16(_mix_with_snr(_from_pcm16(waves_pcm16[idx]), n_wav, snr_db=float(snr), rng=rng))
                real_waves[snr] = noisy

        n_ov = len(strat_arr)
        ov_waves = np.zeros((n_ov, n_len), dtype=np.int16)
        ov_labels = np.zeros((n_ov, num_classes), dtype=np.float32)
        for j in range(n_ov):
            idx_a = strat_arr[j]
            other_pool = f_idx[cidx[f_idx] != cidx[idx_a]]
            idx_b = int(rng.choice(other_pool))
            alpha = float(rng.uniform(0.55, 0.90))
            mix = _from_pcm16(waves_pcm16[idx_a]) + alpha * _from_pcm16(waves_pcm16[idx_b])
            peak = float(np.max(np.abs(mix)))
            if peak > 1e-6:
                mix = (mix / peak * 0.95).astype(np.float32)
            ov_waves[j] = _to_pcm16(mix)
            ov_labels[j, cidx[idx_a]] = 1.0
            ov_labels[j, cidx[idx_b]] = 1.0

        suites[val_f] = {
            "val_indices": f_idx,
            "strat_indices": strat_arr,
            "strat_y": cidx[strat_arr],
            "synth_waves": synth_waves,
            "real_waves": real_waves,
            "ov_waves": ov_waves,
            "ov_labels": ov_labels,
        }
    return suites


def build_within_fold_train_pools(
    data: Dict[str, Any],
    stage: str,
    weak_classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Pre-generate strictly within-fold augmented & overlap training pools (zero cross-fold leakage)."""
    waves_pcm16 = data["waves_pcm16"]
    cidx = data["class_indices"]
    folds = data["folds"]
    num_classes = data["num_classes"]
    n_len = waves_pcm16.shape[1]

    rng = np.random.default_rng(2026 if stage == "core" else 4096)
    aug_waves: List[np.ndarray] = []
    aug_labels: List[np.ndarray] = []
    aug_folds: List[int] = []

    for f in (1, 2, 3, 4):
        f_idx = np.where(folds == f)[0]
        for idx in f_idx:
            w = _from_pcm16(waves_pcm16[idx])
            shift = int(rng.integers(-PANNS_SAMPLE_RATE // 3, PANNS_SAMPLE_RATE // 3 + 1))
            w = np.clip(np.roll(w, shift) * float(rng.uniform(0.70, 1.10)), -1.0, 1.0).astype(np.float32)

            use_real = (stage == "augmented") and bool(data["ms_train"]) and (rng.random() < 0.70)
            if use_real:
                n_wav = data["ms_train"][int(rng.integers(0, len(data["ms_train"])))]
                w = _mix_with_snr(w, n_wav, snr_db=float(rng.uniform(4.0, 14.0)), rng=rng)
            elif rng.random() < 0.55:
                kind = "pink" if rng.random() < 0.6 else "white"
                n_wav = _make_synth_noise(n_len, kind, rng)
                w = _mix_with_snr(w, n_wav, snr_db=float(rng.uniform(4.0, 16.0)), rng=rng)

            y = np.zeros(num_classes, dtype=np.float32)
            y[cidx[idx]] = 1.0
            aug_waves.append(_to_pcm16(w))
            aug_labels.append(y)
            aug_folds.append(f)

        # Within-fold 2-sound overlaps
        for _ in range(120):
            i_a = int(rng.choice(f_idx))
            i_b = int(rng.choice(f_idx[cidx[f_idx] != cidx[i_a]]))
            alpha = float(rng.uniform(0.50, 0.95))
            mix = _from_pcm16(waves_pcm16[i_a]) + alpha * _from_pcm16(waves_pcm16[i_b])
            peak = float(np.max(np.abs(mix)))
            if peak > 1e-6:
                mix = (mix / peak * 0.94).astype(np.float32)
            y = np.zeros(num_classes, dtype=np.float32)
            y[cidx[i_a]] = 1.0
            y[cidx[i_b]] = 1.0
            aug_waves.append(_to_pcm16(mix))
            aug_labels.append(y)
            aug_folds.append(f)

        # Pure stationary noise negatives (y=0)
        for k_neg in range(12):
            kind = "white" if k_neg % 2 == 0 else "pink"
            nw = _make_synth_noise(n_len, kind, rng) * float(rng.uniform(0.05, 0.35))
            aug_waves.append(_to_pcm16(nw))
            aug_labels.append(np.zeros(num_classes, dtype=np.float32))
            aug_folds.append(f)

    added_extra = 0
    if stage == "augmented" and data["weak_recs"]:
        target_weak_set = set(weak_classes) if weak_classes else None
        extra_counts_by_cls: Dict[str, int] = {}
        for rec in data["weak_recs"]:
            if target_weak_set and rec["category"] not in target_weak_set:
                continue
            rf = rec["fold"]
            w = _from_pcm16(rec["wave_pcm16"])
            y = np.zeros(num_classes, dtype=np.float32)
            y[rec["class_idx"]] = 1.0
            aug_waves.append(_to_pcm16(w))
            aug_labels.append(y)
            aug_folds.append(rf)
            added_extra += 1
            extra_counts_by_cls[rec["category"]] = extra_counts_by_cls.get(rec["category"], 0) + 1
            shift = int(rng.integers(-PANNS_SAMPLE_RATE // 4, PANNS_SAMPLE_RATE // 4 + 1))
            w_shift = np.roll(w, shift)
            if data["ms_train"]:
                n_wav = data["ms_train"][int(rng.integers(0, len(data["ms_train"])))]
                w_shift = _mix_with_snr(w_shift, n_wav, snr_db=float(rng.uniform(6.0, 16.0)), rng=rng)
            aug_waves.append(_to_pcm16(w_shift))
            aug_labels.append(y)
            aug_folds.append(rf)

        # For weak classes with < 4 extra external recordings (e.g. helicopter, mouse_click),
        # synthesize 1 additional within-fold realistic MS-SNSD + temporal shift variant per clip
        if target_weak_set:
            scarce_cls = {c for c in target_weak_set if extra_counts_by_cls.get(c, 0) < 4}
            idx_to_cls = data["idx_to_class"]
            for i_clip in range(len(waves_pcm16)):
                cname = idx_to_cls[int(cidx[i_clip])]
                if cname not in scarce_cls:
                    continue
                rf = int(folds[i_clip])
                w = _from_pcm16(waves_pcm16[i_clip])
                shift = int(rng.integers(-PANNS_SAMPLE_RATE // 3, PANNS_SAMPLE_RATE // 3 + 1))
                w_aug = np.clip(np.roll(w, shift) * float(rng.uniform(0.75, 1.05)), -1.0, 1.0).astype(np.float32)
                if data["ms_train"]:
                    n_wav = data["ms_train"][int(rng.integers(0, len(data["ms_train"])))]
                    w_aug = _mix_with_snr(w_aug, n_wav, snr_db=float(rng.uniform(8.0, 18.0)), rng=rng)
                y = np.zeros(num_classes, dtype=np.float32)
                y[cidx[i_clip]] = 1.0
                aug_waves.append(_to_pcm16(w_aug))
                aug_labels.append(y)
                aug_folds.append(rf)

    logger.info("Built stage=%s train pool -> total_aug=%d (core=%d, extra_weak_orig=%d)",
                stage, len(aug_waves), len(waves_pcm16), added_extra)
    return {
        "aug_waves_pcm16": np.stack(aug_waves, axis=0),
        "aug_labels": np.stack(aug_labels, axis=0),
        "aug_folds": np.array(aug_folds, dtype=np.int32),
        "added_extra_clips": added_extra,
    }


# ---------------------------------------------------------------------------
# Standardized Evaluation & Calibration Metrics
# ---------------------------------------------------------------------------

def _evaluate_predictions(
    probs_clean: np.ndarray,
    y_true_idx: np.ndarray,
    y_true_onehot: np.ndarray,
    probs_ov: np.ndarray,
    y_ov: np.ndarray,
    probs_synth: Dict[int, np.ndarray],
    probs_real: Dict[int, np.ndarray],
    strat_y: np.ndarray,
    probs_unk: np.ndarray,
) -> Dict[str, Any]:
    y_pred_top1 = np.argmax(probs_clean, axis=1)
    acc = float(accuracy_score(y_true_idx, y_pred_top1))
    top3 = np.argsort(-probs_clean, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true_idx[i] in top3[i] for i in range(len(y_true_idx))]))
    macro_f1 = float(f1_score(y_true_idx, y_pred_top1, average="macro", zero_division=0))
    per_cls_f1 = f1_score(y_true_idx, y_pred_top1, labels=np.arange(probs_clean.shape[1]), average=None, zero_division=0)
    mean_ap = float(average_precision_score(y_true_onehot, probs_clean, average="macro"))

    pred_ov_bin = (probs_ov >= config.DETECTION_THRESHOLD).astype(np.int32)
    ov_micro_f1 = float(f1_score(y_ov, pred_ov_bin, average="micro", zero_division=0))
    ov_macro_f1 = float(f1_score(y_ov, pred_ov_bin, average="macro", zero_division=0))

    synth_acc = {str(snr): float(accuracy_score(strat_y, np.argmax(p, axis=1))) for snr, p in probs_synth.items()}
    real_acc = {str(snr): float(accuracy_score(strat_y, np.argmax(p, axis=1))) for snr, p in probs_real.items()}

    known_max = np.max(probs_clean, axis=1)
    unk_max = np.max(probs_unk, axis=1) if len(probs_unk) else np.zeros((0,), np.float32)

    def_far = float(np.mean(unk_max >= config.DETECTION_THRESHOLD)) if len(unk_max) else 0.0
    def_rej = 1.0 - def_far
    def_mdr = float(np.mean(known_max < config.DETECTION_THRESHOLD))

    if len(unk_max) >= 4:
        unk_cal, unk_eval = unk_max[::2], unk_max[1::2]
        known_cal, known_eval = known_max[::2], known_max[1::2]
        best_score = -1e9
        best_thr = config.DETECTION_THRESHOLD
        for cand in np.linspace(0.20, 0.85, 66):
            rej_c = float(np.mean(unk_cal < cand))
            mdr_c = float(np.mean(known_cal < cand))
            score = rej_c - mdr_c - max(0.0, mdr_c - 0.15) * 1.5
            if score > best_score:
                best_score = score
                best_thr = float(cand)
        cal_far = float(np.mean(unk_eval >= best_thr))
        cal_rej = 1.0 - cal_far
        cal_mdr = float(np.mean(known_eval < best_thr))
    else:
        best_thr = config.DETECTION_THRESHOLD
        cal_far, cal_rej, cal_mdr = def_far, def_rej, def_mdr

    return {
        "clean_accuracy": acc,
        "clean_top3_accuracy": top3_acc,
        "clean_macro_f1": macro_f1,
        "clean_mAP": mean_ap,
        "overlap_micro_f1": ov_micro_f1,
        "overlap_macro_f1": ov_macro_f1,
        "synth_noise_accuracy": synth_acc,
        "realistic_noise_accuracy": real_acc,
        "unknown_default_far": def_far,
        "unknown_default_rejection": def_rej,
        "known_default_mdr": def_mdr,
        "unknown_calibrated_threshold": best_thr,
        "unknown_calibrated_far": cal_far,
        "unknown_calibrated_rejection": cal_rej,
        "known_calibrated_mdr": cal_mdr,
        "per_class_f1": [float(v) for v in per_cls_f1],
    }


def _aggregate_cv_metrics(fold_results: Dict[int, Dict[str, Any]], idx_to_class: Dict[int, str]) -> Dict[str, Any]:
    scalar_keys = [
        "clean_accuracy", "clean_top3_accuracy", "clean_macro_f1", "clean_mAP",
        "overlap_micro_f1", "overlap_macro_f1",
        "unknown_default_far", "unknown_default_rejection", "known_default_mdr",
        "unknown_calibrated_threshold", "unknown_calibrated_far",
        "unknown_calibrated_rejection", "known_calibrated_mdr",
    ]
    summary: Dict[str, Any] = {"folds": fold_results, "summary": {}}
    for k in scalar_keys:
        vals = [fold_results[f][k] for f in sorted(fold_results)]
        summary["summary"][k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    for noise_key in ("synth_noise_accuracy", "realistic_noise_accuracy"):
        snrs = sorted(fold_results[1][noise_key].keys(), key=lambda x: int(x), reverse=True)
        summary["summary"][noise_key] = {}
        for snr in snrs:
            vals = [fold_results[f][noise_key][snr] for f in sorted(fold_results)]
            summary["summary"][noise_key][snr] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    pcf1_mat = np.array([fold_results[f]["per_class_f1"] for f in sorted(fold_results)], dtype=np.float32)
    pcf1_mean = np.mean(pcf1_mat, axis=0)
    per_class_summary = {idx_to_class[i]: float(pcf1_mean[i]) for i in range(len(pcf1_mean))}
    summary["summary"]["per_class_f1_mean"] = dict(sorted(per_class_summary.items(), key=lambda kv: kv[1]))
    return summary


# ---------------------------------------------------------------------------
# CV Loops
# ---------------------------------------------------------------------------

def _run_frozen_embedding_cv(
    model_name: str,
    builder_fn: Callable[[int], Any],
    core_feats: np.ndarray,
    core_y_onehot: np.ndarray,
    core_y_idx: np.ndarray,
    core_folds: np.ndarray,
    aug_feats: np.ndarray,
    aug_y_onehot: np.ndarray,
    aug_folds: np.ndarray,
    suite_feats: Dict[int, Dict[str, Any]],
    unk_feats: np.ndarray,
    idx_to_class: Dict[int, str],
    epochs: int = 32,
) -> Dict[str, Any]:
    import tensorflow as tf
    from tensorflow import keras

    num_classes = len(idx_to_class)
    fold_results: Dict[int, Dict[str, Any]] = {}
    t_start = time.perf_counter()

    for val_f in (1, 2, 3, 4):
        keras.utils.set_random_seed(42 + val_f)
        tr_core = core_folds != val_f
        va_core = core_folds == val_f
        tr_aug = aug_folds != val_f

        X_tr = np.concatenate([core_feats[tr_core], aug_feats[tr_aug]], axis=0)
        y_tr = np.concatenate([core_y_onehot[tr_core], aug_y_onehot[tr_aug]], axis=0)
        X_va = core_feats[va_core]
        y_va_oh = core_y_onehot[va_core]
        y_va_idx = core_y_idx[va_core]

        perm = np.random.default_rng(100 + val_f).permutation(len(X_tr))
        X_tr, y_tr = X_tr[perm], y_tr[perm]

        model = builder_fn(num_classes)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        )
        cbs = [
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0),
        ]
        model.fit(X_tr, y_tr, validation_data=(X_va, y_va_oh), epochs=epochs, batch_size=64, callbacks=cbs, verbose=0)

        sf_d = suite_feats[val_f]
        probs_clean = model.predict(X_va, batch_size=64, verbose=0)
        probs_ov = model.predict(sf_d["ov_feats"], batch_size=64, verbose=0)
        probs_synth = {snr: model.predict(arr, batch_size=64, verbose=0) for snr, arr in sf_d["synth_feats"].items()}
        probs_real = {snr: model.predict(arr, batch_size=64, verbose=0) for snr, arr in sf_d["real_feats"].items()}
        probs_unk = model.predict(unk_feats, batch_size=64, verbose=0) if len(unk_feats) else np.zeros((0, num_classes))

        res = _evaluate_predictions(
            probs_clean, y_va_idx, y_va_oh, probs_ov, sf_d["ov_labels"],
            probs_synth, probs_real, sf_d["strat_y"], probs_unk,
        )
        fold_results[val_f] = res
        logger.info(
            "[%s] Fold %d: Acc=%.2f%% | MacroF1=%.2f%% | OverlapF1=%.2f%% | Real10=%.2f%% | FAR=%.2f%%",
            model_name, val_f,
            res["clean_accuracy"] * 100, res["clean_macro_f1"] * 100,
            res["overlap_micro_f1"] * 100,
            res["realistic_noise_accuracy"].get("10", 0.0) * 100,
            res["unknown_calibrated_far"] * 100,
        )
        tf.keras.backend.clear_session()
        gc.collect()

    out = _aggregate_cv_metrics(fold_results, idx_to_class)
    out["train_eval_seconds"] = round(time.perf_counter() - t_start, 2)
    return out


def _run_yamnet_finetuned_cv(
    model_name: str,
    core_patches: np.ndarray,
    core_embs: np.ndarray,
    core_y_onehot: np.ndarray,
    core_y_idx: np.ndarray,
    core_folds: np.ndarray,
    aug_patches: np.ndarray,
    aug_embs: np.ndarray,
    aug_y_onehot: np.ndarray,
    aug_folds: np.ndarray,
    suite_patches: Dict[int, Dict[str, Any]],
    unk_patches: np.ndarray,
    idx_to_class: Dict[int, str],
) -> Dict[str, Any]:
    import tensorflow as tf
    from tensorflow import keras

    num_classes = len(idx_to_class)
    fold_results: Dict[int, Dict[str, Any]] = {}
    t_start = time.perf_counter()

    for val_f in (1, 2, 3, 4):
        keras.utils.set_random_seed(42 + val_f)
        tr_core = core_folds != val_f
        va_core = core_folds == val_f
        tr_aug = aug_folds != val_f

        X_tr_e = np.concatenate([core_embs[tr_core], aug_embs[tr_aug]], axis=0)
        y_tr = np.concatenate([core_y_onehot[tr_core], aug_y_onehot[tr_aug]], axis=0)
        X_va_e = core_embs[va_core]
        y_va_oh = core_y_onehot[va_core]
        y_va_idx = core_y_idx[va_core]

        perm = np.random.default_rng(100 + val_f).permutation(len(X_tr_e))
        head_model = build_yamnet_head_model(num_classes=num_classes)
        head_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        )
        head_model.fit(
            X_tr_e[perm], y_tr[perm], validation_data=(X_va_e, y_va_oh),
            epochs=25, batch_size=64,
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0),
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=0),
            ],
            verbose=0,
        )

        X_tr_p = np.concatenate([core_patches[tr_core], aug_patches[tr_aug]], axis=0)[perm]
        X_va_p = core_patches[va_core]

        full_model = build_yamnet_sed_model(num_classes=num_classes, trainable_backbone=True)
        copy_yamnet_head_weights(head_model, full_model)
        bb = full_model.get_layer("yamnet_backbone")
        for layer in bb.layers:
            layer.trainable = any(f"layer{k}" in layer.name for k in (12, 13, 14))

        full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        )
        full_model.fit(
            X_tr_p, y_tr[perm], validation_data=(X_va_p, y_va_oh),
            epochs=4, batch_size=32,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1)],
            verbose=2,
        )

        sp = suite_patches[val_f]
        probs_clean = full_model.predict(X_va_p, batch_size=64, verbose=0)
        probs_ov = full_model.predict(sp["ov_feats"], batch_size=64, verbose=0)
        probs_synth = {snr: full_model.predict(arr, batch_size=64, verbose=0) for snr, arr in sp["synth_feats"].items()}
        probs_real = {snr: full_model.predict(arr, batch_size=64, verbose=0) for snr, arr in sp["real_feats"].items()}
        probs_unk = full_model.predict(unk_patches, batch_size=64, verbose=0) if len(unk_patches) else np.zeros((0, num_classes))

        res = _evaluate_predictions(
            probs_clean, y_va_idx, y_va_oh, probs_ov, sp["ov_labels"],
            probs_synth, probs_real, sp["strat_y"], probs_unk,
        )
        fold_results[val_f] = res
        logger.info(
            "[%s] Fold %d: Acc=%.2f%% | MacroF1=%.2f%% | OverlapF1=%.2f%% | Real10=%.2f%% | FAR=%.2f%%",
            model_name, val_f,
            res["clean_accuracy"] * 100, res["clean_macro_f1"] * 100,
            res["overlap_micro_f1"] * 100,
            res["realistic_noise_accuracy"].get("10", 0.0) * 100,
            res["unknown_calibrated_far"] * 100,
        )
        tf.keras.backend.clear_session()
        gc.collect()

    out = _aggregate_cv_metrics(fold_results, idx_to_class)
    out["train_eval_seconds"] = round(time.perf_counter() - t_start, 2)
    return out


def _run_mobilenet_cv(
    model_name: str,
    core_specs: np.ndarray,
    core_y_onehot: np.ndarray,
    core_y_idx: np.ndarray,
    core_folds: np.ndarray,
    aug_specs: np.ndarray,
    aug_y_onehot: np.ndarray,
    aug_folds: np.ndarray,
    suite_specs: Dict[int, Dict[str, Any]],
    unk_specs: np.ndarray,
    idx_to_class: Dict[int, str],
) -> Dict[str, Any]:
    import tensorflow as tf
    from tensorflow import keras

    num_classes = len(idx_to_class)
    fold_results: Dict[int, Dict[str, Any]] = {}
    t_start = time.perf_counter()

    for val_f in (1, 2, 3, 4):
        keras.utils.set_random_seed(42 + val_f)
        tr_core = core_folds != val_f
        va_core = core_folds == val_f
        tr_aug = aug_folds != val_f

        X_tr = np.concatenate([core_specs[tr_core], aug_specs[tr_aug]], axis=0)
        y_tr = np.concatenate([core_y_onehot[tr_core], aug_y_onehot[tr_aug]], axis=0)
        X_va = core_specs[va_core]
        y_va_oh = core_y_onehot[va_core]
        y_va_idx = core_y_idx[va_core]

        perm = np.random.default_rng(100 + val_f).permutation(len(X_tr))
        X_tr, y_tr = X_tr[perm], y_tr[perm]

        model = build_mobilenet_v2_sed_lite(num_classes=num_classes, learning_rate=1e-3)
        bb = next((l for l in model.layers if "mobilenetv2" in l.name.lower()), None)
        if bb is not None:
            bb.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        )
        model.fit(
            X_tr, y_tr, validation_data=(X_va, y_va_oh),
            epochs=8, batch_size=32,
            callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=0)],
            verbose=2,
        )

        if bb is not None:
            bb.trainable = True
            for l in bb.layers[:-25]:
                l.trainable = False
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=2e-4),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        )
        model.fit(
            X_tr, y_tr, validation_data=(X_va, y_va_oh),
            epochs=10, batch_size=32,
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=0),
            ],
            verbose=2,
        )

        ss = suite_specs[val_f]
        probs_clean = model.predict(X_va, batch_size=64, verbose=0)
        probs_ov = model.predict(ss["ov_feats"], batch_size=64, verbose=0)
        probs_synth = {snr: model.predict(arr, batch_size=64, verbose=0) for snr, arr in ss["synth_feats"].items()}
        probs_real = {snr: model.predict(arr, batch_size=64, verbose=0) for snr, arr in ss["real_feats"].items()}
        probs_unk = model.predict(unk_specs, batch_size=64, verbose=0) if len(unk_specs) else np.zeros((0, num_classes))

        res = _evaluate_predictions(
            probs_clean, y_va_idx, y_va_oh, probs_ov, ss["ov_labels"],
            probs_synth, probs_real, ss["strat_y"], probs_unk,
        )
        fold_results[val_f] = res
        logger.info(
            "[%s] Fold %d: Acc=%.2f%% | MacroF1=%.2f%% | OverlapF1=%.2f%% | Real10=%.2f%% | FAR=%.2f%%",
            model_name, val_f,
            res["clean_accuracy"] * 100, res["clean_macro_f1"] * 100,
            res["overlap_micro_f1"] * 100,
            res["realistic_noise_accuracy"].get("10", 0.0) * 100,
            res["unknown_calibrated_far"] * 100,
        )
        tf.keras.backend.clear_session()
        gc.collect()

    out = _aggregate_cv_metrics(fold_results, idx_to_class)
    out["train_eval_seconds"] = round(time.perf_counter() - t_start, 2)
    return out


def _extract_suite_for(eval_suites: Dict[int, Dict[str, Any]], fn: Callable[[np.ndarray], np.ndarray]) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for val_f, s in eval_suites.items():
        out[val_f] = {
            "strat_y": s["strat_y"],
            "ov_labels": s["ov_labels"],
            "ov_feats": fn(s["ov_waves"]),
            "synth_feats": {snr: fn(arr) for snr, arr in s["synth_waves"].items()},
            "real_feats": {snr: fn(arr) for snr, arr in s["real_waves"].items()},
        }
    return out


def _save_cv_results(payload: Dict[str, Any], path: Path = CV_RESULTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Low-RAM Sequential Orchestration Across Stage A and Stage B
# ---------------------------------------------------------------------------

def run_benchmark(stages: Tuple[str, ...] = ("core", "augmented")) -> Dict[str, Any]:
    """Run fair 4-Fold CV (Folds 1-4) processing one model family at a time for low peak RAM."""
    data = load_cv_dataset_and_assets()
    eval_suites = build_within_fold_eval_suites(data)
    idx_to_class = data["idx_to_class"]

    results: Dict[str, Any] = {}
    if CV_RESULTS_PATH.exists():
        try:
            results = json.loads(CV_RESULTS_PATH.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    results["protocol"] = {
        "cv_folds": [1, 2, 3, 4],
        "held_out_test_fold": 5,
        "core_cv_clips": int(len(data["waves_pcm16"])),
        "num_classes": int(data["num_classes"]),
        "unknown_val_clips": int(len(data["unk_val_pcm16"])),
        "ms_snsd_val_noise_files": int(len(data["ms_val"])),
        "ms_snsd_train_noise_files": int(len(data["ms_train"])),
    }

    pool_core = build_within_fold_train_pools(data, stage="core") if "core" in stages else None

    # ---- Phase 1: YAMNet Family (Stage A) ----
    if "core" in stages and pool_core is not None:
        stage_a = results.setdefault("stage_a_core", {})

        # ---- Phase 1: YAMNet Family (Stage A) ----
        need_yam_frozen = "yamnet_sed_frozen" not in stage_a
        need_yam_ft = "yamnet_sed_finetuned" not in stage_a
        if need_yam_frozen or need_yam_ft:
            logger.info("=== Stage A (Core Folds 1-4): Extracting YAMNet features ===")
            yam_bb = build_yamnet_backbone()
            core_yam_p = _batch_compute_yamnet_patches(data["waves_pcm16"])
            core_yam_e = _batch_compute_yamnet_embeddings(core_yam_p, yam_bb)
            unk_yam_p = _batch_compute_yamnet_patches(data["unk_val_pcm16"])
            unk_yam_e = _batch_compute_yamnet_embeddings(unk_yam_p, yam_bb)
            suite_yam_p = _extract_suite_for(eval_suites, _batch_compute_yamnet_patches)
            suite_yam_e = {
                f: {
                    "strat_y": d["strat_y"],
                    "ov_labels": d["ov_labels"],
                    "ov_feats": _batch_compute_yamnet_embeddings(d["ov_feats"], yam_bb),
                    "synth_feats": {s: _batch_compute_yamnet_embeddings(a, yam_bb) for s, a in d["synth_feats"].items()},
                    "real_feats": {s: _batch_compute_yamnet_embeddings(a, yam_bb) for s, a in d["real_feats"].items()},
                }
                for f, d in suite_yam_p.items()
            }
            aug_yam_p = _batch_compute_yamnet_patches(pool_core["aug_waves_pcm16"])
            aug_yam_e = _batch_compute_yamnet_embeddings(aug_yam_p, yam_bb)

            if need_yam_frozen:
                stage_a["yamnet_sed_frozen"] = _run_frozen_embedding_cv(
                    "yamnet_sed_frozen", lambda nc: build_yamnet_head_model(num_classes=nc),
                    core_yam_e, data["labels_onehot"], data["class_indices"], data["folds"],
                    aug_yam_e, pool_core["aug_labels"], pool_core["aug_folds"],
                    suite_yam_e, unk_yam_e, idx_to_class,
                )
                _save_cv_results(results)

            if need_yam_ft:
                stage_a["yamnet_sed_finetuned"] = _run_yamnet_finetuned_cv(
                    "yamnet_sed_finetuned",
                    core_yam_p, core_yam_e, data["labels_onehot"], data["class_indices"], data["folds"],
                    aug_yam_p, aug_yam_e, pool_core["aug_labels"], pool_core["aug_folds"],
                    suite_yam_p, unk_yam_p, idx_to_class,
                )
                _save_cv_results(results)

            del core_yam_p, core_yam_e, unk_yam_p, unk_yam_e, suite_yam_p, suite_yam_e, aug_yam_p, aug_yam_e, yam_bb
            gc.collect()

        # ---- Phase 2: PANNs Cnn14 Family (Stage A) ----
        if "panns_cnn14_frozen" not in stage_a:
            logger.info("=== Stage A (Core Folds 1-4): Extracting PANNs Cnn14 embeddings ===")
            cnn14 = build_panns_cnn14_backbone()
            core_panns = _batch_compute_panns_embeddings(data["waves_pcm16"], cnn14)
            unk_panns = _batch_compute_panns_embeddings(data["unk_val_pcm16"], cnn14)
            suite_panns = _extract_suite_for(eval_suites, lambda arr: _batch_compute_panns_embeddings(arr, cnn14))
            aug_panns = _batch_compute_panns_embeddings(pool_core["aug_waves_pcm16"], cnn14)

            stage_a["panns_cnn14_frozen"] = _run_frozen_embedding_cv(
                "panns_cnn14_frozen", lambda nc: build_panns_head_model(num_classes=nc),
                core_panns, data["labels_onehot"], data["class_indices"], data["folds"],
                aug_panns, pool_core["aug_labels"], pool_core["aug_folds"],
                suite_panns, unk_panns, idx_to_class,
            )
            _save_cv_results(results)
            del core_panns, unk_panns, suite_panns, aug_panns, cnn14
            gc.collect()

        # ---- Phase 3: MobileNetV2-SED Lite Baseline (Stage A) ----
        if "mobilenet_v2_sed_lite" not in stage_a:
            logger.info("=== Stage A (Core Folds 1-4): Extracting MobileNetV2 3-ch features ===")
            core_mnet = _batch_compute_mobilenet_specs(data["waves_pcm16"])
            unk_mnet = _batch_compute_mobilenet_specs(data["unk_val_pcm16"])
            suite_mnet = _extract_suite_for(eval_suites, _batch_compute_mobilenet_specs)
            aug_mnet = _batch_compute_mobilenet_specs(pool_core["aug_waves_pcm16"])

            stage_a["mobilenet_v2_sed_lite"] = _run_mobilenet_cv(
                "mobilenet_v2_sed_lite",
                core_mnet, data["labels_onehot"], data["class_indices"], data["folds"],
                aug_mnet, pool_core["aug_labels"], pool_core["aug_folds"],
                suite_mnet, unk_mnet, idx_to_class,
            )
            _save_cv_results(results)
            del core_mnet, unk_mnet, suite_mnet, aug_mnet
            gc.collect()

        del pool_core
        gc.collect()

    # Determine weak classes strictly from Stage A Folds 1-4 CV results (F1 < 0.85)
    stage_a_ref = results.get("stage_a_core", {})
    weak_classes_target: Optional[List[str]] = None
    if stage_a_ref:
        ref_key = "yamnet_sed_frozen" if "yamnet_sed_frozen" in stage_a_ref else next(iter(stage_a_ref))
        pcf1 = stage_a_ref[ref_key]["summary"].get("per_class_f1_mean", {})
        weak_classes_target = [c for c, f1_v in pcf1.items() if f1_v < 0.85]
        if len(weak_classes_target) < 12:
            weak_classes_target = list(pcf1.keys())[:12]
        results["stage_a_weak_classes_targeted"] = {
            "reference_model": ref_key,
            "weak_classes": weak_classes_target,
        }
        _save_cv_results(results)

    # ---- Stage B: Weak-Class Extra Clips + Realistic MS-SNSD Noise ----
    if "augmented" in stages:
        pool_aug = build_within_fold_train_pools(data, stage="augmented", weak_classes=weak_classes_target)
        stage_b = results.setdefault("stage_b_augmented", {})

        need_b_yam_frozen = "yamnet_sed_frozen" not in stage_b
        need_b_yam_ft = "yamnet_sed_finetuned" not in stage_b
        if need_b_yam_frozen or need_b_yam_ft:
            logger.info("=== Stage B (Weak-Class + MS-SNSD Noise Folds 1-4): YAMNet Family ===")
            yam_bb = build_yamnet_backbone()
            core_yam_p = _batch_compute_yamnet_patches(data["waves_pcm16"])
            core_yam_e = _batch_compute_yamnet_embeddings(core_yam_p, yam_bb)
            unk_yam_p = _batch_compute_yamnet_patches(data["unk_val_pcm16"])
            unk_yam_e = _batch_compute_yamnet_embeddings(unk_yam_p, yam_bb)
            suite_yam_p = _extract_suite_for(eval_suites, _batch_compute_yamnet_patches)
            suite_yam_e = {
                f: {
                    "strat_y": d["strat_y"],
                    "ov_labels": d["ov_labels"],
                    "ov_feats": _batch_compute_yamnet_embeddings(d["ov_feats"], yam_bb),
                    "synth_feats": {s: _batch_compute_yamnet_embeddings(a, yam_bb) for s, a in d["synth_feats"].items()},
                    "real_feats": {s: _batch_compute_yamnet_embeddings(a, yam_bb) for s, a in d["real_feats"].items()},
                }
                for f, d in suite_yam_p.items()
            }
            aug_yam_p = _batch_compute_yamnet_patches(pool_aug["aug_waves_pcm16"])
            aug_yam_e = _batch_compute_yamnet_embeddings(aug_yam_p, yam_bb)

            if need_b_yam_frozen:
                stage_b["yamnet_sed_frozen"] = _run_frozen_embedding_cv(
                    "yamnet_sed_frozen_aug", lambda nc: build_yamnet_head_model(num_classes=nc),
                    core_yam_e, data["labels_onehot"], data["class_indices"], data["folds"],
                    aug_yam_e, pool_aug["aug_labels"], pool_aug["aug_folds"],
                    suite_yam_e, unk_yam_e, idx_to_class,
                )
                _save_cv_results(results)

            if need_b_yam_ft:
                stage_b["yamnet_sed_finetuned"] = _run_yamnet_finetuned_cv(
                    "yamnet_sed_finetuned_aug",
                    core_yam_p, core_yam_e, data["labels_onehot"], data["class_indices"], data["folds"],
                    aug_yam_p, aug_yam_e, pool_aug["aug_labels"], pool_aug["aug_folds"],
                    suite_yam_p, unk_yam_p, idx_to_class,
                )
                _save_cv_results(results)
            del core_yam_p, core_yam_e, unk_yam_p, unk_yam_e, suite_yam_p, suite_yam_e, aug_yam_p, aug_yam_e, yam_bb
            gc.collect()

        if "panns_cnn14_frozen" not in stage_b:
            logger.info("=== Stage B (Weak-Class + MS-SNSD Noise Folds 1-4): PANNs Cnn14 ===")
            cnn14 = build_panns_cnn14_backbone()
            core_panns = _batch_compute_panns_embeddings(data["waves_pcm16"], cnn14)
            unk_panns = _batch_compute_panns_embeddings(data["unk_val_pcm16"], cnn14)
            suite_panns = _extract_suite_for(eval_suites, lambda arr: _batch_compute_panns_embeddings(arr, cnn14))
            aug_panns = _batch_compute_panns_embeddings(pool_aug["aug_waves_pcm16"], cnn14)

            stage_b["panns_cnn14_frozen"] = _run_frozen_embedding_cv(
                "panns_cnn14_frozen_aug", lambda nc: build_panns_head_model(num_classes=nc),
                core_panns, data["labels_onehot"], data["class_indices"], data["folds"],
                aug_panns, pool_aug["aug_labels"], pool_aug["aug_folds"],
                suite_panns, unk_panns, idx_to_class,
            )
            _save_cv_results(results)
            del core_panns, unk_panns, suite_panns, aug_panns, cnn14
            gc.collect()

        if "mobilenet_v2_sed_lite" not in stage_b:
            logger.info("=== Stage B (Weak-Class + MS-SNSD Noise Folds 1-4): MobileNetV2-SED Lite ===")
            core_mnet = _batch_compute_mobilenet_specs(data["waves_pcm16"])
            unk_mnet = _batch_compute_mobilenet_specs(data["unk_val_pcm16"])
            suite_mnet = _extract_suite_for(eval_suites, _batch_compute_mobilenet_specs)
            aug_mnet = _batch_compute_mobilenet_specs(pool_aug["aug_waves_pcm16"])

            stage_b["mobilenet_v2_sed_lite"] = _run_mobilenet_cv(
                "mobilenet_v2_sed_lite_aug",
                core_mnet, data["labels_onehot"], data["class_indices"], data["folds"],
                aug_mnet, pool_aug["aug_labels"], pool_aug["aug_folds"],
                suite_mnet, unk_mnet, idx_to_class,
            )
            _save_cv_results(results)
            del core_mnet, unk_mnet, suite_mnet, aug_mnet
            gc.collect()

        del pool_aug
        gc.collect()

    logger.info("All CV benchmark stages completed and saved to %s", CV_RESULTS_PATH)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leak-free 4-Fold CV Benchmark (Folds 1-4)")
    parser.add_argument("--stages", nargs="+", default=["core", "augmented"], choices=["core", "augmented"])
    args = parser.parse_args()
    run_benchmark(stages=tuple(args.stages))
