"""Final model training (Folds 1-3), Fold 4 + negative calibration, ONNX export, and Fold 5 evaluation.

Trains and compares on the exact same training/validation/evaluation setup:
  1. Preserved Fallback: MobileNetV2-SED Lite (22.05 kHz, 3-ch Log-Mel + PCEN + Delta)
  2. Audio-Pretrained Transfer Candidate: YAMNet-SED Fine-Tuned (16 kHz AudioSet + SED Head)

Strict split discipline:
  - Folds 1-3 + Stage-B Folds 1-3 weak-class clips + MS-SNSD noise_train -> Training
  - Fold 4 (408 core clips) + held-out unknown_val (45 clips) -> Threshold & Unknown Calibration
  - Fold 5 (408 core clips) + within-Fold-5 overlaps + MS-SNSD noise_test + unseen unknown_test -> Final Evaluation
"""

import gc
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
import soxr
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.audio_pretrained import (
    PANNS_SAMPLE_RATE,
    YAMNET_NUM_PATCHES,
    YAMNET_SAMPLE_RATE,
    build_panns_cnn14_backbone,
    build_panns_head_model,
    build_yamnet_backbone,
    build_yamnet_head_model,
    build_yamnet_sed_model,
    copy_yamnet_head_weights,
    extract_yamnet_patches,
    prepare_waveform_for_sr,
)
from src.cv_benchmark import (
    _batch_compute_mobilenet_specs,
    _batch_compute_panns_embeddings,
    _batch_compute_yamnet_embeddings,
    _batch_compute_yamnet_patches,
    _filter_nonspeech_noises,
    _from_pcm16,
    _load_wav_mono,
    _make_synth_noise,
    _mix_with_snr,
    _resample_32k,
    _to_pcm16,
    build_within_fold_train_pools,
    load_cv_dataset_and_assets,
)
from src.download_data import resolve_audio_path
from src.feature_extraction import extract_features
from src.model import WeightedMultilabelBCE, build_mobilenet_v2_sed_lite, build_sed_export_model
from src.tflite_utils import convert_model_to_tflite

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _export_keras_to_onnx(keras_model: Any, input_sig: Any, dest_onnx: Path, opset: int = 15) -> Path:
    """Export Keras 3 model cleanly to ONNX via tf2onnx and verify ONNXRuntime load."""
    import tensorflow as tf
    import tf2onnx

    # Disable layout optimization or keep clean static-rank signature
    model_proto, _ = tf2onnx.convert.from_keras(
        keras_model,
        input_signature=[input_sig],
        opset=opset,
    )
    dest_onnx.parent.mkdir(parents=True, exist_ok=True)
    with open(dest_onnx, "wb") as f:
        f.write(model_proto.SerializeToString())

    # Smoke-check exported ONNX
    sess = ort.InferenceSession(str(dest_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    shape = [1 if (d is None or not isinstance(d, int)) else d for d in sess.get_inputs()[0].shape]
    dummy = np.zeros(tuple(shape), dtype=np.float32)
    sess.run(None, {in_name: dummy})
    logger.info("Verified ONNX export -> %s (%.2f MB)", dest_onnx, dest_onnx.stat().st_size / (1024 * 1024))
    return dest_onnx


def calibrate_fold4_and_unknown(
    val_probs: np.ndarray,
    val_y_idx: np.ndarray,
    val_y_onehot: np.ndarray,
    unk_probs: np.ndarray,
    idx_to_class: Dict[int, str],
) -> Dict[str, Any]:
    """Calibrate per-class detection thresholds (Fold 4) and unknown rejection threshold (Fold 4 + unknown_val)."""
    num_classes = len(idx_to_class)
    per_class_thresh: Dict[str, float] = {}
    per_class_val_f1: Dict[str, float] = {}

    for c in range(num_classes):
        cname = idx_to_class[c]
        y_true_c = val_y_onehot[:, c]
        y_score_c = val_probs[:, c]
        best_f1 = -1.0
        best_t = config.DETECTION_THRESHOLD
        for cand in np.linspace(0.25, 0.72, 20):
            y_pred_c = (y_score_c >= cand).astype(np.int32)
            f1_c = float(f1_score(y_true_c, y_pred_c, zero_division=0))
            if f1_c > best_f1:
                best_f1 = f1_c
                best_t = float(cand)
        per_class_thresh[cname] = round(best_t, 3)
        per_class_val_f1[cname] = round(best_f1, 4)

    # Calibrate unknown rejection cutoff using held-out unknown_val + Fold 4 known peaks
    known_peaks = np.max(val_probs, axis=1)
    unk_peaks = np.max(unk_probs, axis=1) if len(unk_probs) else np.zeros((0,), np.float32)

    best_unk_t = config.DETECTION_THRESHOLD
    if len(unk_peaks) > 0:
        best_score = -1e9
        for cand in np.linspace(0.25, 0.90, 66):
            rej_rate = float(np.mean(unk_peaks < cand))
            mdr = float(np.mean(known_peaks < cand))
            # Match CV unknown calibration rule (Youden J with soft penalty beyond 15% MDR)
            score = rej_rate - mdr - max(0.0, mdr - 0.15) * 1.5
            if score > best_score:
                best_score = score
                best_unk_t = float(cand)

    val_pred_top1 = np.argmax(val_probs, axis=1)
    return {
        "global_threshold": round(float(np.median(list(per_class_thresh.values()))), 3),
        "unknown_threshold": round(best_unk_t, 3),
        "per_class_thresholds": per_class_thresh,
        "per_class_val_f1": per_class_val_f1,
        "val_clean_acc": round(float(accuracy_score(val_y_idx, val_pred_top1)), 4),
        "val_clean_macro_f1": round(float(f1_score(val_y_idx, val_pred_top1, average="macro", zero_division=0)), 4),
        "val_unknown_far": round(float(np.mean(unk_peaks >= best_unk_t)), 4) if len(unk_peaks) else 0.0,
        "val_known_mdr": round(float(np.mean(known_peaks < best_unk_t)), 4),
    }


def _train_final_yamnet_sed(
    X_tr_p: np.ndarray,
    y_tr: np.ndarray,
    X_va_p: np.ndarray,
    y_va_oh: np.ndarray,
    num_classes: int,
    finetune_backbone: bool = False,
) -> Tuple[Any, Any, Dict[str, List[float]]]:
    """Train final Folds 1-3 YAMNet-SED (frozen head, plus optional Stage-2 top-block fine-tuning)."""
    from tensorflow import keras

    keras.utils.set_random_seed(config.RANDOM_SEED)
    yam_bb = build_yamnet_backbone()
    X_tr_e = _batch_compute_yamnet_embeddings(X_tr_p, yam_bb)
    X_va_e = _batch_compute_yamnet_embeddings(X_va_p, yam_bb)

    head_model = build_yamnet_head_model(num_classes=num_classes)
    head_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
    )
    h1 = head_model.fit(
        X_tr_e, y_tr,
        validation_data=(X_va_e, y_va_oh),
        epochs=32,
        batch_size=64,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ],
        verbose=2,
    )
    hist_dict = {k: [float(v) for v in vals] for k, vals in h1.history.items()}

    if finetune_backbone:
        full_model = build_yamnet_sed_model(num_classes=num_classes, trainable_backbone=True, return_frame_probs=False)
        copy_yamnet_head_weights(head_model, full_model)
        bb = full_model.get_layer("yamnet_backbone")
        for layer in bb.layers:
            layer.trainable = any(f"layer{k}" in layer.name for k in (12, 13, 14))

        full_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=8e-5),
            loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        )
        h2 = full_model.fit(
            X_tr_p, y_tr,
            validation_data=(X_va_p, y_va_oh),
            epochs=5,
            batch_size=32,
            callbacks=[
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
                keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True, verbose=1),
            ],
            verbose=2,
        )
        for k, vals in h2.history.items():
            if k in hist_dict:
                hist_dict[k].extend([float(v) for v in vals])
        backbone_weights = full_model.get_layer("yamnet_backbone").get_weights()
        head_source = full_model
    else:
        backbone_weights = yam_bb.get_weights()
        head_source = head_model

    export_model = build_yamnet_sed_model(num_classes=num_classes, trainable_backbone=False, return_frame_probs=True)
    export_model.get_layer("yamnet_backbone").set_weights(backbone_weights)
    copy_yamnet_head_weights(head_source, export_model)

    del yam_bb, X_tr_e, X_va_e
    gc.collect()
    return head_source, export_model, hist_dict


def _train_final_panns_head(
    X_tr_p16: np.ndarray,
    y_tr: np.ndarray,
    X_va_p16: np.ndarray,
    y_va_oh: np.ndarray,
    unk_val_p16: np.ndarray,
    idx_to_class: Dict[int, str],
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Train final Folds 1-3 PANNs Cnn14 Frozen SED head + Fold 4 calibration."""
    from tensorflow import keras

    num_classes = len(idx_to_class)
    cnn14 = build_panns_cnn14_backbone()
    X_tr_e = _batch_compute_panns_embeddings(X_tr_p16, cnn14, batch_size=16)
    X_va_e = _batch_compute_panns_embeddings(X_va_p16, cnn14, batch_size=16)
    X_unk_e = _batch_compute_panns_embeddings(unk_val_p16, cnn14, batch_size=16)

    keras.utils.set_random_seed(config.RANDOM_SEED)
    panns_head = build_panns_head_model(num_classes=num_classes)
    panns_head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
    )
    panns_head.fit(
        X_tr_e, y_tr,
        validation_data=(X_va_e, y_va_oh),
        epochs=32,
        batch_size=64,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ],
        verbose=2,
    )
    panns_head.save(str(config.MODELS_DIR / "panns_cnn14_head.keras"))
    return cnn14, panns_head, {"X_va_e": X_va_e, "X_unk_e": X_unk_e}


def _train_final_mobilenet_fallback(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va_oh: np.ndarray,
    num_classes: int,
) -> Tuple[Any, Any]:
    """Train preserved Folds 1-3 MobileNetV2-SED Lite fallback under identical Stage-B data."""
    from tensorflow import keras

    keras.utils.set_random_seed(config.RANDOM_SEED)
    model = build_mobilenet_v2_sed_lite(num_classes=num_classes, learning_rate=1e-3)
    bb = next((l for l in model.layers if "mobilenetv2" in l.name.lower()), None)
    if bb is not None:
        bb.trainable = False
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
    )
    model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va_oh),
        epochs=10,
        batch_size=64,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1)],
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
        X_tr, y_tr,
        validation_data=(X_va, y_va_oh),
        epochs=14,
        batch_size=64,
        callbacks=[
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ],
        verbose=2,
    )

    export_model = build_sed_export_model(model)
    return model, export_model


def load_fold5_and_unseen_test_assets() -> Dict[str, Any]:
    """Load strictly untouched Fold 5 + unseen unknown_test + unseen MS-SNSD noise_test."""
    meta_csv = config.DATA_DIR / "target_esc50.csv"
    df_all = pd.read_csv(meta_csv)
    test_df = df_all[df_all["fold"] == 5].copy().reset_index(drop=True)
    mapping = json.loads((config.MODELS_DIR / "class_mapping.json").read_text(encoding="utf-8"))
    class_to_idx = mapping["class_to_idx"]
    num_classes = len(class_to_idx)

    n_len = PANNS_SAMPLE_RATE * int(config.DURATION)
    waves_pcm16 = np.zeros((len(test_df), n_len), dtype=np.int16)
    y_idx = np.zeros((len(test_df),), dtype=np.int32)
    y_oh = np.zeros((len(test_df), num_classes), dtype=np.float32)

    for i, row in test_df.iterrows():
        p = resolve_audio_path(row["filename"])
        if p is None or not p.exists():
            raise FileNotFoundError(f"Missing Fold 5 clip: {row['filename']}")
        waves_pcm16[i] = _to_pcm16(_load_wav_mono(p, target_sr=PANNS_SAMPLE_RATE))
        ci = int(class_to_idx[row["category"]])
        y_idx[i] = ci
        y_oh[i, ci] = 1.0

    manifest = json.loads((config.DATA_DIR / "external_curated_manifest.json").read_text(encoding="utf-8"))
    ms_test_nonspeech = _filter_nonspeech_noises(manifest.get("ms_snsd_noises", {}).get("test_noise", []))

    unk_test_list: List[np.ndarray] = []
    unk_test_sources: List[str] = []
    for rec in manifest.get("unknown_test_clips", []):
        p = Path(rec["path"])
        if p.exists() and not any(tok in p.name for tok in ("Babble", "Neighbor")):
            unk_test_list.append(_to_pcm16(_load_wav_mono(p, target_sr=PANNS_SAMPLE_RATE)))
            unk_test_sources.append(rec.get("source", p.name))

    # Deterministic Fold 5 2-sound overlaps (200 mixtures strictly within Fold 5)
    rng = np.random.default_rng(5555)
    ov_waves = np.zeros((200, n_len), dtype=np.int16)
    ov_labels = np.zeros((200, num_classes), dtype=np.float32)
    for j in range(200):
        ia = j % len(test_df)
        cand_b = np.where(y_idx != y_idx[ia])[0]
        ib = int(rng.choice(cand_b))
        alpha = float(rng.uniform(0.55, 0.90))
        mix = _from_pcm16(waves_pcm16[ia]) + alpha * _from_pcm16(waves_pcm16[ib])
        pk = float(np.max(np.abs(mix)))
        if pk > 1e-6:
            mix = (mix / pk * 0.95).astype(np.float32)
        ov_waves[j] = _to_pcm16(mix)
        ov_labels[j, y_idx[ia]] = 1.0
        ov_labels[j, y_idx[ib]] = 1.0

    return {
        "df": test_df,
        "class_to_idx": class_to_idx,
        "idx_to_class": {int(v): k for k, v in class_to_idx.items()},
        "waves_pcm16": waves_pcm16,
        "y_idx": y_idx,
        "y_onehot": y_oh,
        "ov_waves_pcm16": ov_waves,
        "ov_labels": ov_labels,
        "unk_test_pcm16": np.stack(unk_test_list, axis=0) if unk_test_list else np.zeros((0, n_len), np.int16),
        "unk_test_sources": unk_test_sources,
        "ms_test_nonspeech": ms_test_nonspeech,
    }


def _run_onnx_batched(onnx_path: Path, x: np.ndarray, batch_size: int = 32) -> Tuple[np.ndarray, float]:
    """Run ONNX CPU batched inference returning (probs, avg_latency_ms_per_clip)."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    # Warmup
    _ = sess.run([out_name], {in_name: x[:1].astype(np.float32)})

    t0 = time.perf_counter()
    outs = []
    for s in range(0, len(x), batch_size):
        outs.append(sess.run([out_name], {in_name: x[s : s + batch_size].astype(np.float32)})[0])
    total_ms = (time.perf_counter() - t0) * 1000.0
    probs = np.concatenate(outs, axis=0)
    return probs, round(total_ms / max(len(x), 1), 3)


def evaluate_predictor_on_fold5(
    predict_pcm16_fn: Any,
    model_size_mb: float,
    fold5: Dict[str, Any],
    calib: Dict[str, Any],
    runtime_label: str = "CPU (ONNX Runtime)",
) -> Dict[str, Any]:
    """Evaluate any model uniformly on untouched Fold 5 + unknown_test + synthetic/MS-SNSD noise suites."""
    idx_to_class = fold5["idx_to_class"]
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    y_idx = fold5["y_idx"]
    n_len = fold5["waves_pcm16"].shape[1]

    probs_clean, avg_ms = predict_pcm16_fn(fold5["waves_pcm16"])
    y_pred = np.argmax(probs_clean, axis=1)

    acc = float(accuracy_score(y_idx, y_pred))
    top3 = np.argsort(-probs_clean, axis=1)[:, :3]
    top3_acc = float(np.mean([y_idx[i] in top3[i] for i in range(len(y_idx))]))
    top5 = np.argsort(-probs_clean, axis=1)[:, :5]
    top5_acc = float(np.mean([y_idx[i] in top5[i] for i in range(len(y_idx))]))
    macro_p = float(precision_score(y_idx, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_idx, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_idx, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_idx, y_pred, average="weighted", zero_division=0))

    core16_idx = [fold5["class_to_idx"][c] for c in config.CORE_16_CATEGORIES if c in fold5["class_to_idx"]]
    core16_mask = np.isin(y_idx, core16_idx)
    core16_acc = float(accuracy_score(y_idx[core16_mask], y_pred[core16_mask])) if np.any(core16_mask) else acc
    core16_f1s = [float(f1_score(y_idx == ci, y_pred == ci, zero_division=0)) for ci in core16_idx]
    core16_macro_f1 = float(np.mean(core16_f1s)) if core16_f1s else macro_f1

    cm = confusion_matrix(y_idx, y_pred, labels=np.arange(len(class_names)))
    rep_dict = classification_report(y_idx, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    rep_text = classification_report(y_idx, y_pred, target_names=class_names, digits=4, zero_division=0)

    probs_ov, _ = predict_pcm16_fn(fold5["ov_waves_pcm16"])
    ov_pred = (probs_ov >= config.DETECTION_THRESHOLD).astype(np.int32)
    ov_micro_f1 = float(f1_score(fold5["ov_labels"], ov_pred, average="micro", zero_division=0))
    ov_macro_f1 = float(f1_score(fold5["ov_labels"], ov_pred, average="macro", zero_division=0))
    ov_top3 = np.argsort(-probs_ov, axis=1)[:, :3]
    ov_both_top3 = float(
        np.mean([
            set(np.where(fold5["ov_labels"][k] > 0.5)[0].tolist()).issubset(set(ov_top3[k].tolist()))
            for k in range(len(probs_ov))
        ])
    )

    probs_unk, _ = predict_pcm16_fn(fold5["unk_test_pcm16"])
    known_max = np.max(probs_clean, axis=1)
    unk_max = np.max(probs_unk, axis=1)
    unk_thr = float(calib["unknown_threshold"])
    def_thr = float(config.DETECTION_THRESHOLD)

    rng = np.random.default_rng(9090)
    synth_white = {}
    synth_white_rows = []
    for snr in (20, 10, 5, 0):
        noisy_p16 = np.zeros_like(fold5["waves_pcm16"])
        for i in range(len(noisy_p16)):
            nw = _make_synth_noise(n_len, "white", rng)
            noisy_p16[i] = _to_pcm16(_mix_with_snr(_from_pcm16(fold5["waves_pcm16"][i]), nw, float(snr), rng))
        pn, _ = predict_pcm16_fn(noisy_p16)
        yp_n = np.argmax(pn, axis=1)
        acc_n = round(float(accuracy_score(y_idx, yp_n)) * 100.0, 2)
        f1_n = round(float(f1_score(y_idx, yp_n, average="macro", zero_division=0)) * 100.0, 2)
        top3_n = np.argsort(-pn, axis=1)[:, :3]
        t3_n = round(float(np.mean([y_idx[k] in top3_n[k] for k in range(len(y_idx))])) * 100.0, 2)
        synth_white[str(snr)] = acc_n
        synth_white_rows.append({
            "snr_label": f"{snr} dB SNR (Synthetic White)",
            "snr_db": snr,
            "accuracy_percentage": acc_n,
            "macro_f1_percentage": f1_n,
            "top3_percentage": t3_n,
        })

    mid_burst_rows = []
    synth_pink = {}
    for snr in (10, 5, 0):
        noisy_p16 = np.zeros_like(fold5["waves_pcm16"])
        b_len = int(1.8 * PANNS_SAMPLE_RATE)
        mid_start = (n_len - b_len) // 2
        for i in range(len(noisy_p16)):
            nw = _make_synth_noise(n_len, "pink", rng)
            w_clean = _from_pcm16(fold5["waves_pcm16"][i])
            cs = np.concatenate([[0.0], np.cumsum(w_clean.astype(np.float64) ** 2)])
            best_s = int(np.argmax(cs[b_len:] - cs[:-b_len]))
            burst = w_clean[best_s : best_s + b_len]
            canvas = np.zeros(n_len, dtype=np.float32)
            canvas[mid_start : mid_start + b_len] = burst
            noisy_p16[i] = _to_pcm16(_mix_with_snr(canvas, nw, float(snr), rng))
        pn, _ = predict_pcm16_fn(noisy_p16)
        yp_n = np.argmax(pn, axis=1)
        acc_n = round(float(accuracy_score(y_idx, yp_n)) * 100.0, 2)
        t3_n = round(float(np.mean([y_idx[k] in np.argsort(-pn[k])[:3] for k in range(len(y_idx))])) * 100.0, 2)
        c16_n = round(float(accuracy_score(y_idx[core16_mask], yp_n[core16_mask])) * 100.0, 2) if np.any(core16_mask) else acc_n
        synth_pink[str(snr)] = acc_n
        mid_burst_rows.append({
            "snr_db": snr,
            "mode": f"Pink Mid-Burst ({snr} dB)",
            "accuracy_percentage": acc_n,
            "top3_percentage": t3_n,
            "core_16_accuracy_percentage": c16_n,
            "segment_fused": {
                "accuracy_percentage": acc_n,
                "top3_percentage": t3_n,
                "core_16_accuracy_percentage": c16_n,
            },
        })

    real_ms_test = {}
    real_ms_rows = []
    if fold5["ms_test_nonspeech"]:
        ms_list = fold5["ms_test_nonspeech"]
        for snr in (20, 10, 5, 0):
            noisy_p16 = np.zeros_like(fold5["waves_pcm16"])
            for i in range(len(noisy_p16)):
                nw = ms_list[i % len(ms_list)]
                noisy_p16[i] = _to_pcm16(_mix_with_snr(_from_pcm16(fold5["waves_pcm16"][i]), nw, float(snr), rng))
            pn, _ = predict_pcm16_fn(noisy_p16)
            yp_n = np.argmax(pn, axis=1)
            acc_n = round(float(accuracy_score(y_idx, yp_n)) * 100.0, 2)
            f1_n = round(float(f1_score(y_idx, yp_n, average="macro", zero_division=0)) * 100.0, 2)
            t3_n = round(float(np.mean([y_idx[k] in np.argsort(-pn[k])[:3] for k in range(len(y_idx))])) * 100.0, 2)
            real_ms_test[str(snr)] = acc_n
            real_ms_rows.append({
                "snr_label": f"{snr} dB SNR (MS-SNSD Real Noise)",
                "snr_db": snr,
                "accuracy_percentage": acc_n,
                "macro_f1_percentage": f1_n,
                "top3_percentage": t3_n,
            })

    pure_noise_waves = np.stack([
        _to_pcm16(_make_synth_noise(n_len, "white", rng) * 0.15) for _ in range(40)
    ], axis=0)
    p_noise, _ = predict_pcm16_fn(pure_noise_waves)
    pure_noise_rej_pct = round(float(np.mean(np.max(p_noise, axis=1) < unk_thr)) * 100.0, 2)

    per_class = {
        cname: {
            "precision": round(float(rep_dict[cname]["precision"]), 4),
            "recall": round(float(rep_dict[cname]["recall"]), 4),
            "f1_score": round(float(rep_dict[cname]["f1-score"]), 4),
            "support": int(rep_dict[cname]["support"]),
        }
        for cname in class_names
    }

    group_summary = {}
    for gname, gclasses in config.CATEGORY_GROUPS.items():
        g_idx = [fold5["class_to_idx"][c] for c in gclasses if c in fold5["class_to_idx"]]
        g_mask = np.isin(y_idx, g_idx)
        if np.any(g_mask):
            group_summary[gname] = {
                "accuracy_pct": round(float(accuracy_score(y_idx[g_mask], y_pred[g_mask])) * 100.0, 2),
                "mean_f1_pct": round(float(np.mean([per_class[fold5["idx_to_class"][ci]]["f1_score"] for ci in g_idx])) * 100.0, 2),
                "class_count": len(g_idx),
            }

    return {
        "dataset": f"ESC-50 + Human Talking ({len(class_names)}-Class Fold 5)",
        "total_classes": len(class_names),
        "classes": class_names,
        "accuracy": round(acc, 4),
        "accuracy_percentage": round(acc * 100.0, 2),
        "top3_accuracy": round(top3_acc, 4),
        "top3_accuracy_percentage": round(top3_acc * 100.0, 2),
        "top5_accuracy_percentage": round(top5_acc * 100.0, 2),
        "macro_precision": round(macro_p, 4),
        "macro_precision_percentage": round(macro_p * 100.0, 2),
        "macro_recall": round(macro_r, 4),
        "macro_recall_percentage": round(macro_r * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_percentage": round(macro_f1 * 100.0, 2),
        "weighted_f1": round(weighted_f1, 4),
        "weighted_f1_percentage": round(weighted_f1 * 100.0, 2),
        "core_16_accuracy_percentage": round(core16_acc * 100.0, 2),
        "core_16_macro_f1_percentage": round(core16_macro_f1 * 100.0, 2),
        "multilabel_overlap_micro_f1_pct": round(ov_micro_f1 * 100.0, 2),
        "multilabel_overlap_macro_f1_pct": round(ov_macro_f1 * 100.0, 2),
        "multilabel_both_in_top3_pct": round(ov_both_top3 * 100.0, 2),
        "detection_threshold": round(float(calib["global_threshold"]), 3),
        "unknown_calibrated_threshold": unk_thr,
        "unknown_test_count": int(len(unk_max)),
        "unknown_calibrated_rejection_pct": round(float(np.mean(unk_max < unk_thr)) * 100.0, 2),
        "unknown_calibrated_far_pct": round(float(np.mean(unk_max >= unk_thr)) * 100.0, 2),
        "known_calibrated_mdr_pct": round(float(np.mean(known_max < unk_thr)) * 100.0, 2),
        "unknown_default_far_pct": round(float(np.mean(unk_max >= def_thr)) * 100.0, 2),
        "unknown_default_rejection_pct": round(float(np.mean(unk_max < def_thr)) * 100.0, 2),
        "pure_noise_rejection_pct": pure_noise_rej_pct,
        "avg_inference_latency_ms": avg_ms,
        "inference_device": runtime_label,
        "compute_device": runtime_label,
        "model_size_mb": round(model_size_mb, 2),
        "model_size_kb": round(model_size_mb * 1024.0, 1),
        "num_test_samples": int(len(y_idx)),
        "group_summary": group_summary,
        "confusion_matrix": cm.tolist(),
        "noise_suites": {
            "synthetic_white_snr_acc_pct": synth_white,
            "synthetic_pink_snr_acc_pct": synth_pink,
            "realistic_ms_snsd_test_snr_acc_pct": real_ms_test,
            "synthetic_white_rows": synth_white_rows,
            "mid_burst_pink_rows": mid_burst_rows,
            "realistic_ms_snsd_rows": real_ms_rows,
        },
        "per_class": per_class,
        "_classification_report_text": rep_text,
    }


def evaluate_onnx_on_fold5(
    onnx_path: Path,
    feat_fn: Any,
    fold5: Dict[str, Any],
    calib: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate a standalone ONNX model identically on untouched Fold 5."""
    return evaluate_predictor_on_fold5(
        predict_pcm16_fn=lambda pcm16: _run_onnx_batched(onnx_path, feat_fn(pcm16)),
        model_size_mb=onnx_path.stat().st_size / (1024 * 1024),
        fold5=fold5,
        calib=calib,
        runtime_label="CPU (ONNX Runtime)",
    )


def run_final_training_and_fold5_comparison(
    replace_if_improved: bool = True,
    reuse_trained: bool = False,
) -> Dict[str, Any]:
    """Train final Folds 1-3 models, calibrate on Fold 4, export ONNX, and benchmark on untouched Fold 5."""
    import tensorflow as tf

    cv_data = load_cv_dataset_and_assets()
    idx_to_class = cv_data["idx_to_class"]
    num_classes = len(idx_to_class)

    # Check Stage-B CV weak classes & whether frozen vs fine-tuned YAMNet won CV
    cv_json_path = config.RESULTS_DIR / "cv_comparison.json"
    cv_summary = json.loads(cv_json_path.read_text(encoding="utf-8")) if cv_json_path.exists() else {}
    weak_list = cv_summary.get("stage_a_weak_classes_targeted", {}).get("weak_classes")
    stage_b_map = cv_summary.get("stage_b_augmented") or cv_summary.get("stage_a_core") or {}
    yam_fr_f1 = stage_b_map.get("yamnet_sed_frozen", {}).get("summary", {}).get("clean_macro_f1", {}).get("mean", 0.0)
    yam_ft_f1 = stage_b_map.get("yamnet_sed_finetuned", {}).get("summary", {}).get("clean_macro_f1", {}).get("mean", 0.0)
    use_finetune_yam = bool(yam_ft_f1 > yam_fr_f1 + 0.005)
    logger.info("CV selection for YAMNet deploy variant -> finetune=%s (frozen MacroF1=%.4f vs finetune=%.4f)",
                use_finetune_yam, yam_fr_f1, yam_ft_f1)

    tr_core_mask = cv_data["folds"] <= 3
    va_core_mask = cv_data["folds"] == 4
    va_waves_p16 = cv_data["waves_pcm16"][va_core_mask]
    y_va_oh = cv_data["labels_onehot"][va_core_mask]
    y_va_idx = cv_data["class_indices"][va_core_mask]
    unk_val_p16 = cv_data["unk_val_pcm16"]

    yam_keras_path = config.MODELS_DIR / "yamnet_sed.keras"
    yam_onnx_path = config.MODELS_DIR / "yamnet_sed.onnx"
    panns_head_path = config.MODELS_DIR / "panns_cnn14_head.keras"
    mnet_keras_path = config.MODELS_DIR / "mobilenet_sed.keras"
    mnet_onnx_path = config.MODELS_DIR / "mobilenet_sed.onnx"
    mnet_tflite_path = config.MODELS_DIR / "mobilenet_sed.tflite"

    need_train_tr = (not reuse_trained) or (not yam_onnx_path.exists()) or (not panns_head_path.exists()) or (not mnet_onnx_path.exists())
    if need_train_tr:
        pool_aug = build_within_fold_train_pools(cv_data, stage="augmented", weak_classes=weak_list)
        tr_aug_mask = pool_aug["aug_folds"] <= 3
        tr_waves_p16 = np.concatenate([cv_data["waves_pcm16"][tr_core_mask], pool_aug["aug_waves_pcm16"][tr_aug_mask]], axis=0)
        y_tr = np.concatenate([cv_data["labels_onehot"][tr_core_mask], pool_aug["aug_labels"][tr_aug_mask]], axis=0)
        perm = np.random.default_rng(config.RANDOM_SEED).permutation(len(tr_waves_p16))
        tr_waves_p16, y_tr = tr_waves_p16[perm], y_tr[perm]
    else:
        pool_aug, tr_waves_p16, y_tr = None, None, None

    # ---- 1. Train (or Reuse) & Calibrate Final YAMNet-SED ----
    X_va_yam = _batch_compute_yamnet_patches(va_waves_p16)
    X_unk_yam = _batch_compute_yamnet_patches(unk_val_p16)
    yam_hist: Dict[str, List[float]] = {}
    if (not reuse_trained) or (not yam_onnx_path.exists()):
        logger.info("=== Training Final YAMNet-SED on Folds 1-3 (%d train, %d Fold-4 val) ===", len(tr_waves_p16), len(va_waves_p16))
        X_tr_yam = _batch_compute_yamnet_patches(tr_waves_p16)
        yam_full, yam_export, yam_hist = _train_final_yamnet_sed(
            X_tr_yam, y_tr, X_va_yam, y_va_oh, num_classes, finetune_backbone=use_finetune_yam
        )
        yam_export.save(str(yam_keras_path))
        _export_keras_to_onnx(
            yam_export,
            tf.TensorSpec((None, YAMNET_NUM_PATCHES, 96, 64), tf.float32, name="yamnet_patches_input"),
            yam_onnx_path,
        )
        del X_tr_yam, yam_full, yam_export
    else:
        logger.info("Reusing already-trained YAMNet-SED -> %s", yam_onnx_path)

    val_probs_yam, _ = _run_onnx_batched(yam_onnx_path, X_va_yam)
    unk_probs_yam, _ = _run_onnx_batched(yam_onnx_path, X_unk_yam)
    calib_yam = calibrate_fold4_and_unknown(val_probs_yam, y_va_idx, y_va_oh, unk_probs_yam, idx_to_class)
    logger.info(
        "YAMNet Fold-4 Calib -> CleanAcc=%.2f%% | MacroF1=%.2f%% | UnkThr=%.3f | UnkFAR=%.2f%% | KnownMDR=%.2f%%",
        calib_yam["val_clean_acc"] * 100, calib_yam["val_clean_macro_f1"] * 100,
        calib_yam["unknown_threshold"], calib_yam["val_unknown_far"] * 100, calib_yam["val_known_mdr"] * 100,
    )
    del X_va_yam, X_unk_yam
    tf.keras.backend.clear_session()
    gc.collect()

    # ---- 2. Preserved MobileNetV2-SED Fallback Calibration ----
    X_va_mnet = _batch_compute_mobilenet_specs(va_waves_p16)
    X_unk_mnet = _batch_compute_mobilenet_specs(unk_val_p16)
    if not mnet_onnx_path.exists():
        logger.info("=== Training MobileNetV2-SED Fallback on Folds 1-3 ===")
        X_tr_mnet = _batch_compute_mobilenet_specs(tr_waves_p16)
        mnet_full, mnet_export = _train_final_mobilenet_fallback(X_tr_mnet, y_tr, X_va_mnet, y_va_oh, num_classes)
        mnet_full.save(str(mnet_keras_path))
        _export_keras_to_onnx(
            mnet_export,
            tf.TensorSpec((None, config.N_MELS, config.TIME_STEPS, config.N_CHANNELS), tf.float32, name="spectrogram_input"),
            mnet_onnx_path,
        )
        try:
            convert_model_to_tflite(mnet_full, output_path=mnet_tflite_path)
        except Exception as exc:
            logger.warning("TFLite fallback export warning: %s", exc)
        del X_tr_mnet, mnet_full, mnet_export
    else:
        logger.info("Using preserved baseline fallback -> %s", mnet_onnx_path)

    val_probs_mnet, _ = _run_onnx_batched(mnet_onnx_path, X_va_mnet)
    unk_probs_mnet, _ = _run_onnx_batched(mnet_onnx_path, X_unk_mnet)
    calib_mnet = calibrate_fold4_and_unknown(val_probs_mnet, y_va_idx, y_va_oh, unk_probs_mnet, idx_to_class)
    logger.info(
        "MobileNetV2 Fallback Fold-4 Calib -> CleanAcc=%.2f%% | MacroF1=%.2f%% | UnkThr=%.3f | UnkFAR=%.2f%% | KnownMDR=%.2f%%",
        calib_mnet["val_clean_acc"] * 100, calib_mnet["val_clean_macro_f1"] * 100,
        calib_mnet["unknown_threshold"], calib_mnet["val_unknown_far"] * 100, calib_mnet["val_known_mdr"] * 100,
    )
    del X_va_mnet, X_unk_mnet
    tf.keras.backend.clear_session()
    gc.collect()

    # ---- 3. Train (or Reuse) & Calibrate PANNs CNN14 Frozen ----
    if (not reuse_trained) or (not panns_head_path.exists()):
        logger.info("=== Training Final PANNs CNN14 Head on Identical Folds 1-3 Stage-B Pool ===")
        cnn14_bb, panns_head, panns_val_cache = _train_final_panns_head(
            tr_waves_p16, y_tr, va_waves_p16, y_va_oh, unk_val_p16, idx_to_class
        )
        X_va_panns_e = panns_val_cache["X_va_e"]
        X_unk_panns_e = panns_val_cache["X_unk_e"]
        del panns_val_cache
    else:
        logger.info("Reusing already-trained PANNs CNN14 head -> %s", panns_head_path)
        cnn14_bb = build_panns_cnn14_backbone()
        panns_head = tf.keras.models.load_model(str(panns_head_path), compile=False)
        X_va_panns_e = _batch_compute_panns_embeddings(va_waves_p16, cnn14_bb, batch_size=16)
        X_unk_panns_e = _batch_compute_panns_embeddings(unk_val_p16, cnn14_bb, batch_size=16)

    val_probs_panns = panns_head.predict(X_va_panns_e, batch_size=64, verbose=0)
    unk_probs_panns = panns_head.predict(X_unk_panns_e, batch_size=64, verbose=0)
    calib_panns = calibrate_fold4_and_unknown(val_probs_panns, y_va_idx, y_va_oh, unk_probs_panns, idx_to_class)
    logger.info(
        "PANNs CNN14 Fold-4 Calib -> CleanAcc=%.2f%% | MacroF1=%.2f%% | UnkThr=%.3f | UnkFAR=%.2f%% | KnownMDR=%.2f%%",
        calib_panns["val_clean_acc"] * 100, calib_panns["val_clean_macro_f1"] * 100,
        calib_panns["unknown_threshold"], calib_panns["val_unknown_far"] * 100, calib_panns["val_known_mdr"] * 100,
    )
    del tr_waves_p16, pool_aug, X_va_panns_e, X_unk_panns_e
    gc.collect()

    # ---- 4. Evaluate ALL 3 Models Identically on Untouched Fold 5 + Unseen Test Negatives & Noise ----
    logger.info("=== Evaluating All 3 Architectures Identically on Untouched Fold 5 ===")
    fold5 = load_fold5_and_unseen_test_assets()
    res_yam_f5 = evaluate_onnx_on_fold5(yam_onnx_path, _batch_compute_yamnet_patches, fold5, calib_yam)
    res_mnet_f5 = evaluate_onnx_on_fold5(mnet_onnx_path, _batch_compute_mobilenet_specs, fold5, calib_mnet)

    def _predict_panns_pcm16(pcm16_arr: np.ndarray) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        embs = _batch_compute_panns_embeddings(pcm16_arr, cnn14_bb, batch_size=16)
        probs = panns_head.predict(embs, batch_size=64, verbose=0)
        ms = ((time.perf_counter() - t0) * 1000.0) / max(len(pcm16_arr), 1)
        return probs, round(ms, 3)

    panns_total_mb = (
        (config.PRETRAINED_DIR / "Cnn14_mAP=0.431.pth").stat().st_size
        + (config.MODELS_DIR / "panns_cnn14_head.keras").stat().st_size
    ) / (1024 * 1024)
    res_panns_f5 = evaluate_predictor_on_fold5(
        _predict_panns_pcm16, panns_total_mb, fold5, calib_panns, runtime_label="CPU (PyTorch Cnn14 + Keras Head)"
    )

    for label, r in (("YAMNet-SED", res_yam_f5), ("PANNs CNN14", res_panns_f5), ("MobileNetV2-SED", res_mnet_f5)):
        logger.info(
            "FOLD 5 RESULT [%-15s]-> Acc=%.2f%% | MacroF1=%.2f%% | Overlap=%.2f%% | Real10=%.2f%% | UnkFAR=%.2f%% (MDR=%.2f%%)",
            label,
            r["accuracy_percentage"], r["macro_f1_percentage"],
            r["multilabel_overlap_micro_f1_pct"],
            r["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"].get("10", 0.0),
            r["unknown_calibrated_far_pct"], r["known_calibrated_mdr_pct"],
        )

    # Gate deployment replacement strictly on measured Fold 5 improvement over preserved fallback
    yam_improved = (res_yam_f5["accuracy_percentage"] > res_mnet_f5["accuracy_percentage"]) and (
        res_yam_f5["macro_f1_percentage"] > res_mnet_f5["macro_f1_percentage"]
    )
    promote_yamnet = bool(replace_if_improved and yam_improved)

    if promote_yamnet:
        shutil.copy2(yam_onnx_path, config.ONNX_MODEL_PATH)
        shutil.copy2(yam_keras_path, config.BEST_MODEL_PATH)
        shutil.copy2(yam_keras_path, config.SED_EXPORT_MODEL_PATH)
        active_key = "yamnet_sed"
        active_res = res_yam_f5
        active_calib = calib_yam
        preproc_cfg = {
            "active_architecture": "yamnet_sed",
            "sample_rate": YAMNET_SAMPLE_RATE,
            "duration_seconds": 5.0,
            "target_samples": int(YAMNET_SAMPLE_RATE * 5.0),
            "n_patches": YAMNET_NUM_PATCHES,
            "patch_frames": 96,
            "n_mels": 64,
            "f_min": 125.0,
            "f_max": 7500.0,
            "input_shape": [10, 96, 64],
            "fallback_architecture": {
                "name": "mobilenet_v2_sed",
                "sample_rate": config.SAMPLE_RATE,
                "input_shape": [96, 216, 3],
                "channels": ["log_mel_db", "pcen", "delta_mel"],
                "onnx_path": "models/mobilenet_sed.onnx",
            },
        }
    else:
        shutil.copy2(mnet_onnx_path, config.ONNX_MODEL_PATH)
        shutil.copy2(mnet_keras_path, config.BEST_MODEL_PATH)
        shutil.copy2(mnet_keras_path, config.SED_EXPORT_MODEL_PATH)
        active_key = "mobilenet_v2_sed"
        active_res = res_mnet_f5
        active_calib = calib_mnet
        preproc_cfg = json.loads(config.PREPROCESSING_CONFIG_PATH.read_text(encoding="utf-8"))
        preproc_cfg["active_architecture"] = "mobilenet_v2_sed"
    config.PREPROCESSING_CONFIG_PATH.write_text(json.dumps(preproc_cfg, indent=4), encoding="utf-8")

    # Persist unified calibration + fallback calibration
    thresholds_payload = {
        "active_architecture": active_key,
        "global_threshold": active_calib["global_threshold"],
        "unknown_threshold": active_calib["unknown_threshold"],
        "per_class_thresholds": active_calib["per_class_thresholds"],
        "per_class_val_f1": active_calib["per_class_val_f1"],
        "val_combined_macro_f1": active_calib["val_clean_macro_f1"],
        "val_unknown_far": active_calib["val_unknown_far"],
        "val_known_mdr": active_calib["val_known_mdr"],
        "arch_calibrations": {
            "yamnet_sed": calib_yam,
            "mobilenet_fallback": calib_mnet,
            "panns_cnn14_frozen": calib_panns,
        },
    }
    config.CLASS_THRESHOLDS_PATH.write_text(json.dumps(thresholds_payload, indent=2), encoding="utf-8")

    # Persist primary metrics JSON cleanly (plus comparison snapshot across all 3 models)
    rep_text = active_res.pop("_classification_report_text", "")
    _ = res_mnet_f5.pop("_classification_report_text", "")
    _ = res_yam_f5.pop("_classification_report_text", "")
    _ = res_panns_f5.pop("_classification_report_text", "")

    metrics_payload = dict(active_res)
    metrics_payload["active_architecture"] = active_key
    metrics_payload["fallback_architecture"] = "mobilenet_v2_sed"
    metrics_payload["fold5_model_comparison"] = {
        "yamnet_sed": {k: v for k, v in res_yam_f5.items() if k != "per_class"},
        "panns_cnn14_frozen": {k: v for k, v in res_panns_f5.items() if k != "per_class"},
        "mobilenet_v2_sed_fallback": {k: v for k, v in res_mnet_f5.items() if k != "per_class"},
    }
    config.METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    (config.RESULTS_DIR / "classification_report.txt").write_text(
        f"Environmental Sound Intelligence — 51-Class Untouched Fold 5 Report ({active_key})\n"
        f"========================================================================\n"
        f"Clean Fold 5 Accuracy: {active_res['accuracy_percentage']:.2f}% (Top-3: {active_res['top3_accuracy_percentage']:.2f}%)\n"
        f"Macro F1: {active_res['macro_f1_percentage']:.2f}% | Overlap Micro-F1: {active_res['multilabel_overlap_micro_f1_pct']:.2f}%\n"
        f"Unseen Unknown Rejection: {active_res['unknown_calibrated_rejection_pct']:.2f}% (FAR: {active_res['unknown_calibrated_far_pct']:.2f}%, Known MDR: {active_res['known_calibrated_mdr_pct']:.2f}%)\n"
        f"Benchmarks on Identical Untouched Fold 5 -> MobileNetV2 Fallback: {res_mnet_f5['accuracy_percentage']:.2f}% | PANNs CNN14 (312MB): {res_panns_f5['accuracy_percentage']:.2f}%\n\n"
        + rep_text,
        encoding="utf-8",
    )

    sw_rows = active_res["noise_suites"]["synthetic_white_rows"]
    mid_rows = active_res["noise_suites"]["mid_burst_pink_rows"]
    rm_rows = active_res["noise_suites"]["realistic_ms_snsd_rows"]
    clean_row = {
        "snr_label": "Clean Audio",
        "snr_db": None,
        "accuracy_percentage": active_res["accuracy_percentage"],
        "macro_f1_percentage": active_res["macro_f1_percentage"],
        "top3_percentage": active_res["top3_accuracy_percentage"],
    }
    noise_payload = {
        "active_architecture": active_key,
        "description": "Untouched Fold 5 Robustness: Synthetic White/Pink + Unseen MS-SNSD Real Background Noise",
        "results": [clean_row] + sw_rows,
        "sound_in_middle_of_noise": mid_rows,
        "realistic_ms_snsd_test_results": [clean_row] + rm_rows,
        "fallback_mobilenet_comparison": {
            "clean_accuracy": res_mnet_f5["accuracy_percentage"],
            "synthetic_white_snr_levels": res_mnet_f5["noise_suites"]["synthetic_white_snr_acc_pct"],
            "realistic_ms_snsd_test_snr_levels": res_mnet_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"],
        },
        "panns_cnn14_comparison": {
            "clean_accuracy": res_panns_f5["accuracy_percentage"],
            "synthetic_white_snr_levels": res_panns_f5["noise_suites"]["synthetic_white_snr_acc_pct"],
            "realistic_ms_snsd_test_snr_levels": res_panns_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"],
        },
    }
    config.NOISE_METRICS_PATH.write_text(json.dumps(noise_payload, indent=2), encoding="utf-8")

    # Regenerate confusion matrix, noise robustness, 3-way comparison, and training curve charts
    try:
        cm_arr = np.asarray(active_res["confusion_matrix"], dtype=np.float32)
        cm_norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1.0)
        fig, ax = plt.subplots(figsize=(18, 15))
        sns.heatmap(cm_norm, cmap="Blues", xticklabels=active_res["classes"], yticklabels=active_res["classes"],
                    cbar_kws={"label": "Recall"}, ax=ax)
        ax.set_title(f"51-Class Fold 5 Normalized Confusion Matrix ({active_key}: {active_res['accuracy_percentage']:.2f}%)", fontsize=14)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        plt.xticks(rotation=90, fontsize=7)
        plt.yticks(rotation=0, fontsize=7)
        plt.tight_layout()
        fig.savefig(config.CONFUSION_MATRIX_PATH, dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 5))
        snrs = [20, 10, 5, 0]
        sw_m = active_res["noise_suites"]["synthetic_white_snr_acc_pct"]
        rm_m = active_res["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"]
        fb_rm = res_mnet_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"]
        pn_rm = res_panns_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"]
        ax.plot(snrs, [sw_m[str(s)] for s in snrs], marker="o", linewidth=2.0, label=f"{active_key} — Synthetic White")
        if rm_m:
            ax.plot(snrs, [rm_m[str(s)] for s in snrs], marker="s", linewidth=2.2, label=f"{active_key} — MS-SNSD Real Noise")
        if pn_rm:
            ax.plot(snrs, [pn_rm[str(s)] for s in snrs], marker="D", linewidth=2.0, label="PANNs CNN14 — MS-SNSD Real Noise")
        if fb_rm:
            ax.plot(snrs, [fb_rm[str(s)] for s in snrs], marker="^", linestyle="--", linewidth=1.8, label="MobileNetV2 Fallback — MS-SNSD Real Noise")
        ax.invert_xaxis()
        ax.set_title("Fold 5 Noise Robustness: Synthetic vs Unseen Realistic Noise", fontsize=13)
        ax.set_xlabel("Signal-to-Noise Ratio (dB)")
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        fig.savefig(config.NOISE_COMPARISON_PATH, dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 5))
        m_names = ["Clean Acc", "Macro F1", "Overlap F1", "MS-SNSD 10dB", "Unknown Rej"]
        yam_vals = [
            res_yam_f5["accuracy_percentage"], res_yam_f5["macro_f1_percentage"],
            res_yam_f5["multilabel_overlap_micro_f1_pct"],
            res_yam_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"].get("10", 0.0),
            res_yam_f5["unknown_calibrated_rejection_pct"],
        ]
        pan_vals = [
            res_panns_f5["accuracy_percentage"], res_panns_f5["macro_f1_percentage"],
            res_panns_f5["multilabel_overlap_micro_f1_pct"],
            res_panns_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"].get("10", 0.0),
            res_panns_f5["unknown_calibrated_rejection_pct"],
        ]
        mob_vals = [
            res_mnet_f5["accuracy_percentage"], res_mnet_f5["macro_f1_percentage"],
            res_mnet_f5["multilabel_overlap_micro_f1_pct"],
            res_mnet_f5["noise_suites"]["realistic_ms_snsd_test_snr_acc_pct"].get("10", 0.0),
            res_mnet_f5["unknown_calibrated_rejection_pct"],
        ]
        x_pos = np.arange(len(m_names))
        w_bar = 0.25
        ax.bar(x_pos - w_bar, mob_vals, w_bar, label=f"MobileNetV2 Fallback ({res_mnet_f5['model_size_mb']} MB)", color="#64748B")
        ax.bar(x_pos, yam_vals, w_bar, label=f"YAMNet-SED Primary ({res_yam_f5['model_size_mb']} MB)", color="#0F766E")
        ax.bar(x_pos + w_bar, pan_vals, w_bar, label=f"PANNs CNN14 Benchmark ({res_panns_f5['model_size_mb']:.0f} MB)", color="#2563EB")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(m_names)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Score (%)")
        ax.set_title("51-Class Untouched Fold 5 Comparison Across All Three Architectures")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        fig.savefig(config.PERFORMANCE_CHART_PATH, dpi=150)
        plt.close(fig)

        # CV Stage A vs Stage B Chart (+ optional training convergence)
        fig, ax = plt.subplots(figsize=(10, 4.8))
        if yam_hist.get("loss"):
            epochs_x = np.arange(1, len(yam_hist["loss"]) + 1)
            ax.plot(epochs_x, yam_hist["loss"], marker="o", label="Train Loss (Folds 1-3)")
            if "val_loss" in yam_hist:
                ax.plot(epochs_x, yam_hist["val_loss"], marker="s", label="Val Loss (Fold 4)")
            ax.set_title(f"Final Training Convergence — {active_key}")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Weighted Multilabel BCE Loss")
        else:
            models_cv = ["mobilenet_v2_sed_lite", "yamnet_sed_frozen", "yamnet_sed_finetuned", "panns_cnn14_frozen"]
            labels_cv = ["MobileNetV2 Lite", "YAMNet Frozen", "YAMNet Fine-Tuned", "PANNs CNN14 Frozen"]
            a_vals = [cv_summary.get("stage_a_core", {}).get(m, {}).get("summary", {}).get("clean_accuracy", {}).get("mean", 0) * 100 for m in models_cv]
            b_vals = [cv_summary.get("stage_b_augmented", {}).get(m, {}).get("summary", {}).get("clean_accuracy", {}).get("mean", 0) * 100 for m in models_cv]
            a_std = [cv_summary.get("stage_a_core", {}).get(m, {}).get("summary", {}).get("clean_accuracy", {}).get("std", 0) * 100 for m in models_cv]
            b_std = [cv_summary.get("stage_b_augmented", {}).get(m, {}).get("summary", {}).get("clean_accuracy", {}).get("std", 0) * 100 for m in models_cv]
            xp = np.arange(len(models_cv))
            ax.bar(xp - 0.18, a_vals, 0.35, yerr=a_std, capsize=4, label="Stage A: Core Dataset", color="#94A3B8")
            ax.bar(xp + 0.18, b_vals, 0.35, yerr=b_std, capsize=4, label="Stage B: Weak Extras + MS-SNSD", color="#0F766E")
            ax.set_xticks(xp)
            ax.set_xticklabels(labels_cv)
            ax.set_ylim(0, 105)
            ax.set_ylabel("4-Fold CV Clean Accuracy (%)")
            ax.set_title("Folds 1-4 Cross-Validation Comparison (Mean +/- Std)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        fig.savefig(config.TRAINING_CURVES_PATH, dpi=150)
        plt.close(fig)
    except Exception as chart_err:
        logger.warning("Chart generation warning: %s", chart_err)

    return metrics_payload


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Final Folds 1-3 training & Fold 5 3-model evaluation")
    parser.add_argument("--reuse-trained", action="store_true", help="Reuse already trained model files in models/")
    args = parser.parse_args()
    run_final_training_and_fold5_comparison(replace_if_improved=True, reuse_trained=args.reuse_trained)
