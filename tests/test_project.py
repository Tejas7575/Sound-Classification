"""Comprehensive automated test suite for Environmental Sound Intelligence (51-Class Noise-Robust SED).

Tests cover:
1. Audio Preprocessing (mono conversion, soxr resampling, padding, truncation, silence handling)
2. 3-Channel Feature Extraction (Log-Mel, PCEN, Temporal Delta shape, range, zero-safety)
3. Multi-Label SED Neural Network Architectures & Dual-Output Export
4. End-to-End Prediction Pipeline (multi-label, sound-in-noise, background rejection, closest match + F1)
5. Explainable AI / Grad-CAM (Keras GradientTape & ONNX SED Grad-CAM)
6. Noise Robustness & DSP Enhancement (artifacts, short tiling, active window, Wiener gating)
7. Hardware Acceleration & Offline CPU Fallback (DirectML GPU + CPU ONNX / TFLite)
8. Streamlit Dashboard AppTest smoke verification across all pages
"""

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

try:
    import tensorflow as tf  # noqa: F401
    from src.model import (
        MODEL_REGISTRY,
        WeightedMultilabelBCE,
        build_lightweight_cnn,
        build_sed_export_model,
    )
    TF_AVAILABLE = True
except (ImportError, OSError, AttributeError, RuntimeError):
    TF_AVAILABLE = False
    MODEL_REGISTRY = {}
    WeightedMultilabelBCE = None
    build_lightweight_cnn = None
    build_sed_export_model = None

import config
from src.audio_enhancement import (
    clean_microphone_artifacts,
    extract_overlapping_long_windows,
    reduce_stationary_noise,
    select_best_active_window,
    tile_short_audio,
)
from src.audio_pretrained import (
    YAMNET_SAMPLE_RATE,
    YAMNET_TARGET_SAMPLES,
    extract_yamnet_patches,
)
from src.download_data import ensure_esc50_audio_file, resolve_audio_path
from src.explainability import (
    analyze_explanation_regions,
    generate_gradcam_heatmap,
    overlay_heatmap_on_spectrogram,
)
from src.feature_extraction import (
    compute_mel_spectrogram,
    extract_features,
    normalize_spectrogram,
)
from src.gpu_utils import (
    get_gpu_telemetry,
    get_onnx_input_shape,
    is_directml_available,
    run_accelerated_inference,
    run_sed_inference_batch,
)
from src.noise_testing import add_gaussian_noise
from src.predict import get_calibrated_unknown_threshold, predict_sound
from src.preprocessing import (
    is_audio_silent,
    load_audio,
    normalize_audio,
    preprocess_audio,
    standardize_duration,
)


class TestAudioPreprocessing(unittest.TestCase):
    """Test audio loading, resampling, standardization, normalization, and silence handling."""

    def setUp(self):
        self.sr = config.SAMPLE_RATE
        self.duration = 3.0
        t = np.linspace(0, self.duration, int(self.sr * self.duration), endpoint=False)
        self.sine_audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        self.wav_buffer = io.BytesIO()
        sf.write(self.wav_buffer, self.sine_audio, self.sr, format="WAV")
        self.wav_buffer.seek(0)

    def test_load_audio_from_buffer(self):
        y, sr = load_audio(self.wav_buffer, target_sr=self.sr)
        self.assertEqual(sr, self.sr)
        self.assertEqual(len(y), len(self.sine_audio))
        self.assertTrue(np.all(np.isfinite(y)))

    def test_standardize_duration_padding(self):
        short_audio = np.ones(22050, dtype=np.float32)
        standardized = standardize_duration(short_audio, target_samples=config.TARGET_SAMPLES)
        self.assertEqual(len(standardized), config.TARGET_SAMPLES)
        self.assertEqual(standardized[30000], 0.0)

    def test_standardize_duration_truncation(self):
        long_audio = np.ones(config.TARGET_SAMPLES + 50000, dtype=np.float32)
        standardized = standardize_duration(long_audio, target_samples=config.TARGET_SAMPLES)
        self.assertEqual(len(standardized), config.TARGET_SAMPLES)

    def test_normalize_audio(self):
        audio = np.array([-2.5, 0.0, 5.0], dtype=np.float32)
        norm = normalize_audio(audio)
        self.assertAlmostEqual(float(np.max(norm)), 1.0, places=5)
        self.assertAlmostEqual(float(np.min(norm)), -0.5, places=5)

    def test_silent_audio_handling(self):
        silent = np.zeros(22050, dtype=np.float32)
        self.assertTrue(is_audio_silent(silent))
        norm = normalize_audio(silent)
        self.assertEqual(float(np.max(norm)), 0.0)

    def test_end_to_end_preprocess_audio(self):
        self.wav_buffer.seek(0)
        processed, meta = preprocess_audio(self.wav_buffer)
        self.assertEqual(len(processed), config.TARGET_SAMPLES)
        self.assertEqual(meta["sample_rate"], config.SAMPLE_RATE)
        self.assertEqual(meta["standardized_duration_seconds"], config.DURATION)
        self.assertFalse(meta["is_silent"])


class TestFeatureExtraction(unittest.TestCase):
    """Test 3-channel Log-Mel, PCEN, and Delta feature extraction."""

    def setUp(self):
        t = np.linspace(0, config.DURATION, config.TARGET_SAMPLES, endpoint=False)
        self.audio = (0.6 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

    def test_mel_spectrogram_dimensions(self):
        mel_db = compute_mel_spectrogram(self.audio)
        self.assertEqual(mel_db.shape, (config.N_MELS, config.TIME_STEPS))
        self.assertTrue(np.all(np.isfinite(mel_db)))

    def test_normalize_spectrogram_range(self):
        mel_db = compute_mel_spectrogram(self.audio)
        norm_spec = normalize_spectrogram(mel_db)
        self.assertGreaterEqual(float(norm_spec.min()), 0.0)
        self.assertLessEqual(float(norm_spec.max()), 1.0)

    def test_extract_features_3ch_shape_and_range(self):
        features = extract_features(self.audio, add_channel_dim=True)
        self.assertEqual(features.shape, config.INPUT_SHAPE)  # (96, 216, 3)
        self.assertGreaterEqual(float(features.min()), 0.0)
        self.assertLessEqual(float(features.max()), 1.0)

    def test_extract_features_silent_safety(self):
        silent = np.zeros(config.TARGET_SAMPLES, dtype=np.float32)
        features = extract_features(silent, add_channel_dim=True)
        self.assertEqual(features.shape, config.INPUT_SHAPE)
        self.assertTrue(np.all(np.isfinite(features)))


@unittest.skipUnless(TF_AVAILABLE, "TensorFlow unavailable in host environment")
class TestModelArchitecture(unittest.TestCase):
    """Test 51-class multi-label SED architectures and export graphs."""

    def test_model_build_and_sed_export(self):
        model = build_lightweight_cnn(
            input_shape=config.INPUT_SHAPE,
            num_classes=len(config.TARGET_CATEGORIES),
        )
        self.assertEqual(model.input_shape, (None, *config.INPUT_SHAPE))
        self.assertEqual(model.output_shape, (None, len(config.TARGET_CATEGORIES)))
        self.assertLess(model.count_params(), 3_500_000)

        layer_names = [l.name for l in model.layers]
        self.assertIn("last_conv_layer", layer_names)
        self.assertIn("frame_probs", layer_names)

        sed_export = build_sed_export_model(model)
        self.assertEqual(len(sed_export.outputs), 2)

    def test_all_candidate_architectures(self):
        expected_n = len(config.TARGET_CATEGORIES)
        for name, builder_fn in MODEL_REGISTRY.items():
            m = builder_fn(input_shape=config.INPUT_SHAPE, num_classes=expected_n)
            self.assertEqual(m.output_shape, (None, expected_n), f"{name} output shape mismatch")
            layer_names = [l.name for l in m.layers]
            self.assertIn("last_conv_layer", layer_names, f"{name} missing last_conv_layer for Grad-CAM")


class TestExplainableAI(unittest.TestCase):
    """Test Grad-CAM heatmap generation and visual overlay."""

    def setUp(self):
        self.model = build_lightweight_cnn() if TF_AVAILABLE else None
        self.dummy_spec = np.random.uniform(0.0, 1.0, size=config.INPUT_SHAPE).astype(np.float32)

    def test_gradcam_heatmap_shape_and_bounds(self):
        if self.model is None and not config.ONNX_MODEL_PATH.exists():
            self.skipTest("Neither TensorFlow nor ONNX model is available.")
        heatmap = generate_gradcam_heatmap(
            model=self.model,
            spectrogram=self.dummy_spec,
            class_index=0,
            layer_name="last_conv_layer",
        )
        self.assertEqual(heatmap.shape, (config.N_MELS, config.TIME_STEPS))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)

    def test_overlay_heatmap_3ch_input(self):
        heatmap = np.zeros((config.N_MELS, config.TIME_STEPS), dtype=np.float32)
        heatmap[20:40, 50:100] = 1.0
        overlay = overlay_heatmap_on_spectrogram(self.dummy_spec, heatmap)
        self.assertEqual(overlay.shape, (config.N_MELS, config.TIME_STEPS, 3))
        self.assertGreaterEqual(float(overlay.min()), 0.0)
        self.assertLessEqual(float(overlay.max()), 1.0)

    def test_analyze_explanation_regions(self):
        heatmap = np.zeros((config.N_MELS, config.TIME_STEPS), dtype=np.float32)
        heatmap[70:90, 40:80] = 1.0
        analysis = analyze_explanation_regions(heatmap)
        self.assertIn("influential_time_window", analysis)
        self.assertIn("dominant_frequency_band", analysis)
        self.assertIn("explanation_summary", analysis)


class TestNoiseTesting(unittest.TestCase):
    """Test synthetic background noise injection at target SNR."""

    def test_add_gaussian_noise(self):
        t = np.linspace(0, 1.0, 22050, endpoint=False)
        audio = (0.8 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)

        noisy = add_gaussian_noise(audio, snr_db=10.0)
        self.assertEqual(len(noisy), len(audio))
        self.assertFalse(np.array_equal(noisy, audio))
        self.assertLessEqual(float(np.max(np.abs(noisy))), 1.0)


class TestEndToEndPrediction(unittest.TestCase):
    """Test 50-class multi-label prediction, closest matches, F1 metadata, and CPU offline fallback."""

    def setUp(self):
        self._history_backup = (
            config.PREDICTION_HISTORY_PATH.read_text(encoding="utf-8")
            if config.PREDICTION_HISTORY_PATH.exists()
            else None
        )

    def tearDown(self):
        if self._history_backup is not None:
            config.PREDICTION_HISTORY_PATH.write_text(self._history_backup, encoding="utf-8")

    def _make_wav_buffer(self, audio: np.ndarray) -> io.BytesIO:
        buf = io.BytesIO()
        sf.write(buf, audio, config.SAMPLE_RATE, format="WAV")
        buf.seek(0)
        return buf

    def test_predict_sound_with_model(self):
        t = np.linspace(0, config.DURATION, config.TARGET_SAMPLES, endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
        buf = self._make_wav_buffer(audio)

        if config.ONNX_MODEL_PATH.exists() or (TF_AVAILABLE and config.BEST_MODEL_PATH.exists()):
            result = predict_sound(buf, with_explanation=True, device="cpu")
        elif TF_AVAILABLE:
            model = build_lightweight_cnn()
            result = predict_sound(buf, model=model, with_explanation=True)
        else:
            self.skipTest("Neither ONNX model nor TensorFlow is available.")

        self.assertIn("predicted_class", result)
        self.assertIn("match_status", result)
        self.assertIn("detected_sounds", result)
        self.assertIn("confidence_percentage", result)
        self.assertIn("probabilities", result)
        self.assertIn("top5_predictions", result)
        self.assertIn("top_3_alternatives", result)
        self.assertIn("interpretation", result)
        self.assertIn("gradcam_heatmap", result)
        self.assertEqual(len(result["probabilities"]), len(config.TARGET_CATEGORIES))
        self.assertEqual(len(result["top5_predictions"]), 5)
        self.assertEqual(len(result["top_3_alternatives"]), 3)

    def test_predict_human_talking_fold5(self):
        if not config.ONNX_MODEL_PATH.exists():
            self.skipTest("ONNX model file not found.")
        speech_sample = resolve_audio_path("5-speech-174-A-50.flac")
        if speech_sample is None:
            self.skipTest("Fold 5 Human Talking sample not found.")
        result = predict_sound(speech_sample, with_explanation=False, device="cpu")
        detected_cats = {d["category"] for d in result.get("detected_sounds", [])}
        self.assertTrue(
            result["predicted_class"] == "human_talking" or "human_talking" in detected_cats,
            f"Expected human_talking, got {result['predicted_class']} ({result['top_5'][:3]})",
        )

    def test_predict_silent_audio(self):
        silent_audio = np.zeros(config.TARGET_SAMPLES, dtype=np.float32)
        buf = self._make_wav_buffer(silent_audio)

        if config.ONNX_MODEL_PATH.exists():
            result = predict_sound(buf, with_explanation=False, device="cpu")
        elif TF_AVAILABLE:
            model = build_lightweight_cnn()
            result = predict_sound(buf, model=model, with_explanation=False)
        else:
            self.skipTest("Neither ONNX model nor TensorFlow is available.")

        self.assertTrue(result["is_uncertain"])
        self.assertEqual(result["match_status"], "Silent")

    def test_predict_sound_cpu_onnx(self):
        if not config.ONNX_MODEL_PATH.exists():
            self.skipTest("ONNX model file not found.")
        t = np.linspace(0, config.DURATION, config.TARGET_SAMPLES, endpoint=False)
        audio = (0.4 * np.sin(2 * np.pi * 800 * t)).astype(np.float32)
        buf = self._make_wav_buffer(audio)

        result = predict_sound(buf, with_explanation=True, device="cpu")
        self.assertIn("CPU", result["compute_device"])
        self.assertEqual(result["gradcam_heatmap"].shape, (config.N_MELS, config.TIME_STEPS))
        self.assertIn("segment_predictions", result)
        self.assertGreaterEqual(len(result["segment_predictions"]), 3)

    def test_noisy_mode_with_room_noise_profile(self):
        if not config.ONNX_MODEL_PATH.exists():
            self.skipTest("ONNX model file not found.")
        rng = np.random.default_rng(7)
        t = np.linspace(0, 2.0, int(2.0 * config.SAMPLE_RATE), endpoint=False)
        room_noise = rng.normal(0.0, 0.08, size=len(t)).astype(np.float32)
        signal = (0.4 * np.sin(2 * np.pi * 1200 * t)).astype(np.float32) + room_noise
        sig_buf = self._make_wav_buffer(signal)
        noise_buf = self._make_wav_buffer(room_noise)

        result = predict_sound(
            sig_buf,
            with_explanation=True,
            device="cpu",
            noise_mode="noisy",
            noise_profile_audio=noise_buf,
        )
        self.assertTrue(result["environment_metrics"]["used_room_noise_profile"])
        self.assertTrue(result["audio_metadata"]["short_clip_tiled"])


class TestNoisyEnvironmentDSP(unittest.TestCase):
    """Test noise reduction, short-clip tiling, and active-window extraction."""

    def test_clean_microphone_artifacts(self):
        t = np.linspace(0, 1.0, config.SAMPLE_RATE, endpoint=False)
        audio = (0.3 * np.sin(2 * np.pi * 600 * t) + 0.4).astype(np.float32)
        audio[500] = 5.0
        cleaned = clean_microphone_artifacts(audio)
        self.assertAlmostEqual(float(np.mean(cleaned)), 0.0, places=2)
        self.assertLessEqual(float(np.max(np.abs(cleaned))), 1.0)

    def test_tile_short_audio(self):
        short = np.ones(22050, dtype=np.float32) * 0.5
        tiled = tile_short_audio(short, target_samples=config.TARGET_SAMPLES)
        self.assertEqual(len(tiled), config.TARGET_SAMPLES)
        self.assertGreater(float(np.abs(tiled[-1000]).mean()), 0.1)

    def test_select_best_active_window(self):
        sr = config.SAMPLE_RATE
        long_audio = np.random.normal(0.0, 0.01, size=int(8.0 * sr)).astype(np.float32)
        long_audio[int(5.5 * sr) : int(7.5 * sr)] = 0.8
        selected, start_sec = select_best_active_window(long_audio, sr=sr)
        self.assertEqual(len(selected), config.TARGET_SAMPLES)
        self.assertGreater(start_sec, 1.0)

    def test_reduce_stationary_noise(self):
        rng = np.random.default_rng(11)
        t = np.linspace(0, 5.0, config.TARGET_SAMPLES, endpoint=False)
        noise = rng.normal(0.0, 0.15, size=len(t)).astype(np.float32)
        sig = np.zeros_like(t, dtype=np.float32)
        sig[config.SAMPLE_RATE : 2 * config.SAMPLE_RATE] = 0.6 * np.sin(2 * np.pi * 1000 * t[: config.SAMPLE_RATE])
        denoised, metrics = reduce_stationary_noise(sig + noise, strength=0.75, noise_profile_audio=noise)
        self.assertEqual(len(denoised), len(sig))
        self.assertTrue(metrics["used_room_noise_profile"])
        self.assertGreater(metrics["noise_reduction_db"], 0.0)


class TestProjectConfiguration(unittest.TestCase):
    """Test 51-class configuration and fold partitioning."""

    def test_target_categories(self):
        self.assertEqual(len(config.TARGET_CATEGORIES), 51)
        self.assertEqual(len(config.CORE_16_CATEGORIES), 16)
        self.assertEqual(len(config.ANIMAL_CATEGORIES), 10)
        self.assertEqual(len(config.ENVIRONMENTAL_CATEGORIES), 41)
        self.assertIn("human_talking", config.TARGET_CATEGORIES)
        self.assertEqual(config.CATEGORY_METADATA["human_talking"]["label"], "Human Talking")

    def test_fold_partitions(self):
        self.assertEqual(config.TRAIN_FOLDS, [1, 2, 3])
        self.assertEqual(config.VAL_FOLDS, [4])
        self.assertEqual(config.TEST_FOLDS, [5])

    def test_ensure_esc50_audio_file_safety_and_cache(self):
        self.assertIsNone(ensure_esc50_audio_file("../escape.wav"))
        self.assertIsNone(ensure_esc50_audio_file("sub/clip.wav"))
        self.assertIsNone(resolve_audio_path("../escape.wav"))
        with tempfile.TemporaryDirectory() as tmpdir:
            audio_dir = Path(tmpdir)
            cached = audio_dir / "sample.wav"
            cached.write_bytes(b"RIFFdemo")
            with patch.object(config, "ESC50_AUDIO_DIR", audio_dir):
                self.assertEqual(ensure_esc50_audio_file("sample.wav"), cached)
                self.assertEqual(resolve_audio_path("sample.wav"), cached)


class TestHardwareAcceleration(unittest.TestCase):
    """Test GPU telemetry and offline CPU/DirectML SED inference."""

    def test_gpu_telemetry_detection(self):
        gpu_info = get_gpu_telemetry()
        self.assertIn("available", gpu_info)

    def test_onnx_model_file_exists(self):
        self.assertTrue(config.ONNX_MODEL_PATH.exists())
        self.assertGreater(config.ONNX_MODEL_PATH.stat().st_size, 500000)

    def test_cpu_and_sed_forward_pass(self):
        expected_n = len(config.TARGET_CATEGORIES)
        raw_shape = get_onnx_input_shape(config.ONNX_MODEL_PATH, device="cpu")
        active_shape = tuple(int(x) for x in raw_shape[-3:]) if raw_shape else config.INPUT_SHAPE
        dummy_feature = np.random.rand(*active_shape).astype(np.float32)
        clip_probs, frame_probs, latency_ms, dev = run_sed_inference_batch(dummy_feature, device="cpu")
        self.assertIsNotNone(clip_probs)
        self.assertEqual(clip_probs.shape, (1, expected_n))
        self.assertTrue(np.all((clip_probs >= 0.0) & (clip_probs <= 1.0)))
        if frame_probs is not None:
            self.assertEqual(frame_probs.shape[0], 1)
            self.assertEqual(frame_probs.shape[2], expected_n)
        self.assertIn("CPU", dev)

        probs, _, _ = run_accelerated_inference(dummy_feature, device="auto")
        self.assertIsNotNone(probs)
        self.assertEqual(len(probs), expected_n)

    def test_mobilenet_fallback_onnx_preserved(self):
        fallback_onnx = config.MODELS_DIR / "mobilenet_sed.onnx"
        self.assertTrue(fallback_onnx.exists(), "Preserved MobileNetV2 fallback ONNX missing.")
        raw_shape = get_onnx_input_shape(fallback_onnx, device="cpu")
        self.assertIsNotNone(raw_shape)
        self.assertEqual(tuple(int(x) for x in raw_shape[-3:]), config.INPUT_SHAPE)


class TestYamnetAndCalibrationPipelines(unittest.TestCase):
    """Test YAMNet-SED primary pipeline, TF-free runtime, >5s multi-window scan, calibration, and CV integrity."""

    def setUp(self):
        self._history_backup = (
            config.PREDICTION_HISTORY_PATH.read_text(encoding="utf-8")
            if config.PREDICTION_HISTORY_PATH.exists()
            else None
        )

    def tearDown(self):
        if self._history_backup is not None:
            config.PREDICTION_HISTORY_PATH.write_text(self._history_backup, encoding="utf-8")

    def test_yamnet_patch_extraction_and_tf_free_inference(self):
        rng = np.random.default_rng(2026)
        wave_16k = (0.35 * np.sin(2 * np.pi * 440.0 * np.linspace(0, 5.0, YAMNET_TARGET_SAMPLES, endpoint=False))).astype(
            np.float32
        )
        patches = extract_yamnet_patches(wave_16k)
        self.assertEqual(patches.shape, (10, 96, 64))
        self.assertTrue(np.all(np.isfinite(patches)))

        buf = io.BytesIO()
        sf.write(buf, wave_16k + rng.normal(0.0, 0.01, size=len(wave_16k)).astype(np.float32), YAMNET_SAMPLE_RATE, format="WAV")
        buf.seek(0)

        with patch.dict(sys.modules, {"tensorflow": None, "torch": None}):
            res_yam = predict_sound(buf, with_explanation=True, device="cpu", model_arch="yamnet")
            buf.seek(0)
            res_mob = predict_sound(buf, with_explanation=False, device="cpu", model_arch="mobilenet")

        self.assertIn("yamnet", res_yam["model_architecture"].lower())
        self.assertIn("mobilenet", res_mob["model_architecture"].lower())
        self.assertEqual(len(res_yam["probabilities"]), len(config.TARGET_CATEGORIES))
        self.assertEqual(len(res_mob["probabilities"]), len(config.TARGET_CATEGORIES))
        self.assertIsNotNone(res_yam["gradcam_heatmap"])
        self.assertEqual(res_yam["gradcam_heatmap"].shape, (config.N_MELS, config.TIME_STEPS))

    def test_long_audio_overlapping_windows_after_5s(self):
        sr = YAMNET_SAMPLE_RATE
        rng = np.random.default_rng(77)
        long_wave = rng.normal(0.0, 0.002, size=int(12.0 * sr)).astype(np.float32)

        speech_sample = resolve_audio_path("5-speech-174-A-50.flac")
        if speech_sample is not None:
            speech_wave, _ = load_audio(speech_sample, target_sr=sr)
            seg_len = min(len(speech_wave), int(4.5 * sr))
            long_wave[int(7.0 * sr) : int(7.0 * sr) + seg_len] = speech_wave[:seg_len]
        else:
            t = np.linspace(0, 4.0, int(4.0 * sr), endpoint=False)
            long_wave[int(7.0 * sr) : int(11.0 * sr)] = (0.7 * np.sin(2 * np.pi * 650.0 * t)).astype(np.float32)

        windows = extract_overlapping_long_windows(long_wave, sr=sr, window_sec=5.0, hop_sec=2.5, max_windows=24)
        self.assertGreaterEqual(len(windows), 4)
        self.assertAlmostEqual(float(windows[-1]["end_sec"]), 12.0, places=2)

        buf = io.BytesIO()
        sf.write(buf, long_wave, sr, format="WAV")
        buf.seek(0)
        res = predict_sound(buf, with_explanation=False, device="cpu", model_arch="yamnet")

        meta = res["audio_metadata"]
        self.assertGreaterEqual(meta["windows_analyzed"], 4)
        self.assertGreaterEqual(meta["coverage_end_sec"], 11.9)
        self.assertTrue(meta["full_coverage_long_audio"])
        self.assertGreaterEqual(meta["active_window_start_sec"], 4.5)
        if speech_sample is not None:
            detected_cats = {d["category"] for d in res.get("detected_sounds", [])}
            self.assertTrue(
                res["predicted_class"] == "human_talking" or "human_talking" in detected_cats,
                f"Late 7.0s-11.5s speech missed: {res['predicted_class']} ({res['top_5'][:3]})",
            )

    def test_calibrated_unknown_rejection_and_threshold(self):
        thr = get_calibrated_unknown_threshold()
        self.assertGreater(thr, 0.50)
        self.assertLessEqual(thr, 0.90)

        rng = np.random.default_rng(123)
        white_noise = rng.normal(0.0, 0.05, size=YAMNET_TARGET_SAMPLES).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, white_noise, YAMNET_SAMPLE_RATE, format="WAV")
        buf.seek(0)

        res = predict_sound(buf, with_explanation=False, device="cpu", model_arch="yamnet")
        self.assertIn("calibrated_unknown_threshold_pct", res)
        self.assertTrue(res["is_uncertain"] or res["confidence"] < thr)

    def test_leak_free_splits_and_metrics_consistency(self):
        import json
        import pandas as pd

        df = pd.read_csv(config.TARGET_CSV_PATH)
        self.assertEqual(df["category"].nunique(), 51)
        self.assertEqual(sorted(df["fold"].unique().tolist()), [1, 2, 3, 4, 5])
        if "src_file" in df.columns:
            max_folds_src = int(df.groupby(["category", "src_file"])["fold"].nunique().max())
            self.assertEqual(max_folds_src, 1, "Fold leakage detected across (category, src_file)!")
        if "speaker" in df.columns:
            sp_df = df[df["speaker"].notna() & (df["speaker"].astype(str).str.strip() != "")]
            if len(sp_df) > 0:
                max_folds_spk = int(sp_df.groupby("speaker")["fold"].nunique().max())
                self.assertEqual(max_folds_spk, 1, "Speaker leakage detected across folds!")

        metrics = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
        noise = json.loads(config.NOISE_METRICS_PATH.read_text(encoding="utf-8"))
        cv_data = json.loads((config.RESULTS_DIR / "cv_comparison.json").read_text(encoding="utf-8"))

        self.assertEqual(metrics["total_classes"], 51)
        self.assertIn("fold5_model_comparison", metrics)
        self.assertIn("yamnet_sed", metrics["fold5_model_comparison"])
        self.assertIn("mobilenet_v2_sed_fallback", metrics["fold5_model_comparison"])
        self.assertIn("panns_cnn14_frozen", metrics["fold5_model_comparison"])
        self.assertIn("unknown_calibrated_far_pct", metrics)
        self.assertIn("known_calibrated_mdr_pct", metrics)
        self.assertIn("realistic_ms_snsd_test_results", noise)
        self.assertIn("stage_a_core", cv_data)
        self.assertIn("stage_b_augmented", cv_data)


class TestStreamlitDashboard(unittest.TestCase):
    """Smoke tests for the Streamlit dashboard app across all 7 pages."""

    def setUp(self):
        self._history_backup = (
            config.PREDICTION_HISTORY_PATH.read_text(encoding="utf-8")
            if config.PREDICTION_HISTORY_PATH.exists()
            else None
        )

    def tearDown(self):
        if self._history_backup is not None:
            config.PREDICTION_HISTORY_PATH.write_text(self._history_backup, encoding="utf-8")

    def test_dashboard_renders_without_exception(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=30).run()
        self.assertFalse(at.exception, f"Unexpected app exception: {at.exception}")
        self.assertTrue(len(at.sidebar.radio) >= 1)

        for page_name in [
            "🎙️ Live Sound Detection",
            "📁 Upload Audio",
            "🏷️ Sound Categories",
            "📊 Prediction Results",
            "📜 Prediction History",
            "ℹ️ About Project",
        ]:
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertFalse(at.exception, f"Exception on page {page_name}: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
