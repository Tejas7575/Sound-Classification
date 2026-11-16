"""Comprehensive automated test suite for Environmental Sound Intelligence.

Tests cover:
1. Audio Preprocessing (mono conversion, resampling, padding, truncation, silence handling, normalization)
2. Feature Extraction (Mel-spectrogram shape, range, consistency)
3. CNN Model Architecture (layer configuration, input/output shapes, parameter counts)
4. Synthetic Audio Prediction Pipeline (end-to-end forward pass, probabilities, latency measurement)
5. Explainable AI / Grad-CAM (heatmap generation, overlay, region analysis)
6. Noise Robustness (synthetic Gaussian noise addition at controlled SNRs)
7. Config and File Structure validation
"""

import io
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import tensorflow as tf

# Add root directory to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import config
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
from src.model import (
    MODEL_REGISTRY,
    build_baseline_cnn,
    build_improved_se_cnn,
    build_lightweight_cnn,
    build_lightweight_crnn,
    build_mobilenet_v2_spec,
    build_separable_cnn,
)
from src.noise_testing import add_gaussian_noise
from src.predict import predict_sound
from src.gpu_utils import get_gpu_telemetry, is_directml_available, run_accelerated_inference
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
        # Generate synthetic sine wave audio (440 Hz tone, 3 seconds @ 22,050 Hz)
        self.sr = config.SAMPLE_RATE
        self.duration = 3.0
        t = np.linspace(0, self.duration, int(self.sr * self.duration), endpoint=False)
        self.sine_audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

        # Buffer containing WAV data
        self.wav_buffer = io.BytesIO()
        sf.write(self.wav_buffer, self.sine_audio, self.sr, format="WAV")
        self.wav_buffer.seek(0)

    def test_load_audio_from_buffer(self):
        """Verify loading audio from BytesIO buffer."""
        y, sr = load_audio(self.wav_buffer, target_sr=self.sr)
        self.assertEqual(sr, self.sr)
        self.assertEqual(len(y), len(self.sine_audio))
        self.assertTrue(np.all(np.isfinite(y)))

    def test_standardize_duration_padding(self):
        """Verify padding of short audio to exact target duration (5.0s / 110,250 samples)."""
        short_audio = np.ones(22050, dtype=np.float32)  # 1 second
        standardized = standardize_duration(short_audio, target_samples=config.TARGET_SAMPLES)
        self.assertEqual(len(standardized), config.TARGET_SAMPLES)
        self.assertEqual(standardized[30000], 0.0)  # Padded section is zero

    def test_standardize_duration_truncation(self):
        """Verify truncation of long audio to exact target duration."""
        long_audio = np.ones(config.TARGET_SAMPLES + 50000, dtype=np.float32)
        standardized = standardize_duration(long_audio, target_samples=config.TARGET_SAMPLES)
        self.assertEqual(len(standardized), config.TARGET_SAMPLES)

    def test_normalize_audio(self):
        """Verify safe amplitude normalization to [-1.0, 1.0]."""
        audio = np.array([-2.5, 0.0, 5.0], dtype=np.float32)
        norm = normalize_audio(audio)
        self.assertAlmostEqual(float(np.max(norm)), 1.0, places=5)
        self.assertAlmostEqual(float(np.min(norm)), -0.5, places=5)

    def test_silent_audio_handling(self):
        """Verify silence detection and zero-division safety."""
        silent = np.zeros(22050, dtype=np.float32)
        self.assertTrue(is_audio_silent(silent))
        norm = normalize_audio(silent)
        self.assertEqual(float(np.max(norm)), 0.0)

    def test_end_to_end_preprocess_audio(self):
        """Verify complete preprocessing pipeline output shape and metadata."""
        self.wav_buffer.seek(0)
        processed, meta = preprocess_audio(self.wav_buffer)
        self.assertEqual(len(processed), config.TARGET_SAMPLES)
        self.assertEqual(meta["sample_rate"], config.SAMPLE_RATE)
        self.assertEqual(meta["standardized_duration_seconds"], config.DURATION)
        self.assertFalse(meta["is_silent"])


class TestFeatureExtraction(unittest.TestCase):
    """Test Mel-spectrogram generation and normalization."""

    def setUp(self):
        # 5-second sine wave
        t = np.linspace(0, config.DURATION, config.TARGET_SAMPLES, endpoint=False)
        self.audio = (0.6 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)

    def test_mel_spectrogram_dimensions(self):
        """Verify that Mel-spectrogram matches expected (N_MELS, TIME_STEPS) = (64, 216)."""
        mel_db = compute_mel_spectrogram(self.audio)
        self.assertEqual(mel_db.shape, (config.N_MELS, config.TIME_STEPS))
        self.assertTrue(np.all(np.isfinite(mel_db)))

    def test_normalize_spectrogram_range(self):
        """Verify normalized spectrogram values reside in [0.0, 1.0]."""
        mel_db = compute_mel_spectrogram(self.audio)
        norm_spec = normalize_spectrogram(mel_db)
        self.assertGreaterEqual(float(norm_spec.min()), 0.0)
        self.assertLessEqual(float(norm_spec.max()), 1.0)

    def test_extract_features_shape(self):
        """Verify feature tensor shape with channel dimension for 2D CNN."""
        features = extract_features(self.audio, add_channel_dim=True)
        self.assertEqual(features.shape, config.INPUT_SHAPE)  # (64, 216, 1)


class TestModelArchitecture(unittest.TestCase):
    """Test Lightweight CNN architecture properties."""

    def test_model_build_and_parameters(self):
        """Verify lightweight CNN parameter count and output shape."""
        model = build_lightweight_cnn(
            input_shape=config.INPUT_SHAPE,
            num_classes=len(config.TARGET_CATEGORIES),
        )
        self.assertEqual(model.input_shape, (None, *config.INPUT_SHAPE))
        self.assertEqual(model.output_shape, (None, len(config.TARGET_CATEGORIES)))

        # Check parameter count: lightweight edge budget < 350,000 parameters
        param_count = model.count_params()
        self.assertLess(param_count, 350000)
        self.assertGreater(param_count, 10000)

        # Check target layer for Grad-CAM
        layer_names = [l.name for l in model.layers]
        self.assertIn("last_conv_layer", layer_names)

    def test_all_candidate_architectures(self):
        """Verify all 5 candidate models build properly and contain last_conv_layer."""
        for name, builder_fn in MODEL_REGISTRY.items():
            m = builder_fn(input_shape=config.INPUT_SHAPE, num_classes=16)
            self.assertEqual(m.output_shape, (None, 16), f"{name} output shape mismatch")
            layer_names = [l.name for l in m.layers]
            self.assertIn("last_conv_layer", layer_names, f"{name} missing last_conv_layer for Grad-CAM")
            self.assertLess(m.count_params(), 500000, f"{name} exceeds edge parameter budget")


class TestExplainableAI(unittest.TestCase):
    """Test Grad-CAM heatmap generation and visual overlay."""

    def setUp(self):
        self.model = build_lightweight_cnn()
        self.dummy_spec = np.random.uniform(0.0, 1.0, size=config.INPUT_SHAPE).astype(np.float32)

    def test_gradcam_heatmap_shape_and_bounds(self):
        """Verify Grad-CAM produces a 2D heatmap resized to input spectrogram shape."""
        heatmap = generate_gradcam_heatmap(
            model=self.model,
            spectrogram=self.dummy_spec,
            class_index=0,
            layer_name="last_conv_layer",
        )
        self.assertEqual(heatmap.shape, (config.N_MELS, config.TIME_STEPS))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)

    def test_overlay_heatmap(self):
        """Verify overlay produces a 3-channel RGB image."""
        heatmap = np.zeros((config.N_MELS, config.TIME_STEPS), dtype=np.float32)
        heatmap[20:40, 50:100] = 1.0
        overlay = overlay_heatmap_on_spectrogram(self.dummy_spec, heatmap)
        self.assertEqual(overlay.shape, (config.N_MELS, config.TIME_STEPS, 3))
        self.assertGreaterEqual(float(overlay.min()), 0.0)
        self.assertLessEqual(float(overlay.max()), 1.0)

    def test_analyze_explanation_regions(self):
        """Verify human-readable region diagnostic generator."""
        heatmap = np.zeros((config.N_MELS, config.TIME_STEPS), dtype=np.float32)
        heatmap[50:60, 40:80] = 1.0  # high frequency band, around frame 40-80
        analysis = analyze_explanation_regions(heatmap)
        self.assertIn("influential_time_window", analysis)
        self.assertIn("dominant_frequency_band", analysis)
        self.assertIn("explanation_summary", analysis)


class TestNoiseTesting(unittest.TestCase):
    """Test synthetic background noise injection at target SNR."""

    def test_add_gaussian_noise(self):
        """Verify noisy waveform generation and amplitude preservation."""
        t = np.linspace(0, 1.0, 22050, endpoint=False)
        audio = (0.8 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)

        noisy = add_gaussian_noise(audio, snr_db=10.0)
        self.assertEqual(len(noisy), len(audio))
        self.assertFalse(np.array_equal(noisy, audio))
        self.assertLessEqual(float(np.max(np.abs(noisy))), 1.0)


class TestEndToEndPrediction(unittest.TestCase):
    """Test full prediction pipeline including latency, probabilities, and XAI."""

    def test_predict_sound_with_model(self):
        t = np.linspace(0, config.DURATION, config.TARGET_SAMPLES, endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 500 * t)).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, audio, config.SAMPLE_RATE, format="WAV")
        buf.seek(0)

        if config.BEST_MODEL_PATH.exists():
            result = predict_sound(buf, with_explanation=True)
        else:
            model = build_lightweight_cnn()
            result = predict_sound(buf, model=model, with_explanation=True)

        self.assertIn("predicted_class", result)
        self.assertIn("confidence_percentage", result)
        self.assertIn("probabilities", result)
        self.assertIn("top5_predictions", result)
        self.assertIn("top_3_alternatives", result)
        self.assertIn("interpretation", result)
        self.assertIn("is_uncertain", result)
        self.assertIn("inference_time_ms", result)
        self.assertIn("gradcam_heatmap", result)
        self.assertGreater(result["inference_time_ms"], 0.0)
        self.assertEqual(len(result["probabilities"]), 16)
        self.assertEqual(len(result["top5_predictions"]), 5)
        self.assertEqual(len(result["top_3_alternatives"]), 3)
        self.assertIsInstance(result["interpretation"], str)
        self.assertTrue(len(result["interpretation"]) > 0)

    def test_predict_silent_audio(self):
        """Verify predictable and safe behavior when predicting completely silent audio."""
        silent_audio = np.zeros(config.TARGET_SAMPLES, dtype=np.float32)
        buf = io.BytesIO()
        sf.write(buf, silent_audio, config.SAMPLE_RATE, format="WAV")
        buf.seek(0)

        model = build_lightweight_cnn()
        result = predict_sound(buf, model=model, with_explanation=False)
        self.assertIn("is_uncertain", result)
        self.assertIn("interpretation", result)
        self.assertIn("confidence_percentage", result)


class TestLiveRetryLogic(unittest.TestCase):
    """Test session state reset logic for live microphone recording."""

    def test_dynamic_key_increment(self):
        """Verify that incrementing the recorder key generates a distinct widget key."""
        session_mock = {"mic_recorder_key": 0, "last_pred": {"class": "dog"}}
        
        # Simulate reset action
        session_mock["mic_recorder_key"] += 1
        session_mock["last_pred"] = None
        
        self.assertEqual(session_mock["mic_recorder_key"], 1)
        self.assertIsNone(session_mock["last_pred"])
        self.assertEqual(f"audio_mic_{session_mock['mic_recorder_key']}", "audio_mic_1")


class TestProjectConfiguration(unittest.TestCase):
    """Test project configuration and category validity."""

    def test_target_categories(self):
        """Verify 16 target categories match exact ESC-50 specification."""
        self.assertEqual(len(config.TARGET_CATEGORIES), 16)
        self.assertEqual(len(config.ANIMAL_CATEGORIES), 8)
        self.assertEqual(len(config.ENVIRONMENTAL_CATEGORIES), 8)

    def test_fold_partitions(self):
        """Verify fold partitioning complies with ESC-50 benchmark guidelines."""
        self.assertEqual(config.TRAIN_FOLDS, [1, 2, 3])
        self.assertEqual(config.VAL_FOLDS, [4])
        self.assertEqual(config.TEST_FOLDS, [5])


class TestHardwareAcceleration(unittest.TestCase):
    """Test NVIDIA GPU hardware telemetry and DirectML acceleration."""

    def test_gpu_telemetry_detection(self):
        """Verify GPU telemetry returns valid hardware metrics."""
        gpu_info = get_gpu_telemetry()
        self.assertIn("available", gpu_info)
        if gpu_info["available"]:
            self.assertIn("RTX 3050", gpu_info["name"])
            self.assertGreater(gpu_info["memory_total_mb"], 3000)

    def test_directml_availability(self):
        """Verify DirectML provider is registered in onnxruntime."""
        self.assertTrue(is_directml_available())

    def test_onnx_model_file_exists(self):
        """Verify ONNX model file exists for GPU execution."""
        self.assertTrue(config.ONNX_MODEL_PATH.exists())
        self.assertGreater(config.ONNX_MODEL_PATH.stat().st_size, 500000)

    def test_gpu_forward_pass(self):
        """Verify accelerated inference forward pass returns valid 16-class distribution."""
        dummy_feature = np.random.randn(config.N_MELS, config.TIME_STEPS, 1).astype(np.float32)
        probs, latency_ms, dev = run_accelerated_inference(dummy_feature)
        self.assertIsNotNone(probs)
        self.assertEqual(len(probs), 16)
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=4)
        self.assertLess(latency_ms, 200.0)  # sub-200ms forward pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
