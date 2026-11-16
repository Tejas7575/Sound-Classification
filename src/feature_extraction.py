"""Feature extraction module for Mel-Spectrogram generation."""

from typing import Tuple
import librosa
import numpy as np

import config


def compute_mel_spectrogram(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    n_mels: int = config.N_MELS,
    n_fft: int = config.N_FFT,
    hop_length: int = config.HOP_LENGTH,
    fmin: float = config.F_MIN,
    fmax: float = config.F_MAX,
) -> np.ndarray:
    """Compute logarithmic Mel-spectrogram from standardized audio waveform.

    Args:
        audio: 1D audio waveform array (normalized).
        sr: Sample rate.
        n_mels: Number of Mel frequency bands (64).
        n_fft: FFT window size (1024).
        hop_length: Number of samples between successive frames (512).
        fmin: Minimum frequency.
        fmax: Maximum frequency.

    Returns:
        Log-scaled Mel-spectrogram in decibels (dB), shape: (n_mels, time_steps).
    """
    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    # Convert power to decibels (log-mel)
    mel_db = librosa.power_to_db(mel_power, ref=np.max)

    # Ensure exact time steps (config.TIME_STEPS = 216)
    expected_steps = config.TIME_STEPS
    current_steps = mel_db.shape[1]

    if current_steps < expected_steps:
        pad_width = expected_steps - current_steps
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="constant", constant_values=mel_db.min())
    elif current_steps > expected_steps:
        mel_db = mel_db[:, :expected_steps]

    return mel_db


def normalize_spectrogram(spec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize spectrogram values to [0.0, 1.0] for stable CNN convergence."""
    min_val = float(spec.min())
    max_val = float(spec.max())
    diff = max_val - min_val
    if diff > eps:
        return (spec - min_val) / diff
    return np.zeros_like(spec)


def extract_features(
    audio: np.ndarray,
    add_channel_dim: bool = True,
) -> np.ndarray:
    """End-to-end feature extraction from audio array to CNN input tensor.

    Returns:
        If add_channel_dim is True: shape (n_mels, time_steps, 1)
        Else: shape (n_mels, time_steps)
    """
    mel_db = compute_mel_spectrogram(audio)
    norm_spec = normalize_spectrogram(mel_db)

    if add_channel_dim:
        return np.expand_dims(norm_spec, axis=-1).astype(np.float32)
    return norm_spec.astype(np.float32)
