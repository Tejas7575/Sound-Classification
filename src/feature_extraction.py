"""Noise-robust 3-channel acoustic feature extraction module.

Computes a 3-channel time-frequency representation (N_MELS x TIME_STEPS x 3):
  - Channel 0: Fixed-range Log-Mel Spectrogram ([-80 dB, 0 dB] -> [0, 1])
  - Channel 1: PCEN (Per-Channel Energy Normalization) — suppresses stationary
    background noise (fans, traffic, hum) while sharpening foreground events
  - Channel 2: Temporal Delta Log-Mel — captures harmonic pitch sweeps and
    transient attack edges in noisy mixtures
"""

import librosa
import numpy as np

import config


def _fix_time_steps(spec: np.ndarray, expected_steps: int = config.TIME_STEPS, fill_value: float = 0.0) -> np.ndarray:
    """Pad or crop a 2D (freq, time) spectrogram to exact expected_steps."""
    current_steps = spec.shape[1]
    if current_steps < expected_steps:
        pad_width = expected_steps - current_steps
        return np.pad(spec, ((0, 0), (0, pad_width)), mode="constant", constant_values=fill_value)
    if current_steps > expected_steps:
        return spec[:, :expected_steps]
    return spec


def compute_mel_power(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    n_mels: int = config.N_MELS,
    n_fft: int = config.N_FFT,
    hop_length: int = config.HOP_LENGTH,
    fmin: float = config.F_MIN,
    fmax: float = config.F_MAX,
) -> np.ndarray:
    """Compute Mel power spectrogram padded/cropped to config.TIME_STEPS."""
    y = np.asarray(audio, dtype=np.float32)
    mel_power = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
        power=2.0,
    )
    return _fix_time_steps(mel_power, expected_steps=config.TIME_STEPS, fill_value=0.0).astype(np.float32)


def compute_mel_spectrogram(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    n_mels: int = config.N_MELS,
    n_fft: int = config.N_FFT,
    hop_length: int = config.HOP_LENGTH,
    fmin: float = config.F_MIN,
    fmax: float = config.F_MAX,
) -> np.ndarray:
    """Compute logarithmic Mel-spectrogram in decibels [-80.0, 0.0] of shape (n_mels, TIME_STEPS)."""
    mel_power = compute_mel_power(
        audio=audio,
        sr=sr,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmin=fmin,
        fmax=fmax,
    )
    if float(np.max(mel_power)) < 1e-12:
        return np.full((n_mels, config.TIME_STEPS), -80.0, dtype=np.float32)
    mel_db = librosa.power_to_db(mel_power, ref=np.max, top_db=80.0)
    return mel_db.astype(np.float32)


def normalize_spectrogram(spec: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize spectrogram values safely into [0.0, 1.0].

    Uses fixed 80 dB scale when input represents dB values in [-80, 0] to avoid
    noise-floor rescaling artifacts; falls back to min-max for arbitrary ranges.
    """
    min_val = float(spec.min())
    max_val = float(spec.max())
    if min_val >= -85.0 and max_val <= 1e-3 and (max_val - min_val) > eps:
        return np.clip((spec + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    diff = max_val - min_val
    if diff > eps:
        return np.clip((spec - min_val) / diff, 0.0, 1.0).astype(np.float32)
    return np.zeros_like(spec, dtype=np.float32)


def compute_pcen_channel(
    mel_power: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    hop_length: int = config.HOP_LENGTH,
) -> np.ndarray:
    """Compute fixed-scale Per-Channel Energy Normalization (PCEN) in [0.0, 1.0]."""
    if float(np.max(mel_power)) < 1e-12:
        return np.zeros_like(mel_power, dtype=np.float32)
    pcen = librosa.pcen(
        mel_power * (2.0 ** 31),
        sr=sr,
        hop_length=hop_length,
        gain=0.8,
        bias=10.0,
        power=0.25,
        time_constant=0.4,
        eps=1e-6,
    )
    # Fixed rational saturation preserves foreground spikes without noise-floor drift
    pcen_norm = pcen / (pcen + 1.0)
    return np.clip(pcen_norm, 0.0, 1.0).astype(np.float32)


def compute_delta_channel(mel_norm: np.ndarray) -> np.ndarray:
    """Compute first-order temporal derivative of normalized Log-Mel mapped to [0.0, 1.0]."""
    if float(np.max(mel_norm)) < 1e-8:
        return np.full_like(mel_norm, 0.5, dtype=np.float32)
    delta = librosa.feature.delta(mel_norm, width=9)
    return np.clip((delta + 0.15) / 0.30, 0.0, 1.0).astype(np.float32)


def extract_features(
    audio: np.ndarray,
    add_channel_dim: bool = True,
) -> np.ndarray:
    """End-to-end feature extraction from audio waveform to 3-channel CNN tensor.

    Returns:
        If add_channel_dim is True: shape (N_MELS, TIME_STEPS, 3) -> [LogMel, PCEN, Delta]
        Else: shape (N_MELS, TIME_STEPS) -> normalized LogMel
    """
    mel_power = compute_mel_power(audio)
    if float(np.max(mel_power)) < 1e-12:
        mel_db = np.full((config.N_MELS, config.TIME_STEPS), -80.0, dtype=np.float32)
    else:
        mel_db = librosa.power_to_db(mel_power, ref=np.max, top_db=80.0).astype(np.float32)

    mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)
    if not add_channel_dim:
        return mel_norm

    pcen_norm = compute_pcen_channel(mel_power)
    delta_norm = compute_delta_channel(mel_norm)
    stacked = np.stack([mel_norm, pcen_norm, delta_norm], axis=-1)
    return stacked.astype(np.float32)
