"""Audio preprocessing module for Environmental Sound Intelligence.

Ensures fast, deterministic, offline-safe preprocessing for:
1. Dataset WAV files (via soundfile + soxr resampling)
2. User-uploaded audio files (WAV, MP3, MPEG, OGG, FLAC)
3. Laptop microphone recordings via Streamlit st.audio_input
"""

import io
import logging
from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import soxr

import config

logger = logging.getLogger(__name__)


def _to_mono_and_resample(y: np.ndarray, sr: int, target_sr: int) -> Tuple[np.ndarray, int]:
    """Convert multi-channel waveform to mono float32 and resample cleanly via soxr."""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sr != target_sr and len(y) > 0:
        y = soxr.resample(y, sr, target_sr).astype(np.float32)
        sr = target_sr
    return y, sr


def load_audio(
    source: Union[str, Path, bytes, io.BytesIO],
    target_sr: int = config.SAMPLE_RATE,
) -> Tuple[np.ndarray, int]:
    """Load audio from file path or memory buffer, convert to mono and target sample rate.

    Uses soundfile + soxr first (fast, zero-warning, offline) and falls back to
    librosa for compressed formats (e.g. MP3) if needed.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Audio file not found: {path}")
            try:
                y, sr = sf.read(str(path), dtype="float32")
                y, sr = _to_mono_and_resample(y, sr, target_sr)
            except Exception:
                y, sr = librosa.load(str(path), sr=target_sr, mono=True)

        elif isinstance(source, (bytes, io.BytesIO)):
            buffer = io.BytesIO(source) if isinstance(source, bytes) else source
            buffer.seek(0)
            try:
                y, sr = sf.read(buffer, dtype="float32")
                y, sr = _to_mono_and_resample(y, sr, target_sr)
            except Exception:
                buffer.seek(0)
                y, sr = librosa.load(buffer, sr=target_sr, mono=True)
        else:
            raise TypeError(f"Unsupported audio source type: {type(source)}")

        y = np.asarray(y, dtype=np.float32)
        if not np.all(np.isfinite(y)):
            y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        return y, int(sr)

    except Exception as e:
        logger.error(f"Error loading audio source: {e}")
        raise ValueError(f"Could not load audio source: {e}")


def standardize_duration(
    audio: np.ndarray,
    target_samples: int = config.TARGET_SAMPLES,
) -> np.ndarray:
    """Pad or truncate audio waveform to exact target duration (default: 5.0 seconds)."""
    current_samples = len(audio)
    if current_samples == target_samples:
        return audio
    if current_samples > target_samples:
        return audio[:target_samples]
    pad_width = target_samples - current_samples
    return np.pad(audio, (0, pad_width), mode="constant", constant_values=0.0)


def normalize_audio(audio: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Safely normalize audio waveform to range [-1.0, 1.0]."""
    max_amp = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if max_amp > eps:
        return (audio / max_amp).astype(np.float32)
    return audio.astype(np.float32)


def is_audio_silent(audio: np.ndarray, threshold: float = 1e-4) -> bool:
    """Check if the audio recording is essentially pure silence or background hiss."""
    if len(audio) == 0:
        return True
    rms = float(np.sqrt(np.mean(np.square(audio))))
    return bool(rms < threshold)


def preprocess_audio(
    source: Union[str, Path, bytes, io.BytesIO],
    target_sr: int = config.SAMPLE_RATE,
    target_samples: int = config.TARGET_SAMPLES,
) -> Tuple[np.ndarray, dict]:
    """Execute full preprocessing pipeline on any supported audio input."""
    raw_audio, sr = load_audio(source, target_sr=target_sr)
    raw_duration = len(raw_audio) / sr
    silent = is_audio_silent(raw_audio)

    normalized_audio = normalize_audio(raw_audio)
    standardized_audio = standardize_duration(normalized_audio, target_samples=target_samples)

    metadata = {
        "sample_rate": sr,
        "original_duration_seconds": round(float(raw_duration), 2),
        "standardized_duration_seconds": round(float(len(standardized_audio) / sr), 2),
        "total_samples": len(standardized_audio),
        "is_silent": silent,
        "max_amplitude": round(float(np.max(np.abs(standardized_audio))) if len(standardized_audio) else 0.0, 4),
    }

    return standardized_audio, metadata
