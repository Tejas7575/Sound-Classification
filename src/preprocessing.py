"""Audio preprocessing module for Environmental Sound Intelligence.

Ensures identical and deterministic preprocessing for:
1. Dataset WAV files
2. User-uploaded audio files (WAV, MP3, OGG, FLAC)
3. Laptop microphone recordings via Streamlit st.audio_input
"""

import io
import logging
from pathlib import Path
from typing import Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf

import config

logger = logging.getLogger(__name__)


def load_audio(
    source: Union[str, Path, bytes, io.BytesIO],
    target_sr: int = config.SAMPLE_RATE,
) -> Tuple[np.ndarray, int]:
    """Load audio from file path or memory buffer, convert to mono and target sample rate.

    Args:
        source: File path, bytes, or BytesIO buffer.
        target_sr: Target sample rate (default: 22,050 Hz).

    Returns:
        Tuple of (audio_waveform, sample_rate).

    Raises:
        ValueError: If audio data is invalid or cannot be decoded.
    """
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"Audio file not found: {path}")
            y, sr = librosa.load(str(path), sr=target_sr, mono=True)

        elif isinstance(source, (bytes, io.BytesIO)):
            if isinstance(source, bytes):
                buffer = io.BytesIO(source)
            else:
                buffer = source
                buffer.seek(0)

            # Use soundfile first for buffer reading
            try:
                y, sr = sf.read(buffer, dtype="float32")
                # If multi-channel, convert to mono
                if y.ndim > 1:
                    y = np.mean(y, axis=1)
                # Resample if needed
                if sr != target_sr:
                    y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
                    sr = target_sr
            except Exception as sf_err:
                # Fallback to librosa.load using BytesIO
                buffer.seek(0)
                y, sr = librosa.load(buffer, sr=target_sr, mono=True)
        else:
            raise TypeError(f"Unsupported audio source type: {type(source)}")

        # Ensure float32 array
        y = np.asarray(y, dtype=np.float32)

        # Check for non-finite values (NaN / Inf)
        if not np.all(np.isfinite(y)):
            y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)

        return y, sr

    except Exception as e:
        logger.error(f"Error loading audio source: {e}")
        raise ValueError(f"Could not load audio source: {e}")


def standardize_duration(
    audio: np.ndarray,
    target_samples: int = config.TARGET_SAMPLES,
) -> np.ndarray:
    """Pad or truncate audio waveform to exact target duration (default: 5.0 seconds).

    Args:
        audio: 1D audio waveform array.
        target_samples: Target number of samples (default: 110,250 for 5s @ 22,050Hz).

    Returns:
        Standardized 1D audio waveform of length target_samples.
    """
    current_samples = len(audio)

    if current_samples == target_samples:
        return audio
    elif current_samples > target_samples:
        # Truncate symmetrically or from start
        return audio[:target_samples]
    else:
        # Pad with zeros at the end
        pad_width = target_samples - current_samples
        return np.pad(audio, (0, pad_width), mode="constant", constant_values=0.0)


def normalize_audio(audio: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Safely normalize audio waveform to range [-1.0, 1.0].

    Gracefully handles silent audio or extremely quiet signals.
    """
    max_amp = np.max(np.abs(audio))
    if max_amp > eps:
        return audio / max_amp
    return audio  # Keep silent audio unchanged without divide-by-zero


def is_audio_silent(audio: np.ndarray, threshold: float = 1e-4) -> bool:
    """Check if the audio recording is essentially pure silence or background hiss."""
    rms = np.sqrt(np.mean(np.square(audio)))
    return bool(rms < threshold)


def preprocess_audio(
    source: Union[str, Path, bytes, io.BytesIO],
    target_sr: int = config.SAMPLE_RATE,
    target_samples: int = config.TARGET_SAMPLES,
) -> Tuple[np.ndarray, dict]:
    """Execute full preprocessing pipeline on any supported audio input.

    Pipeline:
    1. Decode & Resample to 22,050 Hz (Mono)
    2. Check silence / energy
    3. Normalize amplitude safely
    4. Standardize duration to exactly 5.0 seconds (pad or truncate)

    Returns:
        Tuple of (preprocessed_waveform, metadata_dict).
    """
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
        "max_amplitude": round(float(np.max(np.abs(standardized_audio))), 4),
    }

    return standardized_audio, metadata
