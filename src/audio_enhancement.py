"""Audio enhancement, noise profiling, and temporal event localization.

Provides:
1. Microphone artifact cleanup (DC offset removal, sub-35 Hz rumble high-pass, pop guard, edge fade).
2. Smooth crossfade tiling for short (<3.5s) recordings and active-window selection for long (>5s) clips.
3. Stationary & room-profile spectral noise estimation + smooth Wiener-style denoising.
4. Multi-variant TTA preparation and overlapping 2s temporal segment scanning returning
   full multi-label class probability vectors for sound-in-noise fusion.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import butter, sosfiltfilt

import config
from src.feature_extraction import extract_features
from src.preprocessing import normalize_audio, standardize_duration

_HP_SOS_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def _get_highpass_sos(sr: int, cutoff_hz: float = 35.0) -> np.ndarray:
    """Return cached SOS coefficients for a Butterworth high-pass filter."""
    key = (int(sr), float(cutoff_hz))
    if key not in _HP_SOS_CACHE:
        nyquist = 0.5 * sr
        norm_cutoff = min(max(cutoff_hz / nyquist, 1e-4), 0.99)
        _HP_SOS_CACHE[key] = butter(4, norm_cutoff, btype="highpass", output="sos")
    return _HP_SOS_CACHE[key]


def clean_microphone_artifacts(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    highpass_hz: float = 35.0,
) -> np.ndarray:
    """Remove DC offset, sub-bass rumble, button-click spikes, and boundary pops."""
    y = np.asarray(audio, dtype=np.float32)
    if len(y) == 0:
        return y

    y = y - float(np.mean(y))

    if len(y) > 256:
        abs_y = np.abs(y)
        p998 = float(np.percentile(abs_y, 99.8))
        peak = float(np.max(abs_y))
        if p998 > 1e-6 and peak > 4.0 * p998:
            thresh = 2.5 * p998
            excess = np.maximum(abs_y - thresh, 0.0)
            compressed = thresh + thresh * np.tanh(excess / (thresh + 1e-8))
            y = np.where(abs_y > thresh, np.sign(y) * compressed, y).astype(np.float32)

    if len(y) >= 32 and sr > 2 * highpass_hz:
        sos = _get_highpass_sos(sr, highpass_hz)
        y = sosfiltfilt(sos, y).astype(np.float32)

    fade_len = min(int(0.015 * sr), len(y) // 8)
    if fade_len > 4:
        fade_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
        y[:fade_len] *= fade_in
        y[-fade_len:] *= fade_in[::-1]

    return normalize_audio(y)


def tile_short_audio(
    audio: np.ndarray,
    target_samples: int = config.TARGET_SAMPLES,
) -> np.ndarray:
    """Smoothly loop/crossfade a short audio clip to fill target_samples without silence cliffs."""
    y = np.asarray(audio, dtype=np.float32)
    if len(y) == 0:
        return np.zeros(target_samples, dtype=np.float32)
    if len(y) >= target_samples:
        return y[:target_samples]

    fade = min(512, max(16, len(y) // 6))
    if len(y) <= 2 * fade:
        fade = 0

    out = y.copy()
    while len(out) < target_samples:
        if fade > 0:
            alpha = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            out[-fade:] = out[-fade:] * (1.0 - alpha) + y[:fade] * alpha
            out = np.concatenate([out, y[fade:]])
        else:
            out = np.concatenate([out, y])
    return out[:target_samples].astype(np.float32)


def select_best_active_window(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    target_samples: int = config.TARGET_SAMPLES,
) -> Tuple[np.ndarray, float]:
    """For clips longer than 5.0s, pick the 5.0s window with highest foreground activity."""
    y = np.asarray(audio, dtype=np.float32)
    if len(y) <= target_samples:
        return y, 0.0

    frame_len = max(256, int(0.05 * sr))
    hop = frame_len
    n_frames = max(1, (len(y) - frame_len) // hop + 1)
    frame_rms = np.array(
        [np.sqrt(np.mean(y[i * hop : i * hop + frame_len] ** 2)) for i in range(n_frames)],
        dtype=np.float32,
    )
    noise_floor = float(np.percentile(frame_rms, 15))
    excess = np.maximum(frame_rms - noise_floor, 0.0)

    win_frames = max(1, target_samples // hop)
    if win_frames >= len(excess):
        return y[:target_samples], 0.0

    csum = np.concatenate([[0.0], np.cumsum(excess)])
    win_scores = csum[win_frames:] - csum[:-win_frames]
    best_frame = int(np.argmax(win_scores))
    start_idx = min(best_frame * hop, len(y) - target_samples)
    return y[start_idx : start_idx + target_samples], round(start_idx / sr, 2)


def estimate_noise_spectrum(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    n_fft: int = 1024,
    hop_length: int = 256,
    noise_profile_audio: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Compute STFT, background noise magnitude profile, and SNR diagnostics."""
    y = np.asarray(audio, dtype=np.float32)
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(S)
    frame_rms = np.sqrt(np.mean(mag ** 2, axis=0))

    n_quiet = max(3, int(0.18 * len(frame_rms)))
    quiet_indices = np.argsort(frame_rms)[:n_quiet]
    local_noise_mag = np.percentile(mag[:, quiet_indices], 75, axis=1, keepdims=True)

    used_room_profile = False
    noise_mag = local_noise_mag
    if noise_profile_audio is not None and len(noise_profile_audio) > n_fft:
        prof_clean = clean_microphone_artifacts(noise_profile_audio, sr=sr)
        S_prof = librosa.stft(prof_clean, n_fft=n_fft, hop_length=hop_length)
        prof_mag = np.percentile(np.abs(S_prof), 75, axis=1, keepdims=True)
        prof_norm = float(np.linalg.norm(prof_mag))
        local_norm = float(np.linalg.norm(local_noise_mag))
        if prof_norm > 1e-8 and local_norm > 1e-8:
            scaled_prof = prof_mag * (local_norm / prof_norm)
            noise_mag = np.maximum(local_noise_mag, 0.85 * scaled_prof)
            used_room_profile = True

    noise_rms = float(np.percentile(frame_rms, 15)) + 1e-8
    signal_rms = float(np.percentile(frame_rms, 90)) + 1e-8
    est_snr_db = float(np.clip(20.0 * np.log10(signal_rms / noise_rms), -5.0, 45.0))
    active_ratio = float(np.mean(frame_rms > (1.8 * noise_rms)) * 100.0)

    waveform_noise_rms = float(np.percentile(np.abs(y), 20)) + 1e-8
    noise_floor_db = float(np.clip(20.0 * np.log10(waveform_noise_rms), -80.0, 0.0))

    if est_snr_db >= 20.0:
        env_quality = "Clean"
    elif est_snr_db >= 10.0:
        env_quality = "Moderate Noise"
    else:
        env_quality = "Noisy Environment"

    metrics = {
        "estimated_snr_db": round(est_snr_db, 1),
        "noise_floor_db": round(noise_floor_db, 1),
        "active_ratio_pct": round(active_ratio, 1),
        "environment_quality": env_quality,
        "used_room_noise_profile": used_room_profile,
    }
    return S, noise_mag, metrics


def reduce_stationary_noise(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    strength: float = 0.6,
    noise_profile_audio: Optional[np.ndarray] = None,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply smooth spectral Wiener gating to attenuate stationary background noise."""
    y = np.asarray(audio, dtype=np.float32)
    if np.max(np.abs(y)) < 1e-6:
        return y, {
            "estimated_snr_db": 0.0,
            "noise_floor_db": -80.0,
            "active_ratio_pct": 0.0,
            "environment_quality": "Silent",
            "used_room_noise_profile": False,
            "noise_reduction_db": 0.0,
        }

    S, noise_mag, metrics = estimate_noise_spectrum(
        y,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        noise_profile_audio=noise_profile_audio,
    )
    mag = np.abs(S)
    phase = np.angle(S)

    mag_smooth = uniform_filter(mag, size=(3, 5))
    snr_tf = np.maximum((mag_smooth ** 2) / (noise_mag ** 2 + 1e-10) - 1.0, 0.0)
    gain = snr_tf / (snr_tf + (1.5 * strength))
    min_gain = max(0.08, 1.0 - 0.85 * strength)
    gain = np.clip(gain, min_gain, 1.0)
    gain = gaussian_filter(gain, sigma=(1.0, 1.5))

    y_denoised = librosa.istft(mag * gain * np.exp(1j * phase), hop_length=hop_length, length=len(y))
    y_denoised = normalize_audio(y_denoised.astype(np.float32))

    raw_floor = float(np.percentile(np.abs(y), 15)) + 1e-8
    den_floor = float(np.percentile(np.abs(y_denoised), 15)) + 1e-8
    reduction_db = max(0.0, round(20.0 * np.log10(raw_floor / den_floor), 1))
    metrics["noise_reduction_db"] = reduction_db
    return y_denoised, metrics


def prepare_audio_variants(
    raw_audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    noise_mode: str = "auto",
    noise_profile_audio: Optional[np.ndarray] = None,
    is_silent: bool = False,
) -> Dict[str, Any]:
    """Standardize duration (active-window crop / short-clip tile) and create TTA variants.

    Note: Because the upgraded SED model already receives PCEN + Log-Mel + Delta features
    trained on heavy noise mixtures, raw high-pass audio retains critical foreground fidelity
    while gentle/strong denoised variants add complementary TTA diversity.
    """
    original_duration = len(raw_audio) / sr
    window_start_sec = 0.0

    if is_silent:
        std_raw = standardize_duration(normalize_audio(raw_audio), config.TARGET_SAMPLES)
        return {
            "raw_standardized": std_raw,
            "primary_waveform": std_raw,
            "variants": [std_raw],
            "weights": np.array([1.0], dtype=np.float32),
            "environment_metrics": {
                "estimated_snr_db": 0.0,
                "noise_floor_db": -80.0,
                "active_ratio_pct": 0.0,
                "environment_quality": "Silent",
                "used_room_noise_profile": False,
                "noise_reduction_db": 0.0,
                "active_window_start_sec": 0.0,
                "short_clip_tiled": False,
            },
        }

    working = np.asarray(raw_audio, dtype=np.float32)
    short_tiled = False
    if len(working) > config.TARGET_SAMPLES:
        working, window_start_sec = select_best_active_window(working, sr=sr, target_samples=config.TARGET_SAMPLES)
    elif len(working) < int(3.5 * sr) and noise_mode != "clean":
        working = tile_short_audio(clean_microphone_artifacts(working, sr=sr), config.TARGET_SAMPLES)
        short_tiled = True

    std_raw = standardize_duration(normalize_audio(working), config.TARGET_SAMPLES)
    hp_wave = clean_microphone_artifacts(std_raw, sr=sr)

    if noise_mode == "clean":
        _, _, env_metrics = estimate_noise_spectrum(hp_wave, sr=sr, noise_profile_audio=noise_profile_audio)
        env_metrics.update({
            "noise_reduction_db": 0.0,
            "active_window_start_sec": window_start_sec,
            "short_clip_tiled": False,
        })
        return {
            "raw_standardized": std_raw,
            "primary_waveform": std_raw,
            "variants": [std_raw],
            "weights": np.array([1.0], dtype=np.float32),
            "environment_metrics": env_metrics,
        }

    den_mild, metrics_mild = reduce_stationary_noise(
        hp_wave, sr=sr, strength=0.38, noise_profile_audio=noise_profile_audio
    )
    den_strong, metrics_strong = reduce_stationary_noise(
        hp_wave, sr=sr, strength=0.68, noise_profile_audio=noise_profile_audio
    )

    est_snr = metrics_mild["estimated_snr_db"]
    shift_samples = int(0.18 * sr)

    if noise_mode == "noisy":
        # Keep hp_wave strong enough that broadband targets + PCEN still work, blended with denoised passes
        shift_base = hp_wave if noise_profile_audio is None else den_mild
        weights = np.array([0.32, 0.28, 0.24, 0.08, 0.08], dtype=np.float32)
        primary_wave = den_mild if noise_profile_audio is None else den_strong
        env_metrics = metrics_strong
    else:
        shift_base = hp_wave
        if est_snr > 18.0:
            weights = np.array([0.55, 0.20, 0.10, 0.075, 0.075], dtype=np.float32)
            primary_wave = den_mild if original_duration < 3.5 else hp_wave
        elif est_snr >= 10.0:
            weights = np.array([0.45, 0.25, 0.15, 0.075, 0.075], dtype=np.float32)
            primary_wave = hp_wave
        else:
            weights = np.array([0.36, 0.28, 0.20, 0.08, 0.08], dtype=np.float32)
            primary_wave = den_mild
        env_metrics = metrics_mild if est_snr >= 10.0 else metrics_strong

    env_metrics["active_window_start_sec"] = window_start_sec
    env_metrics["short_clip_tiled"] = short_tiled

    variants = [
        hp_wave,
        den_mild,
        den_strong,
        np.roll(shift_base, shift_samples),
        np.roll(shift_base, -shift_samples),
    ]
    return {
        "raw_standardized": std_raw,
        "primary_waveform": primary_wave,
        "variants": variants,
        "weights": weights,
        "environment_metrics": env_metrics,
    }


def scan_temporal_segments(
    audio: np.ndarray,
    sr: int,
    batch_infer_fn: Callable[[np.ndarray], np.ndarray],
    idx_to_class: Dict[int, str],
    window_sec: float = 2.0,
    hop_sec: float = 1.0,
    feature_extractor_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Run one batched pass over overlapping windows to localize acoustic events."""
    y = np.asarray(audio, dtype=np.float32)
    win_samples = int(window_sec * sr)
    hop_samples = int(hop_sec * sr)
    if len(y) < win_samples:
        return []

    starts = list(range(0, len(y) - win_samples + 1, hop_samples))
    if starts[-1] + win_samples < len(y):
        starts.append(len(y) - win_samples)

    ext_fn = feature_extractor_fn or (lambda w: extract_features(w, add_channel_dim=True))
    tiled_windows = [tile_short_audio(y[s : s + win_samples], config.TARGET_SAMPLES) for s in starts]
    batch_features = np.stack(
        [ext_fn(w) for w in tiled_windows],
        axis=0,
    ).astype(np.float32)

    probs_batch = batch_infer_fn(batch_features)
    if probs_batch is None:
        return []

    overall_rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8
    timeline: List[Dict[str, Any]] = []
    for s, probs in zip(starts, probs_batch):
        seg = y[s : s + win_samples]
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        top_idx = int(np.argmax(probs))
        cls_name = idx_to_class[top_idx]
        meta = config.CATEGORY_METADATA.get(cls_name, {})
        conf_pct = round(float(probs[top_idx]) * 100.0, 1)
        timeline.append({
            "start_sec": round(s / sr, 1),
            "end_sec": round((s + win_samples) / sr, 1),
            "time_range": f"{s / sr:.1f}s - {(s + win_samples) / sr:.1f}s",
            "category": cls_name,
            "label": meta.get("label", cls_name),
            "icon": meta.get("icon", "🔊"),
            "confidence_percentage": conf_pct,
            "relative_energy": round(seg_rms / overall_rms, 2),
            "probs": probs.astype(np.float32),
        })
    return timeline


def extract_overlapping_long_windows(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    window_sec: float = config.DURATION,
    hop_sec: float = 2.5,
    max_windows: int = 24,
) -> List[Dict[str, Any]]:
    """Partition recordings longer than 5.0s into overlapping 5.0s windows covering the entire clip."""
    y = np.asarray(audio, dtype=np.float32)
    win_samples = int(round(window_sec * sr))
    if len(y) <= win_samples:
        std_w = standardize_duration(y, win_samples)
        rms = float(np.sqrt(np.mean(std_w ** 2))) if len(std_w) else 0.0
        return [{
            "start_sec": 0.0,
            "end_sec": round(len(y) / sr, 2),
            "time_range": f"0.0s - {len(y) / sr:.1f}s",
            "waveform": std_w,
            "rms": rms,
        }]

    total_span = len(y) - win_samples
    raw_hop = max(int(round(hop_sec * sr)), 1)
    starts = list(range(0, total_span + 1, raw_hop))
    if starts[-1] < total_span:
        starts.append(total_span)

    if len(starts) > max_windows:
        lin_idx = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
        starts = [starts[i] for i in sorted(set(lin_idx.tolist()))]
        if starts[-1] != total_span:
            starts[-1] = total_span

    windows: List[Dict[str, Any]] = []
    for s in starts:
        seg = y[s : s + win_samples]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        windows.append({
            "start_sec": round(s / sr, 2),
            "end_sec": round((s + win_samples) / sr, 2),
            "time_range": f"{s / sr:.1f}s - {(s + win_samples) / sr:.1f}s",
            "waveform": clean_microphone_artifacts(normalize_audio(seg), sr=sr),
            "rms": rms,
        })
    return windows
