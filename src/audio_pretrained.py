"""Audio-pretrained transfer-learning architectures and exact feature pipelines.

Supports:
1. YAMNet Transfer Learning (AudioSet-pretrained, 16 kHz, 64-bin Log-Mel patches):
   - Pure NumPy/SciPy exact spectrogram patch extractor matching official TF `features.py`
     so ONNX/TFLite runtime inference requires zero TensorFlow dependency.
   - Frozen-embedding training + optional Stage-2 top-block fine-tuning.
   - Temporal Attention + Max-Pool Sound Event Detection (SED) head emitting
     both `[clip_probs, frame_probs]`.
2. PANNs CNN14 Transfer Learning (AudioSet-pretrained, 32 kHz, 64-bin Log-Mel):
   - Exact `Cnn14_mAP=0.431.pth` architecture + frozen 2048-D clip & 15-frame embeddings
     with a compact SED/MLP classifier head (optional PyTorch benchmark & ONNX export).
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soxr

import config

logger = logging.getLogger(__name__)

# Official YAMNet hyperparameters
YAMNET_SAMPLE_RATE = 16000
YAMNET_DURATION = 5.0
YAMNET_TARGET_SAMPLES = int(YAMNET_SAMPLE_RATE * YAMNET_DURATION)  # 80,000
YAMNET_STFT_WIN_SEC = 0.025
YAMNET_STFT_HOP_SEC = 0.010
YAMNET_WIN_SAMPLES = 400
YAMNET_HOP_SAMPLES = 160
YAMNET_FFT_LENGTH = 512
YAMNET_NUM_SPEC_BINS = 257
YAMNET_MEL_BANDS = 64
YAMNET_MEL_MIN_HZ = 125.0
YAMNET_MEL_MAX_HZ = 7500.0
YAMNET_LOG_OFFSET = 0.001
YAMNET_PATCH_WIN_SEC = 0.96
YAMNET_PATCH_HOP_SEC = 0.48
YAMNET_PATCH_FRAMES = 96
YAMNET_PATCH_BANDS = YAMNET_MEL_BANDS
YAMNET_PATCH_HOP_FRAMES = 48
YAMNET_NUM_PATCHES = 10  # Exact patch count for 5.0s waveform after official pad_waveform
YAMNET_EMBEDDING_DIM = 1024

# Official PANNs CNN14 hyperparameters
PANNS_SAMPLE_RATE = 32000
PANNS_TARGET_SAMPLES = int(PANNS_SAMPLE_RATE * config.DURATION)  # 160,000
PANNS_EMBEDDING_DIM = 2048

_YAMNET_LAYER_DEFS = [
    ("conv", 3, 2, 32),
    ("sep", 3, 1, 64),
    ("sep", 3, 2, 128),
    ("sep", 3, 1, 128),
    ("sep", 3, 2, 256),
    ("sep", 3, 1, 256),
    ("sep", 3, 2, 512),
    ("sep", 3, 1, 512),
    ("sep", 3, 1, 512),
    ("sep", 3, 1, 512),
    ("sep", 3, 1, 512),
    ("sep", 3, 1, 512),
    ("sep", 3, 2, 1024),
    ("sep", 3, 1, 1024),
]

_YAMNET_MEL_MATRIX: Optional[np.ndarray] = None
_YAMNET_HANN_WINDOW: Optional[np.ndarray] = None


def _hz_to_mel_htk(hz: np.ndarray) -> np.ndarray:
    return 1127.0 * np.log(1.0 + hz / 700.0)


def _get_yamnet_mel_and_window() -> Tuple[np.ndarray, np.ndarray]:
    """Compute and cache exact TF-equivalent mel filterbank and periodic Hann window."""
    global _YAMNET_MEL_MATRIX, _YAMNET_HANN_WINDOW
    if _YAMNET_MEL_MATRIX is None:
        nyq = YAMNET_SAMPLE_RATE / 2.0
        linear_freqs = np.linspace(0.0, nyq, YAMNET_NUM_SPEC_BINS, dtype=np.float64)[1:]
        spec_bins_mel = _hz_to_mel_htk(linear_freqs)[:, None]
        edges_mel = np.linspace(
            _hz_to_mel_htk(np.array(YAMNET_MEL_MIN_HZ)),
            _hz_to_mel_htk(np.array(YAMNET_MEL_MAX_HZ)),
            YAMNET_MEL_BANDS + 2,
            dtype=np.float64,
        )
        lower = edges_mel[:-2][None, :]
        center = edges_mel[1:-1][None, :]
        upper = edges_mel[2:][None, :]
        lower_slopes = (spec_bins_mel - lower) / (center - lower)
        upper_slopes = (upper - spec_bins_mel) / (upper - center)
        weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
        _YAMNET_MEL_MATRIX = np.vstack([np.zeros((1, YAMNET_MEL_BANDS)), weights]).astype(np.float32)

    if _YAMNET_HANN_WINDOW is None:
        _YAMNET_HANN_WINDOW = (
            0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(YAMNET_WIN_SAMPLES) / float(YAMNET_WIN_SAMPLES))
        ).astype(np.float32)

    return _YAMNET_MEL_MATRIX, _YAMNET_HANN_WINDOW


def prepare_waveform_for_sr(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int,
    target_duration: float = config.DURATION,
) -> np.ndarray:
    """Resample waveform to target_sr, peak-normalize safely, and pad/crop to target_duration."""
    y = np.asarray(waveform, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=1, dtype=np.float32)
    if orig_sr != target_sr and len(y) > 0:
        y = soxr.resample(y, orig_sr, target_sr).astype(np.float32)

    target_len = int(round(target_sr * target_duration))
    if len(y) > target_len:
        y = y[:target_len]
    elif len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")

    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = (y / peak).astype(np.float32)
    return y


def extract_yamnet_patches(
    waveform: np.ndarray,
    orig_sr: int = config.SAMPLE_RATE,
    num_patches: int = YAMNET_NUM_PATCHES,
) -> np.ndarray:
    """Extract exact YAMNet Log-Mel patches of shape (num_patches, 96, 64) in pure NumPy.

    Matches `waveform_to_log_mel_spectrogram_patches` in Google AudioSet YAMNet (`features.py`).
    """
    y = prepare_waveform_for_sr(waveform, orig_sr=orig_sr, target_sr=YAMNET_SAMPLE_RATE)
    mel_w, hann = _get_yamnet_mel_and_window()

    min_samp = int(round((YAMNET_PATCH_WIN_SEC + YAMNET_STFT_WIN_SEC - YAMNET_STFT_HOP_SEC) * YAMNET_SAMPLE_RATE))
    hop_s = int(round(YAMNET_PATCH_HOP_SEC * YAMNET_SAMPLE_RATE))
    n = len(y)
    pad_n = max(0, min_samp - n)
    n2 = max(n, min_samp)
    rem = n2 - min_samp
    n_hops = int(np.ceil(rem / float(hop_s)))
    pad_n += hop_s * n_hops - rem
    if pad_n > 0:
        y = np.pad(y, (0, pad_n), mode="constant")

    n_stft = (len(y) - YAMNET_WIN_SAMPLES) // YAMNET_HOP_SAMPLES + 1
    idx = np.arange(YAMNET_WIN_SAMPLES)[None, :] + (np.arange(n_stft) * YAMNET_HOP_SAMPLES)[:, None]
    frames = y[idx] * hann[None, :]
    mag = np.abs(np.fft.rfft(frames, n=YAMNET_FFT_LENGTH, axis=1)).astype(np.float32)
    log_mel = np.log(mag @ mel_w + YAMNET_LOG_OFFSET).astype(np.float32)

    n_avail = (len(log_mel) - YAMNET_PATCH_FRAMES) // YAMNET_PATCH_HOP_FRAMES + 1
    p_idx = np.arange(YAMNET_PATCH_FRAMES)[None, :] + (np.arange(n_avail) * YAMNET_PATCH_HOP_FRAMES)[:, None]
    patches = log_mel[p_idx].astype(np.float32)

    if len(patches) > num_patches:
        patches = patches[:num_patches]
    elif len(patches) < num_patches:
        pad_p = num_patches - len(patches)
        patches = np.pad(patches, ((0, pad_p), (0, 0), (0, 0)), mode="constant", constant_values=np.log(YAMNET_LOG_OFFSET))
    return patches


# ---------------------------------------------------------------------------
# YAMNet Keras Model Builders & ONNX/TFLite Weight Transfer
# ---------------------------------------------------------------------------

def build_yamnet_backbone(weights_path: Optional[Path] = None) -> Any:
    """Build AudioSet-pretrained YAMNet embedding backbone: (96, 64) -> (1024,)."""
    import h5py
    from tensorflow import keras
    from tensorflow.keras import layers

    if weights_path is None:
        weights_path = config.PRETRAINED_DIR / "yamnet.h5"
    if not weights_path.exists():
        raise FileNotFoundError(f"YAMNet pretrained weights missing at {weights_path}")

    inp = keras.Input(shape=(YAMNET_PATCH_FRAMES, YAMNET_PATCH_BANDS), name="yamnet_patch_input")
    net = layers.Reshape((YAMNET_PATCH_FRAMES, YAMNET_PATCH_BANDS, 1), name="yamnet_reshape")(inp)
    for i, (kind, k, s, f) in enumerate(_YAMNET_LAYER_DEFS):
        lname = f"layer{i + 1}"
        if kind == "conv":
            net = layers.Conv2D(f, (k, k), strides=s, padding="same", use_bias=False, name=f"{lname}_conv")(net)
            net = layers.BatchNormalization(center=True, scale=False, epsilon=1e-4, name=f"{lname}_conv_bn")(net)
            net = layers.ReLU(name=f"{lname}_relu")(net)
        else:
            net = layers.DepthwiseConv2D(
                (k, k), strides=s, depth_multiplier=1, padding="same", use_bias=False, name=f"{lname}_depthwise_conv"
            )(net)
            net = layers.BatchNormalization(center=True, scale=False, epsilon=1e-4, name=f"{lname}_depthwise_conv_bn")(net)
            net = layers.ReLU(name=f"{lname}_depthwise_conv_relu")(net)
            net = layers.Conv2D(
                f, (1, 1), strides=1, padding="same", use_bias=False, name=f"{lname}_pointwise_conv"
            )(net)
            net = layers.BatchNormalization(center=True, scale=False, epsilon=1e-4, name=f"{lname}_pointwise_conv_bn")(net)
            net = layers.ReLU(name=f"{lname}_pointwise_conv_relu")(net)

    emb = layers.GlobalAveragePooling2D(name="yamnet_embeddings")(net)
    backbone = keras.Model(inputs=inp, outputs=emb, name="yamnet_backbone")

    with h5py.File(str(weights_path), "r") as hf:
        for i in range(1, 15):
            lname = f"layer{i}"
            if i == 1:
                backbone.get_layer(f"{lname}_conv").set_weights([hf[f"{lname}/conv/{lname}/conv/kernel:0"][:]])
                bn_g = hf[f"{lname}/conv/bn/{lname}/conv/bn"]
                backbone.get_layer(f"{lname}_conv_bn").set_weights([
                    bn_g["beta:0"][:], bn_g["moving_mean:0"][:], bn_g["moving_variance:0"][:]
                ])
            else:
                backbone.get_layer(f"{lname}_depthwise_conv").set_weights([
                    hf[f"{lname}/depthwise_conv/{lname}/depthwise_conv/depthwise_kernel:0"][:]
                ])
                dw_bn = hf[f"{lname}/depthwise_conv/bn/{lname}/depthwise_conv/bn"]
                backbone.get_layer(f"{lname}_depthwise_conv_bn").set_weights([
                    dw_bn["beta:0"][:], dw_bn["moving_mean:0"][:], dw_bn["moving_variance:0"][:]
                ])
                backbone.get_layer(f"{lname}_pointwise_conv").set_weights([
                    hf[f"{lname}/pointwise_conv/{lname}/pointwise_conv/kernel:0"][:]
                ])
                pw_bn = hf[f"{lname}/pointwise_conv/bn/{lname}/pointwise_conv/bn"]
                backbone.get_layer(f"{lname}_pointwise_conv_bn").set_weights([
                    pw_bn["beta:0"][:], pw_bn["moving_mean:0"][:], pw_bn["moving_variance:0"][:]
                ])

    logger.info(f"Loaded AudioSet YAMNet backbone from {weights_path}")
    return backbone


def _build_embedding_sed_head_layers(
    seq_tensor: Any,
    num_classes: int,
    num_frames: int,
    hidden_dim: int = 256,
    dropout_rate: float = 0.35,
) -> Tuple[Any, Any]:
    """Attach temporal attention + max-pool multi-label SED head to (B, T, D) embeddings."""
    from tensorflow.keras import layers

    x = layers.LayerNormalization(name="emb_ln")(seq_tensor)
    x = layers.Dropout(0.20, name="emb_in_drop")(x)
    x = layers.Conv1D(hidden_dim, 1, padding="same", activation="relu", name="head_proj")(x)
    x = layers.Dropout(dropout_rate, name="head_drop")(x)

    frame_logits = layers.Conv1D(num_classes, 1, padding="same", name="frame_logits")(x)
    frame_probs = layers.Activation("sigmoid", name="frame_probs")(frame_logits)
    att_logits = layers.Conv1D(num_classes, 1, padding="same", name="att_logits")(x)
    att_weights = layers.Softmax(axis=1, name="att_weights")(att_logits)

    att_weighted = layers.Multiply(name="att_mul")([frame_probs, att_weights])
    att_gap = layers.GlobalAveragePooling1D(name="att_gap")(att_weighted)
    att_pool = layers.Rescaling(float(num_frames), name="att_sum_scale")(att_gap)
    max_pool = layers.GlobalMaxPooling1D(name="time_max")(frame_probs)
    clip_probs = layers.Average(name="class_probabilities")([att_pool, max_pool])
    return clip_probs, frame_probs


def build_yamnet_head_model(
    num_classes: int = len(config.TARGET_CATEGORIES),
    num_patches: int = YAMNET_NUM_PATCHES,
    hidden_dim: int = 256,
    dropout_rate: float = 0.35,
) -> Any:
    """Build lightweight head-only Keras model accepting frozen (N, 10, 1024) YAMNet embeddings."""
    from tensorflow import keras

    inp = keras.Input(shape=(num_patches, YAMNET_EMBEDDING_DIM), name="yamnet_emb_input")
    clip_probs, _ = _build_embedding_sed_head_layers(
        inp, num_classes=num_classes, num_frames=num_patches, hidden_dim=hidden_dim, dropout_rate=dropout_rate
    )
    return keras.Model(inputs=inp, outputs=clip_probs, name="YAMNet_SED_Head")


def build_yamnet_sed_model(
    num_classes: int = len(config.TARGET_CATEGORIES),
    num_patches: int = YAMNET_NUM_PATCHES,
    hidden_dim: int = 256,
    dropout_rate: float = 0.35,
    weights_path: Optional[Path] = None,
    trainable_backbone: bool = False,
    return_frame_probs: bool = False,
) -> Any:
    """Build end-to-end YAMNet SED model: (B, 10, 96, 64) -> clip_probs (B, C) [and frame_probs]."""
    from tensorflow import keras

    backbone = build_yamnet_backbone(weights_path=weights_path)
    backbone.trainable = trainable_backbone

    inp = keras.Input(shape=(num_patches, YAMNET_PATCH_FRAMES, YAMNET_PATCH_BANDS), name="yamnet_patches_input")
    flat = keras.ops.reshape(inp, (-1, YAMNET_PATCH_FRAMES, YAMNET_PATCH_BANDS))
    embs_flat = backbone(flat)
    embs = keras.ops.reshape(embs_flat, (-1, num_patches, YAMNET_EMBEDDING_DIM))
    clip_probs, frame_probs = _build_embedding_sed_head_layers(
        embs, num_classes=num_classes, num_frames=num_patches, hidden_dim=hidden_dim, dropout_rate=dropout_rate
    )
    outputs = [clip_probs, frame_probs] if return_frame_probs else clip_probs
    return keras.Model(inputs=inp, outputs=outputs, name="YAMNet_SED")


def copy_yamnet_head_weights(head_model: Any, full_model: Any) -> Any:
    """Copy trained SED head layer weights into the full end-to-end YAMNet_SED model."""
    head_layers = ["emb_ln", "head_proj", "frame_logits", "att_logits"]
    for lname in head_layers:
        full_model.get_layer(lname).set_weights(head_model.get_layer(lname).get_weights())
    return full_model


# ---------------------------------------------------------------------------
# PANNs CNN14 Transfer Learning (PyTorch 32 kHz AudioSet Pretrained)
# ---------------------------------------------------------------------------

def build_panns_cnn14_backbone(weights_path: Optional[Path] = None) -> Any:
    """Instantiate exact PANNs Cnn14 pretrained on AudioSet (32 kHz, 2048-D embedding + 15-frame map)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if weights_path is None:
        weights_path = config.PRETRAINED_DIR / "Cnn14_mAP=0.431.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"PANNs Cnn14 checkpoint missing at {weights_path}")

    class _ConvBlock(nn.Module):
        def __init__(self, in_c: int, out_c: int):
            super().__init__()
            self.conv1 = nn.Conv2d(in_c, out_c, 3, 1, 1, bias=False)
            self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_c)
            self.bn2 = nn.BatchNorm2d(out_c)

        def forward(self, x, pool_size=(2, 2)):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            if pool_size != (1, 1):
                x = F.avg_pool2d(x, kernel_size=pool_size)
            return x

    class _STFT(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_real = nn.Conv1d(1, 513, 1024, stride=320, padding=0, bias=False)
            self.conv_imag = nn.Conv1d(1, 513, 1024, stride=320, padding=0, bias=False)

        def forward(self, x):
            x = F.pad(x.unsqueeze(1), (512, 512), mode="reflect")
            r = self.conv_real(x)
            im = self.conv_imag(x)
            return (r ** 2 + im ** 2).transpose(1, 2).unsqueeze(1)

    class _SpecExt(nn.Module):
        def __init__(self):
            super().__init__()
            self.stft = _STFT()

    class _LogmelExt(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("melW", torch.zeros(513, 64))

        def forward(self, power):
            return 10.0 * torch.log10(torch.clamp(torch.matmul(power, self.melW), min=1e-10))

    class _Cnn14(nn.Module):
        def __init__(self):
            super().__init__()
            self.spectrogram_extractor = _SpecExt()
            self.logmel_extractor = _LogmelExt()
            self.bn0 = nn.BatchNorm2d(64)
            self.conv_block1 = _ConvBlock(1, 64)
            self.conv_block2 = _ConvBlock(64, 128)
            self.conv_block3 = _ConvBlock(128, 256)
            self.conv_block4 = _ConvBlock(256, 512)
            self.conv_block5 = _ConvBlock(512, 1024)
            self.conv_block6 = _ConvBlock(1024, 2048)
            self.fc1 = nn.Linear(2048, 2048, bias=True)
            self.fc_audioset = nn.Linear(2048, 527, bias=True)

        def forward(self, waveform):
            x = self.spectrogram_extractor.stft(waveform)
            x = self.logmel_extractor(x)
            x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
            x = self.conv_block1(x, (2, 2))
            x = self.conv_block2(x, (2, 2))
            x = self.conv_block3(x, (2, 2))
            x = self.conv_block4(x, (2, 2))
            x = self.conv_block5(x, (2, 2))
            x = self.conv_block6(x, (1, 1))
            frame_map = torch.mean(x, dim=3)  # (B, 2048, T_frames)
            x_pool = torch.mean(frame_map, dim=2) + torch.max(frame_map, dim=2)[0]
            emb = F.relu_(self.fc1(x_pool))
            return emb, frame_map.transpose(1, 2)  # (B, 2048), (B, T_frames, 2048)

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    cnn14 = _Cnn14()
    cnn14.load_state_dict(ckpt["model"], strict=True)
    cnn14.eval()
    for p in cnn14.parameters():
        p.requires_grad = False
    logger.info(f"Loaded AudioSet PANNs Cnn14 backbone from {weights_path}")
    return cnn14


def extract_panns_embeddings_batch(
    waveforms_32k: np.ndarray,
    cnn14_model: Any,
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute frozen PANNs Cnn14 clip (N, 2048) and temporal frame (N, 15, 2048) embeddings."""
    import torch

    embs_list = []
    fmaps_list = []
    with torch.no_grad():
        for start in range(0, len(waveforms_32k), batch_size):
            batch = torch.from_numpy(waveforms_32k[start : start + batch_size].astype(np.float32))
            emb, fmap = cnn14_model(batch)
            embs_list.append(emb.numpy())
            fmaps_list.append(fmap.numpy())
    return np.concatenate(embs_list, axis=0), np.concatenate(fmaps_list, axis=0)


def build_panns_head_model(
    num_classes: int = len(config.TARGET_CATEGORIES),
    num_frames: int = 15,
    hidden_dim: int = 256,
    dropout_rate: float = 0.40,
) -> Any:
    """Build lightweight Keras SED head over frozen PANNs Cnn14 (15, 2048) frame embeddings."""
    from tensorflow import keras

    inp = keras.Input(shape=(num_frames, PANNS_EMBEDDING_DIM), name="panns_frame_emb_input")
    clip_probs, _ = _build_embedding_sed_head_layers(
        inp, num_classes=num_classes, num_frames=num_frames, hidden_dim=hidden_dim, dropout_rate=dropout_rate
    )
    return keras.Model(inputs=inp, outputs=clip_probs, name="PANNs_CNN14_SED_Head")
