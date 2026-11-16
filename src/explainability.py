"""Explainable AI (XAI) module using Grad-CAM for Audio Mel-Spectrograms."""

from typing import Dict, Optional, Tuple, Union
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.cm as cm

import config


def generate_gradcam_heatmap(
    model: keras.Model,
    spectrogram: np.ndarray,
    class_index: Optional[int] = None,
    layer_name: str = "last_conv_layer",
) -> np.ndarray:
    """Compute Grad-CAM heatmap for a given input Mel-spectrogram.

    Args:
        model: Trained Keras model.
        spectrogram: Spectrogram tensor with shape (64, 216, 1) or (1, 64, 216, 1).
        class_index: Target class index. If None, uses top predicted class.
        layer_name: Name of the convolutional layer to extract activations from.

    Returns:
        2D numpy array heatmap of shape (64, 216) with values in [0.0, 1.0].
    """
    if spectrogram.ndim == 3:
        spec_tensor = np.expand_dims(spectrogram, axis=0)
    else:
        spec_tensor = spectrogram

    spec_tensor = tf.cast(spec_tensor, tf.float32)

    # Find the target convolutional layer
    try:
        conv_layer = model.get_layer(layer_name)
    except ValueError:
        # Fallback to the last Conv2D layer in the model
        conv_layers = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
        if not conv_layers:
            raise ValueError("No Conv2D layers found in model for Grad-CAM.")
        conv_layer = conv_layers[-1]

    # Create sub-model mapping input -> (conv_layer_output, model_output)
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(spec_tensor)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    # Gradient of the top class score w.r.t. the convolutional feature maps
    grads = tape.gradient(loss, conv_outputs)

    # Channel-wise mean of gradients (importance weights)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight each feature map channel by its gradient importance
    conv_outputs_single = conv_outputs[0]  # shape: (H_conv, W_conv, Channels)
    heatmap = tf.reduce_sum(conv_outputs_single * pooled_grads, axis=-1)

    # Apply ReLU: only positive features contributing to the class are kept
    heatmap = tf.maximum(heatmap, 0.0)

    # Normalize heatmap between 0 and 1
    max_heat = tf.reduce_max(heatmap)
    if max_heat > 1e-8:
        heatmap = heatmap / max_heat
    else:
        heatmap = tf.zeros_like(heatmap)

    heatmap_np = heatmap.numpy()

    # Resize heatmap back to input spectrogram dimensions (N_MELS, TIME_STEPS) = (64, 216)
    # tf.image.resize expects shape (batch, height, width, channels)
    heatmap_expanded = heatmap_np[np.newaxis, ..., np.newaxis]
    heatmap_resized = tf.image.resize(
        heatmap_expanded,
        size=(config.N_MELS, config.TIME_STEPS),
        method="bilinear",
    )
    heatmap_final = tf.squeeze(heatmap_resized).numpy()

    # Safe normalization
    h_min, h_max = heatmap_final.min(), heatmap_final.max()
    if h_max > h_min:
        heatmap_final = (heatmap_final - h_min) / (h_max - h_min)
    else:
        heatmap_final = np.zeros_like(heatmap_final)

    return heatmap_final


def overlay_heatmap_on_spectrogram(
    spectrogram: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> np.ndarray:
    """Superimpose Grad-CAM heatmap over a grayscale/normalized spectrogram image.

    Args:
        spectrogram: 2D array (64, 216) normalized to [0, 1].
        heatmap: 2D array (64, 216) in [0, 1].
        alpha: Blending weight for heatmap.
        colormap_name: Matplotlib colormap (e.g. 'jet', 'inferno', 'magma').

    Returns:
        RGB image array with shape (64, 216, 3) in [0.0, 1.0].
    """
    if spectrogram.ndim == 3:
        spectrogram = spectrogram[:, :, 0]

    # Base spectrogram as grayscale RGB
    spec_norm = (spectrogram - spectrogram.min()) / (spectrogram.max() - spectrogram.min() + 1e-6)
    base_rgb = np.stack([spec_norm, spec_norm, spec_norm], axis=-1)

    # Apply colormap to heatmap safely across matplotlib versions
    try:
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(colormap_name)
    except Exception:
        cmap = cm.get_cmap(colormap_name)
    colored_heatmap = cmap(heatmap)[:, :, :3]  # drop alpha channel

    # Linear blend
    blended = (1.0 - alpha) * base_rgb + alpha * colored_heatmap
    blended = np.clip(blended, 0.0, 1.0)
    return blended


def analyze_explanation_regions(
    heatmap: np.ndarray,
    threshold: float = 0.6,
    duration: float = config.DURATION,
    fmin: float = config.F_MIN,
    fmax: float = config.F_MAX,
) -> Dict[str, Union[float, str]]:
    """Extract human-interpretable audio region explanations from the Grad-CAM heatmap.

    Returns details about influential time windows and frequency bands.
    """
    n_mels, time_steps = heatmap.shape
    time_profile = np.mean(heatmap, axis=0)  # average importance across frequencies over time
    freq_profile = np.mean(heatmap, axis=1)  # average importance across time over frequencies

    # Identify influential time intervals
    active_time_indices = np.where(time_profile >= (threshold * np.max(time_profile) if np.max(time_profile) > 0 else 0))[0]

    if len(active_time_indices) > 0:
        start_sec = round((active_time_indices[0] / time_steps) * duration, 2)
        end_sec = round(((active_time_indices[-1] + 1) / time_steps) * duration, 2)
        time_desc = f"{start_sec}s - {end_sec}s"
    else:
        time_desc = "Distributed across entire clip"

    # Identify dominant Mel frequency band
    peak_freq_bin = int(np.argmax(freq_profile))
    # Approximate frequency range: lower third = Low, middle third = Mid, top third = High
    if peak_freq_bin < (n_mels / 3):
        freq_desc = "Low Frequencies (Bass / Rumble / Low Tones: ~20Hz - 800Hz)"
    elif peak_freq_bin < (2 * n_mels / 3):
        freq_desc = "Mid Frequencies (Fundamental Vowels & Body: ~800Hz - 3.5kHz)"
    else:
        freq_desc = "High Frequencies (Sharp Transients / Screech / Shatter: ~3.5kHz - 11kHz)"

    return {
        "influential_time_window": time_desc,
        "dominant_frequency_band": freq_desc,
        "peak_attention_time_sec": round((float(np.argmax(time_profile)) / time_steps) * duration, 2),
        "explanation_summary": (
            f"The CNN model's decision was heavily influenced by acoustic cues in the "
            f"time window [{time_desc}] within the {freq_desc} range."
        ),
    }
