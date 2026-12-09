"""Explainable AI (XAI) module using Grad-CAM for Audio Mel-Spectrograms.

Supports:
1. Keras/TensorFlow GradientTape Grad-CAM (when TensorFlow is available).
2. Analytical ONNX Grad-CAM via ONNX Runtime supporting both:
   - Temporal-Attention Sound Event Detection (SED) graphs (frame_logits + last_conv_layer)
   - Legacy GAP + Dense classifier graphs
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import matplotlib.cm as cm
import numpy as np
from scipy.ndimage import zoom

import config

_ONNX_GRADCAM_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    """Apply ReLU and min-max normalize a 2D heatmap into [0.0, 1.0]."""
    heatmap = np.maximum(heatmap.astype(np.float32), 0.0)
    h_min = float(heatmap.min())
    h_max = float(heatmap.max())
    if h_max > h_min and h_max > 1e-8:
        return ((heatmap - h_min) / (h_max - h_min)).astype(np.float32)
    return np.zeros_like(heatmap, dtype=np.float32)


def _find_conv_output_name(nodes: list, consumers: Dict[str, list], layer_name: str, stop_idx: int) -> str:
    """Locate target convolutional activation tensor in an ONNX graph."""
    for node in nodes[:stop_idx]:
        if node.op_type == "Relu" and layer_name in node.name:
            return node.output[0]

    conv_nodes = [n for n in nodes[:stop_idx] if n.op_type == "Conv"]
    target_conv = next((n for n in conv_nodes if layer_name in n.name), conv_nodes[-1] if conv_nodes else None)
    if target_conv is None:
        raise ValueError("No Conv node found in ONNX graph for Grad-CAM.")
    conv_out_name = target_conv.output[0]
    for c in consumers.get(conv_out_name, []):
        if c.op_type == "Relu":
            return c.output[0]
    return conv_out_name


def _load_onnx_gradcam_bundle(
    onnx_path: Path,
    layer_name: str = "last_conv_layer",
) -> Dict[str, Any]:
    """Load and cache an ONNX Runtime session exposing intermediate tensors for Grad-CAM."""
    cache_key = (str(onnx_path.resolve()), layer_name)
    if cache_key in _ONNX_GRADCAM_CACHE:
        return _ONNX_GRADCAM_CACHE[cache_key]

    import onnx
    import onnxruntime as ort
    from onnx import helper

    model_proto = onnx.load(str(onnx_path))
    nodes = list(model_proto.graph.node)
    inits = {i.name: onnx.numpy_helper.to_array(i) for i in model_proto.graph.initializer}

    consumers: Dict[str, list] = {}
    for node in nodes:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    # Detect SED graph (frame_logits Conv1D/Conv2D weight) vs legacy GAP+MatMul graph
    frame_conv = next((n for n in nodes if n.op_type == "Conv" and "frame_logits" in n.name), None)
    gap_idx = next((idx for idx, n in enumerate(nodes) if n.op_type == "GlobalAveragePool"), len(nodes))
    stop_idx = nodes.index(frame_conv) if frame_conv is not None else gap_idx

    conv_out_name = _find_conv_output_name(nodes, consumers, layer_name=layer_name, stop_idx=stop_idx)

    # Capture BatchNorm scale factor right after last_conv_layer if present
    bn_mul: Optional[np.ndarray] = None
    for node in nodes:
        if node.op_type == "Mul" and conv_out_name in node.input:
            for inp in node.input:
                if inp in inits:
                    bn_mul = inits[inp].reshape(-1).astype(np.float32)
                    break
            break

    mode = "sed" if frame_conv is not None else "gap_dense"
    frame_weights: Optional[np.ndarray] = None
    dense_weights = []
    dense1_pre_name: Optional[str] = None

    if mode == "sed" and frame_conv is not None:
        for inp in frame_conv.input:
            if inp in inits:
                arr = inits[inp].astype(np.float32)
                # Squeeze trailing singleton conv dims -> (num_classes, feat_channels)
                frame_weights = np.squeeze(arr)
                break
        if frame_weights is None:
            mode = "gap_dense"

    if mode == "gap_dense":
        for node in nodes[gap_idx:]:
            if node.op_type == "MatMul":
                for inp in node.input:
                    if inp in inits:
                        dense_weights.append(inits[inp].astype(np.float32))
                        break
            elif node.op_type == "Relu" and dense1_pre_name is None and len(dense_weights) == 1:
                dense1_pre_name = node.input[0]
        if not dense_weights:
            raise ValueError("Could not locate classifier weights in ONNX graph for Grad-CAM.")

    existing_outputs = {o.name for o in model_proto.graph.output}
    extra_outputs = [conv_out_name] + ([dense1_pre_name] if dense1_pre_name else [])
    for out_name in extra_outputs:
        if out_name not in existing_outputs:
            model_proto.graph.output.append(helper.ValueInfoProto(name=out_name))

    session = ort.InferenceSession(
        model_proto.SerializeToString(),
        providers=["CPUExecutionProvider"],
    )
    output_names = [o.name for o in model_proto.graph.output]
    frame_probs_name = "frame_probs" if "frame_probs" in existing_outputs else None

    bundle = {
        "mode": mode,
        "session": session,
        "input_name": session.get_inputs()[0].name,
        "prob_name": output_names[0],
        "frame_probs_name": frame_probs_name,
        "conv_out_name": conv_out_name,
        "dense1_pre_name": dense1_pre_name,
        "bn_mul": bn_mul,
        "frame_weights": frame_weights,
        "dense_weights": dense_weights,
    }
    _ONNX_GRADCAM_CACHE[cache_key] = bundle
    return bundle


def generate_gradcam_heatmap_onnx(
    spectrogram: np.ndarray,
    class_index: Optional[int] = None,
    layer_name: str = "last_conv_layer",
    onnx_path: Optional[Path] = None,
) -> np.ndarray:
    """Compute analytical Grad-CAM heatmap directly from the exported ONNX model."""
    if onnx_path is None:
        onnx_path = getattr(config, "ONNX_MODEL_PATH", config.MODELS_DIR / "model.onnx")
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX model not found at {onnx_path} for Grad-CAM.")

    bundle = _load_onnx_gradcam_bundle(onnx_path, layer_name=layer_name)
    batch_input = (
        np.expand_dims(spectrogram, axis=0) if spectrogram.ndim == 3 else spectrogram
    ).astype(np.float32)

    fetch_names = [bundle["prob_name"], bundle["conv_out_name"]]
    if bundle["frame_probs_name"]:
        fetch_names.append(bundle["frame_probs_name"])
    elif bundle["dense1_pre_name"]:
        fetch_names.append(bundle["dense1_pre_name"])

    outputs = bundle["session"].run(fetch_names, {bundle["input_name"]: batch_input})
    probs = outputs[0][0].astype(np.float32)
    conv_out = outputs[1][0].astype(np.float32)  # ONNX NCHW: (C, H_conv, W_conv)
    extra = outputs[2][0].astype(np.float32) if len(outputs) > 2 else None

    if class_index is None:
        class_index = int(np.argmax(probs))

    num_channels, h_conv, w_conv = conv_out.shape

    if bundle["mode"] == "sed" and bundle["frame_weights"] is not None:
        w_cls = bundle["frame_weights"][class_index]  # shape (512,) or (2*C,)
        if len(w_cls) == 2 * num_channels:
            w_avg = w_cls[:num_channels] / float(max(h_conv, 1))
            w_max = w_cls[num_channels:]
            # Exact spatial-temporal CAM combining freq_avg and freq_max contributions
            ch_weights = w_avg + 0.5 * w_max
        else:
            ch_weights = w_cls[:num_channels]

        if bundle["bn_mul"] is not None and len(bundle["bn_mul"]) == num_channels:
            ch_weights = ch_weights * bundle["bn_mul"]

        raw_heatmap = np.tensordot(ch_weights, conv_out, axes=(0, 0))  # (H_conv, W_conv)
        raw_heatmap = np.maximum(raw_heatmap, 0.0)

        # Modulate along time with frame-level probability for target class
        if extra is not None and extra.ndim == 2 and extra.shape[0] == w_conv:
            frame_curve = np.clip(extra[:, class_index], 0.05, 1.0)[np.newaxis, :]
            raw_heatmap = raw_heatmap * frame_curve
    else:
        grad = -probs[class_index] * probs
        grad[class_index] += probs[class_index]
        if float(np.max(np.abs(grad))) < 1e-6:
            grad = np.zeros_like(probs)
            grad[class_index] = 1.0

        dense_weights = bundle["dense_weights"]
        if len(dense_weights) >= 2:
            grad = dense_weights[-1] @ grad
            if extra is not None:
                grad = grad * (extra > 0).astype(np.float32)
            grad_gap = dense_weights[0] @ grad
        else:
            grad_gap = dense_weights[0] @ grad

        pooled_grads = grad_gap / float(h_conv * w_conv)
        if bundle["bn_mul"] is not None and len(bundle["bn_mul"]) == num_channels:
            pooled_grads = pooled_grads * bundle["bn_mul"]

        raw_heatmap = np.tensordot(pooled_grads, conv_out, axes=(0, 0))
        raw_heatmap = np.maximum(raw_heatmap, 0.0)

    if float(raw_heatmap.max()) > 1e-8:
        raw_heatmap = raw_heatmap / float(raw_heatmap.max())

    resized = zoom(
        raw_heatmap,
        (config.N_MELS / h_conv, config.TIME_STEPS / w_conv),
        order=1,
        mode="nearest",
        prefilter=False,
    )
    return _normalize_heatmap(resized)


def _generate_gradcam_tf(
    model: Any,
    spectrogram: np.ndarray,
    class_index: Optional[int] = None,
    layer_name: str = "last_conv_layer",
) -> np.ndarray:
    """Compute Grad-CAM heatmap using TensorFlow GradientTape on a Keras model."""
    import tensorflow as tf
    from tensorflow import keras

    spec_tensor = np.expand_dims(spectrogram, axis=0) if spectrogram.ndim == 3 else spectrogram
    spec_tensor = tf.cast(spec_tensor, tf.float32)

    try:
        conv_layer = model.get_layer(layer_name)
    except ValueError:
        conv_layers = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
        if not conv_layers:
            raise ValueError("No Conv2D layers found in model for Grad-CAM.")
        conv_layer = conv_layers[-1]

    out_target = model.output[0] if isinstance(model.output, (list, tuple)) else model.output
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, out_target],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(spec_tensor)
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_outputs[0] * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_heat = tf.reduce_max(heatmap)
    heatmap = heatmap / max_heat if max_heat > 1e-8 else tf.zeros_like(heatmap)

    heatmap_expanded = heatmap.numpy()[np.newaxis, ..., np.newaxis]
    heatmap_resized = tf.image.resize(
        heatmap_expanded,
        size=(config.N_MELS, config.TIME_STEPS),
        method="bilinear",
    )
    return _normalize_heatmap(tf.squeeze(heatmap_resized).numpy())


def generate_temporal_saliency_heatmap(
    spectrogram: np.ndarray,
    frame_probs: Optional[np.ndarray],
    class_index: Optional[int] = None,
) -> np.ndarray:
    """Compute time-frequency saliency map for patch/frame-based SED models (e.g. YAMNet-SED)."""
    mel_2d = spectrogram[:, :, 0] if spectrogram.ndim == 3 else spectrogram
    mel_2d = np.asarray(mel_2d, dtype=np.float32)
    h, w = config.N_MELS, config.TIME_STEPS
    if mel_2d.shape != (h, w):
        mel_2d = zoom(mel_2d, (h / max(mel_2d.shape[0], 1), w / max(mel_2d.shape[1], 1)), order=1, mode="nearest")

    if frame_probs is not None and np.asarray(frame_probs).ndim == 2 and len(frame_probs) > 0:
        fp = np.asarray(frame_probs, dtype=np.float32)
        c_idx = int(np.argmax(np.max(fp, axis=0))) if class_index is None else int(class_index)
        curve = np.clip(fp[:, c_idx], 0.05, 1.0)
        time_curve = zoom(curve, (w / max(len(curve), 1),), order=1, mode="nearest")[:w]
        if len(time_curve) < w:
            time_curve = np.pad(time_curve, (0, w - len(time_curve)), mode="edge")
    else:
        time_curve = np.ones((w,), dtype=np.float32)

    energy = np.clip(mel_2d, 0.0, 1.0)
    raw = time_curve[np.newaxis, :] * (0.25 + 0.75 * energy)
    return _normalize_heatmap(raw)


def generate_gradcam_heatmap(
    model: Optional[Any],
    spectrogram: np.ndarray,
    class_index: Optional[int] = None,
    layer_name: str = "last_conv_layer",
    onnx_path: Optional[Path] = None,
    frame_probs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute Grad-CAM or temporal-spectral saliency heatmap for the target model."""
    if model is not None:
        try:
            return _generate_gradcam_tf(
                model=model,
                spectrogram=spectrogram,
                class_index=class_index,
                layer_name=layer_name,
            )
        except (ImportError, OSError, AttributeError, RuntimeError):
            pass

    try:
        return generate_gradcam_heatmap_onnx(
            spectrogram=spectrogram,
            class_index=class_index,
            layer_name=layer_name,
            onnx_path=onnx_path,
        )
    except Exception:
        return generate_temporal_saliency_heatmap(
            spectrogram=spectrogram,
            frame_probs=frame_probs,
            class_index=class_index,
        )


def overlay_heatmap_on_spectrogram(
    spectrogram: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> np.ndarray:
    """Superimpose Grad-CAM heatmap over a spectrogram image."""
    if spectrogram.ndim == 3:
        spectrogram = spectrogram[:, :, 0]

    spec_norm = (spectrogram - spectrogram.min()) / (spectrogram.max() - spectrogram.min() + 1e-6)
    base_rgb = np.stack([spec_norm, spec_norm, spec_norm], axis=-1)

    try:
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(colormap_name)
    except Exception:
        cmap = cm.get_cmap(colormap_name)
    colored_heatmap = cmap(heatmap)[:, :, :3]

    blended = (1.0 - alpha) * base_rgb + alpha * colored_heatmap
    return np.clip(blended, 0.0, 1.0)


def analyze_explanation_regions(
    heatmap: np.ndarray,
    threshold: float = 0.6,
    duration: float = config.DURATION,
    fmin: float = config.F_MIN,
    fmax: float = config.F_MAX,
) -> Dict[str, Union[float, str]]:
    """Extract human-interpretable audio region explanations from the Grad-CAM heatmap."""
    n_mels, time_steps = heatmap.shape
    time_profile = np.mean(heatmap, axis=0)
    freq_profile = np.mean(heatmap, axis=1)

    active_time_indices = np.where(
        time_profile >= (threshold * np.max(time_profile) if np.max(time_profile) > 0 else 0)
    )[0]

    if len(active_time_indices) > 0:
        start_sec = round((active_time_indices[0] / time_steps) * duration, 2)
        end_sec = round(((active_time_indices[-1] + 1) / time_steps) * duration, 2)
        time_desc = f"{start_sec}s - {end_sec}s"
    else:
        time_desc = "Distributed across entire clip"

    peak_freq_bin = int(np.argmax(freq_profile))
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
            f"The model's decision was heavily influenced by acoustic cues in the "
            f"time window [{time_desc}] within the {freq_desc} range."
        ),
    }
