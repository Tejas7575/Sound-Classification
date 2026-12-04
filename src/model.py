"""Noise-Robust Multi-Label Sound Event Detection (SED) & Edge Neural Architectures.

Contains:
1. MobileNetV2_SED (ImageNet-pretrained backbone loaded offline from models/pretrained/
   + Temporal Attention & Max-Pool Multi-Label Sound Event Detection head)
2. MobileNetV2_SED_Lite (alpha=0.5 compact edge variant)
3. Improved SE-CNN (Multi-label GAP+GMP Residual Squeeze-and-Excitation CNN)
4. Depthwise Separable CNN (Multi-label SeparableConv2D architecture)
5. Lightweight CRNN (Conv2D + Bidirectional GRU sequence classifier)
6. Baseline CNN (Multi-label 4-block 2D CNN)
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config

logger = logging.getLogger(__name__)


def _resolve_mobilenet_weights_path(alpha: float) -> Optional[Path]:
    """Locate cached offline MobileNetV2 ImageNet weights inside models/pretrained/."""
    alpha_str = f"{alpha:.1f}" if alpha in (0.5, 1.0) else str(alpha)
    if alpha == 1.0:
        alpha_str = "1.0"
    elif alpha == 0.5:
        alpha_str = "0.5"
    candidate = config.PRETRAINED_DIR / f"mobilenet_v2_weights_tf_dim_ordering_tf_kernels_{alpha_str}_224_no_top.h5"
    if candidate.exists():
        return candidate
    return None


def _build_mobilenet_v2_backbone(input_shape: Tuple[int, int, int], alpha: float) -> keras.Model:
    """Instantiate MobileNetV2 backbone completely offline if weights exist locally."""
    local_weights = _resolve_mobilenet_weights_path(alpha)
    if local_weights is not None:
        base = keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None,
            alpha=alpha,
        )
        base.load_weights(str(local_weights))
        logger.info(f"Loaded offline MobileNetV2 (alpha={alpha}) weights from {local_weights}")
        return base

    try:
        return keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
            alpha=alpha,
        )
    except Exception as exc:
        logger.warning(f"ImageNet weights unavailable offline ({exc}); initializing MobileNetV2 from scratch.")
        return keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights=None,
            alpha=alpha,
        )


def _se_block(x: tf.Tensor, channels: int, ratio: int = 4) -> tf.Tensor:
    """Squeeze-and-Excitation channel attention block."""
    squeeze = layers.GlobalAveragePooling2D()(x)
    excitation = layers.Dense(max(channels // ratio, 8), activation="relu")(squeeze)
    excitation = layers.Dense(channels, activation="sigmoid")(excitation)
    excitation = layers.Reshape((1, 1, channels))(excitation)
    return layers.Multiply()([x, excitation])


@keras.utils.register_keras_serializable(package="ESI")
class WeightedMultilabelBCE(keras.losses.Loss):
    """Positive-weighted label-smoothed Binary Cross-Entropy for 50-class multi-label audio."""

    def __init__(
        self,
        pos_weight: float = 3.0,
        label_smoothing: float = 0.01,
        name: str = "weighted_multilabel_bce",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.pos_weight = float(pos_weight)
        self.label_smoothing = float(label_smoothing)

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-6, 1.0 - 1e-6)
        if self.label_smoothing > 0.0:
            y_true = y_true * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        pos_term = self.pos_weight * y_true * (-tf.math.log(y_pred))
        neg_term = (1.0 - y_true) * (-tf.math.log(1.0 - y_pred))
        return tf.reduce_mean(pos_term + neg_term, axis=-1)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"pos_weight": self.pos_weight, "label_smoothing": self.label_smoothing})
        return cfg


def _compile_multilabel_model(model: keras.Model, learning_rate: float) -> keras.Model:
    """Compile model with positive-weighted label-smoothed multi-label BCE."""
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=WeightedMultilabelBCE(pos_weight=3.0, label_smoothing=0.01),
        metrics=[
            keras.metrics.AUC(name="auc", curve="PR", multi_label=True, num_labels=model.output_shape[-1]),
            keras.metrics.BinaryAccuracy(name="bin_acc", threshold=0.35),
        ],
    )
    return model


def _build_sed_head(
    feat: tf.Tensor,
    num_classes: int,
    head_channels: int = 256,
    dropout_rate: float = 0.35,
) -> tf.Tensor:
    """Build Temporal Attention + Max-Pool Sound Event Detection head.

    Preserves temporal frames so short target bursts buried inside long
    background noise are detected cleanly without average-pooling dilution.
    """
    feat = layers.Conv2D(head_channels, (1, 1), padding="same", activation="relu", name="last_conv_layer")(feat)
    feat = layers.BatchNormalization(name="sed_bn")(feat)

    freq_bins = int(feat.shape[1])
    time_frames = int(feat.shape[2])

    f_avg = layers.AveragePooling2D(pool_size=(freq_bins, 1), name="freq_avg")(feat)
    f_max = layers.MaxPooling2D(pool_size=(freq_bins, 1), name="freq_max")(feat)
    f_comb = layers.Concatenate(axis=-1, name="freq_concat")([f_avg, f_max])
    seq = layers.Reshape((time_frames, head_channels * 2), name="time_seq")(f_comb)
    seq = layers.Dropout(dropout_rate, name="seq_drop")(seq)

    frame_logits = layers.Conv1D(num_classes, 1, padding="same", name="frame_logits")(seq)
    frame_probs = layers.Activation("sigmoid", name="frame_probs")(frame_logits)
    att_logits = layers.Conv1D(num_classes, 1, padding="same", name="att_logits")(seq)
    att_weights = layers.Softmax(axis=1, name="att_weights")(att_logits)

    att_weighted = layers.Multiply(name="att_mul")([frame_probs, att_weights])
    att_gap = layers.GlobalAveragePooling1D(name="att_gap")(att_weighted)
    att_pool = layers.Rescaling(float(time_frames), name="att_sum_scale")(att_gap)
    max_pool = layers.GlobalMaxPooling1D(name="time_max")(frame_probs)
    clip_probs = layers.Average(name="class_probabilities")([att_pool, max_pool])
    return clip_probs


def build_mobilenet_v2_sed(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
    alpha: float = 1.0,
) -> keras.Model:
    """MobileNetV2 backbone + Temporal Attention Sound Event Detection head."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")
    x = layers.Rescaling(2.0, offset=-1.0, name="mobilenet_rescale")(inputs)
    backbone = _build_mobilenet_v2_backbone(input_shape=input_shape, alpha=alpha)
    backbone._name = "mobilenet_backbone"
    feat = backbone(x)
    clip_probs = _build_sed_head(feat, num_classes=num_classes, head_channels=256 if alpha >= 0.9 else 192)
    name = "MobileNetV2_SED" if alpha >= 0.9 else "MobileNetV2_SED_Lite"
    model = keras.Model(inputs=inputs, outputs=clip_probs, name=name)
    return _compile_multilabel_model(model, learning_rate=learning_rate)


def build_mobilenet_v2_sed_lite(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Compact alpha=0.5 MobileNetV2 SED model for ultra-lightweight edge execution."""
    return build_mobilenet_v2_sed(
        input_shape=input_shape,
        num_classes=num_classes,
        learning_rate=learning_rate,
        alpha=0.5,
    )


def build_sed_export_model(trained_model: keras.Model) -> keras.Model:
    """Create a dual-output [clip_probs, frame_probs] model sharing trained weights for ONNX/SED."""
    try:
        frame_probs = trained_model.get_layer("frame_probs").output
        return keras.Model(
            inputs=trained_model.inputs,
            outputs=[trained_model.output, frame_probs],
            name=f"{trained_model.name}_Export",
        )
    except ValueError:
        return trained_model


def build_baseline_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """4-block multi-label 2D CNN baseline with GAP+GMP pooling."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.2, name="drop1")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.25, name="drop3")(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    gap = layers.GlobalAveragePooling2D(name="gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="gmp")(x)
    x = layers.Concatenate(name="pool_concat")([gap, gmp])

    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Baseline_CNN")
    return _compile_multilabel_model(model, learning_rate=learning_rate)


def build_improved_se_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Multi-label SE-CNN with Squeeze-and-Excitation attention and SED pooling."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = _se_block(x, 32)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="drop1")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = _se_block(x, 64)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = _se_block(x, 128)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.2, name="drop3")(x)

    x = layers.Conv2D(160, (3, 3), padding="same", activation="relu", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = _se_block(x, 160)
    x = layers.MaxPooling2D((4, 4), name="pool4")(x)

    outputs = _build_sed_head(x, num_classes=num_classes, head_channels=160, dropout_rate=0.3)
    model = keras.Model(inputs=inputs, outputs=outputs, name="Improved_SE_CNN_SED")
    return _compile_multilabel_model(model, learning_rate=learning_rate)


def build_separable_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Ultra-lightweight Depthwise Separable CNN with multi-label SED output."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="drop1")(x)

    x = layers.SeparableConv2D(64, (3, 3), padding="same", activation="relu", name="sep_conv1")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    x = layers.SeparableConv2D(128, (3, 3), padding="same", activation="relu", name="sep_conv2")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.2, name="drop3")(x)

    x = layers.SeparableConv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    x = layers.BatchNormalization(name="bn4")(x)

    gap = layers.GlobalAveragePooling2D(name="gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="gmp")(x)
    x = layers.Concatenate(name="pool_concat")([gap, gmp])
    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Separable_CNN")
    return _compile_multilabel_model(model, learning_rate=learning_rate)


def build_lightweight_crnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Convolutional Recurrent Neural Network (Conv2D + Bidirectional GRU) for sequence patterns."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.2, name="drop1")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D((4, 2), name="pool3")(x)
    x = layers.Dropout(0.2, name="drop3")(x)

    freq_dim = int(x.shape[1])
    time_dim = int(x.shape[2])
    ch_dim = int(x.shape[3])
    x = layers.Permute((2, 1, 3), name="time_major_permute")(x)
    x = layers.Reshape((time_dim, freq_dim * ch_dim), name="sequence_reshape")(x)

    x = layers.Bidirectional(
        layers.GRU(64, return_sequences=False, dropout=0.2),
        name="bidirectional_gru",
    )(x)

    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="sigmoid", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Lightweight_CRNN")
    return _compile_multilabel_model(model, learning_rate=learning_rate)


MODEL_REGISTRY = {
    "mobilenet_v2_sed": build_mobilenet_v2_sed,
    "mobilenet_v2_sed_lite": build_mobilenet_v2_sed_lite,
    "improved_se_cnn": build_improved_se_cnn,
    "separable_cnn": build_separable_cnn,
    "lightweight_crnn": build_lightweight_crnn,
    "baseline_cnn": build_baseline_cnn,
}


def build_lightweight_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
    architecture: str = "mobilenet_v2_sed",
) -> keras.Model:
    """Build the selected architecture from registry (defaults to MobileNetV2_SED)."""
    builder = MODEL_REGISTRY.get(architecture, build_mobilenet_v2_sed)
    return builder(
        input_shape=input_shape,
        num_classes=num_classes,
        learning_rate=learning_rate,
    )


def get_model_summary_string(model: keras.Model) -> str:
    """Return model summary as a formatted string."""
    stream = []
    model.summary(print_fn=lambda x: stream.append(x))
    return "\n".join(stream)
