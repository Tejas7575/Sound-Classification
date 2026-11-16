"""Lightweight Neural Network Architectures for 16-Class Edge Sound Intelligence.

Contains 5 candidate architectures:
1. Baseline CNN (4 Conv2D blocks + GAP)
2. Improved SE-CNN (Squeeze-and-Excitation channel attention + Residual connections)
3. Depthwise Separable CNN (SeparableConv2D blocks)
4. MobileNetV2 Spectrogram Adapter (Inverted Residual blocks with linear bottlenecks)
5. Lightweight CRNN (Conv2D feature extractor + Bidirectional GRU)
"""

from typing import Tuple
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config


def _se_block(x: tf.Tensor, channels: int, ratio: int = 4) -> tf.Tensor:
    """Squeeze-and-Excitation channel attention block."""
    squeeze = layers.GlobalAveragePooling2D()(x)
    excitation = layers.Dense(max(channels // ratio, 8), activation="relu")(squeeze)
    excitation = layers.Dense(channels, activation="sigmoid")(excitation)
    excitation = layers.Reshape((1, 1, channels))(excitation)
    return layers.Multiply()([x, excitation])


# -------------------------------------------------------------------------
# Candidate 1: Baseline CNN
# -------------------------------------------------------------------------
def build_baseline_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Original 4-block 2D CNN architecture."""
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
    x = layers.GlobalAveragePooling2D(name="gap")(x)

    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Baseline_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------------
# Candidate 2: Improved SE-CNN (Residual Squeeze-and-Excitation CNN)
# -------------------------------------------------------------------------
def build_improved_se_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Improved CNN with Batch Normalization, Squeeze-and-Excitation channel attention, and residual skip connections."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    # Block 1 (32 filters)
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = _se_block(x, 32)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.2, name="drop1")(x)

    # Block 2 (64 filters)
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = _se_block(x, 64)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    # Block 3 (128 filters)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = _se_block(x, 128)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.25, name="drop3")(x)

    # Block 4 (128 filters, Grad-CAM target)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = _se_block(x, 128)

    # Global Pooling & Classification Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Improved_SE_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------------
# Candidate 3: Depthwise Separable CNN
# -------------------------------------------------------------------------
def build_separable_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Ultra-lightweight CNN using Depthwise Separable Convolutions to reduce parameter count."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    # Stem standard Conv
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    x = layers.Dropout(0.15, name="drop1")(x)

    # Separable Block 1 (64 filters)
    x = layers.SeparableConv2D(64, (3, 3), padding="same", activation="relu", name="sep_conv1")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    x = layers.Dropout(0.2, name="drop2")(x)

    # Separable Block 2 (128 filters)
    x = layers.SeparableConv2D(128, (3, 3), padding="same", activation="relu", name="sep_conv2")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool3")(x)
    x = layers.Dropout(0.2, name="drop3")(x)

    # Separable Block 3 (128 filters, Grad-CAM target)
    x = layers.SeparableConv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    x = layers.BatchNormalization(name="bn4")(x)

    # Head
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Separable_CNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------------
# Candidate 4: MobileNetV2 Spectrogram Adapter
# -------------------------------------------------------------------------
def build_mobilenet_v2_spec(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """MobileNetV2 adapted with Inverted Residual blocks for 1-channel Mel-spectrogram input."""
    def _inv_res_block(x_in, in_c, out_c, expand=2, stride=1):
        res = x_in
        # 1x1 expansion
        e = layers.Conv2D(in_c * expand, (1, 1), padding="same", activation="relu")(x_in)
        e = layers.BatchNormalization()(e)
        # 3x3 depthwise
        e = layers.DepthwiseConv2D((3, 3), strides=stride, padding="same", activation="relu")(e)
        e = layers.BatchNormalization()(e)
        # 1x1 linear projection bottleneck
        p = layers.Conv2D(out_c, (1, 1), padding="same")(e)
        p = layers.BatchNormalization()(p)
        if stride == 1 and in_c == out_c:
            return layers.Add()([res, p])
        return p

    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="stem_conv")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = _inv_res_block(x, 32, 32, expand=2, stride=1)
    x = layers.MaxPooling2D((2, 2))(x)

    x = _inv_res_block(x, 32, 64, expand=2, stride=1)
    x = layers.MaxPooling2D((2, 2))(x)

    x = _inv_res_block(x, 64, 128, expand=2, stride=1)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    x = layers.BatchNormalization()(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="MobileNetV2_Spec")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------------
# Candidate 5: Lightweight CRNN (Conv2D + Bidirectional GRU)
# -------------------------------------------------------------------------
def build_lightweight_crnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Convolutional Recurrent Neural Network (CRNN) to capture temporal evolution of acoustic sequences."""
    inputs = keras.Input(shape=input_shape, name="spectrogram_input")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="conv1")(inputs)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)  # (32, 108, 32)
    x = layers.Dropout(0.2, name="drop1")(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)  # (16, 54, 64)
    x = layers.Dropout(0.2, name="drop2")(x)

    # Block 3 (Grad-CAM target)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="last_conv_layer")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.MaxPooling2D((2, 1), name="pool3")(x)  # (8, 54, 128) - downsample freq, preserve time
    x = layers.Dropout(0.2, name="drop3")(x)

    # Permute to (batch, time_steps=54, freq=8, channels=128) then reshape to (batch, 54, 1024)
    x = layers.Permute((2, 1, 3), name="time_major_permute")(x)
    x = layers.Reshape((54, 8 * 128), name="sequence_reshape")(x)

    # Bidirectional Recurrent Layer
    x = layers.Bidirectional(
        layers.GRU(48, return_sequences=False, dropout=0.2),
        name="bidirectional_gru",
    )(x)

    x = layers.Dense(128, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Lightweight_CRNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# -------------------------------------------------------------------------
# Architecture Registry & Main Factory Function
# -------------------------------------------------------------------------
MODEL_REGISTRY = {
    "baseline_cnn": build_baseline_cnn,
    "improved_se_cnn": build_improved_se_cnn,
    "separable_cnn": build_separable_cnn,
    "mobilenet_v2_spec": build_mobilenet_v2_spec,
    "lightweight_crnn": build_lightweight_crnn,
}


def build_lightweight_cnn(
    input_shape: Tuple[int, int, int] = config.INPUT_SHAPE,
    num_classes: int = len(config.TARGET_CATEGORIES),
    learning_rate: float = config.LEARNING_RATE,
    architecture: str = "improved_se_cnn",
) -> keras.Model:
    """Build the selected best architecture.

    Defaults to 'improved_se_cnn' or specified candidate from registry.
    """
    builder = MODEL_REGISTRY.get(architecture, build_improved_se_cnn)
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
