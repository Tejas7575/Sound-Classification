"""TensorFlow Lite conversion, offline CPU fallback inference, and benchmarking."""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)
_TFLITE_INTERPRETER = None


def convert_model_to_tflite(
    keras_model_path: Path = config.BEST_MODEL_PATH,
    tflite_output_path: Path = config.TFLITE_MODEL_PATH,
    quantize: bool = True,
) -> Path:
    """Convert a trained Keras model into a TensorFlow Lite (.tflite) model."""
    import tensorflow as tf
    from tensorflow import keras

    if not keras_model_path.exists():
        raise FileNotFoundError(f"Keras model not found at {keras_model_path}")

    logger.info(f"Converting Keras model {keras_model_path} to TFLite (quantize={quantize})...")
    model = keras.models.load_model(str(keras_model_path), compile=False)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()

    tflite_output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tflite_output_path, "wb") as f:
        f.write(tflite_model)

    size_kb = tflite_output_path.stat().st_size / 1024
    logger.info(f"TFLite model saved to {tflite_output_path} ({size_kb:.1f} KB)")
    return tflite_output_path


def run_tflite_inference_batch(
    feature_batch: np.ndarray,
    tflite_path: Path = config.TFLITE_MODEL_PATH,
) -> Tuple[Optional[np.ndarray], float, str]:
    """Run offline CPU inference using TFLite Interpreter as an edge fallback."""
    global _TFLITE_INTERPRETER
    if not tflite_path.exists():
        return None, 0.0, "TFLite Missing"

    try:
        import tensorflow as tf

        if _TFLITE_INTERPRETER is None:
            _TFLITE_INTERPRETER = tf.lite.Interpreter(model_path=str(tflite_path))
            _TFLITE_INTERPRETER.allocate_tensors()

        interpreter = _TFLITE_INTERPRETER
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        batch_input = (
            np.expand_dims(feature_batch, axis=0) if feature_batch.ndim == 3 else feature_batch
        ).astype(np.float32)

        preds = []
        t0 = time.perf_counter()
        for idx in range(len(batch_input)):
            interpreter.set_tensor(input_details[0]["index"], batch_input[idx : idx + 1])
            interpreter.invoke()
            preds.append(interpreter.get_tensor(output_details[0]["index"])[0])
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return np.array(preds, dtype=np.float32), latency_ms, "CPU (TFLite Edge)"
    except Exception as exc:
        logger.warning(f"TFLite inference fallback failed: {exc}")
        return None, 0.0, "CPU"


def benchmark_tflite_vs_keras(
    sample_input: np.ndarray,
    keras_model_path: Path = config.BEST_MODEL_PATH,
    tflite_model_path: Path = config.TFLITE_MODEL_PATH,
    num_runs: int = 20,
) -> Dict[str, Any]:
    """Compare Keras and TFLite model predictions, file sizes, and CPU inference latency."""
    import tensorflow as tf
    from tensorflow import keras

    if sample_input.ndim == 3:
        batch_input = np.expand_dims(sample_input, axis=0).astype(np.float32)
    else:
        batch_input = sample_input.astype(np.float32)

    keras_model = keras.models.load_model(str(keras_model_path), compile=False)
    _ = keras_model.predict(batch_input, verbose=0)
    t0 = time.perf_counter()
    for _ in range(num_runs):
        keras_preds = keras_model.predict(batch_input, verbose=0)[0]
    keras_latency_ms = ((time.perf_counter() - t0) / num_runs) * 1000.0
    keras_size_kb = keras_model_path.stat().st_size / 1024.0

    interpreter = tf.lite.Interpreter(model_path=str(tflite_model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    interpreter.set_tensor(input_details[0]["index"], batch_input)
    interpreter.invoke()

    t0 = time.perf_counter()
    for _ in range(num_runs):
        interpreter.set_tensor(input_details[0]["index"], batch_input)
        interpreter.invoke()
        tflite_preds = interpreter.get_tensor(output_details[0]["index"])[0]
    tflite_latency_ms = ((time.perf_counter() - t0) / num_runs) * 1000.0
    tflite_size_kb = tflite_model_path.stat().st_size / 1024.0

    diff = np.max(np.abs(keras_preds - tflite_preds))
    pred_match = int(np.argmax(keras_preds)) == int(np.argmax(tflite_preds))

    return {
        "keras_size_kb": round(keras_size_kb, 1),
        "keras_latency_ms": round(keras_latency_ms, 2),
        "tflite_size_kb": round(tflite_size_kb, 1),
        "tflite_latency_ms": round(tflite_latency_ms, 2),
        "size_reduction_pct": round((1.0 - (tflite_size_kb / keras_size_kb)) * 100, 1),
        "max_probability_difference": float(diff),
        "prediction_classes_match": bool(pred_match),
    }
