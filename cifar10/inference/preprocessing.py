# -*- coding: utf-8 -*-
"""
Preprocessing contract for the CIFAR-10 inference service.

Pillow decodes RGB images and resizes them with bilinear interpolation. The
model signature supplies static spatial dimensions, and the model family
supplies defaults for dynamic dimensions. NumPy converts the resized pixels to
float32 and applies the model family's scaling and channel order:

    cnn / resnet        default 32x32, x / 255
    resnet50            default 224x224, RGB->BGR, subtract Caffe means
    efficientnetb0      default 224x224, raw [0, 255] for in-graph normalization
"""

import io
from typing import BinaryIO, Callable, Dict, Tuple

import numpy as np
from PIL import Image

# keras.applications.resnet50 preprocess_input uses caffe-mode preprocessing:
# RGB->BGR, then subtract the per-channel BGR means.
KERAS_CAFFE_BGR_MEAN = np.array([103.939, 116.779, 123.680], dtype=np.float32)


def _preprocess_unit_scale(x: np.ndarray) -> np.ndarray:
    """cnn / resnet: trained with plain x / 255 scaling."""
    return x / 255.0


def _preprocess_caffe_bgr(x: np.ndarray) -> np.ndarray:
    """Equivalent to tf.keras.applications.resnet50.preprocess_input (caffe mode).

    Input x: float32 HWC in [0, 255], RGB order.
    """
    x = x[..., ::-1]                    # RGB -> BGR
    return x - KERAS_CAFFE_BGR_MEAN     # broadcast over H, W


def _preprocess_passthrough(x: np.ndarray) -> np.ndarray:
    """keras EfficientNet: feed raw [0, 255] float32 unchanged.

    The normalization lives inside the model graph, so it is already part of
    the exported SavedModel / ONNX file.
    """
    return x


# model_name -> (input size, preprocessing function)
MODEL_SPECS: Dict[str, Tuple[int, Callable[[np.ndarray], np.ndarray]]] = {
    "cnn": (32, _preprocess_unit_scale),
    "resnet": (32, _preprocess_unit_scale),
    "resnet50": (224, _preprocess_caffe_bgr),
    "efficientnetb0": (224, _preprocess_passthrough),
}


def preprocess_image(model_name: str, img_bytes: bytes | BinaryIO,
                     input_size: Tuple[int | None, int | None] | None = None) -> np.ndarray:
    """Prepare an image for inference with an optional (height, width) signature.

    Returns:
        float32 array of shape (1, H, W, 3) ready for the model input.
    """
    if model_name not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model type: {model_name}. Available: {sorted(MODEL_SPECS)}"
        )

    size, preprocess_func = MODEL_SPECS[model_name]
    height, width = input_size if input_size is not None else (None, None)
    source = io.BytesIO(img_bytes) if isinstance(img_bytes, bytes) else img_bytes
    with Image.open(source) as img:
        resized = img.convert("RGB").resize(
            (width or size, height or size), Image.Resampling.BILINEAR,
        )
        x = np.asarray(resized, dtype=np.float32)
    return np.expand_dims(preprocess_func(x), axis=0)
