# -*- coding: utf-8 -*-
"""
Model loading backends for the CIFAR-10 inference service.

Three interchangeable backends over the same deployment contract:

    onnx    (default)  artifacts/<model>/model.onnx      via ONNX Runtime
    tf                 artifacts/<model>/saved_model/    via tf.saved_model
    tflite             artifacts/<model>/model.tflite    via TFLite interpreter

Runtimes are imported lazily inside the backend classes. The ONNX inference
path uses ONNX Runtime without importing TensorFlow. Loading a TensorFlow
SavedModel or the TensorFlow Lite fallback imports TensorFlow on demand.

All three backends expose the same interface:
    predict(model_name, batch) -> np.ndarray   # softmax probabilities
    describe(model_name)       -> dict         # input/output signature
    input_size(model_name)     -> tuple        # input height and width
    available_models()         -> list[str]
"""

import logging
import os
from pathlib import Path
from threading import Lock
from typing import Dict, List, Tuple

import numpy as np

from preprocessing import MODEL_SPECS

logger = logging.getLogger("inference")

# Deployment contract shared with training (train/train.py exports here)
ARTIFACTS_DIR = Path(
    os.environ.get("ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts")
)


class BackendBase:
    """Common interface + model caching for all serving backends."""

    name = "base"

    def __init__(self) -> None:
        self._cache: Dict[str, object] = {}
        self._lock = Lock()

    # -- to be implemented by subclasses ------------------------------------
    @property
    def artifact_relpath(self) -> Path:
        """Model file/dir (relative to artifacts/<model>/) this backend serves."""
        raise NotImplementedError

    def _load(self, model_path: Path):
        raise NotImplementedError

    def _artifact_marker(self, model_path: Path) -> Path:
        return model_path

    def _input_shape(self, handle):
        raise NotImplementedError

    def _predict(self, handle, batch: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _describe(self, handle) -> Dict:
        raise NotImplementedError

    # -- shared implementation ----------------------------------------------
    def _check_input_contract(self, rank4_shape, model_name: str) -> None:
        """Fail fast if the model does not match the NHWC (batch, H, W, 3) contract."""
        if len(rank4_shape) != 4 or rank4_shape[-1] != 3:
            raise ValueError(
                f"Model {model_name}: expected NHWC input (batch, H, W, 3), "
                f"got {list(rank4_shape)}. Export an NHWC model with train/train.py "
                f"and install its {self.artifact_relpath} artifact."
            )

    def load(self, model_name: str):
        """Load (and cache) a model; thread-safe."""
        with self._lock:
            if model_name in self._cache:
                return self._cache[model_name]

            installed = self._installed_artifacts()
            model_path = installed.get(model_name)
            if model_path is None:
                raise FileNotFoundError(
                    f"No {self.name} model for {model_name!r}. "
                    f"Available models: {sorted(installed) or 'none'}. "
                    f"Train with ../train/train.py or set ARTIFACTS_DIR."
                )

            logger.info(f"[{self.name}] Loading model: {model_name} -> {model_path}")
            handle = self._load(model_path)
            self._check_input_contract(self._input_shape(handle), model_name)
            self._cache[model_name] = handle
            logger.info(f"[{self.name}] Model {model_name} loaded and cached")
            return handle

    def predict(self, model_name: str, batch: np.ndarray) -> np.ndarray:
        """Run one batch; returns softmax probabilities (N, num_classes)."""
        return self._predict(self.load(model_name), batch)

    def describe(self, model_name: str) -> Dict:
        """Input/output signature for /model-info."""
        return self._describe(self.load(model_name))

    def input_size(self, model_name: str) -> Tuple[int | None, int | None]:
        """Return the declared height and width, with None for dynamic dimensions."""
        _, height, width, _ = self._input_shape(self.load(model_name))
        return (height if isinstance(height, int) else None,
                width if isinstance(width, int) else None)

    def available_models(self) -> List[str]:
        """List installed model IDs with a registered preprocessing family."""
        return sorted(self._installed_artifacts())

    def _installed_artifacts(self) -> Dict[str, Path]:
        root = ARTIFACTS_DIR.resolve()
        artifacts = {}
        if not root.is_dir():
            return artifacts

        for model_name in MODEL_SPECS:
            try:
                entry = root / model_name
                if not entry.is_dir():
                    continue
                path = (entry / self.artifact_relpath).resolve()
                if path == root or not path.is_relative_to(root):
                    continue
                marker = self._artifact_marker(path).resolve()
                if marker.is_relative_to(root) and marker.is_file():
                    artifacts[model_name] = path
            except (OSError, RuntimeError):
                logger.warning("Could not resolve artifact for %s", model_name)
        return artifacts

    def cached_models(self) -> List[str]:
        with self._lock:
            return sorted(self._cache.keys())


class OrtBackend(BackendBase):
    """ONNX Runtime backend (CPU-optimized, no TensorFlow dependency)."""

    name = "onnx"

    @property
    def artifact_relpath(self) -> Path:
        return Path("model.onnx")

    def _load(self, model_path: Path):
        import onnxruntime as ort  # lazy: keeps TF-free deployments TF-free

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 4
        sess_options.execution_mode = ort.ExecutionMode.ORT_PARALLEL
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        return ort.InferenceSession(
            str(model_path), sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

    def _input_shape(self, session):
        return session.get_inputs()[0].shape

    def _predict(self, session, batch: np.ndarray) -> np.ndarray:
        input_name = session.get_inputs()[0].name
        return session.run(None, {input_name: batch})[0]

    def _describe(self, session) -> Dict:
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        return {
            "inputs": {i.name: {"shape": list(i.shape), "dtype": i.type} for i in inputs},
            "outputs": [o.name for o in outputs],
        }


class TfSavedModelBackend(BackendBase):
    """TensorFlow SavedModel backend (serving_default signature)."""

    name = "tf"

    @property
    def artifact_relpath(self) -> Path:
        return Path("saved_model")

    def _artifact_marker(self, model_path: Path) -> Path:
        return model_path / "saved_model.pb"

    def _load(self, model_path: Path):
        import tensorflow as tf  # lazy SavedModel runtime import

        loaded = tf.saved_model.load(str(model_path))
        return loaded.signatures["serving_default"]

    def _input_shape(self, infer):
        inputs = infer.structured_input_signature[1]
        return next(iter(inputs.values())).shape.as_list()

    def _predict(self, infer, batch: np.ndarray) -> np.ndarray:
        import tensorflow as tf

        output = infer(tf.constant(batch))
        return list(output.values())[0].numpy()

    def _describe(self, infer) -> Dict:
        return {
            "inputs": {
                k: {"shape": str(v.shape), "dtype": str(v.dtype)}
                for k, v in infer.structured_input_signature[1].items()
            },
            "outputs": list(infer.structured_outputs.keys()),
        }


class TfliteBackend(BackendBase):
    """TensorFlow Lite backend (flatbuffer, dynamic batch input)."""

    name = "tflite"

    @property
    def artifact_relpath(self) -> Path:
        return Path("model.tflite")

    def _load(self, model_path: Path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf  # lazy fallback interpreter import
            Interpreter = tf.lite.Interpreter
        interpreter = Interpreter(model_path=str(model_path))
        return _TfliteHandle(interpreter)

    def _input_shape(self, handle):
        signature = handle.input_details["shape_signature"]
        return [None if int(dim) <= 0 else int(dim) for dim in signature]

    def _predict(self, handle, batch: np.ndarray) -> np.ndarray:
        return handle.run(batch)

    def _describe(self, handle) -> Dict:
        def details(info):
            shape = [int(dim) for dim in info["shape_signature"]]
            return {"shape": shape, "dtype": str(np.dtype(info["dtype"]))}

        return {
            "inputs": {handle.input_details["name"]: details(handle.input_details)},
            "outputs": [handle.output_details["name"]],
        }


class _TfliteHandle:
    """Interpreter wrapper: serializes calls and resizes the batch dimension."""

    def __init__(self, interpreter):
        self.interpreter = interpreter
        self.lock = Lock()
        self.input_details = interpreter.get_input_details()[0]
        self.output_details = interpreter.get_output_details()[0]
        self._batch_size = int(self.input_details["shape"][0])
        interpreter.allocate_tensors()

    def run(self, batch: np.ndarray) -> np.ndarray:
        with self.lock:
            if batch.shape[0] != self._batch_size:
                shape = [batch.shape[0], *batch.shape[1:]]
                self.interpreter.resize_tensor_input(self.input_details["index"], shape)
                self.interpreter.allocate_tensors()
                self._batch_size = batch.shape[0]
            self.interpreter.set_tensor(self.input_details["index"], batch)
            self.interpreter.invoke()
            return self.interpreter.get_tensor(self.output_details["index"])


BACKENDS = {cls.name: cls for cls in (OrtBackend, TfSavedModelBackend, TfliteBackend)}


def get_backend(name: str) -> BackendBase:
    """Instantiate a backend by name ('onnx' | 'tf' | 'tflite')."""
    name = (name or "onnx").lower()
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend: {name!r}. Available: {sorted(BACKENDS)}")
    return BACKENDS[name]()
