# -*- coding: utf-8 -*-
"""
pytest configuration for the inference test suite.

Configure per-run directories for model artifacts, uploads, and results before
the application is imported. The suite loads a synthetic ONNX model.
"""

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="cifar10_inference_test_")).resolve()
atexit.register(shutil.rmtree, _TEST_ROOT, ignore_errors=True)
_ARTIFACTS_DIR = _TEST_ROOT / "artifacts"
_ARTIFACTS_DIR.mkdir()
os.environ["ARTIFACTS_DIR"] = str(_ARTIFACTS_DIR)
os.environ["INFERENCE_STORAGE_DIR"] = str(_TEST_ROOT / "storage")
os.environ["BACKEND"] = "onnx"
