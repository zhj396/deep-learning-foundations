# -*- coding: utf-8 -*-
"""
Inference service test suite - Flask test client + a synthetic ONNX model.

Covers the serving layer only (no CIFAR download, no pretrained weights):

1. Preprocessing contract (preprocessing.py): unit scaling, caffe BGR mean
   subtraction, and the EfficientNet pass-through, asserted numerically.
2. DynamicBatcher (batcher.py): intra-request batching through one
   predict_fn call, per-item error propagation without killing the worker,
   deadline handling, and the wait() timeout safety net.
3. HTTP surface (app.py) via Flask's test client against a tiny synthetic
   ONNX logistic-regression model: /health, /model-info, /predict
   (single, multi-image, ZIP, bad file), /predict_from_dir with upload-dir
   path confinement, and CSV download.
4. Backend selection and the backend contract (backends.py): per-request
   backend choice, artifact-format model discovery, TFLite dynamic batches,
   and the TensorFlow-free ONNX path.
5. Storage confinement and retention (app.py): directory ownership and link
   rejection, generated-filename downloads, upload renewal, and cleanup.

The test run uses temporary directories for artifacts, uploads, and CSVs.
PNG fixtures exercise preprocessing, batching, and ONNX inference.
"""

import csv
import gc
import io
import os
import subprocess
import sys
import threading
import time
import weakref
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto
import pytest
from PIL import Image

import app as service
import backends
import batcher as batcher_module
from backends import OrtBackend
from batcher import DynamicBatcher, RequestItem
from preprocessing import MODEL_SPECS, preprocess_image

# ---------------------------------------------------------------------------
# Synthetic ONNX model: NHWC float32 (N, 4, 4, 3) -> 10 class probabilities
# MatMul over flattened pixels, bias, and softmax, with seeded weights.
# ---------------------------------------------------------------------------


def _build_synthetic_onnx(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    weights = rng.normal(scale=0.1, size=(4 * 4 * 3, 10)).astype(np.float32)
    bias = rng.normal(scale=0.01, size=(10,)).astype(np.float32)

    initializers = [
        helper.make_tensor("weights", TensorProto.FLOAT, weights.shape,
                           weights.flatten().tolist()),
        helper.make_tensor("bias", TensorProto.FLOAT, bias.shape, bias.tolist()),
    ]
    nodes = [
        helper.make_node("Reshape", ["input", "shape_2d"], ["flat"]),
        helper.make_node("MatMul", ["flat", "weights"], ["logits"]),
        helper.make_node("Add", ["logits", "bias"], ["scores"]),
        helper.make_node("Softmax", ["scores"], ["output_0"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "synthetic_clf",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["N", 4, 4, 3])],
        [helper.make_tensor_value_info("output_0", TensorProto.FLOAT, ["N", 10])],
        initializer=initializers,
    )
    shape_const = helper.make_tensor(
        "shape_2d", TensorProto.INT64, [2], [-1, 4 * 4 * 3])
    graph.initializer.append(shape_const)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9  # keep the fixture loadable across ORT versions
    onnx.save(model, str(path))


def _png_bytes(seed: int = 0, size: int = 28) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _zip_bytes(*entries) -> io.BytesIO:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries:
            archive.writestr(name, content)
    buf.seek(0)
    return buf


def _make_symlink(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (NotImplementedError, OSError):
        pytest.skip("Creating symbolic links requires platform support")


@pytest.fixture(scope="module")
def artifacts():
    """Synthetic artifact with a signature that overrides its preprocessing default."""
    from backends import ARTIFACTS_DIR
    model_dir = ARTIFACTS_DIR / "synth"
    model_dir.mkdir(exist_ok=True)
    _build_synthetic_onnx(model_dir / "model.onnx")
    MODEL_SPECS["synth"] = (8, lambda x: x / 255.0)
    yield ARTIFACTS_DIR
    MODEL_SPECS.pop("synth", None)


@pytest.fixture(scope="module")
def client(artifacts):
    """Flask test client serving the synthetic model."""
    previous_testing = service.app.config["TESTING"]
    service.app.config["TESTING"] = True
    with service.app.test_client() as c:
        yield c
    service.app.config["TESTING"] = previous_testing


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    path = tmp_path / "uploads"
    path.mkdir()
    monkeypatch.setattr(service, "UPLOAD_DIR", path)
    return path


# ---------------------------------------------------------------------------
# 1. Preprocessing contract
# ---------------------------------------------------------------------------


class TestPreprocessing:
    def test_unit_scale_cnn(self):
        x = np.full((32, 32, 3), 128.0)
        out = MODEL_SPECS["cnn"][1](x)
        assert out.shape == (32, 32, 3)
        np.testing.assert_allclose(out, 128.0 / 255.0)

    def test_caffe_bgr_resnet50(self):
        # distinct channel values: RGB -> BGR swap + mean subtraction
        x = np.zeros((224, 224, 3), dtype=np.float32)
        x[..., 0] = 200.0  # R -> lands last after swap
        x[..., 2] = 100.0  # B -> lands first after swap
        out = MODEL_SPECS["resnet50"][1](x)
        np.testing.assert_allclose(out[..., 0], 100.0 - 103.939, atol=1e-4)
        np.testing.assert_allclose(out[..., 1], 0.0 - 116.779, atol=1e-4)
        np.testing.assert_allclose(out[..., 2], 200.0 - 123.680, atol=1e-4)

    def test_efficientnet_passthrough(self):
        x = np.full((224, 224, 3), 255.0, dtype=np.float32)
        out = MODEL_SPECS["efficientnetb0"][1](x)
        np.testing.assert_array_equal(out, x)  # raw [0, 255], unchanged

    def test_resizes_and_returns_batch(self):
        out = preprocess_image("cnn", _png_bytes(1, size=28))
        assert out.shape == (1, 32, 32, 3)
        assert out.dtype == np.float32

    @pytest.mark.parametrize(("input_size", "expected_size"), [
        ((40, 24), (40, 24)), ((None, 24), (32, 24)),
    ])
    def test_resizes_to_signature(self, input_size, expected_size):
        out = preprocess_image("cnn", _png_bytes(), input_size)
        assert out.shape == (1, *expected_size, 3)

    def test_unknown_model_raises(self):
        with pytest.raises(ValueError, match="Unknown model type"):
            preprocess_image("nope", _png_bytes())


# ---------------------------------------------------------------------------
# 2. DynamicBatcher: batching, failure safety, timeout
# ---------------------------------------------------------------------------


class TestBatcher:
    def test_intra_request_batching_single_call(self):
        calls = []

        def predict_fn(batch):
            calls.append(batch.shape[0])
            return np.tile(np.arange(10, dtype=np.float32) / 45, (batch.shape[0], 1))

        batcher = DynamicBatcher(predict_fn, poll_interval_s=0.02)
        items = [RequestItem(np.zeros((1, 4, 4, 3), np.float32), f"{i}.png")
                 for i in range(5)]
        batcher.submit(items)
        results = [batcher.wait(it) for it in items]
        assert len(results) == 5
        assert calls == [5]  # one backend call for the whole request
        for it in items:
            assert it.error is None

    def test_error_does_not_kill_worker(self):
        state = {"fail": True}

        def predict_fn(batch):
            if state["fail"]:
                raise RuntimeError("boom")
            return np.ones((batch.shape[0], 10), np.float32) / 10

        batcher = DynamicBatcher(predict_fn)
        bad = [RequestItem(np.zeros((1, 4, 4, 3), np.float32), "bad.png")]
        batcher.submit(bad)
        with pytest.raises(RuntimeError, match="boom"):
            batcher.wait(bad[0])
        assert batcher.alive  # worker survived the exception

        state["fail"] = False
        good = [RequestItem(np.zeros((1, 4, 4, 3), np.float32), "good.png")]
        batcher.submit(good)
        result = batcher.wait(good[0])  # same worker serves the next batch
        np.testing.assert_allclose(result, 0.1)

    @pytest.mark.parametrize("fail", [False, True])
    def test_completed_batch_releases_input_arrays(self, fail):
        def predict_fn(batch):
            if fail:
                raise RuntimeError("inference error")
            return np.full((len(batch), 10), 0.1, dtype=np.float32)

        batcher = DynamicBatcher(predict_fn)

        def submit_and_wait():
            items = [RequestItem(np.zeros((1, 4, 4, 3), np.float32), f"{i}.png")
                     for i in range(3)]
            references = [weakref.ref(item.img) for item in items]
            batcher.submit(items)
            for item in items:
                if fail:
                    with pytest.raises(RuntimeError, match="inference error"):
                        batcher.wait(item)
                else:
                    batcher.wait(item)
            return references

        references = submit_and_wait()
        deadline = time.monotonic() + 2
        while any(ref() is not None for ref in references) and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.01)
        assert all(ref() is None for ref in references)

    @pytest.mark.parametrize("late_failure", [False, True])
    def test_wait_timeout(self, monkeypatch, late_failure):
        now = [0.0]
        monkeypatch.setattr(batcher_module, "monotonic", lambda: now[0])
        entered, release = threading.Event(), threading.Event()

        def predict_fn(batch):
            if batch[0, 0, 0, 0] == 0:
                entered.set()
                assert release.wait(5)
                if late_failure:
                    raise RuntimeError("Late inference failure")
            return np.ones((batch.shape[0], 10), np.float32) / 10

        batcher = DynamicBatcher(predict_fn, wait_timeout_s=2.0)
        item = RequestItem(np.zeros((1, 4, 4, 3), np.float32), "slow.png")
        next_item = RequestItem(np.ones((1, 4, 4, 3), np.float32), "next.png")
        batcher.submit([item])
        try:
            assert entered.wait(5)
            now[0] = 3.0
            with pytest.raises(TimeoutError) as timed_out:
                batcher.wait(item)
            assert item.event.is_set()
            assert item.error is timed_out.value
            assert item.result is None
            batcher.submit([next_item])
        finally:
            release.set()

        np.testing.assert_allclose(batcher.wait(next_item), 0.1)
        assert item.result is None and item.error is timed_out.value
        with pytest.raises(TimeoutError) as repeated:
            batcher.wait(item)
        assert repeated.value is timed_out.value

    def test_wait_preserves_result_when_completion_races_timeout(self, monkeypatch):
        batcher = DynamicBatcher(lambda batch: np.full((len(batch), 10), 0.1, np.float32))
        item = RequestItem(np.zeros((1, 4, 4, 3), np.float32), "done.png")
        batcher.submit([item])
        assert item.event.wait(5)
        monkeypatch.setattr(item.event, "wait", lambda _: False)
        np.testing.assert_allclose(batcher.wait(item), 0.1)
        assert item.error is None

    def test_expired_items_share_deadline_and_skip_prediction(self, monkeypatch):
        now = [0.0]
        monkeypatch.setattr(batcher_module, "monotonic", lambda: now[0])
        entered, release = threading.Event(), threading.Event()
        calls = []

        def predict_fn(batch):
            image_id = int(batch[0, 0, 0, 0])
            calls.append(image_id)
            if image_id == 0:
                entered.set()
                assert release.wait(5)
            return np.full((len(batch), 10), 0.1, dtype=np.float32)

        batcher = DynamicBatcher(predict_fn, max_batch_size=1, wait_timeout_s=2.0)
        items = [RequestItem(np.full((1, 4, 4, 3), i, np.float32), f"{i}.png")
                 for i in range(4)]
        batcher.submit(items[:3])
        try:
            assert entered.wait(5)
            assert [item.deadline for item in items[:3]] == [2.0] * 3
            now[0] = 3.0

            def wait_for_expired_item(timeout):
                assert timeout == 0
                return False

            for item in items[:2]:
                monkeypatch.setattr(item.event, "wait", wait_for_expired_item)
                with pytest.raises(TimeoutError):
                    batcher.wait(item)
                assert item.event.is_set() and isinstance(item.error, TimeoutError)
            batcher.submit(items[3:])
        finally:
            release.set()

        np.testing.assert_allclose(batcher.wait(items[3]), 0.1)
        with pytest.raises(TimeoutError):
            batcher.wait(items[2])
        assert items[2].event.is_set()
        assert calls == [0, 3]

    def test_prediction_count_mismatch_resolves_all_items(self):
        batcher = DynamicBatcher(lambda batch: np.full((1, 10), 0.1, dtype=np.float32))
        items = [RequestItem(np.zeros((1, 4, 4, 3), np.float32), name)
                 for name in ("one.png", "two.png")]
        batcher.submit(items)

        for item in items:
            with pytest.raises(RuntimeError, match="Expected 2 predictions, got 1"):
                batcher.wait(item)
            assert item.event.is_set()

        next_item = RequestItem(np.zeros((1, 4, 4, 3), np.float32), "next.png")
        batcher.submit([next_item])
        np.testing.assert_allclose(batcher.wait(next_item), 0.1)

    def test_multi_request_items_merge_into_batches(self):
        calls = []
        entered, release = threading.Event(), threading.Event()

        def predict_fn(batch):
            request_ids = batch[:, 0, 0, 0].astype(int).tolist()
            if request_ids == [-1]:
                entered.set()
                assert release.wait(5)
            else:
                calls.append(request_ids)
            return np.ones((batch.shape[0], 10), np.float32) / 10

        batcher = DynamicBatcher(predict_fn)
        blocker = RequestItem(np.full((1, 4, 4, 3), -1, np.float32), "blocker.png")
        batcher.submit([blocker])
        all_items = []
        try:
            assert entered.wait(5)
            for request_id in range(4):
                items = [RequestItem(np.full((1, 4, 4, 3), request_id, np.float32), f"{i}.png")
                         for i in range(3)]
                batcher.submit(items)
                all_items.extend(items)
        finally:
            release.set()

        batcher.wait(blocker)
        for it in all_items:
            batcher.wait(it)
        assert sorted(request_id for batch in calls for request_id in batch) == [
            request_id for request_id in range(4) for _ in range(3)
        ]
        assert any(len(set(batch)) > 1 for batch in calls)


# ---------------------------------------------------------------------------
# 3. HTTP surface via Flask test client
# ---------------------------------------------------------------------------


class TestHealthAndModelInfo:
    def test_health_lists_synthetic_model(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.get_json()
        assert body["status"] == "healthy"
        assert body["backend"] == "onnx"
        assert body["backends_available"] == ["onnx", "tf", "tflite"]
        assert "synth" in body["models_available"]

    def test_model_info_signature(self, client):
        r = client.get("/model-info?model=synth")
        assert r.status_code == 200
        sig = r.get_json()["signature"]
        assert sig["inputs"]["input"]["shape"] == ["N", 4, 4, 3]

    def test_model_info_unknown_model(self, client):
        r = client.get("/model-info?model=missing")
        assert r.status_code == 500
        assert r.get_json()["status"] == "error"


class TestBackendSelection:
    @pytest.fixture
    def fake_backend(self, monkeypatch):
        """Register a second backend under the name 'fake'."""
        class FakeBackend:
            name = "fake"

            def input_size(self, model_name):
                return (4, 4)

            def predict(self, model_name, batch):
                probs = np.full((len(batch), 10), 0.01, dtype=np.float32)
                probs[:, 0] = 0.91
                return probs

            def describe(self, model_name):
                return {"inputs": {}, "outputs": []}

            def available_models(self):
                return ["synth"]

            def cached_models(self):
                return []

        fake = FakeBackend()
        monkeypatch.setitem(backends.BACKENDS, "fake", lambda: fake)
        monkeypatch.setitem(service.BACKEND_INSTANCES, "fake", fake)
        # Batchers are created lazily in the module-level BATCHERS dict; give
        # each test its own copy so a stale worker is not reused by the next.
        monkeypatch.setattr(service, "BATCHERS", dict(service.BATCHERS))
        return fake

    @pytest.mark.parametrize("request_kwargs", [
        {"data": {"image": None, "model": "synth", "backend": "missing"}},
        {"json": {"model_name": "synth", "backend": "missing", "files": ["cat.png"]}},
    ])
    def test_unknown_backend_rejected(self, client, request_kwargs):
        if "data" in request_kwargs:
            request_kwargs["data"]["image"] = (io.BytesIO(_png_bytes()), "cat.png")
            response = client.post("/predict", data=request_kwargs["data"])
        else:
            response = client.post("/predict_from_dir", json=request_kwargs["json"])
        assert response.status_code == 400
        assert "Unknown backend" in response.get_json()["error"]

    def test_non_string_json_backend_rejected(self, client):
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "backend": 1, "files": ["cat.png"],
        })
        assert response.status_code == 400
        assert "backend must be a string" in response.get_json()["error"]

    def test_selected_backend_serves_request(self, client, upload_dir, fake_backend):
        info = client.get("/model-info?model=synth&backend=fake")
        assert info.status_code == 200
        assert info.get_json()["backend"] == "fake"

        upload = client.post("/upload", data={
            "files": (io.BytesIO(_png_bytes()), "cat.png"),
        })
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "backend": "fake", "top_k": 1,
            "files": upload.get_json()["files"],
        })
        assert response.status_code == 200
        body = response.get_json()
        assert body["backend"] == "fake"
        assert body["results"][0]["top"][0] == {
            "class": service.CLASS_NAMES[0], "confidence": 0.91,
        }
        assert "fake:synth" in service.BATCHERS
        assert service.BACKEND.name == "onnx"  # startup default is unchanged

    def test_form_backend_and_default_backend_separate_batchers(self, client, fake_backend):
        response = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes()), "cat.png"),
            "model": "synth", "backend": "fake", "top_k": "1",
        })
        assert response.status_code == 200
        body = response.get_json()
        assert body["backend"] == "fake"
        assert body["results"][0]["top"][0]["class"] == service.CLASS_NAMES[0]

        default = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes()), "cat.png"),
            "model": "synth", "top_k": "1",
        })
        assert default.status_code == 200
        assert default.get_json()["backend"] == "onnx"
        assert {"fake:synth", "onnx:synth"} <= set(service.BATCHERS)


class TestPredict:
    @pytest.mark.parametrize("top_k", [3, 10])
    def test_single_image(self, client, top_k):
        r = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes(2)), "img.png", "image/png"),
            "model": "synth", "top_k": str(top_k),
        })
        assert r.status_code == 200
        body = r.get_json()
        assert body["status"] == "success" and body["total"] == 1
        top = body["results"][0]["top"]
        assert len(top) == top_k
        confidences = [item["confidence"] for item in top]
        assert confidences == sorted(confidences, reverse=True)
        assert all(0 <= value <= 1 for value in confidences)
        classes = {item["class"] for item in top}
        assert len(classes) == top_k and classes <= set(service.CLASS_NAMES)
        if top_k == len(service.CLASS_NAMES):
            assert sum(confidences) == pytest.approx(1.0, abs=1e-3)
        assert "csv_url" in body

    @pytest.mark.parametrize(("prediction", "error"), [
        pytest.param(np.full(9, 0.1), "Expected 10 class probabilities", id="class-count"),
        pytest.param(np.full((1, 10), 0.1), "Expected 10 class probabilities", id="rank"),
        pytest.param(np.full(10, np.nan), "finite probabilities", id="nan"),
        pytest.param(np.full(10, np.inf), "finite probabilities", id="infinity"),
        pytest.param(np.full(10, -0.1), "must be in [0, 1]", id="negative"),
        pytest.param(np.full(10, 1.1), "must be in [0, 1]", id="above-one"),
        pytest.param(np.full(10, 0.2), "must sum to 1", id="unnormalized"),
    ])
    def test_invalid_model_output_reports_file_error(self, client, monkeypatch, prediction, error):
        def predict_fn(model_name, batch):
            return np.repeat(prediction[np.newaxis, ...], len(batch), axis=0)

        monkeypatch.setattr(service.BACKEND, "predict", predict_fn)
        response = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes()), "invalid.png"), "model": "synth",
        })
        assert response.status_code == 400
        body = response.get_json()
        assert body["details"][0]["filename"] == "invalid.png"
        assert error in body["details"][0]["error"]

    def test_invalid_stored_prediction_preserves_partial_results(
        self, client, upload_dir, monkeypatch,
    ):
        def predict_fn(model_name, batch):
            output = np.full((len(batch), 10), 0.1, dtype=np.float32)
            output[-1, 0] = np.nan
            return output

        monkeypatch.setattr(service.BACKEND, "predict", predict_fn)
        upload = client.post("/upload", data={"files": [
            (io.BytesIO(_png_bytes()), "valid.png"), (io.BytesIO(_png_bytes(1)), "invalid.png"),
        ]})
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": upload.get_json()["files"],
        })
        assert response.status_code == 200
        body = response.get_json()
        assert body["total"] == 1
        assert [row["filename"] for row in body["results"]] == ["valid.png"]
        assert body["failed"][0]["filename"] == "invalid.png"
        assert "finite probabilities" in body["failed"][0]["error"]
        csv_response = client.get(body["csv_url"])
        assert csv_response.status_code == 200
        rows = csv.DictReader(io.StringIO(csv_response.get_data(as_text=True)))
        assert {row["filename"] for row in rows} == {body["results"][0]["file_id"]}

    @pytest.mark.parametrize(("batch_seconds", "prepared_counts", "result_count"), [
        (1, [2, 4, 5], 5),
        (15, [2, 4], 2),
    ])
    def test_multi_image_batched(
        self, client, monkeypatch, batch_seconds, prepared_counts, result_count,
    ):
        now = [0.0]
        prepared = 0
        prepared_at_prediction = []
        original_preprocess = service.preprocess_image

        def track_preprocessing(*args):
            nonlocal prepared
            prepared += 1
            return original_preprocess(*args)

        def predict_batch(batch):
            prepared_at_prediction.append(prepared)
            now[0] += batch_seconds
            return service.BACKEND.predict("synth", batch)

        batcher = DynamicBatcher(predict_batch, max_batch_size=2)
        monkeypatch.setattr(service, "preprocess_image", track_preprocessing)
        monkeypatch.setattr(service, "get_batcher", lambda *_: batcher)
        monkeypatch.setattr(service, "monotonic", lambda: now[0])
        monkeypatch.setattr(batcher_module, "monotonic", lambda: now[0])

        names = [f"{i}.png" for i in range(5)]
        response = client.post("/predict", data={
            "image": [(io.BytesIO(_png_bytes(i)), name, "image/png")
                      for i, name in enumerate(names)],
            "model": "synth", "top_k": "1",
        })
        assert response.status_code == 200
        body = response.get_json()
        assert prepared_at_prediction == prepared_counts
        assert prepared == prepared_counts[-1]
        assert body["total"] == result_count
        assert [item["filename"] for item in body["results"]] == names[:result_count]
        failed = body.get("failed", [])
        assert [item["filename"] for item in failed] == names[result_count:]
        assert all("timed out" in item["error"] for item in failed)

    def test_zip_batch(self, client):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for i in range(3):
                zf.writestr(f"{i}.png", _png_bytes(20 + i))
            zf.writestr("notes.txt", b"not an image")  # filtered out, not extracted
        r = client.post("/predict", data={
            "zip": (io.BytesIO(buf.getvalue()), "batch.zip", "application/zip"),
            "model": "synth",
        })
        assert r.status_code == 200
        body = r.get_json()
        assert body["total"] == 3  # txt member excluded

    def test_invalid_extension_rejected(self, client):
        r = client.post("/predict", data={
            "image": (io.BytesIO(b"MZ..."), "evil.exe", "application/octet-stream"),
            "model": "synth",
        })
        assert r.status_code == 400
        assert r.get_json()["details"][0]["filename"] == "evil.exe"

    def test_mixed_extensions_report_partial_failure(self, client):
        response = client.post("/predict", data={
            "image": [(io.BytesIO(_png_bytes()), "cat.png"), (io.BytesIO(b"notes"), "notes.txt")],
            "model": "synth",
        })
        assert response.status_code == 200
        body = response.get_json()
        assert body["total"] == 1
        assert body["failed"] == [{"filename": "notes.txt", "error": "Unsupported file type"}]

    def test_unknown_model_reports_per_file_failure(self, client):
        # Model input lookup fails and contributes an error for each submitted image.
        r = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes(3)), "img.png", "image/png"),
            "model": "missing-model",
        })
        assert r.status_code == 400  # no result succeeded
        body = r.get_json()
        assert body["status"] == "error"
        assert body["details"][0]["filename"] == "img.png"
        # an unknown model name never allocates a batcher or its worker thread
        assert "onnx:missing-model" not in service.BATCHERS

    def test_csv_download(self, client):
        r = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes(4)), "img.png", "image/png"),
            "model": "synth", "top_k": "2",
        })
        csv_url = r.get_json()["csv_url"]
        r2 = client.get("/" + csv_url.split("//", 1)[1].split("/", 1)[1])
        assert r2.status_code == 200
        lines = r2.get_data(as_text=True).strip().splitlines()
        assert lines[0] == "filename,class,confidence,rank"
        assert len(lines) == 3  # header + 2 rows (top_k=2)

    def test_csv_preserves_filenames_as_text(self, client):
        names = ["cat, tabby.png", "+ kitten.png"]
        response = client.post("/predict", data={
            "image": [(io.BytesIO(_png_bytes(i)), name) for i, name in enumerate(names)],
            "model": "synth", "top_k": "1",
        })
        assert response.status_code == 200
        result = response.get_json()
        assert [row["filename"] for row in result["results"]] == names
        csv_response = client.get(result["csv_url"])
        rows = csv.DictReader(io.StringIO(csv_response.get_data(as_text=True)))
        assert [row["filename"] for row in rows] == [names[0], f"./{names[1]}"]


class TestRequestValidation:
    @pytest.mark.parametrize("top_k", [
        0, -1, 11, "three", "1_0", "+3", " 3", pytest.param("9" * 5000, id="long-digit-string"),
    ])
    def test_top_k_validation_on_both_routes(self, client, top_k):
        form = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes()), "cat.png"),
            "model": "synth", "top_k": str(top_k),
        })
        stored = client.post("/predict_from_dir", json={
            "model_name": "synth", "top_k": top_k, "files": ["cat.png"],
        })
        for response in (form, stored):
            assert response.status_code == 400
            assert "top_k" in response.get_json()["error"]

    def test_json_top_k_requires_an_integer(self, client):
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "top_k": True, "files": ["cat.png"],
        })
        assert response.status_code == 400
        assert "top_k" in response.get_json()["error"]

    @pytest.mark.parametrize(("endpoint", "field"), [
        ("/upload", "files"), ("/predict", "image"), ("/predict_from_dir", None),
    ])
    def test_oversized_request_returns_json_413(self, client, monkeypatch, endpoint, field):
        monkeypatch.setitem(service.app.config, "MAX_CONTENT_LENGTH", 64)
        if field is None:
            response = client.post(endpoint, json={"files": ["cat.png"] * 10})
        else:
            response = client.post(endpoint, data={field: (io.BytesIO(_png_bytes()), "cat.png")})
        assert response.status_code == 413
        assert response.get_json()["status"] == "error"


class TestUpload:
    def test_upload_paths_are_unique_and_list_nested_images(self, client, upload_dir):
        first = _png_bytes(1)
        second = _png_bytes(2)
        original = client.post("/upload", data={"files": (io.BytesIO(first), "cat.png")})
        newer = client.post("/upload", data={"files": (io.BytesIO(second), "cat.png")})
        archive = client.post("/upload", data={
            "files": (_zip_bytes(("album/cat.png", second)), "album.zip"),
        })
        original_path, newer_path, nested_path = (
            Path(response.get_json()["files"][0]) for response in (original, newer, archive)
        )
        assert len({original_path, newer_path, nested_path}) == 3
        assert original_path.read_bytes() == first
        assert newer_path.read_bytes() == nested_path.read_bytes() == second
        assert nested_path.parent.name == "album"
        listed = client.get("/uploaded_files").get_json()["files"]
        paths = {entry["path"] for entry in listed}
        assert paths == {str(original_path), str(newer_path), str(nested_path)}
        inferred = client.post("/predict_from_dir", json={
            "model_name": "synth", "top_k": 1, "files": sorted(paths),
        })
        assert inferred.status_code == 200
        body = inferred.get_json()
        assert body["total"] == 3
        assert [row["filename"] for row in body["results"]] == ["cat.png"] * 3
        file_ids = [Path(path).relative_to(upload_dir.resolve()).as_posix()
                    for path in sorted(paths)]
        assert [row["file_id"] for row in body["results"]] == file_ids
        csv_response = client.get(body["csv_url"])
        assert csv_response.status_code == 200
        rows = csv.DictReader(io.StringIO(csv_response.get_data(as_text=True)))
        assert [row["filename"] for row in rows] == file_ids

    def test_sanitized_name_retains_image_extension(self, client, upload_dir):
        response = client.post("/upload", data={"files": (io.BytesIO(_png_bytes()), "猫.png")})
        saved, = response.get_json()["files"]
        assert Path(saved).suffix == ".png"
        assert client.get("/uploaded_files").get_json()["files"][0]["path"] == saved

    def test_individual_upload_failure_preserves_successful_paths(self, client, upload_dir):
        long_name = "a" * 300 + ".png"
        response = client.post("/upload", data={"files": [
            (io.BytesIO(_png_bytes(1)), "first.png"),
            (io.BytesIO(_png_bytes(2)), long_name),
            (io.BytesIO(_png_bytes(3)), "last.png"),
        ]})
        assert response.status_code == 200
        body = response.get_json()
        assert body["status"] == "success"
        assert body["skipped"] == [long_name]
        assert [Path(path).name for path in body["files"]] == ["first.png", "last.png"]
        listed = client.get("/uploaded_files").get_json()["files"]
        assert {entry["path"] for entry in listed} == set(body["files"])
        assert all(service.UPLOAD_DIRECTORY_NAME.fullmatch(path.name)
                   for path in upload_dir.iterdir())

    def test_listing_skips_staging_and_publication_holds_storage_lock(
        self, client, upload_dir, monkeypatch,
    ):
        staging = upload_dir / ".upload-in-progress"
        staged_images = staging / "images"
        staged_images.mkdir(parents=True)
        (staged_images / "hidden.png").write_bytes(_png_bytes())
        resolve_upload_path = service.resolve_upload_path
        rename = Path.rename

        def resolve_published_path(path, root):
            assert not path.is_relative_to(staging)
            return resolve_upload_path(path, root)

        def rename_published_images(path, target):
            if path.parent.name.startswith(service.UPLOAD_STAGING_PREFIX):
                assert service.STORAGE_LOCK.locked()
            return rename(path, target)

        monkeypatch.setattr(service, "resolve_upload_path", resolve_published_path)
        monkeypatch.setattr(Path, "rename", rename_published_images)
        assert client.get("/uploaded_files").get_json()["files"] == []

        upload = client.post("/upload", data={"files": (io.BytesIO(_png_bytes()), "cat.png")})
        assert upload.status_code == 200
        saved, = upload.get_json()["files"]
        listed = client.get("/uploaded_files").get_json()["files"]
        assert [entry["path"] for entry in listed] == [saved]
        assert staged_images.is_dir()

    @pytest.mark.parametrize("limit", ["MAX_ZIP_MEMBERS", "MAX_ZIP_CONTENT_SIZE"])
    def test_zip_quota_on_upload_and_inference(self, client, upload_dir, monkeypatch, limit):
        monkeypatch.setattr(service, limit, 1)
        images = [("one.png", _png_bytes(1)), ("two.png", _png_bytes(2))]
        upload = client.post("/upload", data={"files": (_zip_bytes(*images), "album.zip")})
        assert upload.status_code == 200
        assert upload.get_json()["skipped"] == ["album.zip"]
        assert list(upload_dir.iterdir()) == []

        predict = client.post("/predict", data={
            "zip": (_zip_bytes(*images), "album.zip"), "model": "synth",
        })
        assert predict.status_code == 400
        assert "ZIP" in predict.get_json()["error"]


class TestPredictFromDir:
    def test_path_confinement(self, client, tmp_path):
        # write one file inside the upload dir and one outside it
        inside = service.UPLOAD_DIR / "inside_test.png"
        inside.write_bytes(_png_bytes(5))
        outside = tmp_path / "outside.png"
        outside.write_bytes(_png_bytes(6))
        try:
            r = client.post("/predict_from_dir", json={
                "model_name": "synth",
                "files": [str(inside), str(outside)],
            })
            assert r.status_code == 200
            body = r.get_json()
            assert body["total"] == 1
            assert body["results"][0]["filename"] == "inside_test.png"
            assert body["failed"][0]["path"] == str(outside)
        finally:
            inside.unlink(missing_ok=True)

    def test_all_paths_outside_rejected(self, client, tmp_path):
        outside = tmp_path / "x.png"
        outside.write_bytes(_png_bytes(7))
        r = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": [str(outside)],
        })
        assert r.status_code == 400
        assert "rejected" in r.get_json()["error"]
        assert r.get_json()["details"][0]["path"] == str(outside)

    def test_links_outside_upload_directory_are_rejected(self, client, upload_dir, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        outside_image = outside / "outside.png"
        outside_image.write_bytes(_png_bytes())
        inside = upload_dir / "inside.png"
        inside.write_bytes(_png_bytes(1))
        linked_file = upload_dir / "linked.png"
        linked_dir = upload_dir / "linked_dir"
        _make_symlink(linked_file, outside_image)
        _make_symlink(linked_dir, outside, directory=True)

        listed = client.get("/uploaded_files").get_json()["files"]
        assert [entry["path"] for entry in listed] == [str(inside)]
        rejected_paths = [str(linked_file), str(linked_dir / outside_image.name)]
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": [str(inside), *rejected_paths],
        })
        assert response.status_code == 200
        body = response.get_json()
        assert [row["filename"] for row in body["results"]] == [inside.name]
        assert [row["path"] for row in body["failed"]] == rejected_paths

    def test_missing_and_unsupported_paths_reported(self, client, upload_dir):
        good = upload_dir / "cat.png"
        missing = upload_dir / "missing.png"
        unsupported = upload_dir / "notes.txt"
        good.write_bytes(_png_bytes())
        unsupported.write_text("notes", encoding="utf-8")
        rejected_paths = [str(missing), str(unsupported)]
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": [str(good), *rejected_paths],
        })
        assert response.status_code == 200
        body = response.get_json()
        assert body["total"] == 1
        assert [(item["file_id"], item["error"]) for item in body["failed"]] == [
            ("missing.png", "File not found"), ("notes.txt", "Unsupported file type"),
        ]
        no_results = client.post("/predict_from_dir", json={"files": rejected_paths})
        assert no_results.status_code == 400
        assert no_results.get_json()["details"] == body["failed"]

    def test_empty_body(self, client):
        r = client.post("/predict_from_dir", json={})
        assert r.status_code == 400

    @pytest.mark.parametrize("body", [[], ["cat.png"], "cat.png"])
    def test_non_object_body(self, client, body):
        r = client.post("/predict_from_dir", json=body)
        assert r.status_code == 400
        assert r.get_json()["error"] == "Expected a JSON object"


class TestZipSlipProtection:
    def test_malicious_zip_entry_rejected(self, client):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../../evil.png", _png_bytes(8))
        r = client.post("/upload", data={
            "files": (io.BytesIO(buf.getvalue()), "attack.zip", "application/zip"),
        })
        assert r.status_code == 200  # upload succeeds but extraction failed
        body = r.get_json()
        assert body["skipped"] == ["attack.zip"]

    @pytest.mark.parametrize(("name", "message"), [
        pytest.param("d/" * 1100 + "cat.png", "path exceeds", id="deep-path"),
        ("NUL.png", "reserved Windows device name"),
        ("album/CON/cat.jpg", "reserved Windows device name"),
        ("album/COM¹ .png", "reserved Windows device name"),
        ("album\\LPT2\\cat.jpeg", "reserved Windows device name"),
    ])
    def test_invalid_zip_components_rejected_before_extraction(
        self, client, upload_dir, name, message,
    ):
        images = [("valid.png", _png_bytes()), (name, _png_bytes(1))]
        upload = client.post("/upload", data={"files": (_zip_bytes(*images), "invalid.zip")})
        assert upload.status_code == 200
        assert upload.get_json()["skipped"] == ["invalid.zip"]
        assert upload.get_json()["files"] == []
        assert list(upload_dir.iterdir()) == []

        predict = client.post("/predict", data={
            "zip": (_zip_bytes(*images), "invalid.zip"), "model": "synth",
        })
        assert predict.status_code == 400
        assert message in predict.get_json()["error"]

    def test_zip_component_limit_includes_filename(self, client, upload_dir, monkeypatch):
        monkeypatch.setattr(service, "MAX_ZIP_PATH_COMPONENTS", 3)
        upload = client.post("/upload", data={
            "files": (_zip_bytes(("a/b/cat.png", _png_bytes())), "album.zip"),
        })
        assert upload.status_code == 200
        saved, = upload.get_json()["files"]
        assert Path(saved).relative_to(upload_dir).parts[1:] == ("a", "b", "cat.png")


class TestStorageConfinement:
    @pytest.mark.parametrize("linked_name", [
        "storage", "cifar10_inference_uploads", "cifar10_inference_results", "ancestor",
    ])
    def test_startup_rejects_linked_storage_directories(self, tmp_path, linked_name):
        outside = tmp_path / "outside"
        outside.mkdir()
        storage = tmp_path / "storage"
        if linked_name == "storage":
            _make_symlink(storage, outside, directory=True)
        elif linked_name == "ancestor":
            linked_parent = tmp_path / "linked_parent"
            _make_symlink(linked_parent, outside, directory=True)
            storage = linked_parent / "storage"
        else:
            storage.mkdir()
            _make_symlink(storage / linked_name, outside, directory=True)

        result = subprocess.run(
            [sys.executable, "-c", "import app"],
            cwd=Path(__file__).parent,
            env={**os.environ, "INFERENCE_STORAGE_DIR": str(storage)},
            capture_output=True,
            text=True,
        )
        assert result.returncode != 0
        assert "Unsafe storage directory" in result.stderr
        assert list(outside.iterdir()) == []

    @pytest.mark.skipif(os.name != "posix", reason="POSIX storage permissions")
    def test_storage_directories_have_controlled_write_access(self, tmp_path):
        private = service.storage_directory(tmp_path / "private", create=True)
        assert private.stat().st_mode & 0o077 == 0

        shared = tmp_path / "shared"
        shared.mkdir()
        shared.chmod(0o777)
        with pytest.raises(PermissionError, match="Unsafe storage directory"):
            service.storage_directory(shared, create=True)
        with pytest.raises(PermissionError, match="unsafe ancestor"):
            service.storage_directory(shared / "nested" / "storage", create=True)
        assert not (shared / "nested").exists()
        existing = shared / "existing"
        existing.mkdir(mode=0o700)
        with pytest.raises(PermissionError, match="unsafe ancestor"):
            service.storage_directory(existing)

        shared.chmod(0o1777)
        assert service.storage_directory(shared, allow_sticky=True) == shared
        assert service.storage_directory(existing) == existing
        nested = service.storage_directory(shared / "nested" / "storage", create=True)
        assert nested.parent.stat().st_mode & 0o077 == 0
        assert nested.stat().st_mode & 0o077 == 0
        with pytest.raises(PermissionError, match="Unsafe storage directory"):
            service.storage_directory(shared)

    @pytest.mark.skipif(os.name != "posix" or not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
    @pytest.mark.parametrize("endpoint", ["predict_from_dir", "download"])
    def test_stored_file_descriptor_rejects_fifo_replacement(
        self, client, upload_dir, tmp_path, monkeypatch, endpoint,
    ):
        if endpoint == "predict_from_dir":
            path = upload_dir / "cat.png"
            path.write_bytes(_png_bytes())
        else:
            result_dir = tmp_path / "results"
            result_dir.mkdir()
            monkeypatch.setattr(service, "RESULT_DIR", result_dir)
            path = result_dir / "results_20000101_000000_abcdef.csv"
            path.write_text("filename,class,confidence,rank\n", encoding="utf-8")

        original_open = os.open
        replaced = False

        def open_replacement(target, flags, mode=0o777, *, dir_fd=None):
            nonlocal replaced
            if Path(os.fsdecode(target)).name == path.name and not replaced:
                assert flags & os.O_NONBLOCK
                path.unlink()
                os.mkfifo(path)
                replaced = True
            return original_open(target, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(os, "open", open_replacement)
        if endpoint == "predict_from_dir":
            response = client.post("/predict_from_dir", json={
                "model_name": "synth", "files": [str(path)],
            })
            assert response.status_code == 400
            assert "regular file" in response.get_json()["details"][0]["error"]
        else:
            assert client.get(f"/download/{path.name}").status_code == 404
        assert replaced

    def test_routes_reject_linked_upload_root(self, client, tmp_path, monkeypatch):
        outside = tmp_path / "outside"
        outside.mkdir()
        outside_image = outside / "outside.png"
        outside_image.write_bytes(_png_bytes())
        linked = tmp_path / "uploads"
        _make_symlink(linked, outside, directory=True)
        monkeypatch.setattr(service, "UPLOAD_DIR", linked)

        upload = client.post("/upload", data={"files": (io.BytesIO(_png_bytes()), "new.png")})
        assert upload.status_code == 500
        assert client.get("/uploaded_files").status_code == 500
        prediction = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": [str(linked / outside_image.name)],
        })
        assert prediction.status_code == 500
        assert list(outside.iterdir()) == [outside_image]

    def test_download_requires_generated_filename_and_regular_file(
        self, client, tmp_path, monkeypatch,
    ):
        result_dir = tmp_path / "results"
        result_dir.mkdir()
        monkeypatch.setattr(service, "RESULT_DIR", result_dir)
        valid_name = "results_20000101_000000_abcdef.csv"
        (result_dir / valid_name).write_bytes(b"filename,class,confidence,rank\n")
        (result_dir / "unrelated.csv").touch()
        nested = result_dir / "nested"
        nested.mkdir()
        (nested / valid_name).touch()

        response = client.get(f"/download/{valid_name}")
        assert response.status_code == 200
        assert response.get_data(as_text=True) == "filename,class,confidence,rank\n"
        etag = response.headers["ETag"]
        response.close()
        partial = client.get(f"/download/{valid_name}", headers={"Range": "bytes=0-7"})
        assert partial.status_code == 206
        assert partial.get_data() == b"filename"
        partial.close()
        cached = client.get(f"/download/{valid_name}", headers={"If-None-Match": etag})
        assert cached.status_code == 304
        cached.close()
        for filename in ("unrelated.csv", f"nested/{valid_name}"):
            assert client.get(f"/download/{filename}").status_code == 404

    def test_download_rejects_symlinked_result(self, client, tmp_path, monkeypatch):
        result_dir = tmp_path / "results"
        result_dir.mkdir()
        monkeypatch.setattr(service, "RESULT_DIR", result_dir)
        outside = tmp_path / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        link_name = "results_20000101_000000_123456.csv"
        _make_symlink(result_dir / link_name, outside)

        assert client.get(f"/download/{link_name}").status_code == 404
        assert outside.read_text(encoding="utf-8") == "outside"

    def test_routes_reject_linked_result_root(self, client, tmp_path, monkeypatch):
        outside = tmp_path / "outside"
        outside.mkdir()
        name = "results_20000101_000000_abcdef.csv"
        sentinel = outside / name
        sentinel.write_text("outside", encoding="utf-8")
        linked = tmp_path / "results"
        _make_symlink(linked, outside, directory=True)
        monkeypatch.setattr(service, "RESULT_DIR", linked)

        assert client.get(f"/download/{name}").status_code == 404
        prediction = client.post("/predict", data={
            "image": (io.BytesIO(_png_bytes()), "img.png"), "model": "synth",
        })
        assert prediction.status_code == 500
        assert list(outside.iterdir()) == [sentinel]
        assert sentinel.read_text(encoding="utf-8") == "outside"


class TestStorageRetention:
    @pytest.mark.parametrize(("model_name", "status"), [("missing", 400), ("synth", 500)])
    def test_failed_request_does_not_renew_upload(
        self, client, upload_dir, monkeypatch, model_name, status,
    ):
        upload = client.post("/upload", data={"files": (io.BytesIO(_png_bytes()), "cat.png")})
        path = Path(upload.get_json()["files"][0])
        last_used = time.time() - 60
        os.utime(path.parent, (last_used, last_used))
        original_mtime = path.parent.stat().st_mtime_ns

        def fail_csv_write(_):
            raise OSError("CSV storage unavailable")

        monkeypatch.setattr(service, "save_results_to_csv", fail_csv_write)
        response = client.post("/predict_from_dir", json={
            "model_name": model_name, "files": [str(path)],
        })
        assert response.status_code == status
        assert path.parent.stat().st_mtime_ns == original_mtime

    def test_partial_success_renews_only_uploads_with_results(self, client, upload_dir):
        archive = _zip_bytes(("album/cat.png", _png_bytes()), ("album/unreadable.png", b"invalid"))
        upload = client.post("/upload", data={"files": [
            (archive, "album.zip"), (io.BytesIO(b"invalid"), "other.png"),
        ]})
        good, sibling, bad = map(Path, upload.get_json()["files"])
        successful_upload, failed_upload = good.parent.parent, bad.parent
        last_used = time.time() - 60
        for directory in (successful_upload, failed_upload):
            os.utime(directory, (last_used, last_used))
        successful_mtime = successful_upload.stat().st_mtime_ns
        failed_mtime = failed_upload.stat().st_mtime_ns

        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": [str(path) for path in (good, sibling, bad)],
        })
        assert response.status_code == 200
        body = response.get_json()
        assert [row["filename"] for row in body["results"]] == ["cat.png"]
        assert [row["filename"] for row in body["failed"]] == ["unreadable.png", "other.png"]
        assert successful_upload.stat().st_mtime_ns > successful_mtime
        assert failed_upload.stat().st_mtime_ns == failed_mtime

    def test_cleanup_waits_for_active_requests(self, client, upload_dir, monkeypatch):
        upload = client.post("/upload", data={"files": (io.BytesIO(_png_bytes()), "cat.png")})
        path = Path(upload.get_json()["files"][0])
        expiration = path.parent.stat().st_mtime + service.STORAGE_RETENTION_SECONDS
        run_batched = service.run_batched

        def infer_during_cleanup(model_name, payloads, top_k, backend=None):
            if model_name == "outer-missing":
                other_client = service.app.test_client()
                other = other_client.post("/predict_from_dir", json={
                    "model_name": "inner-missing", "files": [str(path)],
                })
                assert other.status_code == 400
                monkeypatch.setattr(service, "time", lambda: expiration + 60)
                monkeypatch.setattr(service, "_next_storage_cleanup_at", float("-inf"))
                listed = other_client.get("/uploaded_files").get_json()["files"]
                assert [entry["path"] for entry in listed] == [str(path)]
            return run_batched(model_name, payloads, top_k, backend=backend)

        monkeypatch.setattr(service, "run_batched", infer_during_cleanup)
        response = client.post("/predict_from_dir", json={
            "model_name": "outer-missing", "files": [str(path)],
        })
        assert response.status_code == 400
        monkeypatch.setattr(service, "_next_storage_cleanup_at", float("-inf"))
        assert client.get("/uploaded_files").get_json()["files"] == []
        assert not path.parent.exists()

    def test_cleanup_handles_recursive_traversal_limit(
        self, client, upload_dir, tmp_path, monkeypatch,
    ):
        upload = upload_dir / ("a" * 32)
        nested = upload / "a" / "b"
        nested.mkdir(parents=True)
        (nested / "cat.png").write_bytes(_png_bytes())
        outside = tmp_path / "outside"
        outside.mkdir()
        sentinel = outside / "cat.png"
        sentinel.write_bytes(_png_bytes(1))
        _make_symlink(nested / "linked", outside, directory=True)

        expired_at = time.time() - service.STORAGE_RETENTION_SECONDS - 60
        os.utime(upload, (expired_at, expired_at))
        rmtree = service.shutil.rmtree
        reached_limit = False

        def remove_with_limit(path, *args, **kwargs):
            nonlocal reached_limit
            if path == upload and not reached_limit:
                reached_limit = True
                raise RecursionError("recursive traversal limit")
            return rmtree(path, *args, **kwargs)

        monkeypatch.setattr(service.shutil, "rmtree", remove_with_limit)
        monkeypatch.setattr(service, "_next_storage_cleanup_at", float("-inf"))
        response = client.get("/uploaded_files")
        assert response.status_code == 200
        assert response.get_json()["files"] == []
        assert reached_limit
        assert not upload.exists()
        assert sentinel.is_file()

    def test_removes_expired_uploads_and_csvs(self, client, upload_dir, tmp_path, monkeypatch):
        result_dir = tmp_path / "results"
        result_dir.mkdir()
        monkeypatch.setattr(service, "RESULT_DIR", result_dir)

        expired_upload, fresh_upload = [
            Path(client.post("/upload", data={
                "files": (io.BytesIO(_png_bytes()), filename),
            }).get_json()["files"][0])
            for filename in ("expired.png", "fresh.png")
        ]
        csv_urls = [
            client.post("/predict_from_dir", json={
                "model_name": "synth", "files": [str(path)],
            }).get_json()["csv_url"]
            for path in (expired_upload, fresh_upload)
        ]
        expired_csv = result_dir / csv_urls[0].rsplit("/", 1)[1]
        csv_prefix = expired_csv.stem.rsplit("_", 1)[0]
        legacy_csv = result_dir / f"{csv_prefix}_abcdef.csv"
        legacy_csv.touch()
        unrelated = result_dir / "keep.csv"
        unrelated.touch()
        staging = upload_dir / ".upload-in-progress"
        staging.mkdir()
        expired_at = time.time() - service.STORAGE_RETENTION_SECONDS - 60
        for path in (expired_upload.parent, expired_csv, legacy_csv, unrelated, staging):
            os.utime(path, (expired_at, expired_at))
        monkeypatch.setattr(service, "_next_storage_cleanup_at", float("-inf"))

        listed = client.get("/uploaded_files").get_json()["files"]
        assert [entry["path"] for entry in listed] == [str(fresh_upload)]
        assert not expired_upload.parent.exists()
        assert not legacy_csv.exists()
        assert unrelated.is_file() and staging.is_dir()
        assert client.get(csv_urls[0]).status_code == 404
        assert client.get(csv_urls[1]).status_code == 200
        last_used = time.time() - 60
        os.utime(fresh_upload.parent, (last_used, last_used))
        response = client.post("/predict_from_dir", json={
            "model_name": "synth", "files": [str(fresh_upload)],
        })
        assert response.status_code == 200
        assert fresh_upload.parent.stat().st_mtime > last_used


class TestBackendContract:
    @pytest.mark.parametrize(("backend_name", "valid_marker", "invalid_marker"), [
        ("onnx", "model.onnx", "model.onnx/saved_model.pb"),
        ("tf", "saved_model/saved_model.pb", "saved_model"),
        ("tflite", "model.tflite", "model.tflite/saved_model.pb"),
    ])
    def test_model_registry_requires_backend_format(
        self, tmp_path, monkeypatch, backend_name, valid_marker, invalid_marker,
    ):
        for model, marker in [("cnn", valid_marker), ("resnet", invalid_marker)]:
            path = tmp_path / model / marker
            path.parent.mkdir(parents=True)
            path.touch()
        monkeypatch.setattr(backends, "ARTIFACTS_DIR", tmp_path)

        backend = backends.get_backend(backend_name)
        assert backend.available_models() == ["cnn"]
        with pytest.raises(FileNotFoundError):
            backend.load("resnet")

    def test_model_registry_filters_unknown_ids(self, tmp_path, monkeypatch):
        installed = tmp_path / "cnn"
        installed.mkdir(parents=True)
        (installed / "model.onnx").touch()
        renamed = tmp_path / "renamed-cnn"
        renamed.mkdir()
        (renamed / "model.onnx").touch()
        monkeypatch.setattr(backends, "ARTIFACTS_DIR", tmp_path)
        backend = OrtBackend()
        assert backend.available_models() == ["cnn"]
        with pytest.raises(FileNotFoundError):
            backend.load("renamed-cnn")

    def test_model_registry_filters_links_outside_artifacts(self, tmp_path, monkeypatch):
        artifacts = tmp_path / "artifacts"
        installed = artifacts / "cnn"
        installed.mkdir(parents=True)
        (installed / "model.onnx").touch()
        shared = tmp_path / "shared"
        shared.mkdir()
        (shared / "model.onnx").touch()
        _make_symlink(artifacts / "resnet", shared, directory=True)

        monkeypatch.setattr(backends, "ARTIFACTS_DIR", artifacts)
        backend = OrtBackend()
        assert backend.available_models() == ["cnn"]
        with pytest.raises(FileNotFoundError):
            backend.load("resnet")

    def test_ort_backend_rejects_non_nhwc(self, tmp_path, monkeypatch):
        # a model whose input is (N, 3, 4, 4) violates the NHWC contract
        monkeypatch.setattr(backends, "ARTIFACTS_DIR", tmp_path)
        model_dir = tmp_path / "cnn"
        model_dir.mkdir()
        model_path = model_dir / "model.onnx"
        _build_synthetic_onnx(model_path, seed=1)
        m = onnx.load(str(model_path))
        m.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 3
        m.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 4
        m.graph.input[0].type.tensor_type.shape.dim[3].dim_value = 4
        onnx.save(m, str(model_path))
        backend = OrtBackend()
        with pytest.raises(ValueError, match="NHWC"):
            backend.load("cnn")

    def test_tflite_backend_serves_dynamic_batches(self, tmp_path, monkeypatch):
        tf = pytest.importorskip("tensorflow")
        rng = np.random.default_rng(3)
        weights = tf.constant(rng.normal(scale=0.1, size=(48, 10)).astype(np.float32))
        bias = tf.constant(np.zeros(10, np.float32))

        class Model(tf.Module):
            @tf.function(input_signature=[tf.TensorSpec([None, 4, 4, 3], tf.float32)])
            def infer(self, x):
                flat = tf.reshape(x, [-1, 48])
                return tf.nn.softmax(tf.matmul(flat, weights) + bias)

        module = Model()
        converter = tf.lite.TFLiteConverter.from_concrete_functions(
            [module.infer.get_concrete_function()], module)
        model_dir = tmp_path / "cnn"
        model_dir.mkdir()
        (model_dir / "model.tflite").write_bytes(converter.convert())
        monkeypatch.setattr(backends, "ARTIFACTS_DIR", tmp_path)

        backend = backends.get_backend("tflite")
        assert backend.name == "tflite"
        assert backend.available_models() == ["cnn"]
        assert backend.input_size("cnn") == (4, 4)
        signature = backend.describe("cnn")
        assert list(signature["inputs"].values())[0]["shape"] == [-1, 4, 4, 3]

        batch = rng.random((3, 4, 4, 3), dtype=np.float32)
        output = backend.predict("cnn", batch)
        expected = tf.nn.softmax(
            tf.matmul(tf.reshape(batch, [-1, 48]), weights) + bias).numpy()
        np.testing.assert_allclose(output, expected, atol=1e-5)
        single = backend.predict("cnn", batch[:1])
        assert single.shape == (1, 10)
        np.testing.assert_allclose(single, expected[:1], atol=1e-5)

    def test_no_tensorflow_imported(self):
        # Checked in a subprocess: this test file itself runs in the same
        # interpreter as the train suite when pytest collects both
        # testpaths from the root, and importing the train suite's
        # modules pulls in TensorFlow there.
        code = (
            "import sys, app, backends; "
            "assert 'tensorflow' not in sys.modules, "
            "sorted(m for m in sys.modules if m.startswith('tensorflow'))"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent,
        )
        assert result.returncode == 0, result.stderr  # ONNX path stays TF-free
