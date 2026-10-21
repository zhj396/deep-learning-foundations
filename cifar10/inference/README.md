# Inference Service — One App, Three Backends

Single Flask service for the models exported by [`../train/`](../train/), with a pluggable
**serving backend** selected at startup (`BACKEND`) and switchable per request or in the Web
UI:

| `BACKEND` | Runtime | Model file | Notes |
|-----------|---------|------------|-------|
| `onnx` (default) | ONNX Runtime (CPU-optimized) | `artifacts/<model>/model.onnx` | **Zero TensorFlow import** — deployable to TF-free edge devices |
| `tf` | TensorFlow `saved_model` | `artifacts/<model>/saved_model/` | Native Keras graph, `serving_default` signature |
| `tflite` | TensorFlow Lite (LiteRT) | `artifacts/<model>/model.tflite` | Flatbuffer with dynamic batch; uses `ai_edge_litert` or `tf.lite.Interpreter` |

Each backend loads its own export format from the shared artifacts directory. The available
model IDs are `cnn`, `resnet`, `resnet50`, and `efficientnetb0` for artifacts installed for
the active backend. Each directory name selects the corresponding preprocessing family.

## Model Layout (deployment contract)

```
cifar10/artifacts/
└── <model_name>/
    ├── saved_model/      ← BACKEND=tf
    ├── model.tflite      ← BACKEND=tflite
    ├── model.onnx        ← BACKEND=onnx (NHWC float32, dynamic batch, opset 17)
    └── model.keras / config.json
```

Override the location with `ARTIFACTS_DIR` (default `../artifacts`).

## Model Weights

The lightweight `cnn` ONNX export (`cifar10/artifacts/cnn/model.onnx`, 2.2 MB, opset 17) and
its `config.json` are committed, so the default ONNX backend serves `cnn` out of the box.
The configuration records the resolved Kaggle training parameters.

The ONNX exports for all four models — including `cnn`, ~102 MiB archived — are attached to
the repository's
[latest GitHub release](https://github.com/zhj396/deep-learning-foundations/releases/latest)
as `cifar10-artifacts-onnx.tar.gz` (a `.sha256` checksum is published next to it). Place the
downloaded archive in the repository root and run the extraction command there.

```bash
tar -xzf cifar10-artifacts-onnx.tar.gz -C cifar10/artifacts
```

Each model directory then contains `model.onnx` and `config.json`. The ONNX full-test
accuracies match the [recorded training results](../train/README.md) within ±0.1pp.

To serve `BACKEND=tflite` (`model.tflite`) or `BACKEND=tf` (`saved_model/`), download
`cifar10-artifacts-all.tar.gz` (~642 MiB) and its `.sha256` from the same release to the
repository root. Run the extraction command from that directory.

```bash
tar -xzf cifar10-artifacts-all.tar.gz -C cifar10/artifacts
```

It is self-contained: it contains the same `model.onnx` exports as the ONNX bundle, plus
`model.tflite`, `saved_model/`, `model.keras` and `config.json` for all four models. The
tf/tflite exports can also be regenerated on Kaggle using `cifar10/train/train.py`. On CPU,
the TensorFlow SavedModel backend executes the full TensorFlow graph for the 224×224
backbones, and a single `resnet50` request can exceed the batcher's 30-second timeout. For
CPU demos, prefer `BACKEND=onnx` or `BACKEND=tflite`.

## Install & Run

Run the serving commands from `cifar10/inference`.

```bash
# ONNX backend (no TensorFlow needed)
pip install onnxruntime flask flask-cors "pillow>=9.1" numpy
BACKEND=onnx python app.py            # http://127.0.0.1:5000

# TF backend
pip install tensorflow flask flask-cors "pillow>=9.1" numpy
BACKEND=tf python app.py

# TFLite backend
pip install tensorflow flask flask-cors "pillow>=9.1" numpy
BACKEND=tflite python app.py
# or install ai-edge-litert and run without the full TensorFlow package
```

Environment: `BACKEND` (onnx|tf|tflite, startup default), `HOST`, `PORT`, `ARTIFACTS_DIR`,
`FLASK_DEBUG=1`. The Web UI has a **Backend** selector populated from `/health`; it sends
the chosen `backend` with each `/predict_from_dir` request. API clients can pass
`backend=onnx|tf|tflite` as a form field (`/predict`), JSON field (`/predict_from_dir`), or
query parameter (`/model-info`); omitting it uses the startup `BACKEND`. ONNX inference uses
ONNX Runtime without importing TensorFlow. The `tf` backend and the `tflite` fallback
interpreter import TensorFlow on demand.

`INFERENCE_STORAGE_DIR` sets the parent of `cifar10_inference_uploads` and
`cifar10_inference_results`. Its default is the system temporary directory. The service
requires real directory paths. On POSIX, the upload and result directories must belong to
the service user and permit writes only by that user. Ancestors must be owned by the service
user or the system, and shared-write ancestors must have the sticky bit set. New storage
directories use mode `0700`. The system temporary parent may be a sticky shared directory
such as `/tmp`.

Web UI: http://localhost:5000

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET    | `/` | Web UI (upload → backend/model → predict → CSV) |
| GET    | `/health` | Default/available backends, cached/available models, batcher liveness |
| GET    | `/model-info?model=cnn&backend=onnx` | Input/output signature of the selected backend |
| POST   | `/upload` | Store images/ZIP server-side (field: `files`) |
| GET    | `/uploaded_files` | List stored images, including images in ZIP subdirectories |
| POST   | `/predict` | Inference (fields: `image` or `zip`, `model`, `top_k`, optional `backend`) |
| POST   | `/predict_from_dir` | Inference on uploaded paths (JSON: `model_name`, `top_k`, `files`, optional `backend`) |
| GET    | `/download/<name>` | Download a result CSV |

`top_k` accepts integers from 1 to 10 and defaults to 3. Each upload has a unique directory.
Pass the paths returned by `/upload` or `/uploaded_files` to `/predict_from_dir`.

## curl Examples

```bash
curl http://localhost:5000/health | jq
curl "http://localhost:5000/model-info?model=cnn" | jq

# Single image (backend defaults to BACKEND)
curl -X POST -F "model=cnn" -F "image=@cat.png" -F "top_k=3" \
     http://localhost:5000/predict | jq

# Explicit backend per request
curl -X POST -F "model=cnn" -F "backend=tf" -F "image=@cat.png" \
     http://localhost:5000/predict | jq

# Multiple images in one request (batched into as few backend calls as possible)
curl -X POST -F "model=cnn" -F "image=@0.png" -F "image=@1.png" \
     http://localhost:5000/predict | jq

# ZIP batch
curl -X POST -F "model=cnn" -F "zip=@images.zip" http://localhost:5000/predict | jq

# Web-UI flow: upload, then predict on server-side paths
curl -F "files=@cat.png" http://localhost:5000/upload \
  | jq '{model_name: "cnn", top_k: 3, files: .files}' \
  | curl -H "Content-Type: application/json" --data-binary @- \
      http://localhost:5000/predict_from_dir | jq
```

The `/upload` response includes saved paths under `files` and skipped filenames under
`skipped`. Partial inference results include per-file errors under `failed`. When every
image fails, the error response uses `details`. ZIP inference selects entries with image
extensions.

The service validates each prediction as a vector of 10 finite probabilities in `[0, 1]`
whose sum is within `1e-3` of 1. Invalid prediction vectors produce per-file errors.

Results and file errors for paths inside the upload directory include `file_id`, the
upload-relative path in POSIX form. It distinguishes images that share a filename. The CSV
`filename` column uses `file_id` for stored images and submitted names for direct inference.
It prefixes formula-like values with `./` so spreadsheet imports read them as text.

Uploads become eligible for cleanup 24 hours after upload or the latest successful result
for any image in the upload. CSVs become eligible 24 hours after creation. File requests
check for expired entries at most once per minute. Cleanup skips uploads that are in use.
Refresh in the web UI checks saved paths against the server and removes expired entries from
the browser's list. The upload and inference controls have independent status indicators.
Files selected during an upload remain available for the next submission.

## Dynamic Batching — How It Works

```
request A ─┐                       ┌─ backend call (batch of N)
request B ─┼─► queue ─► worker ────┤   every ~5 ms poll window,
request C ─┘  (mutex)   thread     └─ results routed back via per-item Events
```

- Flask runs `threaded=True`: concurrent requests enqueue `RequestItem`s and block on
  per-item `threading.Event`s; the worker drains up to 32 items per call.
- Each request prepares up to 32 images at a time. It submits them together and collects the
  results before preparing the next batch.
- Each `(backend, model)` pair has its own batcher and caches its own model handle.
- All batches in a request share a 30 s deadline from the first enqueue. Images that reach
  the deadline before processing return timeout errors. The batcher signals each item's
  event on a result, an error, or a timeout, including timeouts during active backend calls.
  The terminal state is assigned once under the queue lock. `/health` reports worker
  liveness.

## Model Input Preprocessing

Pillow resizes decoded RGB pixels with bilinear interpolation, then NumPy casts the resized
pixels to `float32` and applies the model family's normalization. Training casts pixels to
`float32` before resizing with TensorFlow. Inference takes height and width from the model
signature and uses the defaults below for dynamic dimensions.

| Model | Default size | Inference normalization | Training normalization |
|-------|--------------|-------------------------|------------------------|
| `cnn`, `resnet` | 32×32 | `x / 255` | `x / 255` in `train/dataset.py` |
| `resnet50` | 224×224 | RGB→BGR, subtract `[103.939, 116.779, 123.680]` | `resnet50.preprocess_input` (Caffe mode) |
| `efficientnetb0` | 224×224 | Raw `[0, 255]` pixels | `efficientnet.preprocess_input` (pass-through) |

EfficientNet normalization runs inside its exported model graph.

## Security Notes

- ZIP paths are validated before extraction. Each archive is limited to 1,000 entries and
  100 MiB of uncompressed image data. Member paths may contain up to 64 components, and
  Windows device names are rejected in every component. `/upload` reports invalid archives
  in `skipped`. `/predict` returns 400 for invalid archives.
- Standalone upload filenames are sanitized with `secure_filename`.
- `/predict_from_dir` resolves paths inside the upload directory. `/download` accepts result
  CSV filenames that identify regular files in the result directory. Both routes verify the
  opened file descriptor before reading its contents.
- The HTTP request body limit is 100 MiB. Oversized requests return JSON with status 413.
- Debug mode is off by default.
