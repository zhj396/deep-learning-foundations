# CIFAR-10: Multi-Backbone Classification and Local Serving

CIFAR-10 classification with four switchable backbones, a reproducible training pipeline,
and a Flask serving app with pluggable TensorFlow / ONNX Runtime / TFLite backends.

```
┌────────────────────────────┐      ┌─────────────────────────┐      ┌──────────────────────────────┐
│ train/                     │      │ artifacts/<model>/      │      │ inference/                   │
│  CIFAR-10 → tf.data        │────▶│  model.keras            │────▶│  one Flask app, :5000        │
│  4 backbones, MirroredStr. │      │  saved_model/           │      │  BACKEND=tf    → SavedModel  │
│  MixUp/CutMix, 2-phase TL  │      │  model.onnx ────────────┼────▶│  BACKEND=onnx  → ORT (no TF) │
│  → evaluate → export       │      │  model.tflite           │      │  BACKEND=tflite → TFLite     │
└────────────────────────────┘      │  config.json            │      │  + dynamic batching, web UI  │
                                    └─────────────────────────┘      └──────────────────────────────┘
```

## Backbones

| Model | Type | Input | Notes |
|---|---|---|---|
| `cnn` | from scratch | 32×32 | 3× (Conv-BN-ReLU ×2, pool, dropout) + MLP head |
| `resnet` | from scratch | 32×32 | custom 6-block ResNet, GAP head, L2 1e-4 |
| `resnet50` | ImageNet transfer | 224×224 | frozen backbone → fine-tune top 20–30%, BN kept frozen |
| `efficientnetb0` | ImageNet transfer | 224×224 | same two-phase recipe |

## Accuracy

Test accuracy on the official CIFAR-10 test split (10,000 images), best checkpoint by
`val_accuracy`, seed 42. Recorded on Kaggle Tesla T4 ×2 (MirroredStrategy, 2 replicas,
global batch 128):

| Backbone | Recipe | Test Acc |
|---|---|---|
| `cnn` | scratch, 50-epoch cap, flip + MixUp/CutMix | 87.00% |
| `resnet` | scratch, 50-epoch cap, flip + MixUp/CutMix | 88.14% |
| `resnet50` | transfer, frozen backbone (30-epoch cap) + fine-tune top 20% | 94.55% |
| `efficientnetb0` | transfer, frozen backbone (30-epoch cap) + fine-tune top 20% | 94.22% |

The two from-scratch backbones differ by ~1.1pp despite their size gap (0.55M vs 0.73M
parameters): cnn reaches 87.00% (ran all 50 epochs) and resnet 88.14% (early-stopped at 30
epochs). ImageNet transfer reaches ~94.4%, with the fine-tune phase adding +3.6pp (resnet50)
/ +4.4pp (efficientnetb0) in validation accuracy on top of the frozen-backbone phase.
Per-model early stopping, validation results, and the ONNX re-evaluation summary are in
[train/README.md](train/README.md).

## Model Weights

The repository ships the lightweight `cnn` ONNX export (`cifar10/artifacts/cnn/model.onnx`,
2.2 MB) with its `config.json`, so the default ONNX backend runs out of the box. The
configuration records the resolved Kaggle training parameters. From `cifar10/inference`, run
`BACKEND=onnx python app.py` (see Serving below for all backends).

The other models and export formats live outside git. Place the downloaded archives in the
repository root and run the extraction commands from that directory.

- **ONNX, all four models** (`cnn`, `resnet`, `resnet50`, `efficientnetb0`;
  `cifar10-artifacts-onnx.tar.gz`, ~102 MiB): download the archive and its `.sha256` from
  the [latest GitHub release][release] and extract it into `cifar10/artifacts/`:
  `tar -xzf cifar10-artifacts-onnx.tar.gz -C cifar10/artifacts`
- **All export formats** (`model.onnx`, `model.tflite`, `saved_model/`, `model.keras` and
  `config.json` for all four models; `cifar10-artifacts-all.tar.gz`, ~642 MiB): download
  this archive and its `.sha256` from the same release and extract it into
  `cifar10/artifacts/` with `tar -xzf cifar10-artifacts-all.tar.gz -C cifar10/artifacts`.
  The self-contained bundle includes the same `model.onnx` files as the ONNX bundle, plus
  `model.tflite` and `saved_model/` for `BACKEND=tflite` and `BACKEND=tf`, and `model.keras`
  for further training. All formats can also be regenerated on Kaggle using
  `cifar10/train/train.py`. See [`train/README.md`](train/README.md) for full-run results
  and the ONNX re-evaluation summary.

[release]: https://github.com/zhj396/deep-learning-foundations/releases/latest

## Quick Start

### Local environment

Run the setup below from the repository root in your local Python environment. The
`requirements.txt` floors are TensorFlow 2.18 and Keras 3.10 (see Operational Notes). Use
the plain `tensorflow>=2.18` entry for CPU runs on native Windows, Linux, or WSL2. For
CUDA-capable NVIDIA GPUs on Linux/WSL2, replace that entry with
`tensorflow[and-cuda]>=2.18`. TensorFlow runs on CPU when its visible GPU list is empty.

```bash
cd cifar10

# Optional cleanup for a local environment with conflicting TensorFlow distributions
# pip uninstall -y tensorflow tensorflow-gpu tensorflow-cpu keras tf-keras

pip install -r requirements.txt

# Verify package versions and visible GPU devices
python -c "import tensorflow as tf, keras; print(tf.__version__, keras.__version__, tf.config.list_physical_devices('GPU'))"
```

### Kaggle environment

Use a Kaggle runtime with TensorFlow >= 2.18 and retain its preinstalled TensorFlow. Start
from the repository root and check both package versions in a notebook cell.

```python
%cd cifar10
!python -c "import tensorflow as tf, keras; print(tf.__version__, keras.__version__)"
```

If Keras is below 3.10, install the required version before launching training.

```python
!pip install -q "keras>=3.10"
```

Install any missing supporting dependencies from `requirements.txt` individually. Package
installs are session-scoped, so run the required installation cells in each new Kaggle
session. For a single-GPU run, set `CUDA_VISIBLE_DEVICES=0` when launching training.

### Training

The commands below assume `cifar10/` is the working directory. In a Kaggle notebook, use
`%cd` for directory changes and `!python` to launch training.

```bash
# Train (multi-GPU auto-detected via MirroredStrategy)
cd train

# From-scratch backbones (32x32)
python train.py --model-type cnn    --epochs 50 --horizontal-flip --use-mix
python train.py --model-type resnet --epochs 50 --horizontal-flip --use-mix

# Transfer-learning backbones (224x224, two-phase: frozen backbone ->
# fine-tune the last 20% of layers at a lower LR)
python train.py --model-type resnet50       --epochs 30 --fine-epochs 20 --fine-tune-ratio 0.2 --horizontal-flip
python train.py --model-type efficientnetb0 --epochs 30 --fine-epochs 20 --fine-tune-ratio 0.2 --horizontal-flip

# LR schedules (--lr-mode; default is plateau)
#   plateau: ReduceLROnPlateau on val_loss — halve LR after `--patience`
#     stagnant epochs, down to `--min-lr`
#   cosine: SGDR-style cosine decay with warm restarts — `--cosine-restart-epochs`
#     per cycle, each cycle 2x longer, peak LR 0.9x per restart
python train.py --model-type cnn --epochs 50 --horizontal-flip --use-mix \
    --lr-mode cosine --cosine-restart-epochs 10 --init-lr 1e-3 --min-lr 1e-6
python train.py --model-type cnn --epochs 50 --horizontal-flip --use-mix \
    --lr-mode plateau --factor 0.5 --patience 3 --min-lr 1e-6
```

### Serving

By default, training exports to `cifar10/artifacts/<model>/` locally and to
`/kaggle/working/artifacts/<model>/` on Kaggle. Download the Kaggle model directories into
`cifar10/artifacts/` for local serving. Set `ARTIFACTS_DIR` to the parent directory of the
models if your artifacts are stored elsewhere.

From the repository root, enter the inference directory and start the selected backend.

```bash
cd cifar10/inference

# Serve — ONNX Runtime backend (default; no TensorFlow dependency)
BACKEND=onnx python app.py          # http://127.0.0.1:5000

# Serve — TensorFlow SavedModel backend (same app, same artifacts)
BACKEND=tf python app.py

# Serve — TFLite backend (ai_edge_litert when installed, tf.lite.Interpreter otherwise)
BACKEND=tflite python app.py

# Serve from an external artifacts directory
ARTIFACTS_DIR=/path/to/artifacts BACKEND=onnx python app.py
```

Details: [train/README.md](train/README.md) · [inference/README.md](inference/README.md)

## Implementation Notes

- **Reproducibility**: seed 42 + stratified split + deterministic ops; resolved config saved
  next to every exported model.
- **tf.data order**: shuffle raw uint8 *before* resize/normalize; the shuffle buffer holds 3
  KB uint8 images (resized float32 at 224×224 is ~600 KB). Augmentation layers are called
  with explicit `training=True` inside `map()`.
- **MixUp/CutMix**: fully in TF ops (`tf.cond` + stateless gamma-ratio beta sampling) so the
  mix ratio is re-drawn per batch under graph tracing.
- **Transfer learning**: same loss across both phases, fresh callback state per phase,
  unfreeze pattern with BatchNorm kept frozen.
- Training and serving share **model-specific normalization**. CNN and custom ResNet use
  `x / 255`. ResNet50 uses RGB-to-BGR conversion and Caffe mean subtraction. EfficientNetB0
  receives raw `[0, 255]` pixels for in-graph normalization. For the 224×224 transfer
  backbones, training casts pixels to float32 and resizes them with `tf.image.resize`; the
  32×32 from-scratch models use the native pixels without resampling. Inference uses Pillow
  bilinear interpolation on decoded RGB pixels before converting to float32.
- **Serving**: dynamic batching with per-item error handling, timeouts, and liveness in
  `/health`; zip-slip-safe uploads and path confinement.

## Operational Notes

- **Multi-GPU training** requires TensorFlow >= 2.18 and Keras >= 3.10. Keras 3.9 can report
  NaN loss and accuracy under `MirroredStrategy`.
  [keras#21467](https://github.com/keras-team/keras/issues/21467) describes this symptom and
  suggests possible overflow of the mirrored `keras.metrics.Mean` accumulator `total`.
  Metric variables in Keras 3.10 use on-read synchronization.
- **Startup diagnostics** can include cuFFT/cuDNN/cuBLAS duplicate factory registration
  messages in a clean TensorFlow runtime. The MapDataset `use_unbounded_threadpool` warning
  reports an unrecognized NodeDef attribute. `train.py` defaults `TF_CPP_MIN_LOG_LEVEL` to
  `2` before importing TensorFlow, which filters C++ INFO and WARNING messages. Level `3`
  also filters ERROR messages, leaving only FATAL. Diagnostics emitted before Abseil
  logging initialization may still appear.
