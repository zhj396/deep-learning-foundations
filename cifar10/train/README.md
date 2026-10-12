# CIFAR-10 Training — Multi-Backbone Classification (TensorFlow / Keras 3)

Training pipeline for the CIFAR-10 project: data loading, augmentation (incl. MixUp/CutMix),
four switchable backbones, LR scheduling, two-phase transfer learning, multi-GPU training,
and deployment export (.keras / SavedModel / TFLite / **ONNX**).

## Project Structure

```
train/
├── config.py         # Dataclass config: CLI args, YAML/JSON files, seeding
├── dataset.py        # CIFAR-10 loading, stratified split, tf.data pipeline
├── data_aug.py       # Augmentation builder + graph-safe MixUp/CutMix
├── model.py          # CIFARModel factory: cnn / resnet / resnet50 / efficientnetb0
├── callbacks.py      # TrainingMonitor (logger), ModelCheckpoint, EarlyStopping
├── scheduler.py      # Cosine-decay-restarts or ReduceLROnPlateau
├── utils.py          # Training curves + prediction previews (headless, Agg backend)
├── export_onnx.py    # SavedModel -> ONNX (also runnable standalone)
├── train.py          # Entry point: train -> fine-tune -> evaluate -> export
└── README.md
```

Outputs (paths anchored to `cifar10/`, independent of the cwd; on Colab/Kaggle
anchored to `/content` resp. `/kaggle/working`):

```
cifar10/
├── checkpoints/<model>/              # intermediate training files
│   ├── best.keras                    # best checkpoint (by val_accuracy)
│   ├── figures/                      # accuracy.png, loss.png, predictions.png
│   └── logs/train.log                # full training log
└── artifacts/<model>/                # deployment-ready exports
    ├── model.keras                   # native Keras format
    ├── saved_model/                  # TF SavedModel directory
    ├── model.tflite                  # optional TFLite export
    ├── model.onnx                    # optional ONNX export
    └── config.json                   # exact resolved config for reproducibility
```

## Environment

- Python ≥ 3.10
- TensorFlow ≥ 2.18 with Keras ≥ 3.10 (the floors in
  `../requirements.txt`): `pip install -r ../requirements.txt`
- Runs on CPU, single GPU, or multi-GPU (auto-detected); GPU on Linux/WSL2
  needs the `[and-cuda]` extra: `pip install "tensorflow[and-cuda]>=2.18"`
- CI: GitHub Actions (`.github/workflows/ci.yml`) — flake8 + CPU smoke tests
  (`test_smoke.py`, no dataset/weights download) on Python 3.11/3.12, on pushes
  to main and on PRs (plus manual `workflow_dispatch` runs)

## Quick Start

```bash
# CPU-friendly sanity run with one training batch and one validation batch per epoch
python train.py --mode sanity --model-type cnn --epochs 2

# From-scratch models
python train.py --model-type cnn    --epochs 50 --horizontal-flip --use-mix
python train.py --model-type resnet --epochs 50 --horizontal-flip --use-mix

# Transfer learning: frozen backbone first, then fine-tune the last 20% of layers
python train.py --model-type resnet50       --epochs 30 --fine-epochs 20 --fine-tune-ratio 0.2 --horizontal-flip
python train.py --model-type efficientnetb0 --epochs 30 --fine-epochs 20 --fine-tune-ratio 0.2 --horizontal-flip
```

The sanity run evaluates the CIFAR-10 test split and saves a Keras model
and a SavedModel. It also attempts TFLite and ONNX export.

Full CLI reference: `python train.py --help`. Config files also work:
`python train.py --config my_config.yaml`; flags passed alongside
`--config` override the matching file values.

### Data loading (local-first, download fallback)

CIFAR-10 is resolved in this order on every run:

1. `cifar10/data/cifar-10-batches-py/` — the six official batches, verified
   with SHA-256 before loading.
2. `cifar10/data/cifar-10-python.tar.gz` — the official archive, verified
   with SHA-256. The loader copies only the expected batch files out of it.
3. `tf.keras.utils.get_file` checks its cache and downloads the archive if
   needed. The loader stages and verifies the local copy before publishing
   it with an atomic replacement.

If a local cache fails verification, the loader tries the next source.

To seed an offline machine, copy `cifar-10-python.tar.gz` into `cifar10/data/`.
`data/` and `*.tar.gz` are gitignored.

## Key Design Points

### Reproducibility

- The default seed (`42`) controls the stratified train/validation split
  and seeds Python, NumPy, and TensorFlow.
- Seeded runs enable deterministic TensorFlow operations. Use the same
  model configuration and runtime environment to repeat a run.
- The resolved config is saved next to the exported model (`artifacts/<model>/config.json`).

### tf.data pipeline order

`slice uint8 → shuffle → resize → preprocess and augment → batch → mix`.
The shuffle buffer stores each image in its native 3 KiB uint8 representation.

### Augmentation inside tf.data

- Random* layers are called with explicit `training=True` inside `map()`.
- MixUp/CutMix uses `tf.cond` to select the transform. MixUp draws one
  beta mixing weight per batch; CutMix draws an independent weight, cut box
  and partner per image. Seeds come from stateless generators driven by a
  counter, so the mixing pattern changes on every batch and every epoch.
- CNN and custom ResNet pixels are scaled to [0, 1] before augmentation.
  Transfer backbones augment in [0, 255] and apply ImageNet preprocessing
  afterward. Contrast uses the pixel range of each augmentation pipeline.
- CNN and custom ResNet support `--brightness LOW HIGH`. The augmenter samples
  a multiplier from that range for each image and clips the scaled pixels to
  `[0, 1]`. For example, `--brightness 1.1 1.3` increases brightness. A scalar
  `brightness` in a config file specifies a symmetric additive adjustment.
  The transfer backbones skip brightness augmentation.

### Two-phase transfer learning

1. **Phase 1** — backbone `trainable = False`: its BatchNormalization layers normalize
   with the pretrained moving statistics, and those statistics stay unchanged.
   Only the head trains at `init_lr`.
2. **Phase 2** (`--fine-tune-ratio` / `--fine-tune-at`) — unfreeze the top fraction of
   backbone layers at `fine_tune_lr`; **BatchNorm layers stay frozen** everywhere.
   Both phases use the same loss (incl. label smoothing). The exported
   checkpoint has the highest validation accuracy across both phases.

### Multi-GPU (MirroredStrategy)

With 2+ visible GPUs (e.g. Kaggle T4 ×2), training automatically runs under
`tf.distribute.MirroredStrategy`: synchronous data parallelism, variables mirrored
per device, gradients all-reduced each step. `--batch-size` sets the global batch
size across all replicas. CPU and single-GPU runs use the default strategy.

### LR scheduling

| `--lr-mode` | Behavior |
|---|---|
| `plateau` (default) | `ReduceLROnPlateau` on `val_loss` (factor 0.5, patience 3) |
| `cosine` | `CosineDecayRestarts`: cycle = `--cosine-restart-epochs` (default 10), each next cycle 2× longer, peak decays 10%/cycle, floor `min_lr` |

Checkpoint/EarlyStopping monitor `val_accuracy`; ReduceLROnPlateau monitors
`val_loss`.

The cosine schedule uses the training dataset's batch count per epoch.
In `sanity` mode this is one optimizer update per epoch.

## Configuration Parameters (defaults)

| Parameter | Default | Description |
|---|---|---|
| `seed` | 42 | Reproducibility seed (None disables) |
| `val_split_ratio` | 0.2 | Stratified validation split |
| `model_type` | cnn | `cnn` / `resnet` / `resnet50` / `efficientnetb0` |
| `input_shape` | auto | 32×32×3 (cnn/resnet), 224×224×3 (backbones); override with `--input-shape` |
| `batch_size` | 128 | Global batch size |
| `epochs` / `patience` | 30 / 3 | Training length / LR-reduction patience |
| `label_smoothing` | 0.1 | Applied in **both** training phases |
| `lr_mode` / `init_lr` / `min_lr` / `factor` | plateau / 1e-3 / 1e-6 / 0.5 | LR schedule |
| `mode` | full | `sanity` = 1-batch smoke test |
| `fine_epochs` / `fine_tune_lr` | 20 / 1e-5 | Phase-2 length / LR |
| `fine_tune_ratio` / `fine_tune_at` | None | Unfreeze last X% / from layer index |
| `use_mix` | False | MixUp + CutMix (batch level) |
| `augmentation` | None | Dict via `--horizontal-flip`, `--rotation`, ... flags |

Use `--horizontal-flip` to mirror training images. Add `--width-shift 0.1`
and `--height-shift 0.1` for small translations. A shift below 1 in
magnitude is a fraction of the image dimension; 1 or more is pixels.

## Fine-tuning Reference

| Backbone | Layers | Recommended unfreeze | LR |
|---|---|---|---|
| ResNet50 | ~175 | last 20–30% (`--fine-tune-ratio 0.2`) | 1e-5 |
| EfficientNetB0 | ~237 | last 20–25% | 1e-5 |

## ONNX Export

`train.py` attempts ONNX conversion after saving the SavedModel. Run the
exporter directly to convert an existing SavedModel.

```bash
python export_onnx.py --model-type cnn                      # uses ../artifacts/cnn/saved_model
python export_onnx.py --saved-model /path/to/saved_model --output /path/model.onnx
```

I/O contract: NHWC float32, dynamic batch — identical to the SavedModel.
The ONNX graph takes preprocessed input for the model type: `cnn`/`resnet`
pixels in [0, 1]; `efficientnetb0` pixels in [0, 255] (rescaling and
normalization are layers inside the model); `resnet50` with the
`keras.applications.resnet50` caffe-mode preprocessing (BGR channel order,
ImageNet channel means subtracted, on [0, 255]).

## Visualization Outputs

- `checkpoints/<model>/figures/accuracy.png`, `loss.png` — train/val curves (smoothed; raw values in `logs/train.log`)
- `checkpoints/<model>/figures/predictions.png` — first 10 test images with true/pred labels + confidence
