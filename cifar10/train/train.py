# -*- coding: utf-8 -*-
"""
CIFAR-10 Training and Model Export Script

Features:
- tf.data pipeline with augmentation and MixUp/CutMix (see dataset.py)
- Multi-GPU data parallelism via MirroredStrategy (auto-detected, e.g. Kaggle T4 x2)
- Two-phase transfer learning for pretrained backbones:
  phase 1 trains the head with a frozen backbone, phase 2 fine-tunes the top
  fraction of backbone layers (BatchNorm layers stay frozen)
- Saves model.keras, saved_model/, and config.json in <root>/artifacts/<model_type>/
- Attempts TFLite and ONNX conversion

Quick start:
    python train.py --mode sanity --model-type cnn --epochs 2   # pipeline smoke test
    python train.py --model-type cnn --epochs 50 --horizontal-flip --use-mix
"""

import os
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

# TensorFlow environment settings (must be set before importing TF)
os.environ.setdefault("TF_GPU_THREAD_MODE", "gpu_private")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # suppress INFO/WARNING C++ logs

import tensorflow as tf

from callbacks import create_training_callbacks
from config import Config, parse_args
from dataset import CIFARDataLoader
from export_onnx import export_saved_model_to_onnx
from model import CIFARModel
from scheduler import create_optimizer_and_scheduler
from utils import VisualizationUtils

# Layer names of the keras.applications backbones as embedded in the wrapper
# model (used to locate them for fine-tuning).
BACKBONE_LAYER_NAMES = {
    "resnet50": "resnet50",
    "efficientnetb0": "efficientnetb0",
}


def setup_tf_runtime(cfg: Config) -> tf.distribute.Strategy:
    """Configure GPU memory growth and pick a distribution strategy.

    Returns MirroredStrategy when 2+ GPUs are visible (synchronous data
    parallelism: the global batch is split across replicas, gradients are
    all-reduced each step), otherwise the default single-device strategy.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            cfg.logger.info(f"Found {len(gpus)} GPU(s); memory growth enabled")
        except RuntimeError as e:
            # Memory growth must be set before the GPU is initialized
            cfg.logger.warning(f"GPU configuration warning: {e}")
    else:
        cfg.logger.info("No GPU detected, running on CPU")

    if len(gpus) > 1:
        strategy = tf.distribute.MirroredStrategy()
        cfg.logger.info(
            f"MirroredStrategy active: {strategy.num_replicas_in_sync} replicas "
            f"(global batch {cfg.batch_size})"
        )
    else:
        strategy = tf.distribute.get_strategy()

    return strategy


def _make_loss_and_metrics(cfg: Config):
    """Loss/metrics used in BOTH training phases so monitored values stay comparable."""
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing)
    metrics = [tf.keras.metrics.CategoricalAccuracy(name="accuracy")]
    return loss, metrics


def _compile_model(model: tf.keras.Model, cfg: Config, optimizer) -> None:
    """Compile with the shared loss/metrics (identical in both training phases)."""
    loss, metrics = _make_loss_and_metrics(cfg)
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)


def _fine_tune_backbone(model: tf.keras.Model, cfg: Config) -> bool:
    """Unfreeze the configured backbone layers and report whether they have weights.

    Batch normalization layers stay frozen to retain their pretrained
    moving statistics. Input layers carry no weights and stay untrainable.
    """
    backbone_name = BACKBONE_LAYER_NAMES[cfg.model_type.lower()]
    try:
        base_model = model.get_layer(backbone_name)
    except ValueError:
        raise RuntimeError(
            f"Could not locate backbone layer {backbone_name!r} in the model. "
            f"Fine-tuning requires a transfer-learning model_type."
        ) from None

    n_layers = len(base_model.layers)
    if cfg.fine_tune_ratio is not None:
        start_idx = int(n_layers * (1.0 - cfg.fine_tune_ratio))
        start_idx = min(start_idx, n_layers - 1)
    else:
        start_idx = cfg.fine_tune_at

    if not 0 <= start_idx < n_layers:
        raise ValueError(f"fine-tune start index {start_idx} out of range [0, {n_layers})")

    cfg.logger.info(f"Selected {n_layers - start_idx}/{n_layers} backbone layers "
                    f"from index {start_idx}")
    base_model.trainable = True
    frozen_types = (tf.keras.layers.BatchNormalization, tf.keras.layers.InputLayer)
    for i, layer in enumerate(base_model.layers):
        layer.trainable = i >= start_idx and not isinstance(layer, frozen_types)

    trainable_count = sum(bool(layer.trainable_weights) for layer in base_model.layers)
    if not trainable_count:
        base_model.trainable = False
        cfg.logger.warning(
            f"Skipping fine-tuning because backbone layers from index {start_idx} "
            "contain no trainable weights. Select more layers to fine-tune the backbone."
        )
        return False

    cfg.logger.info(f"Backbone unfrozen: {trainable_count} trainable layers "
                    f"(BatchNorm layers kept frozen)")
    return True


def _export_artifacts(best_model: tf.keras.Model, cfg: Config) -> None:
    """Save the Keras model and SavedModel, then attempt TFLite and ONNX conversion.

    The optional conversion steps log their errors independently.
    """
    art_dir = cfg.artifacts_dir / cfg.model_type
    art_dir.mkdir(parents=True, exist_ok=True)
    saved_model_dir = art_dir / "saved_model"

    # 1. Native Keras format (primary artifact)
    keras_path = art_dir / "model.keras"
    best_model.save(keras_path)
    cfg.logger.info(f"Saved .keras model: {keras_path}")

    # 2. TF SavedModel (standard TF serving format)
    # Keras export provides the serving_default signature used by tf2onnx.
    try:
        best_model.export(str(saved_model_dir))
    except AttributeError:
        tf.saved_model.save(best_model, str(saved_model_dir))
    cfg.logger.info(f"Saved SavedModel: {saved_model_dir}")

    # 3. TFLite (edge deployment)
    # Clear the destination and publish the completed conversion atomically.
    tflite_path = art_dir / "model.tflite"
    try:
        tflite_path.unlink(missing_ok=True)
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        tflite_model = converter.convert()
        with TemporaryDirectory(dir=art_dir, prefix=".tflite-") as staging:
            staged_path = Path(staging) / tflite_path.name
            staged_path.write_bytes(tflite_model)
            staged_path.replace(tflite_path)
        cfg.logger.info(f"Saved TFLite model: {tflite_path}")
    except Exception as e:
        cfg.logger.error(f"TFLite export failed (non-fatal): {e}")

    # 4. ONNX (served by ONNX Runtime)
    onnx_path = art_dir / "model.onnx"
    try:
        export_saved_model_to_onnx(saved_model_dir, onnx_path, logger=cfg.logger)
    except Exception as e:
        cfg.logger.error(f"ONNX export failed (non-fatal): {e}. "
                         f"Install tf2onnx or run export_onnx.py manually.")

    # 5. Resolved configuration (reproducibility: exact params next to the model)
    cfg.save(art_dir / "config.json")


def _wants_fine_tune(cfg: Config) -> bool:
    """Return True for full runs with a pretrained backbone and fine-tuning options.

    Log a warning for fine-tuning options supplied to cnn or resnet.
    """
    requested = (
        cfg.fine_tune_at is not None
        or (cfg.fine_tune_ratio is not None and cfg.fine_tune_ratio > 0)
    )
    if not requested:
        return False
    if cfg.model_type.lower() not in BACKBONE_LAYER_NAMES:
        cfg.logger.warning(
            f"Fine-tuning options are ignored for model_type={cfg.model_type!r}: "
            f"only {sorted(BACKBONE_LAYER_NAMES)} have a pretrained backbone."
        )
        return False
    return cfg.mode == "full"


def train(cfg: Config) -> None:
    """Full training pipeline: data -> model -> train -> (fine-tune) -> evaluate -> export."""
    strategy = setup_tf_runtime(cfg)

    # ===============================
    # Data
    # ===============================
    dataset = CIFARDataLoader(cfg, num_replicas=strategy.num_replicas_in_sync)

    train_batches = dataset.train_dataset()
    val_batches = dataset.val_dataset()
    if cfg.mode == "sanity":
        train_batches = train_batches.take(1)
        val_batches = val_batches.take(1)

    steps_per_epoch = len(train_batches)
    if not steps_per_epoch:
        raise ValueError(f"batch_size {cfg.batch_size} exceeds the training split "
                         f"of {len(dataset.x_train)} examples")

    # ===============================
    # Model + optimizer (inside strategy scope so variables are mirrored)
    # ===============================
    with strategy.scope():
        model = CIFARModel(cfg).build()
        optimizer, scheduler_callbacks = create_optimizer_and_scheduler(cfg, steps_per_epoch)
        _compile_model(model, cfg, optimizer)

    model.summary()
    trainable_params = sum(
        tf.size(v).numpy() for v in model.trainable_weights
    )
    cfg.logger.info(f"Trainable parameters: {trainable_params:,}")

    best_model_path = cfg.ckpt_dir / "best.keras"
    callback_list = scheduler_callbacks + create_training_callbacks(cfg, str(best_model_path))

    # ===============================
    # Training (phase 1)
    # ===============================
    if cfg.mode == "sanity":
        cfg.logger.info("=" * 60)
        cfg.logger.info("Running sanity check (1 batch train / 1 batch val per epoch)")
        cfg.logger.info("=" * 60)
    else:
        cfg.logger.info("=" * 60)
        cfg.logger.info("Starting full training")
        cfg.logger.info("=" * 60)

    history = model.fit(
        train_batches,
        validation_data=val_batches,
        epochs=cfg.epochs,
        verbose=0,
        callbacks=callback_list,
    )

    phase_one_best = max(
        (score for score in history.history.get("val_accuracy", ()) if isfinite(score)),
        default=None,
    )
    if phase_one_best is None or not best_model_path.is_file():
        raise RuntimeError(f"Training did not save a checkpoint with finite val_accuracy: "
                           f"{best_model_path}")

    # ===============================
    # Fine-tuning (phase 2, pretrained backbones only)
    # ===============================
    fine_tune = _wants_fine_tune(cfg)
    if fine_tune:
        with strategy.scope():
            model.load_weights(best_model_path)
            fine_tune = _fine_tune_backbone(model, cfg)

    if fine_tune:
        cfg.logger.info("=" * 60)
        cfg.logger.info("Entering fine-tuning phase...")
        cfg.logger.info("=" * 60)

        initial_epoch = len(history.history.get("loss", []))
        total_epochs = initial_epoch + cfg.fine_epochs
        cfg.logger.info(
            f"Fine-tuning from epoch {initial_epoch} to {total_epochs} "
            f"(constant lr={cfg.fine_tune_lr})"
        )

        with strategy.scope():
            _compile_model(model, cfg,
                           tf.keras.optimizers.Adam(learning_rate=cfg.fine_tune_lr))

        # A candidate is saved only after exceeding the phase-one best score.
        with TemporaryDirectory(dir=cfg.ckpt_dir, prefix=".fine-tune-") as staging:
            fine_checkpoint = Path(staging) / "best.keras"
            ft_callback_list = create_training_callbacks(cfg, str(fine_checkpoint), phase_one_best)
            history_fine = model.fit(
                train_batches,
                validation_data=val_batches,
                epochs=total_epochs,
                initial_epoch=initial_epoch,
                verbose=0,
                callbacks=ft_callback_list,
            )
            if fine_checkpoint.is_file():
                fine_checkpoint.replace(best_model_path)

        for metric, values in history_fine.history.items():
            history.history.setdefault(metric, []).extend(values)

        cfg.logger.info("Fine-tuning phase completed")

    # ===============================
    # Load best checkpoint and evaluate on the official test split
    # ===============================
    cfg.logger.info("Loading best checkpoint (by val_accuracy) for final evaluation...")
    best_model = tf.keras.models.load_model(best_model_path)
    test_batches = dataset.test_dataset()
    loss, acc = best_model.evaluate(test_batches, verbose=0)
    cfg.logger.info(f"TEST RESULTS | accuracy: {acc * 100:.2f}% | loss: {loss:.4f}")

    # ===============================
    # Export deployment artifacts
    # ===============================
    _export_artifacts(best_model, cfg)

    # ===============================
    # Visualization
    # ===============================
    VisualizationUtils.plot_training_curves(history, str(cfg.fig_dir), logger=cfg.logger)
    VisualizationUtils.visualize_predictions(
        model=best_model,
        save_path=str(cfg.fig_dir),
        test_dataset=test_batches,
        class_names=cfg.class_names,
        raw_images=dataset.x_test,
        logger=cfg.logger,
    )


if __name__ == "__main__":
    train(parse_args())
