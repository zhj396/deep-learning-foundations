# -*- coding: utf-8 -*-
"""CPU smoke tests with synthetic data and temporary training outputs."""

import hashlib
import io
import json
import logging
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import dataset
from callbacks import create_training_callbacks
from config import Config, ProjectEnv, parse_args
from data_aug import CutMixMixup, DataAugmentation, TrainingAugmentationLayer
from model import CIFARModel
from utils import VisualizationUtils, plt

NUM_CLASSES = 10


@pytest.fixture(autouse=True)
def _throwaway_root(monkeypatch, tmp_path):
    """Store config-generated outputs in a per-test temporary directory."""
    monkeypatch.setattr(ProjectEnv, "_detect_root_dir",
                        lambda *args, **kwargs: tmp_path)


def _build_config(model_type: str):
    cfg = parse_args([])
    cfg.model_type = model_type
    cfg.input_shape = None
    cfg.__post_init__()  # re-resolve the input shape for the new model type
    return cfg


def _forward_check(model, input_shape) -> None:
    probs = model(tf.random.uniform((2, *input_shape)), training=False)
    assert probs.shape == (2, NUM_CLASSES)
    assert np.allclose(tf.reduce_sum(probs, axis=1).numpy(), 1.0, atol=1e-5)


def test_training_config_keeps_devices_configurable(tmp_path):
    config_file = tmp_path / "runtime.json"
    config_file.write_text(json.dumps({"root_dir": str(tmp_path)}), encoding="utf-8")
    probe = """
from train import parse_args
import tensorflow as tf

parse_args()
cpu = tf.config.list_physical_devices("CPU")[0]
tf.config.set_logical_device_configuration(cpu, [tf.config.LogicalDeviceConfiguration()])
"""
    subprocess.run(
        [sys.executable, "-c", probe, "--config", str(config_file), "--use-mix"],
        cwd=Path(__file__).resolve().parent,
        check=True,
    )


def test_cnn_build_and_forward():
    cfg = _build_config("cnn")
    _forward_check(CIFARModel(cfg).build(), tuple(cfg.input_shape))


def test_custom_resnet_build_and_forward():
    cfg = _build_config("resnet")
    _forward_check(CIFARModel(cfg).build(), tuple(cfg.input_shape))


def test_cutmix_mixup_graph_mode():
    augmenter = CutMixMixup(img_size=(32, 32), num_classes=NUM_CLASSES)
    ds = (
        tf.data.Dataset.from_tensor_slices(
            (tf.random.uniform((16, 32, 32, 3)),
             tf.random.uniform((16,), 0, NUM_CLASSES, tf.int32))
        )
        .batch(8, drop_remainder=True)
        .map(augmenter)
    )
    for images, labels in ds.take(2):
        assert images.shape == (8, 32, 32, 3)
        assert labels.shape == (8, NUM_CLASSES)
        # Mixed label probabilities sum to 1 for each image
        assert np.allclose(tf.reduce_sum(labels, axis=1).numpy(), 1.0, atol=1e-5)


def test_lambda_resampled_inside_traced_graph():
    """Check that repeated calls to a traced function draw fresh mixing ratios."""
    augmenter = CutMixMixup(img_size=(32, 32), num_classes=NUM_CLASSES)

    @tf.function
    def draw():
        return augmenter._sample_lambda(1.0)

    lambdas = {round(float(draw()), 6) for _ in range(5)}
    assert len(lambdas) == 5


def test_cifar_cache_recovers_after_interrupted_copy(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    batch_dir = data_dir / dataset.CIFAR10_EXTRACTED_DIR
    batch_dir.mkdir(parents=True)
    local_archive = data_dir / dataset.CIFAR10_ARCHIVE_NAME
    local_archive.write_bytes(b"incomplete archive")

    source = tmp_path / "cached-download.tar.gz"
    digests = {}
    with tarfile.open(source, "w:gz") as tar:
        for label, name in enumerate(dataset.CIFAR10_BATCH_SHA256):
            content = pickle.dumps({"data": np.zeros((1, 3072), np.uint8), "labels": [label]})
            member = tarfile.TarInfo(f"{batch_dir.name}/{name}")
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
            digests[name] = hashlib.sha256(content).hexdigest()
            (batch_dir / name).write_bytes(content)
        tar.addfile(tarfile.TarInfo(f"{batch_dir.name}/readme.txt"))
    (batch_dir / "data_batch_1").write_bytes(b"incomplete batch")

    archive_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(dataset, "CIFAR10_ARCHIVE_SHA256", archive_digest)
    monkeypatch.setattr(dataset, "CIFAR10_BATCH_SHA256", digests)

    def get_file(*, fname, origin, file_hash, hash_algorithm):
        assert fname == local_archive.name and origin == dataset.CIFAR10_URL
        assert file_hash == archive_digest and hash_algorithm == "sha256"
        return str(source)

    def interrupted_copy(source_path, staged_path):
        staged_path.write_bytes(b"interrupted")
        raise OSError("copy interrupted")

    logger = logging.getLogger(__name__)
    monkeypatch.setattr(tf.keras.utils, "get_file", get_file)
    with monkeypatch.context() as temporary:
        temporary.setattr(dataset.shutil, "copyfile", interrupted_copy)
        with pytest.raises(OSError, match="copy interrupted"):
            dataset.load_cifar10(data_dir, logger)
    assert local_archive.read_bytes() == b"incomplete archive"

    (x_train, y_train), (x_test, y_test) = dataset.load_cifar10(data_dir, logger)
    assert x_train.shape == (5, 32, 32, 3) and x_test.shape == (1, 32, 32, 3)
    assert y_train.ravel().tolist() == [0, 1, 2, 3, 4] and y_test.item() == 5
    assert local_archive.read_bytes() == source.read_bytes()
    assert not (batch_dir / "readme.txt").exists()


def test_fine_tune_checkpoint_uses_phase_one_threshold(tmp_path):
    cfg = SimpleNamespace(logger=logging.getLogger(__name__), patience=3)
    candidate = tmp_path / "candidate.keras"
    checkpoint = create_training_callbacks(cfg, str(candidate), initial_value_threshold=0.9)[1]
    checkpoint.set_model(SimpleNamespace(save=lambda path, **kwargs: Path(path).touch()))
    checkpoint.on_epoch_end(0, {"val_accuracy": 0.8})
    assert not candidate.exists()
    checkpoint.on_epoch_end(1, {"val_accuracy": 0.95})
    assert candidate.is_file()


@pytest.mark.parametrize("model_type,augmentation", [
    ("resnet50", {"brightness": (0.8, 1.2)}),
    ("efficientnetb0", {"brightness": (0.8, 1.2), "fill_mode": "reflect"}),
    ("resnet50", {"contrast": 0.2}),
])
def test_transfer_augmentation_preserves_preprocessing(model_type, augmentation):
    loader = dataset.CIFARDataLoader.__new__(dataset.CIFARDataLoader)
    loader.logger = logging.getLogger(__name__)
    loader.cfg = SimpleNamespace(
        model_type=model_type, input_shape=(224, 224, 3), use_augmentation=True,
        augmentation=augmentation, batch_size=2, use_mix=False, num_classes=NUM_CLASSES,
    )
    loader._setup_preprocessing()
    images = np.full((2, 32, 32, 3), 64, dtype=np.uint8)
    labels = np.array([0, 1])
    train_images, _ = next(iter(loader._build_dataset(images, labels, training=True)))
    val_images, _ = next(iter(loader._build_dataset(images, labels, training=False)))
    np.testing.assert_allclose(train_images.numpy(), val_images.numpy(), atol=1e-4)


def test_legacy_augmentation_and_wrapper_serialization():
    generator = ImageDataGenerator(rotation_range=15, width_shift_range=4)
    builder = DataAugmentation(generator, rotation=30)
    for _ in range(2):
        aug = builder.build()
        assert [type(layer).__name__ for layer in aug.layers] == [
            "RandomRotation", "RandomTranslation",
        ]
    assert generator.rotation_range == 15 and not hasattr(generator, "rotation")

    wrapper = TrainingAugmentationLayer(tf.keras.layers.Rescaling(0.5))
    config = tf.keras.utils.serialize_keras_object(wrapper)
    restored = tf.keras.utils.deserialize_keras_object(config)
    inputs = tf.ones((1, 2, 2, 3), dtype=tf.float64)
    scaled = np.full(inputs.shape, 0.5)
    for layer in (wrapper, restored):
        inference = layer(inputs, training=False)
        assert inference.dtype == inputs.dtype
        np.testing.assert_array_equal(inference.numpy(), inputs.numpy())
        np.testing.assert_array_equal(layer(inputs).numpy(), inputs.numpy())
        np.testing.assert_array_equal(layer(inputs, training=True).numpy(), scaled)

    always = TrainingAugmentationLayer(tf.keras.layers.Rescaling(0.5), training_only=False)
    np.testing.assert_array_equal(always(inputs, training=False).numpy(), scaled)


def test_training_only_augmentation_with_traced_training_flag():
    layer = DataAugmentation([tf.keras.layers.Rescaling(0.5)], training_only=True).build()

    @tf.function
    def apply(inputs, training):
        return layer(inputs, training=training)

    inputs = tf.ones((1, 2, 2, 3))
    scaled = np.full(inputs.shape, 0.5)
    np.testing.assert_array_equal(apply(inputs, tf.constant(False)).numpy(), inputs.numpy())
    np.testing.assert_array_equal(apply(inputs, tf.constant(True)).numpy(), scaled)


def test_prediction_preview_handles_integer_columns_and_empty_dataset(tmp_path, monkeypatch):
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    labels = np.array([[3], [7]])
    model = SimpleNamespace(predict=lambda images, verbose: np.eye(NUM_CLASSES)[[3, 7]])
    titles = []

    def capture(fig, path):
        titles.extend(axis.get_title().splitlines()[0] for axis in fig.axes)
        plt.close(fig)

    monkeypatch.setattr(VisualizationUtils, "_save_plot", capture)
    VisualizationUtils.visualize_predictions(model, str(tmp_path), x_test=images, y_test=labels)
    empty = tf.data.Dataset.from_tensor_slices((images, labels)).batch(2).take(0)
    VisualizationUtils.visualize_predictions(model, str(tmp_path), test_dataset=empty)
    assert titles == ["True: 3", "True: 7"]


@pytest.mark.parametrize("low, high", [(1.1, 1.3), (0.9, 1.1), (0.7, 0.9)])
def test_cli_brightness_samples_per_image_multipliers(low, high):
    cfg = parse_args(["--brightness", str(low), str(high)])
    layer = DataAugmentation(cfg.augmentation, training_only=True).build()
    pixels = np.broadcast_to([0.2, 0.4, 0.6], (16, 2, 2, 3)).astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices(pixels)
    ds = ds.map(lambda image: layer(image, training=True)).batch(len(pixels))
    outputs = next(iter(ds)).numpy()
    multipliers = outputs[:, :1, :1, :1] / pixels[:, :1, :1, :1]

    assert np.all(multipliers >= low - 1e-6)
    assert np.all(multipliers <= high + 1e-6)
    assert np.ptp(multipliers) > 0
    np.testing.assert_allclose(outputs, pixels * multipliers, rtol=1e-6)


def test_legacy_brightness_multiplier_round_trip_in_dataset():
    generator = ImageDataGenerator(brightness_range=(1.2, 1.2))
    layer = DataAugmentation(generator, value_range=(0, 255), training_only=True).build()
    config = tf.keras.utils.serialize_keras_object(layer)
    restored = tf.keras.utils.deserialize_keras_object(config)
    image = tf.constant([[[50.0, 100.0, 240.0]]])

    ds = tf.data.Dataset.from_tensors(image).map(lambda x: restored(x, training=True))
    np.testing.assert_allclose(next(iter(ds)).numpy(), [[[60.0, 120.0, 255.0]]], rtol=1e-6)
    np.testing.assert_array_equal(restored(image, training=False).numpy(), image.numpy())


def test_scalar_brightness_keeps_the_additive_layer():
    layer = DataAugmentation({"brightness": 0.2}).build()
    assert isinstance(layer.layers[0], tf.keras.layers.RandomBrightness)


def test_contrast_pair_maps_to_symmetric_multiplier_range():
    pair = DataAugmentation(datagen={"contrast": [0.8, 1.2]}, value_range=(0, 1)).build()
    contrast = pair.layers[0]
    assert contrast.factor == pytest.approx((0.2, 0.2))

    scalar = DataAugmentation(datagen={"contrast": 0.2}, value_range=(0, 1)).build()
    assert scalar.layers[0].factor == pytest.approx((0, 0.2))

    contrast = tf.keras.layers.RandomContrast.from_config({**contrast.get_config(), "seed": 0})
    # These pixels stay within the clipping range at every supported multiplier.
    low_pixel, high_pixel = 0.25, 0.75
    image = tf.constant([[[[low_pixel], [high_pixel]]]])
    images = tf.repeat(image, repeats=256, axis=0)
    adjusted = contrast(images, training=True).numpy()
    multipliers = (adjusted[:, 0, 1, 0] - adjusted[:, 0, 0, 0]) / (high_pixel - low_pixel)
    assert 0.8 - 1e-6 <= multipliers.min() < 1.0
    assert 1.0 < multipliers.max() <= 1.2 + 1e-6


def test_translation_shift_units():
    for value, expected in [(0.1, 0.1), (0.5, 0.5), (2, 2 / 32), (2.0, 2 / 32),
                            (-2.0, -2 / 32)]:
        aug = DataAugmentation(datagen={"width_shift": value}, image_size=(32, 32)).build()
        assert aug.layers[0].width_factor == pytest.approx(expected)


def test_mixup_cutmix_varies_across_dataset_iterations():
    """Compare soft labels across dataset iterations with op determinism enabled."""
    tf.random.set_seed(42)
    tf.config.experimental.enable_op_determinism()
    augmenter = CutMixMixup(img_size=(32, 32), num_classes=NUM_CLASSES)
    images = tf.random.uniform((16, 32, 32, 3))
    labels = tf.range(16, dtype=tf.int32) % NUM_CLASSES
    ds = tf.data.Dataset.from_tensor_slices((images, labels)).batch(8).map(augmenter)

    def epoch_labels():
        return [np.round(mixed_labels.numpy(), decimals=4).tolist() for _, mixed_labels in ds]

    assert epoch_labels() != epoch_labels()


def test_cutmix_uses_per_sample_lambda_and_box():
    augmenter = CutMixMixup(img_size=(32, 32), num_classes=NUM_CLASSES)
    images = tf.random.uniform((8, 32, 32, 3))
    labels = tf.range(8, dtype=tf.int32)
    _, mixed = augmenter._cutmix(images, labels, augmenter._fresh_seed())
    own_class_weight = tf.reduce_sum(
        mixed * tf.gather(tf.eye(NUM_CLASSES, dtype=tf.float32), labels), axis=1)
    assert len({round(float(w), 4) for w in own_class_weight}) > 1


def test_cli_flags_override_config_file(tmp_path):
    config_file = tmp_path / "base.json"
    config_file.write_text(
        '{"epochs": 7, "batch_size": 64, "mode": "snaity", "fine_tune_ratio": 1.2, '
        '"augmentation": {"horizontal_flip": true, "rotation": 10.0}}',
        encoding="utf-8",
    )
    cfg = parse_args([
        "--config", str(config_file), "--epochs", "1", "--mode", "sanity",
        "--fine-tune-ratio", "1", "--rotation", "20", "--use-mix",
    ])
    assert cfg.epochs == 1 and cfg.mode == "sanity"
    assert cfg.fine_tune_ratio == 1.0
    assert cfg.batch_size == 64          # from the file
    assert cfg.use_mix is True           # flag-only field
    assert cfg.augmentation == {"horizontal_flip": True, "rotation": 20.0}
    assert cfg.seed == 42                # untouched default


@pytest.mark.parametrize("remaining", [None, {"horizontal_flip": True}])
def test_zero_cli_flags_disable_file_augmentation(tmp_path, caplog, remaining):
    config_file = tmp_path / "base.json"
    augmentation = {"rotation": 10.0, "width_shift": 0.2, **(remaining or {})}
    config_file.write_text(json.dumps({"augmentation": augmentation}), encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="train"):
        cfg = parse_args([
            "--config", str(config_file), "--rotation", "0", "--width-shift", "0", "--zoom", "0",
        ])

    assert cfg.augmentation == remaining
    assert cfg.use_augmentation == bool(remaining)
    assert "CLI flags overriding the config file: rotation, width_shift" in caplog.messages


def test_empty_config_file_raises_clear_error(tmp_path):
    for name, text in [("empty.yaml", ""), ("null.json", "null")]:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="mapping of Config fields"):
            Config.from_file(path)


@pytest.mark.parametrize("settings, field", [
    ({"mode": "snaity"}, "mode"),
    ({"fine_tune_ratio": 0}, "fine_tune_ratio"),
    ({"fine_tune_ratio": -0.2}, "fine_tune_ratio"),
    ({"fine_tune_ratio": 1.2}, "fine_tune_ratio"),
    ({"fine_tune_ratio": "0.2"}, "fine_tune_ratio"),
    ({"fine_tune_ratio": True}, "fine_tune_ratio"),
    ({"fine_tune_at": -1}, "fine_tune_at"),
    ({"fine_tune_at": "3"}, "fine_tune_at"),
    ({"fine_tune_at": 1.5}, "fine_tune_at"),
    ({"fine_tune_at": True}, "fine_tune_at"),
])
def test_invalid_file_training_settings_fail_before_creating_outputs(tmp_path, settings, field):
    config_file = tmp_path / "settings.json"
    config_file.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        parse_args(["--config", str(config_file)])

    assert list(tmp_path.iterdir()) == [config_file]


@pytest.mark.parametrize("ratio", ["1.2", "nan", "inf"])
def test_invalid_cli_fine_tune_ratio_fails_before_creating_outputs(tmp_path, ratio):
    with pytest.raises(ValueError, match="fine_tune_ratio"):
        parse_args(["--model-type", "resnet50", "--fine-tune-ratio", ratio])

    assert not list(tmp_path.iterdir())


def test_negative_cli_fine_tune_at_fails_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match="fine_tune_at"):
        parse_args(["--model-type", "resnet50", "--fine-tune-at", "-1"])

    assert not list(tmp_path.iterdir())


def test_small_positive_fine_tune_ratio_selects_the_last_layer():
    from train import _fine_tune_backbone

    cfg = Config(model_type="resnet50", fine_tune_ratio=1e-20)
    layers = [SimpleNamespace(trainable=False) for _ in range(2)]
    backbone = SimpleNamespace(layers=layers, trainable=False)
    model = SimpleNamespace(get_layer=lambda name: backbone)

    _fine_tune_backbone(model, cfg)

    assert [layer.trainable for layer in layers] == [False, True]


def test_fine_tune_backbone_excludes_input_and_batch_norm_layers(caplog):
    from train import _fine_tune_backbone

    cfg = Config(model_type="resnet50", fine_tune_ratio=1.0)
    layers = [
        tf.keras.layers.InputLayer(shape=(4,)),
        tf.keras.layers.Dense(2),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dense(2),
    ]
    backbone = SimpleNamespace(layers=layers, trainable=False)
    model = SimpleNamespace(get_layer=lambda name: backbone)

    with caplog.at_level(logging.INFO, logger="train"):
        _fine_tune_backbone(model, cfg)

    assert [layer.trainable for layer in layers] == [False, True, False, True]
    assert "Backbone unfrozen: 2 trainable layers" in caplog.text


def test_fine_tune_request_warns_for_from_scratch_model(caplog):
    from train import _wants_fine_tune

    logger = logging.getLogger("test-fine-tune")
    cfg = SimpleNamespace(model_type="cnn", mode="full", fine_tune_at=None,
                          fine_tune_ratio=0.2, logger=logger)
    with caplog.at_level(logging.WARNING, logger="test-fine-tune"):
        assert _wants_fine_tune(cfg) is False
    assert "ignored" in caplog.text

    cfg.model_type = "resnet50"
    assert _wants_fine_tune(cfg) is True
    cfg.mode = "sanity"
    assert _wants_fine_tune(cfg) is False


def test_training_monitor_reads_lr_from_optimizer():
    from callbacks import TrainingMonitor

    monitor = TrainingMonitor(logging.getLogger("test-monitor"))
    monitor.set_model(SimpleNamespace(
        optimizer=SimpleNamespace(learning_rate=tf.constant(0.001))))
    assert monitor._current_lr({}) == pytest.approx(0.001)
    assert monitor._current_lr({"learning_rate": 0.5}) == 0.5


def test_failed_export_removes_stale_artifacts(tmp_path, monkeypatch):
    import train as train_module

    art_root = tmp_path / "artifacts"
    art_dir = art_root / "cnn"
    art_dir.mkdir(parents=True)
    (art_dir / "model.tflite").write_bytes(b"stale")
    (art_dir / "model.onnx").write_bytes(b"stale")

    class StubModel:
        def save(self, path):
            Path(path).touch()

        def export(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "saved_model.pb").touch()

    def fail(*args, **kwargs):
        raise RuntimeError("conversion unavailable")

    cfg = SimpleNamespace(artifacts_dir=art_root, model_type="cnn",
                          logger=logging.getLogger(__name__), save=lambda path: None)
    monkeypatch.setattr(train_module, "export_saved_model_to_onnx", fail)
    monkeypatch.setattr(train_module.tf.lite.TFLiteConverter, "from_saved_model", fail)

    train_module._export_artifacts(StubModel(), cfg)
    assert not (art_dir / "model.tflite").exists()
    assert not (art_dir / "model.onnx").exists()
    assert (art_dir / "model.keras").is_file()
    assert (art_dir / "saved_model" / "saved_model.pb").is_file()
