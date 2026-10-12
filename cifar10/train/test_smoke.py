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


def test_training_loggers_keep_output_paths_separate(tmp_path):
    first = Config(root_dir=tmp_path / "first")
    second = Config(root_dir=tmp_path / "second")
    same_path = Config(root_dir=first.root_dir)
    first.logger.info("first training run")
    second.logger.info("second training run")

    first_log = (first.log_dir / "train.log").read_text(encoding="utf-8")
    second_log = (second.log_dir / "train.log").read_text(encoding="utf-8")
    assert same_path.logger is first.logger
    assert first_log.count("first training run") == 1
    assert second_log.count("second training run") == 1
    assert "first training run" not in second_log
    assert "second training run" not in first_log


def test_fallback_logger_prints_to_console_once(tmp_path, capsys):
    cfg = Config(root_dir=tmp_path / "run")
    cfg.logger.info("single console line")
    VisualizationUtils.plot_training_curves(
        SimpleNamespace(history={
            "accuracy": [0.5], "val_accuracy": [0.5],
            "loss": [1.0], "val_loss": [1.0],
        }),
        str(tmp_path / "figures"),
    )
    console = capsys.readouterr().out
    assert console.count("single console line") == 1
    assert console.count("Plot saved:") == 2
    log_text = (cfg.log_dir / "train.log").read_text(encoding="utf-8")
    assert "single console line" in log_text
    assert "Plot saved:" not in log_text


def test_training_logger_prints_once_with_root_console_handler(tmp_path, capsys):
    root_logger = logging.getLogger()
    root_handler = logging.StreamHandler(sys.stderr)
    root_logger.addHandler(root_handler)
    try:
        cfg = Config(root_dir=tmp_path / "run")
        cfg.logger.info("single project message")
        logging.getLogger("train").info("single fallback message")

        captured = capsys.readouterr()
        console = captured.out + captured.err
        assert console.count("single project message") == 1
        assert console.count("single fallback message") == 1
        log_text = (cfg.log_dir / "train.log").read_text(encoding="utf-8")
        assert log_text.count("single project message") == 1
        assert "single fallback message" not in log_text
    finally:
        root_logger.removeHandler(root_handler)
        root_handler.close()


def test_cnn_build_and_forward():
    cfg = Config(model_type="cnn")
    _forward_check(CIFARModel(cfg).build(), tuple(cfg.input_shape))


def test_custom_resnet_build_and_forward():
    cfg = Config(model_type="resnet")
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


@pytest.fixture
def cifar_cache_files(tmp_path, monkeypatch):
    keras_home = tmp_path / "keras"
    keras_cache = keras_home / "datasets"
    keras_cache.mkdir(parents=True)
    monkeypatch.setenv("KERAS_HOME", str(keras_home))
    source = tmp_path / "cached-download.tar.gz"
    batches = {}
    batch_dir = dataset.CIFAR10_EXTRACTED_DIR
    with tarfile.open(source, "w:gz") as tar:
        for label, name in enumerate(dataset.CIFAR10_BATCH_SHA256):
            content = pickle.dumps({"data": np.zeros((1, 3072), np.uint8), "labels": [label]})
            member = tarfile.TarInfo(f"{batch_dir}/{name}")
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
            batches[name] = content
        tar.addfile(tarfile.TarInfo(f"{batch_dir}/readme.txt"))
    archive_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(dataset, "CIFAR10_ARCHIVE_SHA256", archive_digest)
    monkeypatch.setattr(dataset, "CIFAR10_BATCH_SHA256", {
        name: hashlib.sha256(content).hexdigest() for name, content in batches.items()
    })
    return source, batches, keras_cache


def test_cifar_cache_recovers_after_interrupted_copy(tmp_path, monkeypatch, cifar_cache_files):
    source, batches, _ = cifar_cache_files
    data_dir = tmp_path / "data"
    batch_dir = data_dir / dataset.CIFAR10_EXTRACTED_DIR
    batch_dir.mkdir(parents=True)
    for name, content in batches.items():
        (batch_dir / name).write_bytes(content)
    (batch_dir / "data_batch_1").write_bytes(b"incomplete batch")
    local_archive = data_dir / dataset.CIFAR10_ARCHIVE_NAME
    local_archive.write_bytes(b"incomplete archive")

    def get_file(*, fname, origin, file_hash, hash_algorithm):
        assert fname == local_archive.name and origin == dataset.CIFAR10_URL
        assert file_hash == dataset.CIFAR10_ARCHIVE_SHA256 and hash_algorithm == "sha256"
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


@pytest.mark.parametrize("valid", [True, False])
def test_cifar_cache_checks_keras_builtin_archive(tmp_path, monkeypatch, cifar_cache_files, valid):
    source, _, keras_cache = cifar_cache_files
    keras_archive = keras_cache / "cifar-10-batches-py-target_archive"
    keras_archive.write_bytes(source.read_bytes() if valid else b"incomplete archive")
    download_requests = []

    def get_file(*, fname, **kwargs):
        download_requests.append(fname)
        return str(source)

    monkeypatch.setattr(tf.keras.utils, "get_file", get_file)
    data_dir = tmp_path / "data"
    (_, y_train), (_, y_test) = dataset.load_cifar10(data_dir, logging.getLogger(__name__))

    assert download_requests == ([] if valid else [dataset.CIFAR10_ARCHIVE_NAME])
    assert y_train.ravel().tolist() == [0, 1, 2, 3, 4] and y_test.item() == 5
    assert (data_dir / dataset.CIFAR10_ARCHIVE_NAME).read_bytes() == source.read_bytes()


@pytest.mark.parametrize("batch_size", [1, 3])
def test_distributed_training_validates_global_batch_size(monkeypatch, batch_size):
    monkeypatch.setattr(dataset, "load_cifar10", lambda *_: pytest.fail("dataset was loaded"))
    with pytest.raises(ValueError, match="positive multiple of the replica count"):
        dataset.CIFARDataLoader(Config(batch_size=batch_size), num_replicas=2)


def test_validation_merges_a_short_replica_tail(monkeypatch):
    images = np.zeros((50, 32, 32, 3), dtype=np.uint8)
    labels = (np.arange(len(images)) % NUM_CLASSES).reshape(-1, 1)
    monkeypatch.setattr(
        dataset, "load_cifar10", lambda *_: ((images, labels), (images[:10], labels[:10])),
    )
    loader = dataset.CIFARDataLoader(Config(batch_size=2, val_split_ratio=0.21), num_replicas=2)

    validation = loader.val_dataset()
    label_batches = [tf.argmax(labels, axis=1).numpy() for _, labels in validation]
    assert [len(batch) for batch in label_batches] == [2, 2, 2, 2, 3]
    np.testing.assert_array_equal(np.concatenate(label_batches), loader.y_val)
    assert loader.val_dataset() is validation


def test_fine_tune_checkpoint_uses_phase_one_threshold(tmp_path):
    cfg = SimpleNamespace(logger=logging.getLogger(__name__), patience=3)
    candidate = tmp_path / "candidate.keras"
    checkpoint = create_training_callbacks(cfg, str(candidate), initial_value_threshold=0.9)[1]
    checkpoint.set_model(SimpleNamespace(save=lambda path, **kwargs: Path(path).touch()))
    checkpoint.on_epoch_end(0, {"val_accuracy": 0.8})
    assert not candidate.exists()
    checkpoint.on_epoch_end(1, {"val_accuracy": 0.95})
    assert candidate.is_file()


def _transfer_loader(model_type: str, augmentation: dict):
    loader = dataset.CIFARDataLoader.__new__(dataset.CIFARDataLoader)
    loader.logger = logging.getLogger(__name__)
    loader.cfg = SimpleNamespace(
        model_type=model_type, input_shape=(224, 224, 3), use_augmentation=True,
        augmentation=augmentation, batch_size=2, use_mix=False, num_classes=NUM_CLASSES,
    )
    loader._setup_preprocessing()
    return loader


def _ramp_batch():
    """Two 32x32 images whose pixels vary across the full uint8 range."""
    ramp = np.linspace(0, 255, 32 * 32, dtype=np.float32).reshape(32, 32).round()
    image = np.stack([ramp, ramp[:, ::-1], ramp.T], axis=-1).astype(np.uint8)
    return np.repeat(image[None], 2, axis=0)


@pytest.mark.parametrize("model_type,augmentation", [
    ("resnet50", {"brightness": (0.8, 1.2)}),
    ("efficientnetb0", {"brightness": (0.8, 1.2), "fill_mode": "reflect"}),
])
def test_transfer_augmentation_preserves_preprocessing(model_type, augmentation):
    loader = _transfer_loader(model_type, augmentation)
    images = _ramp_batch()
    labels = np.array([0, 1])
    train_images, _ = next(iter(loader._build_dataset(images, labels, training=True)))
    val_images, _ = next(iter(loader._build_dataset(images, labels, training=False)))
    np.testing.assert_allclose(train_images.numpy(), val_images.numpy(), atol=1e-4)


def test_transfer_contrast_augments_raw_pixels_before_preprocessing():
    loader = _transfer_loader("resnet50", {"contrast": 0.2})
    images = _ramp_batch()
    labels = np.array([0, 1])
    train_images, _ = next(iter(loader._build_dataset(images, labels, training=True)))
    train_images = train_images.numpy()
    # Contrast stretches and clips raw pixels to [0, 255]; the ImageNet caffe
    # channel means (BGR order) are subtracted afterward.
    means = np.array([103.939, 116.779, 123.68], dtype=np.float32)
    assert np.all(train_images >= -means - 1e-4)
    assert np.all(train_images <= 255.0 - means + 1e-4)
    assert train_images.min() < 0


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


@pytest.mark.parametrize("input_dtype, output_dtype", [
    (tf.float32, tf.float32), (tf.float64, tf.float64), (tf.uint8, tf.float32),
])
def test_training_only_augmentation_with_traced_training_flag(input_dtype, output_dtype):
    layer = DataAugmentation([tf.keras.layers.Rescaling(0.5)], training_only=True).build()

    @tf.function
    def apply(inputs, training):
        return layer(inputs, training=training)

    inputs = tf.fill((1, 2, 2, 3), tf.cast(3, input_dtype))
    unchanged = apply(inputs, tf.constant(False))
    scaled = apply(inputs, tf.constant(True))
    eager_scaled = layer(inputs, training=True)
    assert unchanged.dtype == scaled.dtype == eager_scaled.dtype == output_dtype
    assert layer(inputs, training=False).dtype == input_dtype
    np.testing.assert_array_equal(unchanged.numpy(), inputs.numpy())
    np.testing.assert_array_equal(scaled.numpy(), np.full(inputs.shape, 1.5))
    np.testing.assert_array_equal(eager_scaled.numpy(), scaled.numpy())


def test_prediction_preview_handles_integer_columns_and_empty_dataset(tmp_path, monkeypatch):
    images = np.zeros((2, 32, 32, 3), dtype=np.uint8)
    labels = np.array([[3], [7]])
    model = SimpleNamespace(predict=lambda images, verbose: np.eye(NUM_CLASSES)[[3, 7]])
    titles = []

    def capture(fig, path, logger):
        titles.extend(axis.get_title().splitlines()[0] for axis in fig.axes)
        plt.close(fig)

    monkeypatch.setattr(VisualizationUtils, "_save_plot", capture)
    VisualizationUtils.visualize_predictions(model, str(tmp_path), x_test=images, y_test=labels)
    assert titles == ["True: 3", "True: 7"]
    titles.clear()

    batches = tf.data.Dataset.from_tensor_slices((images, labels)).batch(1)
    VisualizationUtils.visualize_predictions(model, str(tmp_path), test_dataset=batches)
    VisualizationUtils.visualize_predictions(model, str(tmp_path), test_dataset=batches.take(0))
    assert titles == ["True: 3", "True: 7"]


def test_prediction_preview_uses_original_rgb_images(tmp_path, monkeypatch):
    raw_images = np.empty((2, 32, 32, 3), dtype=np.uint8)
    raw_images[0] = [224, 16, 32]
    raw_images[1] = [12, 48, 192]
    inputs = tf.keras.applications.resnet50.preprocess_input(tf.cast(raw_images, tf.float32))
    batches = tf.data.Dataset.from_tensor_slices((inputs, [0, 1])).batch(1)
    displayed = []

    def predict(images, verbose):
        np.testing.assert_array_equal(images, inputs.numpy())
        return np.eye(NUM_CLASSES)[:2]

    def capture(fig, path, logger):
        displayed.extend(np.asarray(axis.images[0].get_array()) for axis in fig.axes)
        plt.close(fig)

    monkeypatch.setattr(VisualizationUtils, "_save_plot", capture)
    VisualizationUtils.visualize_predictions(
        SimpleNamespace(predict=predict), str(tmp_path),
        test_dataset=batches, raw_images=raw_images,
    )
    np.testing.assert_allclose(np.stack(displayed), raw_images.astype(np.float32) / 255.0)


def test_prediction_preview_accepts_float_raw_images(tmp_path, monkeypatch):
    raw_images = np.full((2, 32, 32, 3), 0.5, dtype=np.float32)
    batches = tf.data.Dataset.from_tensor_slices((raw_images, [0, 1])).batch(1)
    displayed = []

    def capture(fig, path, logger):
        displayed.extend(np.asarray(axis.images[0].get_array()) for axis in fig.axes)
        plt.close(fig)

    monkeypatch.setattr(VisualizationUtils, "_save_plot", capture)
    VisualizationUtils.visualize_predictions(
        SimpleNamespace(predict=lambda images, verbose: np.eye(NUM_CLASSES)[:2]),
        str(tmp_path), test_dataset=batches, raw_images=raw_images,
    )
    np.testing.assert_allclose(np.stack(displayed), raw_images)


def test_prediction_preview_rejects_non_numeric_raw_images(tmp_path):
    batches = tf.data.Dataset.from_tensor_slices(
        (np.zeros((2, 32, 32, 3), np.float32), [0, 1])
    ).batch(1)
    with pytest.raises(TypeError, match="raw_images"):
        VisualizationUtils.visualize_predictions(
            SimpleNamespace(predict=lambda images, verbose: np.eye(NUM_CLASSES)[:2]),
            str(tmp_path), test_dataset=batches,
            raw_images=np.zeros((2, 32, 32, 3), dtype=bool),
        )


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


def test_brightness_pair_pipeline_is_wrapped_for_training_only():
    layer = DataAugmentation(
        datagen={"brightness": (0.8, 1.2)}, value_range=(0, 1), training_only=True,
    ).build()
    assert isinstance(layer, TrainingAugmentationLayer)

    image = tf.fill((1, 4, 4, 3), 0.5)
    np.testing.assert_array_equal(layer(image, training=False).numpy(), image.numpy())
    brightened = layer(image, training=True).numpy()
    assert np.all(brightened >= 0.5 * 0.8 - 1e-6)
    assert np.all(brightened <= 0.5 * 1.2 + 1e-6)


@pytest.mark.parametrize("datagen", [
    {"brightness": (2.0, 2.0)}, ImageDataGenerator(brightness_range=(2.0, 2.0)),
])
def test_brightness_pair_honors_wrapped_layer_training_default(datagen):
    layer = DataAugmentation(datagen).build()
    image = tf.fill((2, 4, 4, 3), 0.25)
    expected = np.full(image.shape, 0.5)

    np.testing.assert_array_equal(layer(image).numpy(), expected)
    np.testing.assert_array_equal(layer(image, training=True).numpy(), expected)
    np.testing.assert_array_equal(layer(image, training=False).numpy(), image.numpy())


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


def test_legacy_spatial_settings_keep_shifts_and_constant_fill(tmp_path):
    generator = ImageDataGenerator(
        width_shift_range=32, height_shift_range=[-16, 8], fill_mode="constant", cval=20,
    )
    builder = DataAugmentation(generator, image_size=(16, 32))
    config_file = tmp_path / "augmentation.yaml"
    builder.save_config(config_file)
    restored = DataAugmentation.from_config_file(config_file, image_size=(16, 32))

    for augmentation in (builder, restored):
        translation = augmentation.build().layers[0]
        assert translation.width_factor == translation.height_factor == 1.0
        assert translation.fill_mode == "constant"
        assert translation.fill_value == 20


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
def test_config_round_trip_keeps_value_range(tmp_path, suffix):
    builder = DataAugmentation(
        datagen={"brightness": (0.8, 1.2), "contrast": [0.8, 1.2]},
        value_range=(0, 255),
    )
    config_file = tmp_path / f"augmentation{suffix}"
    builder.save_config(config_file)

    restored = DataAugmentation.from_config_file(config_file)

    assert restored.value_range == (0, 255)
    for augmentation in (builder, restored):
        layers = augmentation.build().aug_model.layers
        assert [layer.value_range for layer in layers] == [(0, 255), (0, 255)]


def test_config_file_without_value_range_keeps_the_unit_range(tmp_path):
    config_file = tmp_path / "augmentation.json"
    config_file.write_text(json.dumps({"contrast": [0.8, 1.2]}), encoding="utf-8")

    restored = DataAugmentation.from_config_file(config_file)

    assert restored.value_range == (0, 1)
    assert restored.build().layers[0].value_range == (0, 1)


@pytest.mark.parametrize("value_range, expected_input, expected_display", [
    ((0, 1), 0.5, 1.0),
    ((0, 255), 127.5, 147.5 / 255.0),
])
def test_preview_augments_in_the_configured_value_range(
    monkeypatch, value_range, expected_input, expected_display,
):
    from matplotlib import pyplot as plt

    builder = DataAugmentation(datagen={"contrast": [0.8, 1.2]}, value_range=value_range)
    seen = {}

    class FillRecorder(tf.keras.layers.Layer):
        def call(self, inputs, training=None):
            seen["batch"] = inputs.numpy()
            return inputs + 20.0  # a fill_value expressed in the layer's pixel range

    displays = []
    monkeypatch.setattr(builder, "build", lambda: FillRecorder())
    monkeypatch.setattr(plt, "imshow", lambda data, *a, **k: displays.append(np.array(data)))
    monkeypatch.setattr(plt, "show", lambda *a, **k: plt.close("all"))

    builder.preview(np.full((4, 4, 3), 0.5, dtype=np.float32), num_samples=2)

    assert seen["batch"].max() == pytest.approx(expected_input)
    assert len(displays) == 2
    assert displays[0][0, 0, 0] == pytest.approx(expected_display)


def test_parallel_mixup_cutmix_seeds_are_unique():
    probe = """
import tensorflow as tf

from data_aug import CutMixMixup

augmenter = CutMixMixup((32, 32))
num_batches = 4096

@tf.autograph.experimental.do_not_convert
def batch_seed(_):
    return augmenter._fresh_seed()[1]

options = tf.data.Options()
options.threading.private_threadpool_size = 8
batches = tf.data.Dataset.range(num_batches).map(batch_seed, num_parallel_calls=8)
batches = batches.with_options(options)

for start in (1, num_batches + 1):
    assert sorted(batches.as_numpy_iterator()) == list(range(start, start + num_batches))
"""
    subprocess.run([sys.executable, "-c", probe], cwd=Path(__file__).resolve().parent, check=True)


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


@pytest.mark.parametrize("p_mixup", [0.0, 1.0])
def test_mixup_cutmix_seed_controls_batch_sequence(p_mixup):
    images = tf.reshape(tf.range(8 * 4 * 4 * 3, dtype=tf.float32), (8, 4, 4, 3))
    labels = tf.range(8, dtype=tf.int32)

    def mix_labels(seed):
        augmenter = CutMixMixup((4, 4), p_mixup=p_mixup, seed=seed)
        return np.stack([augmenter(images, labels)[1].numpy() for _ in range(4)])

    first = mix_labels(17)
    np.testing.assert_array_equal(first, mix_labels(17))
    assert not np.array_equal(first, mix_labels(23))


def test_mixup_cutmix_none_seed_draws_fresh_base(monkeypatch):
    import data_aug

    seeds = iter([17, 23])
    monkeypatch.setattr(data_aug, "randbits", lambda _: next(seeds))
    first = CutMixMixup((4, 4), seed=None)
    second = CutMixMixup((4, 4), seed=None)

    np.testing.assert_array_equal(first._fresh_seed(), CutMixMixup((4, 4), seed=17)._fresh_seed())
    np.testing.assert_array_equal(second._fresh_seed(), CutMixMixup((4, 4), seed=23)._fresh_seed())


def test_training_dataset_passes_configured_mix_seed(monkeypatch):
    images = np.zeros((50, 32, 32, 3), dtype=np.uint8)
    labels = (np.arange(len(images)) % NUM_CLASSES).reshape(-1, 1)
    monkeypatch.setattr(
        dataset, "load_cifar10", lambda *_: ((images, labels), (images[:10], labels[:10])),
    )
    observed = []

    def make_augmenter(**kwargs):
        observed.append(kwargs["seed"])
        return CutMixMixup(**kwargs)

    monkeypatch.setattr(dataset, "CutMixMixup", make_augmenter)
    cfg = Config(seed=17, batch_size=2, use_mix=True)
    loader = dataset.CIFARDataLoader(cfg)
    loader.train_dataset()
    assert observed == [cfg.seed]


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
def test_zero_cli_flags_disable_file_augmentation(tmp_path, remaining):
    config_file = tmp_path / "base.json"
    augmentation = {"rotation": 10.0, "width_shift": 0.2, **(remaining or {})}
    config_file.write_text(json.dumps({"augmentation": augmentation}), encoding="utf-8")

    cfg = parse_args([
        "--config", str(config_file), "--rotation", "0", "--width-shift", "0", "--zoom", "0",
    ])

    assert cfg.augmentation == remaining
    assert cfg.use_augmentation == bool(remaining)
    log_text = (cfg.log_dir / "train.log").read_text(encoding="utf-8")
    assert "CLI flags overriding the config file: rotation, width_shift" in log_text


def test_empty_config_file_raises_clear_error(tmp_path):
    for name, text in [("empty.yaml", ""), ("null.json", "null")]:
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="mapping of Config fields"):
            Config.from_file(path)


def test_config_serialization_accepts_a_hand_built_logger(tmp_path):
    # logging.Logger(...) built directly is not registered with getLogger(), so
    # its __reduce__ raises PicklingError; serialization must not copy it.
    cfg = Config(logger=logging.Logger("caller.logger"))
    data = cfg.to_dict()

    assert "logger" not in data
    assert data == Config().to_dict()

    path = tmp_path / "config.json"
    cfg.save(path)
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(cfg.to_json())
    assert Config.from_file(path).input_shape == cfg.input_shape


@pytest.mark.parametrize("settings, field", [
    ({"mode": "snaity"}, "mode"),
    ({"batch_size": 0}, "batch_size"),
    ({"batch_size": -8}, "batch_size"),
    ({"batch_size": 2.0}, "batch_size"),
    ({"batch_size": True}, "batch_size"),
    ({"batch_size": "8"}, "batch_size"),
    ({"epochs": 0}, "epochs"),
    ({"epochs": True}, "epochs"),
    ({"epochs": 1.5}, "epochs"),
    ({"cosine_restart_epochs": 0}, "cosine_restart_epochs"),
    ({"cosine_restart_epochs": True}, "cosine_restart_epochs"),
    ({"cosine_restart_epochs": 1.5}, "cosine_restart_epochs"),
    ({"fine_epochs": 0}, "fine_epochs"),
    ({"fine_epochs": 1.5}, "fine_epochs"),
    ({"fine_tune_ratio": 0}, "fine_tune_ratio"),
    ({"fine_tune_ratio": -0.2}, "fine_tune_ratio"),
    ({"fine_tune_ratio": 1.2}, "fine_tune_ratio"),
    ({"fine_tune_ratio": "0.2"}, "fine_tune_ratio"),
    ({"fine_tune_ratio": True}, "fine_tune_ratio"),
    ({"fine_tune_at": -1}, "fine_tune_at"),
    ({"fine_tune_at": "3"}, "fine_tune_at"),
    ({"fine_tune_at": 1.5}, "fine_tune_at"),
    ({"fine_tune_at": True}, "fine_tune_at"),
    ({"input_shape": [32, 32, 1]}, "input_shape"),
    ({"input_shape": [32, 0, 3]}, "input_shape"),
    ({"input_shape": [32, 32]}, "input_shape"),
    ({"input_shape": [32.5, 32, 3]}, "input_shape"),
    ({"input_shape": [True, 32, 3]}, "input_shape"),
    ({"input_shape": 32}, "input_shape"),
    ({"input_shape": [7, 32, 3]}, "input_shape"),
    ({"model_type": "resnet50", "input_shape": [16, 32, 3]}, "input_shape"),
    ({"model_type": "efficientnetb0", "input_shape": [32, 16, 3]}, "input_shape"),
])
def test_invalid_file_training_settings_fail_before_creating_outputs(tmp_path, settings, field):
    config_file = tmp_path / "settings.json"
    config_file.write_text(json.dumps(settings), encoding="utf-8")

    with pytest.raises(ValueError, match=field):
        parse_args(["--config", str(config_file)])

    assert list(tmp_path.iterdir()) == [config_file]


@pytest.mark.parametrize("options, field", [
    (["--epochs", "0"], "epochs"),
    (["--lr-mode", "cosine", "--cosine-restart-epochs", "0"], "cosine_restart_epochs"),
    (["--cosine-restart-epochs", "0"], "cosine_restart_epochs"),
    (["--fine-epochs", "0"], "fine_epochs"),
])
def test_invalid_cli_epoch_counts_fail_before_creating_outputs(tmp_path, options, field):
    with pytest.raises(ValueError, match=rf"{field} must be a positive integer"):
        parse_args(options)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ratio", ["1.2", "nan", "inf"])
def test_invalid_cli_fine_tune_ratio_fails_before_creating_outputs(tmp_path, ratio):
    with pytest.raises(ValueError, match="fine_tune_ratio"):
        parse_args(["--model-type", "resnet50", "--fine-tune-ratio", ratio])

    assert not list(tmp_path.iterdir())


def test_negative_cli_fine_tune_at_fails_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match="fine_tune_at"):
        parse_args(["--model-type", "resnet50", "--fine-tune-at", "-1"])

    assert not list(tmp_path.iterdir())


def test_cli_input_shape_requires_rgb_channels_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match="input_shape"):
        parse_args(["--input-shape", "32,32,1"])

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("model_type, shape", [
    ("cnn", (8, 9, 3)),
    ("resnet", (1, 2, 3)),
    ("resnet50", (32, 64, 3)),
    ("efficientnetb0", (48, 32, 3)),
])
def test_config_accepts_supported_rgb_shapes(model_type, shape):
    cfg = Config(model_type=model_type, input_shape=shape)
    assert cfg.input_shape == shape


def test_small_positive_fine_tune_ratio_selects_the_last_layer():
    from train import _fine_tune_backbone

    cfg = Config(model_type="resnet50", fine_tune_ratio=1e-20)
    backbone = tf.keras.Sequential([
        tf.keras.Input((4,)), tf.keras.layers.Dense(2), tf.keras.layers.Dense(2),
    ])
    backbone.trainable = False
    model = SimpleNamespace(get_layer=lambda name: backbone)

    assert _fine_tune_backbone(model, cfg)
    assert [layer.trainable for layer in backbone.layers] == [False, True]


def test_fine_tune_backbone_excludes_input_and_batch_norm_layers():
    from train import _fine_tune_backbone

    cfg = Config(model_type="resnet50", fine_tune_ratio=1.0)
    inputs = tf.keras.Input((4,))
    x = tf.keras.layers.Dense(2)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    backbone = tf.keras.Model(inputs, tf.keras.layers.Dense(2)(x))
    backbone.trainable = False
    model = SimpleNamespace(get_layer=lambda name: backbone)

    assert _fine_tune_backbone(model, cfg)

    assert [layer.trainable for layer in backbone.layers] == [False, True, False, True]
    log_text = (cfg.log_dir / "train.log").read_text(encoding="utf-8")
    assert "Backbone unfrozen: 2 trainable layers" in log_text


@pytest.mark.parametrize("ratio, phase_two_weights", [(1.0, [2.0]), (0.01, [])])
def test_fine_tuning_resumes_best_weights_when_the_selection_has_weights(
    ratio, phase_two_weights, monkeypatch,
):
    import train as train_module

    cfg = Config(model_type="resnet50", epochs=2, fine_epochs=1, fine_tune_ratio=ratio)
    dense = tf.keras.layers.Dense(1, use_bias=False)
    backbone = tf.keras.Sequential(
        [tf.keras.Input((1,)), dense, tf.keras.layers.Activation("relu")], name="resnet50",
    )
    backbone.trainable = False
    model = tf.keras.Sequential([
        tf.keras.Input((1,)), backbone, tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ])
    samples = tf.data.Dataset.from_tensor_slices(
        (tf.ones((2, 1)), tf.one_hot([0, 1], NUM_CLASSES)),
    ).batch(2)
    loader = SimpleNamespace(
        x_test=np.zeros((2, 32, 32, 3), dtype=np.uint8),
        train_dataset=lambda: samples, val_dataset=lambda: samples, test_dataset=lambda: samples,
    )
    observed = []

    def fit(*args, initial_epoch=0, **kwargs):
        if initial_epoch:
            observed.append(dense.kernel.numpy().item())
            return SimpleNamespace(history={"loss": [1.0], "val_accuracy": [0.9]})

        model.optimizer.build(model.trainable_variables)
        dense.kernel.assign([[2.0]])
        model.save(cfg.ckpt_dir / "best.keras")
        dense.kernel.assign([[1.0]])
        return SimpleNamespace(history={"loss": [2.0, 1.0], "val_accuracy": [0.9, 0.9001]})

    monkeypatch.setattr(train_module, "CIFARDataLoader", lambda *args, **kwargs: loader)
    monkeypatch.setattr(CIFARModel, "build", lambda self: model)
    monkeypatch.setattr(model, "fit", fit)
    monkeypatch.setattr(train_module, "_export_artifacts", lambda *args: None)
    monkeypatch.setattr(VisualizationUtils, "plot_training_curves", lambda *args, **kwargs: None)
    monkeypatch.setattr(VisualizationUtils, "visualize_predictions", lambda **kwargs: None)

    train_module.train(cfg)

    assert observed == phase_two_weights
    log_text = (cfg.log_dir / "train.log").read_text(encoding="utf-8")
    assert ("contain no trainable weights" in log_text) == (not phase_two_weights)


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


def test_training_monitor_reads_lr_of_a_mirrored_optimizer():
    """On the Kaggle GPU x2 accelerator fit() runs under MirroredStrategy.

    The optimizer then keeps its constant LR in a mirrored backend variable,
    which float() rejects; convert_to_numpy unwraps it.
    """
    from callbacks import TrainingMonitor

    try:
        strategy = tf.distribute.MirroredStrategy()
    except Exception as exc:  # pragma: no cover - only on device-pinned builds
        pytest.skip(f"MirroredStrategy unavailable: {exc}")

    with strategy.scope():  # same as the fine-tune recompile in train.py
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)

    monitor = TrainingMonitor(logging.getLogger("test-monitor"))
    monitor.set_model(SimpleNamespace(optimizer=optimizer))
    assert monitor._current_lr({}) == pytest.approx(1e-4, rel=1e-3)


@pytest.mark.parametrize("cleanup_blocked", [False, True])
def test_optional_export_failures_allow_config_export(tmp_path, monkeypatch, cleanup_blocked):
    import export_onnx
    import train as train_module

    art_root = tmp_path / "artifacts"
    art_dir = art_root / "cnn"
    art_dir.mkdir(parents=True)
    tflite_path = art_dir / "model.tflite"
    if cleanup_blocked:
        tflite_path.mkdir()
    else:
        tflite_path.write_bytes(b"stale")
    (art_dir / "model.onnx").write_bytes(b"stale")

    class StubModel:
        def save(self, path):
            Path(path).touch()

        def export(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "saved_model.pb").touch()

    def fail(*args, **kwargs):
        raise RuntimeError("conversion unavailable")

    def fail_onnx(cmd, **kwargs):
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"partial")
        return subprocess.CompletedProcess(cmd, 1, stderr="conversion unavailable")

    cfg = SimpleNamespace(artifacts_dir=art_root, model_type="cnn",
                          logger=logging.getLogger(__name__), save=lambda path: Path(path).touch())
    monkeypatch.setattr(export_onnx.subprocess, "run", fail_onnx)
    monkeypatch.setattr(train_module.tf.lite.TFLiteConverter, "from_saved_model", fail)

    train_module._export_artifacts(StubModel(), cfg)
    assert tflite_path.exists() == cleanup_blocked
    assert not (art_dir / "model.onnx").exists()
    assert not list(art_dir.glob(".onnx-*"))
    assert not list(art_dir.glob(".tflite-*"))
    assert (art_dir / "model.keras").is_file()
    assert (art_dir / "saved_model" / "saved_model.pb").is_file()
    assert (art_dir / "config.json").is_file()


def test_onnx_export_keeps_existing_output_when_source_is_missing(tmp_path):
    from export_onnx import export_saved_model_to_onnx

    saved_model = tmp_path / "saved_model"
    saved_model.mkdir()
    output = tmp_path / "model.onnx"
    original = b"existing ONNX model"
    output.write_bytes(original)

    with pytest.raises(FileNotFoundError, match=r"saved_model\.pb missing"):
        export_saved_model_to_onnx(saved_model, output)

    assert output.read_bytes() == original


@pytest.mark.parametrize("relative_output, message", [
    ("saved_model/saved_model.pb", "SavedModel input files"),
    ("saved_model/variables/variables.index", "SavedModel input files"),
    ("saved_model/assets/model.onnx", "SavedModel input files"),
    ("model.txt", r"\.onnx suffix"),
])
def test_onnx_export_rejects_unsafe_destinations(
    tmp_path, monkeypatch, relative_output, message,
):
    import export_onnx

    saved_model = tmp_path / "saved_model"
    saved_model.mkdir()
    (saved_model / "saved_model.pb").write_bytes(b"source model")
    output = tmp_path / relative_output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"keep this file")
    monkeypatch.setattr(
        export_onnx.subprocess, "run", lambda *args, **kwargs: pytest.fail("conversion ran"),
    )

    with pytest.raises(ValueError, match=message):
        export_onnx.export_saved_model_to_onnx(saved_model, output)

    assert output.read_bytes() == b"keep this file"


@pytest.mark.parametrize("link_in_source", [False, True])
def test_onnx_export_rejects_symlinked_source_paths(tmp_path, link_in_source):
    from export_onnx import export_saved_model_to_onnx

    saved_model = tmp_path / "saved_model"
    saved_model.mkdir()
    source_file = saved_model / "saved_model.pb"
    source_file.write_bytes(b"source model")
    outside_file = tmp_path / "outside.onnx"
    outside_file.write_bytes(b"existing model")
    if link_in_source:
        output, target = saved_model / "model.onnx", outside_file
    else:
        output, target = tmp_path / "model.onnx", source_file
    try:
        output.symlink_to(target)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Symlinks unavailable: {error}")

    with pytest.raises(ValueError, match="SavedModel input files"):
        export_saved_model_to_onnx(saved_model, output)

    assert output.is_symlink()
    assert source_file.read_bytes() == b"source model"
    assert outside_file.read_bytes() == b"existing model"


@pytest.mark.parametrize("component", ["assets", "variables"])
def test_onnx_export_rejects_output_through_a_linked_saved_model_component(
    tmp_path, monkeypatch, component,
):
    import export_onnx

    saved_model = tmp_path / "saved_model"
    linked = saved_model / component
    linked.mkdir(parents=True)
    (saved_model / "saved_model.pb").write_bytes(b"source model")
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "model.onnx"
    outside_file.write_bytes(b"existing model")
    linked.rmdir()
    try:
        linked.symlink_to(outside)
    except (OSError, NotImplementedError) as error:
        pytest.skip(f"Symlinks unavailable: {error}")
    monkeypatch.setattr(
        export_onnx.subprocess, "run", lambda *args, **kwargs: pytest.fail("conversion ran"),
    )

    # The destination is written as being inside the SavedModel directory, so it
    # is rejected even though the link makes it resolve to the outside.
    with pytest.raises(ValueError, match="SavedModel input files"):
        export_onnx.export_saved_model_to_onnx(saved_model, linked / "model.onnx")

    assert linked.is_symlink()
    assert outside_file.read_bytes() == b"existing model"


def test_onnx_cli_uses_the_training_artifacts_root(tmp_path, monkeypatch):
    import export_onnx

    model_dir = tmp_path / "artifacts" / "cnn"
    saved_model = model_dir / "saved_model"
    saved_model.mkdir(parents=True)
    (saved_model / "saved_model.pb").touch()
    output = model_dir / "model.onnx"
    output.write_bytes(b"old")

    def convert(cmd, **kwargs):
        assert Path(cmd[cmd.index("--saved-model") + 1]) == saved_model
        staged_path = Path(cmd[cmd.index("--output") + 1])
        assert staged_path != output
        assert not output.exists()
        staged_path.write_bytes(b"converted")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sys, "argv", ["export_onnx.py", "--model-type", "cnn"])
    monkeypatch.setattr(export_onnx.subprocess, "run", convert)

    export_onnx.main()

    assert output.read_bytes() == b"converted"
    assert not list(model_dir.glob(".onnx-*"))
