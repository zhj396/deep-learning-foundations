# -*- coding: utf-8 -*-
"""
Dataset Module:
1. Loads CIFAR-10 (local-first: extracted batches -> local archive -> download)
2. Selects pixel preprocessing for the configured backbone
3. Shuffles raw uint8 training images before resizing and preprocessing
4. Optional augmentation and MixUp/CutMix
5. Dataset statistics and sample visualization
"""

import hashlib
import os
from pathlib import Path
import pickle
import shutil
import tarfile
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from config import Config
from data_aug import CutMixMixup, DataAugmentation

# keras.application preprocessing functions for transfer-learning backbones.
# They expect uint8-range [0, 255] float input, which is what the raw CIFAR
# arrays provide before any scaling.
PREPROCESS_FUNCTIONS = {
    "resnet50": tf.keras.applications.resnet50.preprocess_input,
    "efficientnetb0": tf.keras.applications.efficientnet.preprocess_input,
}

# ======================================================
# CIFAR-10 raw data source (official URL, tar.gz archive
# with pickled batch files, identical to keras' cache)
# ======================================================
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_ARCHIVE_NAME = "cifar-10-python.tar.gz"
CIFAR10_KERAS_ARCHIVE_NAME = "cifar-10-batches-py-target_archive"
# The official archive SHA-256 is also pinned by Keras' CIFAR-10 loader.
CIFAR10_ARCHIVE_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
CIFAR10_EXTRACTED_DIR = "cifar-10-batches-py"
CIFAR10_TRAIN_BATCHES = [f"data_batch_{i}" for i in range(1, 6)]
CIFAR10_TEST_BATCH = "test_batch"
CIFAR10_BATCH_SHA256 = {
    "data_batch_1": "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "data_batch_2": "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "data_batch_3": "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "data_batch_4": "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
    "test_batch": "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
}


class _CIFAR10IntegrityError(ValueError):
    """A local CIFAR-10 file differs from the official distribution."""


def _verify_batch(name: str, content: bytes) -> None:
    if hashlib.sha256(content).hexdigest() != CIFAR10_BATCH_SHA256[name]:
        raise _CIFAR10IntegrityError(f"CIFAR-10 batch SHA-256 mismatch: {name}")


def _unpickle_cifar_batch(path: Path) -> Dict[str, Any]:
    """Verify a CIFAR-10 batch before deserializing the same bytes."""
    content = path.read_bytes()
    _verify_batch(path.name, content)
    raw = pickle.loads(content, encoding="bytes")
    # Keys are bytes in the raw files (b'data', b'labels'); normalize to str
    return {k.decode() if isinstance(k, bytes) else k: v for k, v in raw.items()}


def _load_cifar10_local(data_dir: Path) -> Tuple[Tuple[np.ndarray, np.ndarray],
                                                 Tuple[np.ndarray, np.ndarray]]:
    """Load CIFAR-10 from extracted batch files in ``data_dir``.

    Returns the same structure as ``tf.keras.datasets.cifar10.load_data()``:
    ((x_train uint8 NHWC, y_train (N, 1) uint8), (x_test, y_test)).
    """
    def _read_batches(batch_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        images, labels = [], []
        for name in batch_names:
            batch = _unpickle_cifar_batch(data_dir / name)
            images.append(np.asarray(batch["data"], dtype=np.uint8))
            labels.extend(np.asarray(batch["labels"], dtype=np.int64).tolist())
        # batch['data'] rows are uint8 vectors in CHW order -> reshape to N x 3 x 32 x 32,
        # then transpose to NHWC (channels-last, keras convention)
        x = np.concatenate(images, axis=0).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        y = np.asarray(labels, dtype=np.uint8).reshape(-1, 1)
        return x, y

    x_train, y_train = _read_batches(CIFAR10_TRAIN_BATCHES)
    x_test, y_test = _read_batches([CIFAR10_TEST_BATCH])
    return (x_train, y_train), (x_test, y_test)


def _extract_cifar10(archive: Path, extracted: Path) -> None:
    """Verify the archive and publish the six official CIFAR-10 batch files."""
    member_names = {f"{CIFAR10_EXTRACTED_DIR}/{name}": name for name in CIFAR10_BATCH_SHA256}
    pending = set(CIFAR10_BATCH_SHA256)

    with (
        archive.open("rb") as source,
        TemporaryDirectory(dir=extracted.parent, prefix=".cifar10-batches-") as staging,
    ):
        checksum = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
        if checksum.hexdigest() != CIFAR10_ARCHIVE_SHA256:
            raise _CIFAR10IntegrityError(f"CIFAR-10 archive SHA-256 mismatch: {archive}")
        source.seek(0)

        stage_dir = Path(staging)
        with tarfile.open(fileobj=source, mode="r|gz") as tar:
            for member in tar:
                name = member_names.get(member.name.removeprefix("./"))
                if name is None:
                    continue
                if not member.isfile() or name not in pending:
                    raise _CIFAR10IntegrityError(f"Invalid CIFAR-10 archive member: {member.name}")
                with tar.extractfile(member) as batch:
                    content = batch.read()
                _verify_batch(name, content)
                (stage_dir / name).write_bytes(content)
                pending.remove(name)

        if pending:
            raise _CIFAR10IntegrityError(f"Missing CIFAR-10 batches: {', '.join(sorted(pending))}")
        if extracted.resolve() != extracted.parent.resolve() / extracted.name:
            raise OSError(f"Cannot publish CIFAR-10 batches through a directory link: {extracted}")
        extracted.mkdir(exist_ok=True)
        for name in CIFAR10_BATCH_SHA256:
            (stage_dir / name).replace(extracted / name)


def _cache_cifar10_archive(source: Path, archive: Path, extracted: Path) -> None:
    """Stage a cache copy and publish it after verifying the archive and batches."""
    with TemporaryDirectory(dir=archive.parent, prefix=".cifar10-archive-") as staging:
        staged_archive = Path(staging) / archive.name
        shutil.copyfile(source, staged_archive)
        _extract_cifar10(staged_archive, extracted)
        staged_archive.replace(archive)


def load_cifar10(data_dir: Path, logger: Any) -> Tuple[Tuple[np.ndarray, np.ndarray],
                                                       Tuple[np.ndarray, np.ndarray]]:
    """Load verified CIFAR-10 batches from disk, the local archive, or Keras' cache."""
    data_dir.mkdir(parents=True, exist_ok=True)
    extracted = data_dir / CIFAR10_EXTRACTED_DIR
    archive = data_dir / CIFAR10_ARCHIVE_NAME

    if all((extracted / name).is_file() for name in CIFAR10_BATCH_SHA256):
        try:
            data = _load_cifar10_local(extracted)
        except (_CIFAR10IntegrityError, FileNotFoundError) as error:
            logger.warning(f"CIFAR-10 extracted cache is invalid: {error}")
        else:
            logger.info(f"Loaded verified CIFAR-10 batches: {extracted}")
            return data

    if archive.is_file():
        try:
            _extract_cifar10(archive, extracted)
        except (_CIFAR10IntegrityError, FileNotFoundError) as error:
            logger.warning(f"CIFAR-10 archive cache is invalid: {error}")
        else:
            logger.info(f"Extracted verified CIFAR-10 archive: {archive}")
            return _load_cifar10_local(extracted)

    keras_home = Path(os.path.expanduser(os.environ.get("KERAS_HOME", "~/.keras")))
    keras_cache_roots = [keras_home]
    if not os.access(keras_home, os.W_OK):
        # Keras uses this fallback for an unwritable cache directory.
        keras_cache_roots.append(Path("/tmp") / ".keras")

    for cache_root in keras_cache_roots:
        keras_archive = cache_root / "datasets" / CIFAR10_KERAS_ARCHIVE_NAME
        if not keras_archive.is_file():
            continue
        try:
            _cache_cifar10_archive(keras_archive, archive, extracted)
        except (_CIFAR10IntegrityError, FileNotFoundError) as error:
            logger.warning(f"Keras CIFAR-10 archive cache is invalid: {error}")
        else:
            logger.info(f"Loaded verified CIFAR-10 archive from Keras cache: {keras_archive}")
            return _load_cifar10_local(extracted)

    logger.info("Fetching the verified CIFAR-10 archive through the Keras cache")
    keras_archive = Path(tf.keras.utils.get_file(
        fname=CIFAR10_ARCHIVE_NAME,
        origin=CIFAR10_URL,
        file_hash=CIFAR10_ARCHIVE_SHA256,
        hash_algorithm="sha256",
    ))

    _cache_cifar10_archive(keras_archive, archive, extracted)
    logger.info(f"Cached verified CIFAR-10 archive: {archive}")
    return _load_cifar10_local(extracted)


class CIFARDataLoader:
    """CIFAR-10 loader with model-specific preprocessing and a tf.data pipeline."""

    def __init__(self, cfg: Config, *, num_replicas: int = 1):
        self.cfg = cfg
        self.logger = cfg.logger
        self.num_replicas = num_replicas

        if cfg.num_classes != 10:
            raise ValueError(f"Only CIFAR-10 (num_classes=10) is supported, got {cfg.num_classes}")
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be positive, got {num_replicas}")
        if cfg.batch_size < num_replicas or cfg.batch_size % num_replicas:
            raise ValueError(f"batch_size {cfg.batch_size} must be a positive multiple of "
                             f"the replica count ({num_replicas})")

        # ======================================================
        # Load raw dataset (kept as uint8 to save memory; the
        # pipeline casts to float32 per element inside map()).
        # Local-first: data/ under the project root, fall back
        # to the keras cache, then online download.
        # ======================================================
        self.data_dir = Path(cfg.root_dir) / "data"
        self.logger.info("Loading CIFAR-10 dataset...")
        (x_train, y_train), (x_test, y_test) = load_cifar10(self.data_dir, self.logger)
        y_train = y_train.flatten()
        y_test = y_test.flatten()

        # ======================================================
        # Resolve preprocessing for the selected model type
        # ======================================================
        self._setup_preprocessing()

        # ======================================================
        # Stratified train/val split (seeded: same split on every
        # run for a given --seed)
        # ======================================================
        self.x_train, self.x_val, self.y_train, self.y_val = train_test_split(
            x_train,
            y_train,
            test_size=cfg.val_split_ratio,
            random_state=cfg.seed,
            shuffle=True,
            stratify=y_train,
        )
        self.x_test = x_test
        self.y_test = y_test

        # Built lazily on first access, then reused (see public accessors below)
        self._train_ds: Optional[tf.data.Dataset] = None
        self._val_ds: Optional[tf.data.Dataset] = None
        self._test_ds: Optional[tf.data.Dataset] = None

        self.logger.info(
            f"Dataset ready. Model: {cfg.model_type}, Input shape: {cfg.input_shape} | "
            f"Train: {len(self.x_train)}, Val: {len(self.x_val)}, Test: {len(self.x_test)}"
        )

    def _setup_preprocessing(self) -> None:
        """Select the preprocessing function for the configured model type.

        Standard models (cnn, resnet): simple [0, 1] scaling.
        Transfer models (resnet50, efficientnetb0): keras.applications
        preprocess_input matching the ImageNet weights.
        """
        model_type = self.cfg.model_type.lower()

        if model_type in PREPROCESS_FUNCTIONS:
            self.need_special_preprocess = True
            self.preprocess_func = PREPROCESS_FUNCTIONS[model_type]
            expected = (224, 224, 3)
            if tuple(self.cfg.input_shape) != expected:
                self.logger.warning(
                    f"{model_type} is pretrained at {expected} but input_shape is "
                    f"{self.cfg.input_shape}. Accuracy may degrade; this is allowed "
                    f"for experimentation only."
                )
        elif model_type in ("cnn", "resnet"):
            self.need_special_preprocess = False
            self.preprocess_func = None
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    # ======================================================
    # Preprocessing Function
    # ======================================================
    def preprocess(
        self, x: tf.Tensor, y: tf.Tensor, augmentation: tf.keras.layers.Layer | None = None,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Resize, apply optional training augmentation, and prepare model inputs."""
        x = tf.cast(x, tf.float32)

        # Resize only when the target shape differs from the native 32x32
        if self.cfg.input_shape[:2] != (32, 32):
            x = tf.image.resize(x, self.cfg.input_shape[:2])

        if not self.need_special_preprocess:
            x = x / 255.0
        if augmentation is not None:
            # ImageNet backbones use the raw pixel range for augmentation.
            # training=True enables the Random* layers inside tf.data.
            x = augmentation(x, training=True)
        if self.need_special_preprocess:
            x = self.preprocess_func(x)

        return x, y

    # ======================================================
    # tf.data Pipeline Builder
    # ======================================================
    def _build_dataset(self, x: np.ndarray, y: np.ndarray, training: bool = False,
                       *, batch_size: int | None = None) -> tf.data.Dataset:
        """Build the tf.data pipeline.

        Order matters:
        1. slice raw uint8 images
        2. shuffle training images in their 3 KiB uint8 representation
        3. cast/resize and scale pixels to the augmentation range
        4. augment training images and apply ImageNet preprocessing
        5. batch (drop_remainder for training -> uniform batch shapes)
        6. MixUp/CutMix (batch level) or one-hot encoding
        """
        ds = tf.data.Dataset.from_tensor_slices((x, y))

        if training:
            ds = ds.shuffle(buffer_size=len(x), reshuffle_each_iteration=True)

        aug_config = (
            dict(self.cfg.augmentation) if training and self.cfg.use_augmentation else {}
        )
        if self.need_special_preprocess and aug_config.pop("brightness", None):
            self.logger.warning(f"Brightness augmentation is disabled for {self.cfg.model_type}.")
        if aug_config:
            aug_layer = DataAugmentation(
                datagen=aug_config,
                image_size=self.cfg.input_shape[:2],
                value_range=(0, 255) if self.need_special_preprocess else (0, 1),
                training_only=True,
                summary=True,
                logger=self.logger,
            ).build()

            def preprocess_with_augmentation(img, lbl):
                return self.preprocess(img, lbl, aug_layer)

            ds = ds.map(preprocess_with_augmentation, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(self.preprocess, num_parallel_calls=tf.data.AUTOTUNE)

        if batch_size is None:
            batch_size = self.cfg.batch_size
        ds = ds.batch(batch_size, drop_remainder=training)

        if training and self.cfg.use_mix:
            augmenter = CutMixMixup(
                img_size=self.cfg.input_shape[:2],
                alpha=1.0,
                mixup_alpha=0.2,
                p_mixup=0.5,
                num_classes=self.cfg.num_classes,
                seed=self.cfg.seed,
            )
            ds = ds.map(augmenter, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            def apply_one_hot(img, lbl):
                return img, tf.one_hot(tf.cast(lbl, tf.int32), self.cfg.num_classes,
                                       dtype=tf.float32)

            ds = ds.map(apply_one_hot, num_parallel_calls=tf.data.AUTOTUNE)

        return ds.prefetch(tf.data.AUTOTUNE)

    # ======================================================
    # Public Dataset Interfaces
    # ======================================================
    def train_dataset(self) -> tf.data.Dataset:
        """Training dataset: shuffled, augmented, optionally mixed.

        Built once and cached; tf.data datasets are immutable and re-iterable,
        so reuse across epochs / fit() calls is safe. The shuffle uses
        reshuffle_each_iteration=True, so every epoch still sees a new order.
        """
        if self._train_ds is None:
            self._train_ds = self._build_dataset(self.x_train, self.y_train, training=True)
        return self._train_ds

    def val_dataset(self) -> tf.data.Dataset:
        """Build deterministic validation batches that include every sample."""
        if self._val_ds is None:
            num_samples = len(self.x_val)
            if num_samples < self.num_replicas:
                raise ValueError(f"Validation split has {num_samples} samples for "
                                 f"{self.num_replicas} replicas. Increase the validation split.")

            batch_size = self.cfg.batch_size
            remainder = num_samples % batch_size
            if 0 < remainder < self.num_replicas:
                # Merge a short tail into the preceding batch so every replica gets data.
                tail_start = num_samples - batch_size - remainder
                head = self._build_dataset(self.x_val[:tail_start], self.y_val[:tail_start])
                tail = self._build_dataset(
                    self.x_val[tail_start:], self.y_val[tail_start:],
                    batch_size=batch_size + remainder,
                )
                self._val_ds = head.concatenate(tail)
            else:
                self._val_ds = self._build_dataset(self.x_val, self.y_val)
        return self._val_ds

    def test_dataset(self) -> tf.data.Dataset:
        """Test dataset (official CIFAR-10 test split): deterministic."""
        if self._test_ds is None:
            self._test_ds = self._build_dataset(self.x_test, self.y_test, training=False)
        return self._test_ds

    # ======================================================
    # Utility Methods
    # ======================================================
    def get_dataset_info(self) -> Dict[str, Any]:
        """Return detailed information about the datasets."""
        return {
            "dataset": "CIFAR-10",
            "train_samples": len(self.x_train),
            "val_samples": len(self.x_val),
            "test_samples": len(self.x_test),
            "total_samples": len(self.x_train) + len(self.x_val) + len(self.x_test),
            "input_shape": self.cfg.input_shape,
            "num_classes": self.cfg.num_classes,
            "model_type": self.cfg.model_type,
            "preprocessing": "imagenet" if self.need_special_preprocess else "unit_scale",
            "batch_size": self.cfg.batch_size,
            "seed": self.cfg.seed,
            "train_class_distribution": np.bincount(self.y_train).tolist(),
            "val_class_distribution": np.bincount(self.y_val).tolist(),
            "test_class_distribution": np.bincount(self.y_test).tolist(),
        }

    def show_sample_batch(self, num_samples: int = 9, dataset_type: str = "train") -> None:
        """Display a batch of images with class names (for debugging)."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self.logger.warning("Matplotlib is not installed. Cannot display sample images.")
            return

        try:
            datasets = {"train": self.train_dataset, "val": self.val_dataset,
                        "test": self.test_dataset}
            if dataset_type not in datasets:
                raise ValueError(f"Unknown dataset_type: {dataset_type}")

            class_names = self.cfg.class_names
            for images, labels in datasets[dataset_type]().take(1):
                images = images.numpy()
                labels = tf.argmax(labels, axis=1).numpy()

                fig, axes = plt.subplots(3, 3, figsize=(12, 12))
                fig.suptitle(f"{dataset_type.capitalize()} Samples - "
                             f"{self.cfg.model_type} ({self.cfg.input_shape})", fontsize=16)

                for i, ax in enumerate(axes.flat):
                    if i >= min(num_samples, len(images)):
                        break
                    img = images[i]
                    if self.need_special_preprocess:
                        # Rescale ImageNet-preprocessed pixels to the display range
                        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                    ax.imshow(np.clip(img, 0, 1))
                    ax.set_title(f"Label: {class_names[labels[i]]}", fontsize=10)
                    ax.axis("off")

                plt.tight_layout()
                plt.show()
                break
        except Exception as e:
            self.logger.error(f"Error displaying sample batch: {e}")


# ======================================================
# Test Function
# ======================================================
def test_data_loader() -> None:
    """Smoke-test the CIFARDataLoader with the default (cnn) config."""
    from config import parse_args

    cfg = parse_args([])
    cfg.batch_size = 16
    loader = CIFARDataLoader(cfg)

    print("\nDataset Information:")
    for key, value in loader.get_dataset_info().items():
        if "distribution" not in key:
            print(f"  {key}: {value}")

    for x_batch, y_batch in loader.train_dataset().take(1):
        print("\nBatch shape check:")
        print(f"  Images: {x_batch.shape}")
        print(f"  Labels: {y_batch.shape}")

    print("\nCIFAR Data Loader test completed successfully!")


if __name__ == "__main__":
    test_data_loader()
