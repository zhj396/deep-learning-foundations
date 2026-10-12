# -*- coding: utf-8 -*-
"""
Data Augmentation Module:
1. Builds augmentation pipelines from dict / ImageDataGenerator / layer list
2. TrainingAugmentationLayer ensures augmentation runs only during training
3. CutMixMixup: batch-level MixUp/CutMix, safe for tf.data graph tracing
4. Preview visualization and config save/load helpers
"""

import json
import logging
from pathlib import Path
from secrets import randbits
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import tensorflow as tf
import yaml
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DEFAULT_LOGGER = logging.getLogger("train")


@tf.keras.utils.register_keras_serializable(package="Custom")
class TrainingAugmentationLayer(tf.keras.layers.Layer):
    """Wrap an augmentation layer with an optional training-only mode.

    With training_only=True, training preserves floating input dtypes and uses
    the compute dtype for integer inputs. A Tensor flag uses the same output
    dtype for both branches. A Python inference flag returns the original inputs.
    With training_only=False, the wrapped layer handles the training flag
    using its own call semantics.
    """

    def __init__(self, model, training_only=True, **kwargs):
        # Keep inputs in their own dtype so an inference call can return them unchanged.
        kwargs.setdefault("autocast", not training_only)
        super().__init__(**kwargs)
        self.training_only = training_only

        if isinstance(model, tf.keras.Sequential):
            # Re-wrap so the Random* layers are properly tracked as sublayers
            self.aug_model = tf.keras.Sequential(
                [layer for layer in model.layers], name=f"{model.name}_tracked"
            )
        elif isinstance(model, tf.keras.layers.Layer):
            self.aug_model = model
        else:
            raise TypeError("model must be a tf.keras.Layer or Sequential instance")

    def build(self, input_shape):
        if not self.aug_model.built:
            self.aug_model.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, training=None):
        if not self.training_only:
            return self.aug_model(inputs, training=training)
        tensor_flag = tf.is_tensor(training)
        if not tensor_flag and not training:
            return inputs

        output_dtypes = tf.nest.map_structure(
            lambda value: self.compute_dtype if value.dtype.is_integer else value.dtype, inputs,
        )

        def augment():
            outputs = self.aug_model(inputs, training=True)
            return tf.nest.map_structure(tf.cast, outputs, output_dtypes)

        if tensor_flag:
            return tf.cond(training, augment,
                           lambda: tf.nest.map_structure(tf.cast, inputs, output_dtypes))
        return augment()

    def get_config(self):
        config = super().get_config()
        config.update({
            "training_only": self.training_only,
            "model": tf.keras.utils.serialize_keras_object(self.aug_model),
        })
        return config

    @classmethod
    def from_config(cls, config):
        config = config.copy()
        model = tf.keras.utils.deserialize_keras_object(config.pop("model"))
        return cls(model=model, **config)


@tf.keras.utils.register_keras_serializable(package="Custom")
class RandomBrightnessMultiplier(layers.Layer):
    """Sample one brightness multiplier per image during training."""

    def __init__(self, brightness_range, value_range=(0, 1), seed=None, **kwargs):
        super().__init__(**kwargs)
        low, high = map(float, brightness_range)
        if not 0.0 <= low <= high < float("inf"):
            raise ValueError(
                "Brightness multipliers must be finite with 0 <= low <= high, "
                f"got {brightness_range!r}"
            )
        self.brightness_range = (low, high)
        self.value_range = tuple(sorted(value_range))
        self.seed = seed
        self._seed_generator = tf.keras.random.SeedGenerator(seed) if low < high else None
        self.input_spec = layers.InputSpec(min_ndim=3, max_ndim=4)

    def _brighten(self, images):
        low, high = self.brightness_range
        multiplier = low
        if self._seed_generator is not None:
            shape = tf.concat([tf.shape(images)[:-3], [1, 1, 1]], axis=0)
            multiplier = tf.keras.random.uniform(
                shape, minval=low, maxval=high, dtype=images.dtype, seed=self._seed_generator,
            )
        return tf.clip_by_value(images * multiplier, *self.value_range)

    def call(self, inputs, training=True):
        images = tf.cast(inputs, self.compute_dtype)
        if tf.is_tensor(training):
            return tf.cond(training, lambda: self._brighten(images), lambda: images)
        return self._brighten(images) if training else images

    def get_config(self):
        return {
            **super().get_config(),
            "brightness_range": self.brightness_range,
            "value_range": self.value_range,
            "seed": self.seed,
        }


class DataAugmentation:
    """Builder for flexible data augmentation pipelines.

    Accepts a config dict, an ImageDataGenerator, an explicit list of Keras
    layers, or None, and returns a single callable layer. ImageDataGenerator
    settings configure the corresponding Keras preprocessing layers.
    """

    def __init__(self, datagen=None, image_size=(32, 32), value_range=(0, 1),
                 summary=False, training_only=False, *, logger: logging.Logger | None = None,
                 **kwargs):
        """
        Args:
            datagen: ImageDataGenerator, dict, list of layers, or None
            image_size: (H, W), used to convert pixel shifts to fractions
            value_range: (min, max) of the input pixel range for brightness and contrast
            summary: Whether to log the enabled augmentations
            training_only: Whether augmentation runs only in training mode
            logger: Logger for augmentation summaries and configuration paths
            kwargs: Additional augmentation parameters
        """
        self.datagen = datagen
        self.image_size = image_size
        self.value_range = value_range
        self.summary = summary
        self.training_only = training_only
        self.logger = logger if logger is not None else DEFAULT_LOGGER
        self.kwargs = kwargs
        self.aug_layers: List[tf.keras.layers.Layer] = []
        self.enabled: List[str] = []

    # ============================================================
    # Core Build Method
    # ============================================================
    def build(self) -> tf.keras.layers.Layer:
        """Build and return the final augmentation layer."""
        self.aug_layers.clear()
        self.enabled.clear()
        config = self._parse_config(self.datagen, self.kwargs)
        fill = {
            "fill_mode": config.get("fill_mode", "reflect"),
            "fill_value": config.get("fill_value", 0.0),
        }

        self._add_rotation_layer(config, fill)
        self._add_translation_layer(config, fill)
        self._add_zoom_layer(config, fill)
        self._add_flip_layers(config)
        self._add_shear_layer(config, fill)
        self._add_brightness_layer(config)
        self._add_contrast_layer(config)

        if self.summary:
            self._print_summary(fill["fill_mode"])

        if not self.aug_layers:
            return layers.Identity(name="data_augmentation")
        sequential = tf.keras.Sequential(self.aug_layers, name="data_augmentation")

        if self.training_only or self._contains_custom_layers(self.aug_layers):
            return TrainingAugmentationLayer(sequential, training_only=self.training_only)
        return sequential

    # ------------------- Individual Augmentation Layers -------------------
    def _add_rotation_layer(self, config: Dict[str, Any], fill: Dict[str, Any]) -> None:
        """Add a RandomRotation layer (config value in degrees)."""
        rotation = config.get("rotation", 0)
        if rotation:
            rotation_factor = rotation / 360.0  # degrees -> fraction of a full turn
            self.aug_layers.append(layers.RandomRotation(rotation_factor, **fill))
            self.enabled.append(f"Rotation({rotation}deg)")

    def _add_translation_layer(self, config: Dict[str, Any], fill: Dict[str, Any]) -> None:
        """Add a RandomTranslation layer.

        A shift whose magnitude is below 1 is a fraction of the image
        dimension; a shift of magnitude 1 or more is in pixels and is divided
        by the image width (width_shift) or height (height_shift).
        """
        width_shift = float(config.get("width_shift", 0.0))
        height_shift = float(config.get("height_shift", 0.0))

        if abs(width_shift) >= 1:
            width_shift = width_shift / self.image_size[1]
        if abs(height_shift) >= 1:
            height_shift = height_shift / self.image_size[0]

        if width_shift or height_shift:
            self.aug_layers.append(
                layers.RandomTranslation(height_shift, width_shift, **fill)
            )
            self.enabled.append(f"Translation(height={height_shift:.3f}, width={width_shift:.3f})")

    def _add_zoom_layer(self, config: Dict[str, Any], fill: Dict[str, Any]) -> None:
        """Add a RandomZoom layer."""
        zoom = config.get("zoom", None)
        if zoom:
            if isinstance(zoom, (float, int)):
                zoom = (1 - zoom, 1 + zoom)
            height_factor = (zoom[0] - 1.0, zoom[1] - 1.0)
            self.aug_layers.append(
                layers.RandomZoom(height_factor=height_factor, width_factor=height_factor, **fill)
            )
            self.enabled.append(f"Zoom({zoom})")

    def _add_flip_layers(self, config: Dict[str, Any]) -> None:
        """Add horizontal and/or vertical RandomFlip layers."""
        if config.get("horizontal_flip", False):
            self.aug_layers.append(layers.RandomFlip("horizontal"))
            self.enabled.append("Flip(horizontal)")

        if config.get("vertical_flip", False):
            self.aug_layers.append(layers.RandomFlip("vertical"))
            self.enabled.append("Flip(vertical)")

    def _add_shear_layer(self, config: Dict[str, Any], fill: Dict[str, Any]) -> None:
        """Add a RandomShear layer if available in the current Keras version."""
        shear = config.get("shear", 0)
        if shear and hasattr(layers, "RandomShear"):
            shear_factor = shear * (np.pi / 180)
            self.aug_layers.append(layers.RandomShear(shear_factor, **fill))
            self.enabled.append(f"Shear({shear}deg)")

    def _add_brightness_layer(self, config: Dict[str, Any]) -> None:
        """Use a multiplier range for pairs and an additive factor for scalars."""
        brightness = config.get("brightness")
        if not brightness:
            return
        if np.isscalar(brightness):
            layer = layers.RandomBrightness(float(brightness), value_range=self.value_range)
        else:
            layer = RandomBrightnessMultiplier(brightness, value_range=self.value_range)
        self.aug_layers.append(layer)
        self.enabled.append(f"Brightness({brightness})")

    def _add_contrast_layer(self, config: Dict[str, Any]) -> None:
        """Add a RandomContrast layer.

        ``channel_shift`` (ImageDataGenerator.channel_shift_range) has no
        dedicated layer in this pipeline: when truthy it is applied as the
        contrast setting and takes precedence over ``contrast``. The
        contrast setting is either a scalar factor or a (low, high) pair.
        A scalar factor is passed to Keras unchanged (values above 1 are
        treated as pixel units and divided by 255). In Keras 3.10 a scalar
        factor f is normalized to (0, f) (the lower bound is clamped to 0),
        so its sampled multipliers are [1, 1 + f] — asymmetric. A (low, high)
        pair is a range of contrast multipliers around 1; it becomes the
        symmetric deviation max(|1 - low|, |1 - high|), passed as the
        (deviation, deviation) pair Keras maps to multipliers in
        [1 - deviation, 1 + deviation] — this is the symmetric path.
        """
        contrast = config.get("channel_shift", None) or config.get("contrast", None)
        if not contrast:
            return
        if isinstance(contrast, (float, int)):
            factor = float(contrast)
            if factor > 1:
                factor /= 255.0
        else:
            low, high = sorted(contrast)
            factor = max(abs(1.0 - low), abs(1.0 - high))
            factor = (factor, factor)
        self.aug_layers.append(layers.RandomContrast(factor, value_range=self.value_range))
        deviation = factor[0] if isinstance(factor, tuple) else factor
        self.enabled.append(f"Contrast({deviation:.3f})")

    # ============================================================
    # Helper Methods
    # ============================================================
    @staticmethod
    def _contains_custom_layers(layers_list: List[tf.keras.layers.Layer]) -> bool:
        """Report whether a layer needs the custom augmentation wrapper.

        A built-in random layer belongs to a Keras or TensorFlow module and has
        a class name beginning with ``Random``.
        """
        return any(
            not (
                type(layer).__module__.startswith(("keras.", "tensorflow."))
                and type(layer).__name__.startswith("Random")
            )
            for layer in layers_list
        )

    @staticmethod
    def _legacy_shift_magnitude(shift) -> float:
        """Read the largest absolute shift in its configured units."""
        return float(np.max(np.abs(shift), initial=0))

    def _parse_config(self, datagen, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Unified config parser for the different accepted input types."""
        if isinstance(datagen, (list, tuple)):
            for layer in datagen:
                if not isinstance(layer, tf.keras.layers.Layer):
                    raise TypeError("All items in list must be tf.keras.layers.Layer instances")
                self.aug_layers.append(layer)
            return kwargs

        if isinstance(datagen, ImageDataGenerator):
            zoom = tuple(datagen.zoom_range)
            config = {
                "rotation": datagen.rotation_range,
                "width_shift": self._legacy_shift_magnitude(datagen.width_shift_range),
                "height_shift": self._legacy_shift_magnitude(datagen.height_shift_range),
                "zoom": None if zoom == (1, 1) else zoom,
                "horizontal_flip": datagen.horizontal_flip,
                "vertical_flip": datagen.vertical_flip,
                "shear": datagen.shear_range,
                "brightness": datagen.brightness_range,
                "channel_shift": datagen.channel_shift_range,
                "fill_mode": datagen.fill_mode,
                "fill_value": datagen.cval,
            }
        elif isinstance(datagen, dict):
            config = datagen.copy()
        elif datagen is None:
            config = {}
        else:
            raise TypeError("datagen must be ImageDataGenerator, dict, list, or None.")

        config.update(kwargs)
        return config

    def _print_summary(self, fill_mode: str) -> None:
        """Log a summary of the enabled augmentations."""
        if self.aug_layers:
            self.logger.info("Enabled data augmentations:")
            for i, name in enumerate(self.enabled, 1):
                self.logger.info(f"  {i:>2}. {name}")
            self.logger.info(f"  Fill mode: {fill_mode} | total layers: {len(self.aug_layers)}")
        else:
            self.logger.info("No data augmentation enabled.")

    # ============================================================
    # Visualization & Config Management
    # ============================================================
    def preview(self, image: Union[np.ndarray, tf.Tensor], num_samples: int = 5,
                figsize: Tuple[int, int] = (15, 3)) -> None:
        """Visualize the augmentation effect on a single image."""
        import matplotlib.pyplot as plt

        bounds = sorted(float(bound) for bound in self.value_range)
        if len(bounds) != 2 or bounds[0] >= bounds[1]:
            raise ValueError(
                f"value_range must be a (min, max) pair with min < max, got {self.value_range!r}"
            )
        low, high = bounds
        span = high - low
        img = tf.convert_to_tensor(image, dtype=tf.float32)
        if tf.reduce_max(img) > 1.0:
            img = img / 255.0
        # Augment in the pixel range the layers clip against, then map the
        # results back to [0, 1] for display only.
        img = img * span + low
        img = tf.expand_dims(img, 0)

        aug_layer = self.build()

        plt.figure(figsize=figsize)
        plt.suptitle("Data Augmentation Preview", fontsize=16, fontweight="bold")
        for i in range(num_samples):
            augmented = aug_layer(img, training=True)[0].numpy()
            plt.subplot(1, num_samples, i + 1)
            plt.imshow(np.clip((augmented - low) / span, 0.0, 1.0))
            plt.title(f"Sample {i + 1}")
            plt.axis("off")
        plt.tight_layout()
        plt.show()

    def save_config(self, path: Union[str, Path]) -> None:
        """Save the augmentation configuration to a YAML/JSON file."""
        config = dict(self._parse_config(self.datagen, self.kwargs))
        config["value_range"] = list(self.value_range)
        path = Path(path)

        if path.suffix in {".yaml", ".yml"}:
            with open(path, "w", encoding="utf-8") as f:
                yaml.safe_dump(config, f, default_flow_style=False, allow_unicode=True)
        elif path.suffix == ".json":
            with open(path, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
        else:
            raise ValueError("Only .yaml/.yml or .json formats are supported.")

        self.logger.info(f"Data augmentation config saved to: {path}")

    @classmethod
    def from_config_file(cls, path: Union[str, Path], image_size=(32, 32),
                         summary=False, training_only=False) -> "DataAugmentation":
        """Load an augmentation config from a YAML or JSON file.

        A file saved before value_range was persisted has no value_range key
        and loads with the default (0, 1) pixel range.
        """
        path = Path(path)
        if path.suffix in {".yaml", ".yml"}:
            with open(path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f)
        elif path.suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                config = json.load(f)
        else:
            raise ValueError("Only .yaml/.yml or .json formats are supported.")

        value_range = (0, 1)
        if isinstance(config, dict):
            value_range = tuple(config.pop("value_range", value_range))

        return cls(datagen=config, image_size=image_size, value_range=value_range,
                   summary=summary, training_only=training_only)


# ============================================================
# CutMix + MixUp Implementation
# ============================================================
class CutMixMixup:
    """Batch-level MixUp / CutMix augmentation for tf.data pipelines.

    MixUp draws one mixing weight per batch. CutMix draws a weight and cut
    box for each image and pairs images using a batch permutation. Each
    augmenter combines its configured seed with a counter that advances across
    batch calls and dataset iterations. The default base seed is 0, and a None
    seed selects a fresh random base seed. A sampled boolean tensor selects the
    transform through ``tf.cond``.

    Expects integer labels of shape ``(batch,)`` and images of shape
    ``(batch, H, W, C)``. Returns mixed images and blended label probabilities.
    """

    def __init__(self, img_size: Tuple[int, int], alpha: float = 1.0,
                 mixup_alpha: float = 0.2, p_mixup: float = 0.5,
                 num_classes: int = 10, *, seed: int | None = 0):
        self.img_size = img_size
        self.alpha = alpha                # CutMix Beta(alpha, alpha)
        self.mixup_alpha = mixup_alpha    # MixUp Beta(alpha, alpha)
        self.p_mixup = p_mixup
        self.num_classes = num_classes
        with tf.device("/CPU:0"):
            base_seed = randbits(63) if seed is None else seed
            self._base_seed = tf.constant([base_seed, 0], dtype=tf.int64)
            self._seed_counter = tf.Variable(
                0, dtype=tf.int64, trainable=False, name="mix_seed_counter",
            )

    def _fresh_seed(self) -> tf.Tensor:
        """Reserve one counter value atomically and derive a stateless seed."""
        step = tf.raw_ops.ResourceCountUpTo(
            resource=self._seed_counter.handle, limit=2**63 - 1, T=tf.int64,
        )
        return tf.random.experimental.stateless_fold_in(self._base_seed, step + 1)

    def _sample_lambda(self, alpha: float, seed: tf.Tensor | None = None) -> tf.Tensor:
        """Sample lambda ~ Beta(alpha, alpha) with TF stateless ops (scalar).

        Draws two independent Gamma(alpha) samples from seeds split off
        ``seed`` (a fresh counter-derived seed when omitted) and divides
        the first by their sum plus a small epsilon.
        """
        if seed is None:
            seed = self._fresh_seed()
        seed_a, seed_b = tf.unstack(tf.random.experimental.stateless_split(seed, num=2))
        g1 = tf.random.stateless_gamma((1,), alpha=alpha, seed=seed_a, dtype=tf.float32)
        g2 = tf.random.stateless_gamma((1,), alpha=alpha, seed=seed_b, dtype=tf.float32)
        return tf.reshape(g1 / (g1 + g2 + 1e-12), ())

    def _mix_labels(self, labels: tf.Tensor, index: tf.Tensor,
                    lam: tf.Tensor) -> tf.Tensor:
        """Blend one-hot labels of the original and shuffled batches."""
        y_a = tf.one_hot(labels, self.num_classes, dtype=tf.float32)
        y_b = tf.one_hot(tf.gather(labels, index), self.num_classes, dtype=tf.float32)
        lam = tf.reshape(tf.cast(lam, tf.float32), (-1, 1))
        return lam * y_a + (1.0 - lam) * y_b

    def _mixup(self, images: tf.Tensor, labels: tf.Tensor,
               seed: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        seed_lam, seed_index = tf.unstack(
            tf.random.experimental.stateless_split(seed, num=2))
        lam = self._sample_lambda(self.mixup_alpha, seed_lam)
        index = tf.random.experimental.stateless_shuffle(
            tf.range(tf.shape(images)[0]), seed=seed_index)
        mixed_images = lam * images + (1.0 - lam) * tf.gather(images, index)
        return mixed_images, self._mix_labels(labels, index, lam)

    def _cutmix(self, images: tf.Tensor, labels: tf.Tensor,
                seed: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """CutMix with a per-sample lambda, box position and partner."""
        batch_size = tf.shape(images)[0]
        seed_lam, seed_box, seed_index = tf.unstack(
            tf.random.experimental.stateless_split(seed, num=3))

        g1_seed, g2_seed = tf.unstack(
            tf.random.experimental.stateless_split(seed_lam, num=2))
        g1 = tf.random.stateless_gamma((batch_size,), alpha=self.alpha, seed=g1_seed,
                                       dtype=tf.float32)
        g2 = tf.random.stateless_gamma((batch_size,), alpha=self.alpha, seed=g2_seed,
                                       dtype=tf.float32)
        lam = g1 / (g1 + g2 + 1e-12)                                # (batch,)

        index = tf.random.experimental.stateless_shuffle(
            tf.range(batch_size), seed=seed_index)

        h = int(self.img_size[0])
        w = int(self.img_size[1])

        # Per-sample cut box size: area fraction (1 - lam) of the full image
        cut_rat = tf.sqrt(1.0 - lam)
        cut_w = tf.cast(float(w) * cut_rat, tf.int32)
        cut_h = tf.cast(float(h) * cut_rat, tf.int32)

        cx_seed, cy_seed = tf.unstack(
            tf.random.experimental.stateless_split(seed_box, num=2))
        cx = tf.random.stateless_uniform((batch_size,), seed=cx_seed, minval=0, maxval=w,
                                         dtype=tf.int32)
        cy = tf.random.stateless_uniform((batch_size,), seed=cy_seed, minval=0, maxval=h,
                                         dtype=tf.int32)

        x1 = tf.clip_by_value(cx - cut_w // 2, 0, w)
        y1 = tf.clip_by_value(cy - cut_h // 2, 0, h)
        x2 = tf.clip_by_value(cx + cut_w // 2, 0, w)
        y2 = tf.clip_by_value(cy + cut_h // 2, 0, h)

        # Per-sample binary mask: 1 inside the cut box, 0 elsewhere
        rows = tf.range(h)[None, :, None]
        cols = tf.range(w)[None, None, :]
        in_y = tf.logical_and(rows >= y1[:, None, None], rows < y2[:, None, None])
        in_x = tf.logical_and(cols >= x1[:, None, None], cols < x2[:, None, None])
        mask = tf.cast(tf.logical_and(in_y, in_x), images.dtype)[:, :, :, None]

        mixed_images = images * (1.0 - mask) + tf.gather(images, index) * mask

        # Adjust lambda for the actual (clipped) box area of each sample
        box_area = tf.cast((x2 - x1) * (y2 - y1), tf.float32)
        lam_adjusted = 1.0 - box_area / float(w * h)
        return mixed_images, self._mix_labels(labels, index, lam_adjusted)

    def __call__(self, images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        """Randomly apply MixUp or CutMix to a batch (graph-trace safe)."""
        labels = tf.cast(labels, tf.int32)
        seed = self._fresh_seed()
        use_mixup = tf.random.stateless_uniform(
            (), seed=seed, minval=0.0, maxval=1.0) < self.p_mixup
        branch_seed = tf.random.experimental.stateless_fold_in(seed, 1)
        return tf.cond(
            use_mixup,
            lambda: self._mixup(images, labels, branch_seed),
            lambda: self._cutmix(images, labels, branch_seed),
        )


# ===================== Test Function =====================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Testing Data Augmentation module...")

    builder = DataAugmentation(
        datagen={
            "rotation": 15,
            "horizontal_flip": True,
            "zoom": 0.2,
            "brightness": (0.8, 1.2),
        },
        summary=True,
    )

    builder.save_config("aug_config.yaml")

    sample_image = tf.random.uniform((32, 32, 3), 0, 1)
    builder.preview(sample_image, num_samples=5)

    # Smoke-test CutMixMixup inside a tf.data map (graph tracing)
    augmenter = CutMixMixup(img_size=(32, 32), num_classes=10)
    ds = tf.data.Dataset.from_tensor_slices(
        (tf.random.uniform((64, 32, 32, 3)), tf.random.uniform((64,), 0, 10, tf.int32))
    ).batch(8).map(augmenter)
    lambdas = set()
    for imgs, lbls in ds.take(4):
        assert imgs.shape == (8, 32, 32, 3) and lbls.shape == (8, 10)
        lambdas.add(float(tf.reduce_max(lbls).numpy()))
    print(f"CutMixMixup graph-mode smoke test passed; distinct label maxima: {len(lambdas)}")
