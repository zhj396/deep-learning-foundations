# -*- coding: utf-8 -*-
"""
CIFAR Configuration Module:
1. Environment detection (Colab, Kaggle, local Jupyter, plain script)
2. Logging system setup
3. Command-line arguments and config files (.yaml/.json)
"""

import copy
import os
import sys
import json
import random
import logging
import argparse
from numbers import Integral, Real
from pathlib import Path
from dataclasses import dataclass, field, fields
from threading import Lock
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
import yaml

# Default input shape per model type. Transfer-learning backbones are
# pretrained at 224x224; the two from-scratch models use native 32x32.
DEFAULT_INPUT_SHAPES: Dict[str, Tuple[int, int, int]] = {
    "cnn": (32, 32, 3),
    "resnet": (32, 32, 3),
    "resnet50": (224, 224, 3),
    "efficientnetb0": (224, 224, 3),
}
MIN_INPUT_SPATIAL_SIZES = {"cnn": 8, "resnet": 1, "resnet50": 32, "efficientnetb0": 32}

MODEL_TYPES = tuple(DEFAULT_INPUT_SHAPES.keys())
LR_MODES = ("cosine", "plateau")
TRAINING_MODES = ("sanity", "full")


# ============================================================
# Environment Detection
# ============================================================
class ProjectEnv:
    """Detect the runtime environment and determine the project root directory.

    The root anchors all output directories (checkpoints/, artifacts/, logs).
    For local runs it is the ``cifar10/`` directory that contains ``train/``,
    regardless of the current working directory.
    """

    def __init__(self) -> None:
        self.root_dir: Path = self._detect_root_dir()

    @staticmethod
    def _detect_root_dir() -> Path:
        """Return the project root based on the execution environment."""
        try:
            # Google Colab
            if "google.colab" in sys.modules:
                return Path("/content")

            # Kaggle Notebook
            if Path("/kaggle/working").exists():
                return Path("/kaggle/working")
        except Exception as e:  # pragma: no cover - defensive
            print(f"[WARNING] Environment detection failed: {e}", file=sys.stderr)

        # Local script / Jupyter: anchor to the cifar10/ directory that
        # contains train/ (config.py lives in train/), never to the cwd.
        return Path(__file__).resolve().parent.parent


# ============================================================
# Logging System
# ============================================================
_logger_setup_lock = Lock()


class _StdoutHandler(logging.StreamHandler):
    """Console handler that writes to the current ``sys.stdout``."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    def emit(self, record: logging.LogRecord) -> None:
        self.stream = sys.stdout
        super().emit(record)


def setup_logger(log_dir: Path, name: str = "train", level: int = logging.INFO) -> logging.Logger:
    """Set up console and per-path file logging.

    The shared ``name`` logger owns the console handler and serves as the
    fallback logger for the training modules. Each output path gets its own
    child logger with a dedicated file handler. Child records propagate only
    to the shared logger.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = (log_dir / f"{name}.log").resolve()
    # Encode the path as a single component of the logger name.
    logger = logging.getLogger(f"{name}.{os.fsencode(log_path).hex()}")
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    with _logger_setup_lock:
        console_logger = logging.getLogger(name)
        console_logger.setLevel(level)
        console_logger.propagate = False
        if not any(isinstance(handler, _StdoutHandler) for handler in console_logger.handlers):
            console_handler = _StdoutHandler()
            console_handler.setFormatter(formatter)
            console_logger.addHandler(console_handler)

        logger.setLevel(level)
        logger.propagate = True
        if logger.handlers:
            return logger

        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.info(f"Logger initialized: {log_path}")
    return logger


# ============================================================
# Global Configuration Class
# ============================================================
@dataclass
class Config:
    """Global configuration parameters for the CIFAR-10 project."""

    # ---------------- Data Parameters ----------------
    seed: Optional[int] = field(
        default=42,
        metadata={"help": "Random seed for reproducibility (data split, init, augmentation)"},
    )
    val_split_ratio: float = field(
        default=0.2,
        metadata={"help": "Validation set split ratio", "range": "(0, 1)"},
    )
    class_names: List[str] = field(
        default_factory=lambda: [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ],
        metadata={"help": "CIFAR-10 class names"},
    )

    # ---------------- Model Parameters ----------------
    input_shape: Optional[Tuple[int, int, int]] = field(
        default=None,
        metadata={"help": "RGB input image shape (H, W, 3). None = auto-select by model_type "
                          "(32x32x3 for cnn/resnet, 224x224x3 for pretrained backbones)"},
    )
    num_classes: int = field(
        default=10,
        metadata={"help": "Number of classification classes"},
    )
    model_type: str = field(
        default="cnn",
        metadata={"help": "Model architecture type", "choices": list(MODEL_TYPES)},
    )

    # ---------------- Training Parameters ----------------
    batch_size: int = field(
        default=128,
        metadata={"help": "Global training batch size, a multiple of the replica count "
                          "under MirroredStrategy"},
    )
    epochs: int = field(
        default=30,
        metadata={"help": "Number of training epochs"},
    )
    patience: int = field(
        default=3,
        metadata={"help": "Patience (epochs) for ReduceLROnPlateau; "
                          "EarlyStopping uses patience + 3"},
    )
    label_smoothing: float = field(
        default=0.1,
        metadata={"help": "Label smoothing factor (used in BOTH training "
                          "phases so val_loss stays comparable)"},
    )
    lr_mode: str = field(
        default="plateau",
        metadata={"help": "Learning rate scheduling strategy", "choices": list(LR_MODES)},
    )
    init_lr: float = field(
        default=1e-3,
        metadata={"help": "Initial learning rate"},
    )
    min_lr: float = field(
        default=1e-6,
        metadata={"help": "Minimum learning rate"},
    )
    factor: float = field(
        default=0.5,
        metadata={"help": "Learning rate reduction factor (plateau mode)"},
    )
    cosine_restart_epochs: int = field(
        default=10,
        metadata={"help": "Length of the first cosine decay cycle in epochs; "
                          "each next cycle doubles (cosine mode)"},
    )
    mode: str = field(
        default="full",
        metadata={"help": "Training mode", "choices": list(TRAINING_MODES)},
    )

    # ---------------- Fine-tuning Parameters ----------------
    fine_epochs: int = field(
        default=20,
        metadata={"help": "Fine-tuning epochs (phase 2 for pretrained backbones)"},
    )
    fine_tune_lr: float = field(
        default=1e-5,
        metadata={"help": "Fine-tuning learning rate"},
    )
    fine_tune_at: Optional[int] = field(
        default=None,
        metadata={"help": "Layer index to start unfreezing from"},
    )
    fine_tune_ratio: Optional[float] = field(
        default=None,
        metadata={"help": "Unfreeze ratio (e.g. 0.2 = last 20% of backbone layers)",
                  "range": "(0, 1]"},
    )

    # ---------------- Data Augmentation Parameters ----------------
    augmentation: Optional[Dict[str, Any]] = field(
        default=None,
        metadata={"help": "Augmentation config dict (see data_aug.DataAugmentation)"},
    )
    use_mix: bool = field(
        default=False,
        metadata={"help": "Whether to use MixUp and CutMix batch augmentation"},
    )

    # ---------------- Path Parameters ----------------
    root_dir: Path = field(
        default_factory=lambda: ProjectEnv().root_dir,
        metadata={"help": "Project root directory (anchor for all outputs)"},
    )

    # Auto-generated paths (not serialized)
    ckpt_dir: Path = field(init=False)
    fig_dir: Path = field(init=False)
    log_dir: Path = field(init=False)
    artifacts_dir: Path = field(init=False)

    # ---------------- Runtime Components ----------------
    logger: Optional[logging.Logger] = field(
        default=None,
        repr=False,
        metadata={"help": "Logger instance"},
    )

    # ============================================================
    # Post-initialization logic
    # ============================================================
    def __post_init__(self) -> None:
        """Validate inputs, create directories, set up logger and seed."""
        if self.model_type not in DEFAULT_INPUT_SHAPES:
            raise ValueError(
                f"Unsupported model_type: {self.model_type!r}. Choices: {list(MODEL_TYPES)}"
            )
        if self.lr_mode not in LR_MODES:
            raise ValueError(f"Unsupported lr_mode: {self.lr_mode!r}. Choices: {list(LR_MODES)}")
        if self.mode not in TRAINING_MODES:
            raise ValueError(f"mode must be one of {list(TRAINING_MODES)}, got {self.mode!r}")
        for field_name, value in (
            ("epochs", self.epochs),
            ("batch_size", self.batch_size),
            ("fine_epochs", self.fine_epochs),
            ("cosine_restart_epochs", self.cosine_restart_epochs),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        if not self.init_lr > 0:
            raise ValueError(f"init_lr must be positive, got {self.init_lr}")
        if self.lr_mode == "cosine" and not 0.0 <= self.min_lr < self.init_lr:
            raise ValueError(
                f"min_lr must be in [0, init_lr) in cosine mode, "
                f"got min_lr={self.min_lr}, init_lr={self.init_lr}"
            )
        if not 0.0 < self.val_split_ratio < 1.0:
            raise ValueError(f"val_split_ratio must be in (0, 1), got {self.val_split_ratio}")
        ratio = self.fine_tune_ratio
        if ratio is not None and (
            not isinstance(ratio, Real) or isinstance(ratio, bool) or not 0.0 < ratio <= 1.0
        ):
            raise ValueError(f"fine_tune_ratio must be a number in (0, 1], got {ratio!r}")
        index = self.fine_tune_at
        if index is not None and (
            isinstance(index, bool) or not isinstance(index, Integral) or index < 0
        ):
            raise ValueError(f"fine_tune_at must be a non-negative integer, got {index!r}")

        # Resolve input shape from model type when not set explicitly.
        if self.input_shape is None:
            self.input_shape = DEFAULT_INPUT_SHAPES[self.model_type]
        else:
            shape_error = (
                "input_shape must contain positive integers (H, W, 3), "
                f"got {self.input_shape!r}"
            )
            try:
                shape = tuple(self.input_shape)
            except TypeError:
                raise ValueError(shape_error) from None
            if (
                len(shape) != 3
                or any(
                    isinstance(dim, bool) or not isinstance(dim, Integral) or dim <= 0
                    for dim in shape
                )
                or shape[2] != 3
            ):
                raise ValueError(shape_error)
            self.input_shape = (int(shape[0]), int(shape[1]), 3)

        min_size = MIN_INPUT_SPATIAL_SIZES[self.model_type]
        if min(self.input_shape[:2]) < min_size:
            raise ValueError(
                f"input_shape height and width must be at least {min_size} for "
                f"{self.model_type}, got {self.input_shape}"
            )

        self.ckpt_dir = self.root_dir / "checkpoints" / self.model_type
        self.fig_dir = self.ckpt_dir / "figures"
        self.log_dir = self.ckpt_dir / "logs"
        self.artifacts_dir = self.root_dir / "artifacts"

        for directory in [self.ckpt_dir, self.fig_dir, self.log_dir, self.artifacts_dir]:
            directory.mkdir(parents=True, exist_ok=True)

        if self.logger is None:
            self.logger = setup_logger(self.log_dir, name="train")
        self.logger.info(f"Project root directory: {self.root_dir}")

        if self.seed is not None:
            self._set_seed()

        self._validate_fine_tune_params()

    def _set_seed(self) -> None:
        """Seed Python, NumPy, and TensorFlow and enable deterministic TensorFlow operations."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)
        tf.config.experimental.enable_op_determinism()

    def _validate_fine_tune_params(self) -> None:
        """Validate fine-tuning parameters (ratio wins over index if both set)."""
        if self.fine_tune_at is not None and self.fine_tune_ratio is not None:
            self.logger.warning(
                "Both fine_tune_at and fine_tune_ratio are set. "
                "fine_tune_ratio will be used and fine_tune_at ignored."
            )
            self.fine_tune_at = None

    @property
    def use_augmentation(self) -> bool:
        """Return True if data augmentation is enabled."""
        return bool(self.augmentation)

    # ============================================================
    # Utility Methods
    # ============================================================
    def to_dict(self) -> Dict[str, Any]:
        """Return a clean, serializable configuration dictionary."""
        # Copy the serializable fields one by one: asdict() deep-copies every
        # field value before the caller can drop it, and a hand-built
        # logging.Logger (not registered with logging.getLogger) raises
        # PicklingError from __reduce__, so it must never be copied.
        config_dict = {
            item.name: copy.deepcopy(getattr(self, item.name))
            for item in fields(self)
            if item.name not in ("logger", "ckpt_dir", "fig_dir", "log_dir", "artifacts_dir")
        }

        # Convert Path objects to strings
        for k, v in config_dict.items():
            if isinstance(v, Path):
                config_dict[k] = str(v)

        return config_dict

    def to_json(self, indent: int = 2) -> str:
        """Return the configuration as a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path = "config.json") -> None:
        """Save the configuration to a JSON file (kept next to exported models)."""
        path = Path(path)
        path.write_text(self.to_json(), encoding="utf-8")
        if self.logger:
            self.logger.info(f"Configuration saved to: {path.resolve()}")

    @classmethod
    def load_file_dict(cls, path: str | Path) -> Dict[str, Any]:
        """Read a YAML or JSON config file into Config constructor arguments."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            if path.suffix in {".yaml", ".yml"}:
                data = yaml.safe_load(f)
            elif path.suffix == ".json":
                data = json.load(f)
            else:
                raise ValueError(
                    f"Unsupported file format: {path.suffix}. Only .yaml/.yml/.json supported."
                )

        if not isinstance(data, dict):
            raise ValueError(
                f"Configuration file {path} must contain a mapping of Config fields, "
                f"got {type(data).__name__}"
            )

        # Convert string paths back to Path objects
        if isinstance(data.get("root_dir"), str):
            data["root_dir"] = Path(data["root_dir"])

        # Convert list shapes back to tuples
        if isinstance(data.get("input_shape"), list):
            data["input_shape"] = tuple(data["input_shape"])

        # Remove auto-generated fields (recomputed in __post_init__)
        for k in ("ckpt_dir", "fig_dir", "log_dir", "artifacts_dir"):
            data.pop(k, None)

        return data

    @classmethod
    def from_file(cls, path: str | Path) -> "Config":
        """Load configuration from a YAML or JSON file."""
        return cls(**cls.load_file_dict(path))

    def __repr__(self) -> str:
        return f"Config(\n{self.to_json(indent=2)}\n)"


# ============================================================
# Argument Parsing
# ============================================================
def parse_shape(value: str) -> Tuple[int, int, int]:
    """Convert a string like '224,224,3' into the tuple (224, 224, 3)."""
    try:
        parts = value.replace("(", "").replace(")", "").replace(" ", "").split(",")
        if len(parts) != 3:
            raise ValueError(f"Expected 3 values, got {len(parts)}")
        return tuple(int(p) for p in parts)  # type: ignore[return-value]
    except Exception as e:
        raise argparse.ArgumentTypeError(f"Invalid input shape: {value!r}, error: {e}")


_AUGMENTATION_CLI_KEYS = (
    "width_shift", "height_shift", "horizontal_flip", "vertical_flip",
    "rotation", "zoom", "brightness", "contrast",
)


def _build_parser(suppress_defaults: bool = False) -> argparse.ArgumentParser:
    """Build the CLI parser.

    With ``suppress_defaults`` every argument default is argparse.SUPPRESS,
    so the parsed namespace contains only the flags that were passed.
    """

    def default(value):
        return argparse.SUPPRESS if suppress_defaults else value

    class EnglishHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs, width=100, max_help_position=40)

    parser = argparse.ArgumentParser(
        description="CIFAR-10 Training Configuration",
        formatter_class=EnglishHelpFormatter,
    )

    # Configuration source
    config_group = parser.add_argument_group("Configuration Source")
    config_group.add_argument("--config", type=str,
                              help="Load configuration from a YAML/JSON file; flags passed "
                                   "on the command line override the file values")

    # Data parameters
    data_group = parser.add_argument_group("Data Parameters")
    data_group.add_argument("--seed", type=int, default=default(42), help="Random seed")
    data_group.add_argument("--val-split", type=float, default=default(0.2),
                            dest="val_split_ratio", help="Validation split ratio")
    data_group.add_argument("--input-shape", type=parse_shape, default=default(None),
                            help="RGB input shape (height,width,3); default: auto by model type")

    # Training parameters
    training_group = parser.add_argument_group("Training Parameters")
    training_group.add_argument("--batch-size", type=int, default=default(128),
                                help="Global batch size, a multiple of the replica count")
    training_group.add_argument("--epochs", type=int, default=default(30),
                                help="Number of training epochs (a positive integer)")
    training_group.add_argument("--patience", type=int, default=default(3),
                                help="Patience for LR reduction")
    training_group.add_argument("--label-smoothing", type=float, default=default(0.1),
                                help="Label smoothing")
    training_group.add_argument("--lr-mode", type=str, choices=list(LR_MODES),
                                default=default("plateau"), help="Learning rate mode")
    training_group.add_argument("--init-lr", type=float, default=default(1e-3),
                                help="Initial learning rate")
    training_group.add_argument("--min-lr", type=float, default=default(1e-6),
                                help="Minimum learning rate")
    training_group.add_argument("--factor", type=float, default=default(0.5),
                                help="LR reduction factor")
    training_group.add_argument("--cosine-restart-epochs", type=int, default=default(10),
                                help="Length of the first cosine cycle (a positive epoch count)")
    training_group.add_argument("--mode", type=str, choices=list(TRAINING_MODES),
                                default=default("full"), help="Training mode")

    # Model parameters
    model_group = parser.add_argument_group("Model Parameters")
    model_group.add_argument("--model-type", type=str, choices=list(MODEL_TYPES),
                             default=default("cnn"), help="Model architecture")

    # Fine-tuning parameters
    fine_tune_group = parser.add_argument_group("Fine-tuning Parameters")
    fine_tune_group.add_argument("--fine-epochs", type=int, default=default(20),
                                 help="Number of fine-tuning epochs (a positive integer)")
    fine_tune_group.add_argument("--fine-tune-lr", type=float, default=default(1e-5),
                                 help="Fine-tuning learning rate")
    fine_tune_group.add_argument("--fine-tune-at", type=int, default=default(None),
                                 help="Unfreeze backbone from this layer index")
    fine_tune_group.add_argument("--fine-tune-ratio", type=float, default=default(None),
                                 help="Unfreeze ratio in (0, 1] (0.2 = last 20%% of layers)")

    # Augmentation parameters
    aug_group = parser.add_argument_group("Data Augmentation Parameters")
    aug_group.add_argument("--width-shift", type=float, default=default(None),
                           help="Width shift (|v| < 1: image fraction, >= 1: pixels)")
    aug_group.add_argument("--height-shift", type=float, default=default(None),
                           help="Height shift (|v| < 1: image fraction, >= 1: pixels)")
    aug_group.add_argument("--horizontal-flip", action="store_true",
                           default=default(False), help="Enable horizontal flip")
    aug_group.add_argument("--vertical-flip", action="store_true",
                           default=default(False), help="Enable vertical flip")
    aug_group.add_argument("--rotation", type=float, default=default(None),
                           help="Rotation range (degrees)")
    aug_group.add_argument("--zoom", type=float, default=default(None), help="Zoom range")
    aug_group.add_argument("--brightness", type=float, nargs=2, default=default(None),
                           help="Brightness multiplier range (e.g. 0.8 1.2)")
    aug_group.add_argument("--contrast", type=float, nargs=2, default=default(None),
                           help="Contrast multiplier range (e.g. 0.8 1.2)")
    aug_group.add_argument("--use-mix", action="store_true", default=default(False),
                           help="Enable MixUp and CutMix")

    return parser


def _apply_cli_overrides(data: Dict[str, Any], explicit: Dict[str, Any]) -> List[str]:
    """Apply explicit CLI flags and return the names of the applied overrides."""
    overridden = []
    for key, value in explicit.items():
        if key == "config":
            continue
        if key in _AUGMENTATION_CLI_KEYS:
            augmentation = dict(data.get("augmentation") or {})
            if value == 0:
                if key not in augmentation:
                    continue
                del augmentation[key]
            else:
                augmentation[key] = value
            data["augmentation"] = augmentation or None
        else:
            data[key] = value
        overridden.append(key)
    return overridden


def parse_args(argv: List[str] | None = None) -> Config:
    """Parse command-line arguments and return a Config instance.

    With ``--config FILE`` the file supplies the base configuration; any
    flag also given on the command line overrides the matching field.
    """
    args = _build_parser().parse_args(argv)

    if args.config:
        data = Config.load_file_dict(args.config)
        explicit = vars(_build_parser(suppress_defaults=True).parse_args(argv))
        overridden = sorted(_apply_cli_overrides(data, explicit))
        config = Config(**data)
        config.logger.info(f"Loaded configuration from: {args.config}")
        if overridden:
            config.logger.info(f"CLI flags overriding the config file: {', '.join(overridden)}")
        return config

    # Build the augmentation config from individual flags.
    # Skip values that are None/False/zero so that e.g. "--rotation 0"
    # does not silently enable an empty augmentation pipeline.
    aug_mapping = {
        "width_shift": args.width_shift,
        "height_shift": args.height_shift,
        "horizontal_flip": args.horizontal_flip,
        "vertical_flip": args.vertical_flip,
        "rotation": args.rotation,
        "zoom": args.zoom,
        "brightness": args.brightness,
        "contrast": args.contrast,
    }
    augmentation_config = {
        key: value for key, value in aug_mapping.items()
        if value is not None and value is not False and value != 0
    }

    config = Config(
        seed=args.seed,
        val_split_ratio=args.val_split_ratio,
        input_shape=args.input_shape,  # None -> auto-resolved from model_type
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        label_smoothing=args.label_smoothing,
        lr_mode=args.lr_mode,
        init_lr=args.init_lr,
        min_lr=args.min_lr,
        factor=args.factor,
        cosine_restart_epochs=args.cosine_restart_epochs,
        mode=args.mode,
        model_type=args.model_type,
        fine_epochs=args.fine_epochs,
        fine_tune_lr=args.fine_tune_lr,
        fine_tune_at=args.fine_tune_at,
        fine_tune_ratio=args.fine_tune_ratio,
        augmentation=augmentation_config or None,
        use_mix=args.use_mix,
    )

    config.logger.info(config)
    return config


if __name__ == "__main__":
    cfg = parse_args()
    cfg.save("config_debug.json")
    print("Configuration test completed.")
