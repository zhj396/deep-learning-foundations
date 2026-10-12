# -*- coding: utf-8 -*-
"""
Standalone ONNX exporter: TF SavedModel -> ONNX (via tf2onnx).

Produces the model.onnx deployment artifact, consumable by ONNX Runtime and
any other ONNX-compatible runtime.
train.py calls export_saved_model_to_onnx() automatically after training;
this script can also convert an existing SavedModel without retraining
(useful for models trained on Kaggle and downloaded locally).

I/O contract (identical to the SavedModel):
- Input:  NHWC float32 with a dynamic batch dimension. tf2onnx names the
  input tensor and the symbolic batch dimension of the ONNX graph (for
  example ``unk__...``); the spatial dimensions are (H, W) with 3 channels.
  The model expects the input already preprocessed for its model_type:
    cnn, resnet     pixels in [0, 1]
    efficientnetb0  pixels in [0, 255]; rescaling and normalization are
                    layers inside the model
    resnet50        keras.applications resnet50 caffe-mode preprocessing:
                    channels reordered RGB to BGR and the ImageNet channel
                    means subtracted, on [0, 255]
- Output: softmax probabilities, shape (N, num_classes) with a dynamic
  first dimension

Usage:
    python export_onnx.py --model-type cnn
        # converts <training root>/artifacts/cnn/saved_model -> .../model.onnx
    python export_onnx.py --saved-model /path/to/saved_model --output /path/out.onnx
"""

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

DEFAULT_LOGGER = logging.getLogger("train")

DEFAULT_OPSET = 17


def export_saved_model_to_onnx(saved_model_dir: str | Path,
                               onnx_path: str | Path,
                               opset: int = DEFAULT_OPSET, *,
                               logger: logging.Logger | None = None) -> Path:
    """Convert a TF SavedModel with tf2onnx and publish the completed ONNX file.

    Once the SavedModel input has been checked, the destination is cleared
    before the conversion attempt.

    Args:
        saved_model_dir: Directory containing saved_model.pb.
        onnx_path: Destination .onnx file outside the SavedModel directory.
        opset: ONNX opset version.
        logger: Training logger when called from the training pipeline.

    Returns:
        Path to the written .onnx file.

    Raises:
        FileNotFoundError: saved_model_dir does not look like a SavedModel.
        ValueError: onnx_path overlaps the SavedModel or has an invalid suffix.
        RuntimeError: tf2onnx conversion failed.
    """
    logger = logger if logger is not None else DEFAULT_LOGGER
    saved_model_dir = Path(saved_model_dir)
    onnx_path = Path(onnx_path)
    saved_model_file = saved_model_dir / "saved_model.pb"
    source_root = saved_model_dir.resolve()
    output_path = onnx_path.resolve()
    # abspath normalises ".." without resolving links, so a symlinked SavedModel
    # component (assets/, variables/) still shows up as a destination inside the
    # SavedModel directory and is rejected, as the documented contract requires.
    lexical_root = Path(os.path.abspath(saved_model_dir))
    lexical_output = Path(os.path.abspath(onnx_path))
    if (
        output_path.is_relative_to(source_root)
        or onnx_path.parent.resolve().is_relative_to(source_root)
        or lexical_output.is_relative_to(lexical_root)
        or output_path == saved_model_file.resolve()
    ):
        raise ValueError("ONNX output must be separate from the SavedModel input files")
    if onnx_path.suffix.lower() != ".onnx":
        raise ValueError(f"ONNX output must have a .onnx suffix: {onnx_path}")

    if not saved_model_file.is_file():
        raise FileNotFoundError(
            f"Not a SavedModel directory (saved_model.pb missing): {saved_model_dir}"
        )

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.unlink(missing_ok=True)

    with TemporaryDirectory(dir=onnx_path.parent, prefix=".onnx-") as staging:
        staged_path = Path(staging) / onnx_path.name
        cmd = [
            sys.executable, "-m", "tf2onnx.convert",
            "--saved-model", str(saved_model_dir),
            "--output", str(staged_path),
            "--opset", str(opset),
        ]
        logger.info(f"Exporting ONNX: {' '.join(cmd)}")

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"tf2onnx failed (exit {result.returncode}):\n{result.stderr[-2000:]}")
            raise RuntimeError(f"ONNX export failed for {saved_model_dir}")
        if not staged_path.is_file() or staged_path.stat().st_size == 0:
            raise RuntimeError(f"tf2onnx did not write an ONNX model for {saved_model_dir}")
        staged_path.replace(onnx_path)

    logger.info(f"Saved ONNX model: {onnx_path.resolve()}")
    return onnx_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Export a trained SavedModel to ONNX")
    parser.add_argument("--model-type", type=str,
                        choices=["cnn", "resnet", "resnet50", "efficientnetb0"],
                        default=None,
                        help="Model name under the default artifacts directory")
    parser.add_argument("--artifacts-dir", type=Path,
                        help="Artifacts root (defaults to the training root's artifacts directory)")
    parser.add_argument("--saved-model", type=str, default=None,
                        help="Explicit SavedModel directory (overrides --model-type)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output .onnx path outside the SavedModel directory")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET, help="ONNX opset")
    args = parser.parse_args()

    if args.saved_model:
        saved_model_dir = Path(args.saved_model)
        onnx_path = Path(args.output or saved_model_dir.parent / "model.onnx")
    elif args.model_type:
        artifacts_dir = args.artifacts_dir
        if artifacts_dir is None:
            from config import ProjectEnv

            artifacts_dir = ProjectEnv().root_dir / "artifacts"
        model_dir = artifacts_dir / args.model_type
        saved_model_dir = model_dir / "saved_model"
        onnx_path = Path(args.output or model_dir / "model.onnx")
    else:
        parser.error("Provide either --model-type or --saved-model")

    export_saved_model_to_onnx(saved_model_dir, onnx_path, opset=args.opset)
    print(f"ONNX export completed: {onnx_path}")


if __name__ == "__main__":
    main()
