# -*- coding: utf-8 -*-
"""
CIFAR-10 inference service (single app, pluggable backends)
===========================================================
Serves the models exported by ../train/train.py through the shared artifacts
directory (default ../artifacts, override with ARTIFACTS_DIR):

    artifacts/<model_name>/saved_model/   tf      (tf.saved_model)
    artifacts/<model_name>/model.tflite   tflite  (TFLite interpreter)
    artifacts/<model_name>/model.onnx     onnx    (ONNX Runtime)

BACKEND selects the startup default; requests may override it with the
`backend` field/query parameter, and the Web UI offers a backend selector.
The ONNX backend never imports TensorFlow (lazy imports in backends.py),
which keeps that deployment path TF-free for edge devices.

Features:
- Web UI (upload -> select -> predict -> CSV download) at /
- Single-image, multi-image, and ZIP batch inference
- Dynamic batching: items from concurrent requests are merged into single
  backend calls (see batcher.py), with per-item errors + timeouts
- Image sizing uses the model signature and normalization uses the model family
- Uploads use unique directories, with size limits on requests and ZIP contents

Endpoints:
    GET  /                     Web UI
    GET  /health               Default/available backends, models, batcher liveness
    GET  /model-info?model=X   Input/output signature (optional &backend=)
    POST /upload               Store images/ZIP server-side (field: files)
    GET  /uploaded_files       List stored images (including ZIP subdirectories)
    POST /predict              Inference (fields: image | zip, model, top_k, backend)
    POST /predict_from_dir     Inference on uploaded paths (JSON, optional backend)
    GET  /download/<name>      Download a result CSV
"""

import csv
import errno
import gc
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import unicodedata
import uuid
import zipfile
from collections import Counter
from contextlib import contextmanager, nullcontext
from datetime import datetime
from functools import partial, wraps
from pathlib import Path, PureWindowsPath
from time import monotonic, time
from typing import Dict, List
from zlib import adler32

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, url_for
from flask_cors import CORS
from werkzeug.exceptions import BadRequest, HTTPException, NotFound
from werkzeug.utils import secure_filename

import backends
from backends import ARTIFACTS_DIR, get_backend
from batcher import DynamicBatcher, RequestItem
from preprocessing import preprocess_image

# ==========================================================
# Configuration
# ==========================================================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("inference")

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MiB per request
MAX_ZIP_CONTENT_SIZE = 100 * 1024 * 1024
MAX_ZIP_MEMBERS = 1000
MAX_ZIP_PATH_COMPONENTS = 64
WINDOWS_DEVICE_NAME = re.compile(
    r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])", re.IGNORECASE,
)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

BACKEND = get_backend(os.environ.get("BACKEND", "onnx"))
# Backend instances are created lazily per requested backend; the startup
# default is constructed at import so request resolution can fall back to it.
BACKEND_INSTANCES = {BACKEND.name: BACKEND}
BACKENDS_LOCK = threading.Lock()


def resolve_backend(name=None):
    """Return the backend instance for a request name, defaulting to BACKEND."""
    if name is None or name == "":
        return BACKEND
    if not isinstance(name, str):
        raise BadRequest("backend must be a string")
    key = name.lower()
    if key not in backends.BACKENDS:
        raise BadRequest(
            f"Unknown backend: {name!r}. Available: {sorted(backends.BACKENDS)}"
        )
    with BACKENDS_LOCK:
        backend = BACKEND_INSTANCES.get(key)
        if backend is None:
            backend = backends.get_backend(key)
            BACKEND_INSTANCES[key] = backend
        return backend


def storage_directory(path: Path, *, create: bool = False, allow_sticky: bool = False) -> Path:
    """Return a real storage directory controlled by the service user."""
    path = Path(os.path.abspath(path))
    message = f"Unsafe storage directory: {path}"
    try:
        if path.resolve() != path:
            raise OSError(message)

        if os.name == "posix":
            uid = os.geteuid()
            # The filesystem root's owner also covers system UID mappings.
            trusted_owners = {uid, 0, Path(path.anchor).lstat().st_uid}

        for directory in (*reversed(path.parents), path):
            try:
                metadata = directory.lstat()
            except FileNotFoundError:
                if not create:
                    raise
                directory.mkdir(mode=0o700, exist_ok=True)
                metadata = directory.lstat()
            if not stat.S_ISDIR(metadata.st_mode):
                raise OSError(message)

            if os.name != "posix":
                continue
            shared_write = metadata.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
            sticky = metadata.st_mode & stat.S_ISVTX
            if directory != path:
                if metadata.st_uid not in trusted_owners or (shared_write and not sticky):
                    raise PermissionError(f"{message}: unsafe ancestor {directory}")
            elif allow_sticky and shared_write and sticky and metadata.st_uid in trusted_owners:
                continue
            elif metadata.st_uid != uid or shared_write:
                raise PermissionError(
                    f"{message}: directory must be owned and writable by the service user only"
                )

        if path.resolve(strict=True) != path:
            raise OSError(message)
    except RuntimeError as exc:
        raise OSError(message) from exc
    return path


DEFAULT_STORAGE_DIR = Path(tempfile.gettempdir()).resolve()
STORAGE_DIR = Path(os.path.abspath(os.environ.get("INFERENCE_STORAGE_DIR") or DEFAULT_STORAGE_DIR))
STORAGE_DIR = storage_directory(
    STORAGE_DIR, create=True, allow_sticky=STORAGE_DIR == DEFAULT_STORAGE_DIR,
)
UPLOAD_DIR = storage_directory(STORAGE_DIR / "cifar10_inference_uploads", create=True)
RESULT_DIR = storage_directory(STORAGE_DIR / "cifar10_inference_results", create=True)
UPLOAD_STAGING_PREFIX = ".upload-"
UPLOAD_DIRECTORY_NAME = re.compile(r"[0-9a-f]{32}")
RESULT_FILENAME = re.compile(r"results_[0-9]{8}_[0-9]{6}_(?:[0-9a-f]{6}|[0-9a-f]{32})\.csv")
STORAGE_RETENTION_SECONDS = 24 * 60 * 60
STORAGE_CLEANUP_INTERVAL_SECONDS = 60
STORAGE_LOCK = threading.Lock()
_uploads_in_use: Counter[Path] = Counter()
_next_storage_cleanup_at = float("-inf")

# One dynamic batcher per (backend, model), lazily created (see get_batcher)
BATCHERS: Dict[str, DynamicBatcher] = {}
BATCHERS_LOCK = threading.Lock()


# ==========================================================
# Helpers
# ==========================================================
def collect_garbage(func):
    """Run gc.collect() after the request (numpy/PIL buffers add up in batches)."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        finally:
            gc.collect()
    return wrapper


def allowed_file(filename: str) -> bool:
    """Check the file extension against the image whitelist."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def zip_image_members(zf: zipfile.ZipFile) -> List[zipfile.ZipInfo]:
    """Validate archive paths and quotas before opening any image member."""
    entries = zf.infolist()
    if len(entries) > MAX_ZIP_MEMBERS:
        raise ValueError(f"ZIP contains more than {MAX_ZIP_MEMBERS} entries")

    images = []
    for entry in entries:
        path = PureWindowsPath(entry.filename)
        if path.anchor or ".." in path.parts:
            raise ValueError("ZIP contains a path outside the archive directory")
        if len(path.parts) > MAX_ZIP_PATH_COMPONENTS:
            raise ValueError(f"ZIP member path exceeds {MAX_ZIP_PATH_COMPONENTS} components")
        for component in path.parts:
            device_name = component.partition(".")[0].partition(":")[0].strip(" ")
            if WINDOWS_DEVICE_NAME.fullmatch(device_name):
                raise ValueError("ZIP contains a reserved Windows device name")
        if not entry.is_dir() and allowed_file(entry.filename):
            images.append(entry)

    if sum(entry.file_size for entry in images) > MAX_ZIP_CONTENT_SIZE:
        raise ValueError("ZIP images exceed the uncompressed size limit")
    return images


def store_upload(file, filename: str, is_zip: bool) -> List[str]:
    """Publish one upload and return the paths of its saved images."""
    root = storage_directory(UPLOAD_DIR)
    staging = tempfile.TemporaryDirectory(prefix=UPLOAD_STAGING_PREFIX, dir=root)
    try:
        images_dir = Path(staging.name) / "images"
        images_dir.mkdir(mode=0o700)
        if is_zip:
            paths = []
            with zipfile.ZipFile(file.stream) as archive:
                for entry in zip_image_members(archive):
                    path = Path(archive.extract(entry, images_dir)).relative_to(images_dir)
                    paths.append(path)
            if not paths:
                raise ValueError("ZIP contains no images")
            if len(set(paths)) != len(paths):
                raise ValueError("ZIP contains duplicate image paths")
        else:
            path = Path(filename)
            file.save(images_dir / path)
            paths = [path]

        destination = root / uuid.uuid4().hex
        saved_files = [str(destination / path) for path in paths]
        with STORAGE_LOCK:
            os.utime(images_dir, None)
            images_dir.rename(destination)
        return saved_files
    finally:
        try:
            staging.cleanup()
        except (OSError, RuntimeError) as exc:
            logger.warning("Could not remove upload staging directory %s: %s", staging.name, exc)


def resolve_upload_path(path: Path, root: Path) -> Path | None:
    """Resolve a path to a published location inside the upload directory."""
    try:
        resolved = path.resolve()
        relative = resolved.relative_to(root)
    except (OSError, RuntimeError, ValueError):
        return None
    if not relative.parts or relative.parts[0].startswith(UPLOAD_STAGING_PREFIX):
        return None
    return resolved


@contextmanager
def storage_directory_fd(root: Path, components: tuple[str, ...]):
    """Open a directory through non-symlink path components on POSIX."""
    if (os.name != "posix" or not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW")
            or os.scandir not in os.supports_fd):
        yield None
        return

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    directory_fd = os.open(root, flags)
    try:
        for component in components:
            child_fd = os.open(component, flags, dir_fd=directory_fd)
            previous_fd = directory_fd
            directory_fd = child_fd
            os.close(previous_fd)
        yield directory_fd
    finally:
        os.close(directory_fd)


def open_regular_file(path: Path, root: Path):
    """Open a regular stored file and verify the opened descriptor."""
    root = storage_directory(root)
    if path == root or not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise ValueError("Path must be inside the storage directory")

    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    relative = path.relative_to(root)
    with storage_directory_fd(root, relative.parts[:-1]) as directory_fd:
        target = relative.name if directory_fd is not None else path
        metadata = os.stat(target, follow_symlinks=False, dir_fd=directory_fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("Stored file must be a regular file")

        fd = os.open(target, flags, dir_fd=directory_fd)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                raise ValueError("Stored file must be a regular file")
            if (not os.path.samestat(metadata, opened) or path.resolve(strict=True) != path
                    or not os.path.samestat(path.lstat(), opened)):
                raise ValueError("Stored file changed during opening")
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise


def open_uploaded_image(path: Path, root: Path):
    """Open a validated upload at its resolved path."""
    if resolve_upload_path(path, root) != path:
        raise ValueError("Path must be inside the upload directory")
    return open_regular_file(path, root)


def parse_top_k(value) -> int:
    """Parse a form or JSON top-k value within the CIFAR-10 class count."""
    max_k = len(CLASS_NAMES)
    message = f"top_k must be an integer between 1 and {max_k}"
    if isinstance(value, bool):
        raise BadRequest(message)
    if isinstance(value, int):
        count = value
    elif isinstance(value, str) and value.isascii() and value.isdigit():
        digits = value.lstrip("0")
        if not digits or len(digits) > len(str(max_k)):
            raise BadRequest(message)
        count = int(digits)
    else:
        raise BadRequest(message)
    if not 1 <= count <= max_k:
        raise BadRequest(message)
    return count


def build_top_k(pred: np.ndarray, top_k: int) -> List[Dict]:
    """Convert one probability vector into a top-k JSON result."""
    pred = np.asarray(pred)
    if pred.shape != (len(CLASS_NAMES),):
        raise ValueError(f"Expected {len(CLASS_NAMES)} class probabilities, got shape {pred.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("Model output must contain finite probabilities")
    if not np.isrealobj(pred) or np.any(pred < 0) or np.any(pred > 1):
        raise ValueError("Model output probabilities must be in [0, 1]")
    if not np.isclose(pred.sum(dtype=np.float64), 1.0, rtol=0.0, atol=1e-3):
        raise ValueError("Model output probabilities must sum to 1")
    return [
        {"class": CLASS_NAMES[j], "confidence": round(float(pred[j]), 4)}
        for j in np.argsort(pred)[::-1][:top_k]
    ]


def save_results_to_csv(results: List[Dict]) -> str:
    """Persist top-k results as CSV; returns a unique file name."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = f"results_{timestamp}_{uuid.uuid4().hex}.csv"
    csv_path = storage_directory(RESULT_DIR) / csv_filename

    with csv_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "class", "confidence", "rank"])
        for r in results:
            filename = r.get("file_id", r["filename"])
            normalized = unicodedata.normalize("NFKC", filename)
            if (normalized.startswith(("\t", "\r", "\n"))
                    or normalized.lstrip().startswith(("=", "+", "-", "@"))):
                # A relative-path prefix keeps the filename cell as text.
                filename = f"./{filename}"
            for rank, pred in enumerate(r["top"], 1):
                writer.writerow([filename, pred["class"], pred["confidence"], rank])

    return csv_filename


def get_batcher(backend, model_name: str) -> DynamicBatcher:
    """Return the (lazily created) batcher for a backend + model, recreating
    it if its worker thread has died for any reason."""
    key = f"{backend.name}:{model_name}"
    with BATCHERS_LOCK:
        batcher = BATCHERS.get(key)
        if batcher is not None and batcher.alive:
            return batcher
        if batcher is not None:
            logger.error(f"Batcher worker for {key} died; recreating")
        batcher = DynamicBatcher(lambda batch: backend.predict(model_name, batch))
        BATCHERS[key] = batcher
        return batcher


def run_batched(model_name: str, payloads, top_k: int, backend=None):
    """Preprocess one batch at a time within a shared inference deadline."""
    backend = backend or BACKEND
    try:
        input_size = backend.input_size(model_name)
    except Exception as e:
        logger.warning("Model %s is unavailable: %s", model_name, e)
        return [], [{**file_info, "error": str(e)} for file_info, _ in payloads]

    batcher = None
    pending = []
    deadline = None
    results = []
    preprocessing_failures = []
    prediction_failures = []

    def collect_predictions():
        nonlocal deadline
        deadline = batcher.submit([item for item, _ in pending], deadline=deadline)
        for item, file_info in pending:
            try:
                top = build_top_k(batcher.wait(item), top_k)
                results.append({**file_info, "top": top})
            except Exception as e:
                prediction_failures.append({**file_info, "error": str(e)})
        pending.clear()

    for file_info, open_image in payloads:
        name = file_info.get("file_id", file_info["filename"])
        if deadline is not None and monotonic() >= deadline:
            if pending:
                collect_predictions()
            prediction_failures.append({**file_info, "error": str(batcher.timeout_error(name))})
            continue
        try:
            with open_image() as source:
                item = RequestItem(preprocess_image(model_name, source, input_size), name)
        except Exception as e:
            logger.warning(f"Skipping unprocessable file {name}: {e}")
            preprocessing_failures.append({**file_info, "error": str(e)})
            continue

        batcher = batcher or get_batcher(backend, model_name)
        pending.append((item, file_info))
        if len(pending) == batcher.max_batch_size:
            collect_predictions()

    if pending:
        collect_predictions()
    return results, preprocessing_failures + prediction_failures


@contextmanager
def payloads_from_paths(file_paths: List[Path], root: Path):
    """Collect stored images and keep their upload directories available during inference."""
    payloads = []
    failures = []
    uploads_by_file_id = {}
    with STORAGE_LOCK:
        for path in file_paths:
            relative = path.relative_to(root)
            file_id = relative.as_posix()
            file_info = {"filename": path.name, "file_id": file_id}
            try:
                if not path.is_file():
                    failures.append({**file_info, "error": "File not found"})
                    continue
                if not allowed_file(path.name):
                    failures.append({**file_info, "error": "Unsupported file type"})
                    continue
                upload_name = relative.parts[0]
                if len(relative.parts) > 1 and UPLOAD_DIRECTORY_NAME.fullmatch(upload_name):
                    uploads_by_file_id[file_id] = root / upload_name
                payloads.append((file_info, partial(open_uploaded_image, path, root)))
            except OSError as exc:
                failures.append({**file_info, "error": str(exc)})
        active_uploads = set(uploads_by_file_id.values())
        _uploads_in_use.update(active_uploads)
    try:
        yield payloads, failures, uploads_by_file_id
    finally:
        with STORAGE_LOCK:
            for directory in active_uploads:
                _uploads_in_use[directory] -= 1
                if not _uploads_in_use[directory]:
                    del _uploads_in_use[directory]


def renew_successful_uploads(results: List[Dict], uploads_by_file_id: Dict[str, Path]) -> None:
    """Renew each upload directory that supplied a successful result."""
    directories = {
        uploads_by_file_id[result["file_id"]]
        for result in results
        if result["file_id"] in uploads_by_file_id
    }
    with STORAGE_LOCK:
        for directory in directories:
            try:
                os.utime(storage_directory(directory), None)
            except OSError as exc:
                logger.warning("Could not renew upload %s (%s)", directory, exc)


def remove_upload_leaf(root: Path, relative: Path) -> None:
    """Remove the files, links, and directory entry of a postorder traversal leaf."""
    with storage_directory_fd(root, relative.parts[:-1]) as parent_fd:
        if parent_fd is None:
            directory = root / relative
            if directory.resolve(strict=True) != directory:
                raise OSError(f"Unsafe upload directory: {directory}")
            shutil.rmtree(directory)
            return

        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(relative.name, flags, dir_fd=parent_fd)
        try:
            with os.scandir(directory_fd) as entries:
                names = [entry.name for entry in entries]
            for name in names:
                os.unlink(name, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
        os.rmdir(relative.name, dir_fd=parent_fd)


def remove_upload_directory(path: Path) -> None:
    """Remove a published upload, including trees that exceed recursive cleanup limits."""
    try:
        shutil.rmtree(path)
        return
    except RecursionError:
        pass
    except OSError as exc:
        if exc.errno not in (errno.EMFILE, errno.ENFILE):
            raise

    path = storage_directory(path)
    root = path.parent
    pending = [(path.relative_to(root), False)]
    while pending:
        relative, visited = pending.pop()
        if visited:
            remove_upload_leaf(root, relative)
            continue

        pending.append((relative, True))
        with storage_directory_fd(root, relative.parts) as directory_fd:
            directory = root / relative
            if directory_fd is None and directory.resolve(strict=True) != directory:
                raise OSError(f"Unsafe upload directory: {directory}")
            with os.scandir(directory if directory_fd is None else directory_fd) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        child = relative / entry.name
                        child_path = root / child
                        if (directory_fd is not None
                                or child_path.resolve(strict=True) == child_path):
                            pending.append((child, False))


# ==========================================================
# Flask App
# ==========================================================
app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


@app.before_request
def expire_stored_files():
    """Reclaim expired uploads and CSVs during requests that use file storage."""
    global _next_storage_cleanup_at
    if request.endpoint not in {
        "upload_files", "get_uploaded_files", "predict", "predict_from_dir", "download_result",
    }:
        return
    with STORAGE_LOCK:
        now = monotonic()
        if now < _next_storage_cleanup_at:
            return
        _next_storage_cleanup_at = now + STORAGE_CLEANUP_INTERVAL_SECONDS
        cutoff = time() - STORAGE_RETENTION_SECONDS
        for directory, names, matches_type, remove in (
            (UPLOAD_DIR, UPLOAD_DIRECTORY_NAME, stat.S_ISDIR, remove_upload_directory),
            (RESULT_DIR, RESULT_FILENAME, stat.S_ISREG, Path.unlink),
        ):
            try:
                directory = storage_directory(directory)
                entries = list(directory.iterdir())
            except OSError as exc:
                logger.warning("Could not list storage directory %s: %s", directory, exc)
                continue
            for path in entries:
                if not names.fullmatch(path.name) or path in _uploads_in_use:
                    continue
                try:
                    metadata = path.lstat()
                    if (matches_type(metadata.st_mode) and metadata.st_mtime <= cutoff
                            and path.resolve(strict=True) == path):
                        remove(path)
                except FileNotFoundError:
                    continue
                except (OSError, RuntimeError) as exc:
                    logger.warning("Could not remove expired storage entry %s: %s", path, exc)


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"status": "error",
                    "error": "Request exceeds the configured size limit"}), 413


@app.errorhandler(BadRequest)
def bad_request(error):
    return jsonify({"status": "error", "error": error.description}), 400


# ==========================================================
# Routes
# ==========================================================
@app.route("/")
def index():
    """Web UI: upload -> select -> configure -> predict -> CSV download."""
    return render_template("flask_infer_frontend.html")


@app.route("/health", methods=["GET"])
def health_check():
    with BATCHERS_LOCK:
        batchers_alive = {name: b.alive for name, b in BATCHERS.items()}
    return jsonify({
        "status": "healthy",
        "backend": BACKEND.name,
        "backends_available": sorted(backends.BACKENDS),
        "artifacts_dir": str(ARTIFACTS_DIR),
        "models_available": BACKEND.available_models(),
        "models_cached": BACKEND.cached_models(),
        "batchers_alive": batchers_alive,
    })


@app.route("/model-info", methods=["GET"])
def model_info():
    """Model input/output signature. Query params: ?model=cnn&backend=onnx"""
    model_name = request.args.get("model", "cnn").lower()
    backend = resolve_backend(request.args.get("backend"))
    try:
        return jsonify({"model": model_name, "backend": backend.name,
                        "signature": backend.describe(model_name)})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/upload", methods=["POST"])
def upload_files():
    """Store uploaded images (field: files) or ZIP archives server-side.

    Each upload receives its own directory. ZIP members are validated before
    extraction and published together.
    """
    try:
        if "files" not in request.files:
            return jsonify({"status": "error", "error": "No files field in the request"}), 400
        storage_directory(UPLOAD_DIR)

        saved_files: List[str] = []
        skipped: List[str] = []

        for file in request.files.getlist("files"):
            raw_name = file.filename or ""
            if not raw_name:
                continue
            is_zip = raw_name.lower().endswith(".zip")
            if not is_zip and not allowed_file(raw_name):
                skipped.append(raw_name)
                continue

            filename = secure_filename(raw_name)
            if not filename:
                skipped.append(raw_name)
                continue
            if not is_zip and not allowed_file(filename):
                extension = raw_name.rsplit(".", 1)[1].lower()
                filename = f"image.{extension}"

            try:
                stored = store_upload(file, filename, is_zip=is_zip)
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Could not store upload %s: %s", raw_name, exc)
                skipped.append(raw_name)
                continue
            saved_files.extend(stored)
            if is_zip:
                logger.info("Extracted %d image(s) from ZIP", len(stored))

        return jsonify({
            "status": "success",
            "message": f"Saved {len(saved_files)} file(s)",
            "files": saved_files,
            "skipped": skipped,
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/uploaded_files", methods=["GET"])
def get_uploaded_files():
    """List image files currently stored in the upload directory."""
    try:
        file_sizes = {}
        with STORAGE_LOCK:
            root = storage_directory(UPLOAD_DIR)
            pending = [root]
            while pending:
                directory = pending.pop()
                if directory != root and resolve_upload_path(directory, root) != directory:
                    continue
                try:
                    entries = list(directory.iterdir())
                except FileNotFoundError:
                    if directory == root:
                        raise
                    continue
                for path in entries:
                    if directory == root and path.name.startswith(UPLOAD_STAGING_PREFIX):
                        continue
                    resolved = resolve_upload_path(path, root)
                    if resolved is None:
                        continue
                    try:
                        metadata = resolved.stat()
                    except FileNotFoundError:
                        continue
                    if stat.S_ISDIR(metadata.st_mode) and resolved == path:
                        pending.append(path)
                    elif stat.S_ISREG(metadata.st_mode) and allowed_file(resolved.name):
                        file_sizes[resolved] = metadata.st_size
        files = [{"name": path.name, "path": str(path), "size": file_sizes[path]}
                 for path in sorted(file_sizes)]
        return jsonify({"status": "success", "files": files})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/predict", methods=["POST"])
@collect_garbage
def predict():
    """Inference on uploaded images: multipart 'image' field(s) or a 'zip'.

    Form fields: model (default cnn), top_k (1–10, default 3), backend
    (default: startup BACKEND).
    """
    try:
        if not request.files:
            return jsonify({"status": "error", "error": "No uploaded files"}), 400

        model_name = request.form.get("model", "cnn").lower()
        top_k = parse_top_k(request.form.get("top_k", 3))
        backend = resolve_backend(request.form.get("backend"))
        rejected = []

        if "image" in request.files:
            payloads = []
            for file in request.files.getlist("image"):
                filename = file.filename or ""
                if not filename:
                    rejected.append({"filename": filename, "error": "Missing filename"})
                elif not allowed_file(filename):
                    rejected.append({"filename": filename, "error": "Unsupported file type"})
                else:
                    payloads.append(({"filename": filename}, partial(nullcontext, file.stream)))
            if not payloads:
                return jsonify({"status": "error", "error": "No valid image files",
                                "details": rejected}), 400
            results, failures = run_batched(model_name, payloads, top_k, backend=backend)

        elif "zip" in request.files:
            zip_file = request.files["zip"]
            if not (zip_file.filename or "").lower().endswith(".zip"):
                return jsonify({"status": "error", "error": "Only ZIP files accepted here"}), 400
            try:
                with zipfile.ZipFile(zip_file.stream) as zf:
                    members = zip_image_members(zf)
                    if not members:
                        raise BadRequest("ZIP contains no images")
                    payloads = (({"filename": entry.filename}, partial(zf.open, entry))
                                for entry in members)
                    results, failures = run_batched(
                        model_name, payloads, top_k, backend=backend)
            except (ValueError, zipfile.BadZipFile) as e:
                raise BadRequest(str(e)) from e

        else:
            return jsonify({
                "status": "error",
                "error": "Upload with field name 'image' (images) or 'zip' (archive)",
            }), 400

        failures = rejected + failures
        if not results:
            return jsonify({"status": "error", "error": "No image could be processed",
                            "details": failures}), 400

        payload = {
            "status": "success",
            "backend": backend.name,
            "model": model_name,
            "total": len(results),
            "csv_url": url_for("download_result",
                               filename=save_results_to_csv(results), _external=True),
            "results": results,
        }
        if failures:
            payload["failed"] = failures
        return jsonify(payload)

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Prediction request failed")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/predict_from_dir", methods=["POST"])
@collect_garbage
def predict_from_dir():
    """Inference on server-side file paths (used by the Web UI after /upload).

    JSON body: {model_name, top_k, files: [<paths>], backend (optional)}
    Paths are restricted to the upload directory.
    """
    try:
        data = request.get_json(silent=True)
        if data is not None and not isinstance(data, dict):
            raise BadRequest("Expected a JSON object")
        if not data:
            return jsonify({"status": "error", "error": "Empty JSON body"}), 400

        model_name = str(data.get("model_name", "cnn")).lower()
        top_k = parse_top_k(data.get("top_k", 3))
        backend = resolve_backend(data.get("backend"))
        paths = data.get("files", [])
        if not paths:
            return jsonify({"status": "error", "error": "No file paths provided"}), 400
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise BadRequest("files must be a list of paths")

        upload_root = storage_directory(UPLOAD_DIR)
        safe_paths = []
        failures = []
        for submitted_path in paths:
            path = Path(submitted_path)
            resolved = resolve_upload_path(path, upload_root)
            if resolved is None:
                failures.append({"filename": path.name, "path": submitted_path,
                                 "error": "Path must be inside the upload directory"})
            else:
                safe_paths.append(resolved)
        if failures:
            logger.warning("Rejected %d path(s) outside the upload directory", len(failures))
        if not safe_paths:
            return jsonify({"status": "error", "details": failures,
                            "error": "All paths rejected (must be inside the upload dir)"}), 400

        with payloads_from_paths(safe_paths, upload_root) as (payloads, rejected, uploads):
            failures.extend(rejected)
            results = []
            if payloads:
                logger.info(f"Processing {len(payloads)} file(s) with model {model_name} "
                            f"[backend={backend.name}]")
                results, inference_failures = run_batched(
                    model_name, payloads, top_k, backend=backend)
                failures.extend(inference_failures)
            if not results:
                return jsonify({"status": "error", "error": "No file could be processed",
                                "details": failures}), 400

            payload = {
                "status": "success",
                "backend": backend.name,
                "model": model_name,
                "total": len(results),
                "csv_url": url_for("download_result",
                                   filename=save_results_to_csv(results), _external=True),
                "results": results,
            }
            if failures:
                payload["failed"] = failures
            response = jsonify(payload)
            renew_successful_uploads(results, uploads)
            return response

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("predict_from_dir failed")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/download/<path:filename>")
def download_result(filename: str):
    """Download a result CSV produced by /predict or /predict_from_dir."""
    if not RESULT_FILENAME.fullmatch(filename):
        raise NotFound()
    with STORAGE_LOCK:
        try:
            root = storage_directory(RESULT_DIR)
            path = root / filename
            source = open_regular_file(path, root)
        except (OSError, RuntimeError, ValueError) as exc:
            raise NotFound() from exc

        try:
            metadata = os.fstat(source.fileno())
            checksum = adler32(str(path).encode()) & 0xFFFFFFFF
            response = send_file(
                source, as_attachment=True, download_name=filename, conditional=False,
                last_modified=metadata.st_mtime,
                etag=f"{metadata.st_mtime}-{metadata.st_size}-{checksum}",
                max_age=lambda _: app.get_send_file_max_age(str(path)),
            )
            response.content_length = metadata.st_size
            return response.make_conditional(
                request.environ, accept_ranges=True, complete_length=metadata.st_size,
            )
        except BaseException:
            source.close()
            raise


# ==========================================================
# Entry Point
# ==========================================================
if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    logger.info(f"Starting CIFAR-10 inference service [backend={BACKEND.name}]")
    logger.info(f"Backends available: {sorted(backends.BACKENDS)}")
    logger.info(f"Artifacts dir: {ARTIFACTS_DIR}")
    logger.info(f"Models available: {BACKEND.available_models()}")
    logger.info(f"Upload dir:    {UPLOAD_DIR}")
    logger.info(f"Result dir:    {RESULT_DIR}")
    logger.info(f"Listening on:  http://{host}:{port}")
    # threaded=True is required for dynamic batching: concurrent requests are
    # what the batcher merges into single backend calls.
    # debug is never enabled by default (the Werkzeug debugger allows RCE).
    app.run(host=host, port=port, debug=os.environ.get("FLASK_DEBUG") == "1", threaded=True)
