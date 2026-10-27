"""Download helpers: OPUS corpus zips and the fastText LID model.

Uses only the standard library (urllib + zipfile) so the pipeline runs
unchanged on Windows, Linux and macOS -- no wget/unzip binaries required.
"""

import errno
import hashlib
import io
import logging
import os
import tempfile
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from prep_config import LID_MODEL_SHA256, LID_MODEL_SIZE, LID_MODEL_URL

logger = logging.getLogger(__name__)

_ARCHIVE_DIGEST_FILE = ".archive.sha256"


@contextmanager
def _corpus_lock(corpus_dir: Path) -> Iterator[None]:
    """Serialize access to a corpus cache across processes."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    # Keep the lock file at a stable path for all cache users.
    with (corpus_dir / ".cache.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _download(url: str, dest: Path, verify: Callable[[Path], None]) -> Path:
    """Download to a temporary directory, verify and publish the cache file."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s -> %s", url, dest)

    def _report(blocks: int, block_size: int, total: int) -> None:
        if total > 0 and blocks % 2000 == 0:
            done = min(blocks * block_size, total)
            logger.info("  ... %d%%", 100 * done // total)

    # Stage each download on the cache filesystem for atomic publication.
    with tempfile.TemporaryDirectory(
        prefix=dest.name + ".", suffix=".part", dir=dest.parent
    ) as tmp_dir:
        tmp = Path(tmp_dir) / dest.name
        urllib.request.urlretrieve(url, tmp, reporthook=_report)
        verify(tmp)
        tmp.replace(dest)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_lid_model(path: Path) -> None:
    """Check the expected size and SHA-256 digest of the LID model."""
    actual = path.stat().st_size
    if actual != LID_MODEL_SIZE:
        raise RuntimeError(
            f"Size mismatch for {path.name}: expected {LID_MODEL_SIZE} bytes, got {actual}"
        )
    digest = _sha256(path)
    if digest != LID_MODEL_SHA256:
        raise RuntimeError(
            f"sha256 mismatch for lid.176.bin: expected {LID_MODEL_SHA256}, got {digest}"
        )


def ensure_lid_model(models_dir: Path) -> Path:
    """Return a size- and SHA-256-verified fastText model, downloading if needed."""
    path = models_dir / "lid.176.bin"
    if path.exists():
        try:
            _verify_lid_model(path)
        except (OSError, RuntimeError) as exc:
            logger.warning("Invalid cached LID model, re-downloading: %s", exc)
        else:
            logger.info("LID model verified (sha256 OK): %s", path)
            return path

    _download(LID_MODEL_URL, path, _verify_lid_model)
    logger.info("LID model verified (sha256 OK): %s", path)
    return path


def _corpus_members(archive: zipfile.ZipFile, stem: str) -> list[zipfile.ZipInfo]:
    """Return the two required, nonempty corpus members."""
    if not stem or "/" in stem or "\\" in stem:
        raise zipfile.BadZipFile(f"Invalid corpus file stem: {stem!r}")
    names = archive.namelist()
    members = []
    for lang in ("en", "pt"):
        name = f"{stem}.en-pt.{lang}"
        if names.count(name) != 1:
            raise zipfile.BadZipFile(f"Expected one archive member named {name}")
        member = archive.getinfo(name)
        if member.file_size == 0:
            raise zipfile.BadZipFile(f"Empty corpus member: {name}")
        members.append(member)
    return members


def _verify_zip(path: Path, stem: str) -> None:
    """Check the required corpus members and verify all member CRCs."""
    with zipfile.ZipFile(path) as archive:
        _corpus_members(archive, stem)
        for member in archive.infolist():
            with archive.open(member) as stream:
                while stream.read(1 << 20):
                    pass


def _download_corpus(url: str, corpus_dir: Path, stem: str) -> tuple[Path, str]:
    """Return the cached corpus zip and its SHA-256 digest."""
    zip_path = corpus_dir / "data.zip"
    if zip_path.exists():
        try:
            _verify_zip(zip_path, stem)
        except Exception:
            # Archive parsing and decompression errors invalidate a cached zip.
            logger.warning("Invalid cached zip, re-downloading: %s", zip_path)
        else:
            logger.info("Corpus zip already present: %s", zip_path)
            return zip_path, _sha256(zip_path)
    _download(url, zip_path, partial(_verify_zip, stem=stem))
    return zip_path, _sha256(zip_path)


def _member_bytes(path: Path, member: zipfile.ZipInfo) -> bytes | None:
    """Read an extracted corpus file if its size and CRC match the archive member."""
    try:
        if path.is_symlink() or not path.is_file():
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        return None
    return data


def _cached_digest(extract_dir: Path) -> str | None:
    try:
        return (extract_dir / _ARCHIVE_DIGEST_FILE).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return None


def _extraction_matches(
    extract_dir: Path, digest: str, members: list[zipfile.ZipInfo]
) -> bool:
    return _cached_digest(extract_dir) == digest and all(
        _member_bytes(extract_dir / member.filename, member) is not None
        for member in members
    )


def _extract_corpus(
    archive: zipfile.ZipFile,
    extract_dir: Path,
    digest: str,
    members: list[zipfile.ZipInfo],
) -> None:
    """Extract the archive and publish the result under the corpus lock."""
    logger.info("Extracting %s -> %s", archive.filename, extract_dir)
    with tempfile.TemporaryDirectory(
        prefix=extract_dir.name + ".", suffix=".part", dir=extract_dir.parent
    ) as tmp_dir:
        staged = Path(tmp_dir) / "extracted"
        previous = Path(tmp_dir) / "previous"
        archive.extractall(staged)
        (staged / _ARCHIVE_DIGEST_FILE).write_text(digest + "\n", encoding="ascii")
        if not _extraction_matches(staged, digest, members):
            raise zipfile.BadZipFile("Extracted corpus members failed verification")

        # Publish complete contents under the corpus lock.
        try:
            if os.path.lexists(extract_dir):
                extract_dir.replace(previous)
            staged.replace(extract_dir)
        except BaseException:
            if not os.path.lexists(extract_dir) and os.path.lexists(previous):
                previous.replace(extract_dir)
            raise


def _split_lines(data: bytes) -> list[str]:
    """Split UTF-8 text bytes into lines with trailing newlines removed."""
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8") as stream:
        return [line.rstrip("\n") for line in stream]


def _read_cached(
    extract_dir: Path, digest: str, members: list[zipfile.ZipInfo]
) -> tuple[list[str], list[str]] | None:
    """Return both corpus sides when the cached extraction matches, else None."""
    if _cached_digest(extract_dir) != digest:
        return None
    lines = []
    for member in members:
        data = _member_bytes(extract_dir / member.filename, member)
        if data is None:
            return None
        lines.append(_split_lines(data))
    return lines[0], lines[1]


def read_corpus(url: str, corpus_dir: Path, stem: str) -> tuple[list[str], list[str]]:
    """Read both corpus sides under one cache lock."""
    with _corpus_lock(corpus_dir):
        zip_path, digest = _download_corpus(url, corpus_dir, stem)
        extract_dir = corpus_dir / "raw"
        with zipfile.ZipFile(zip_path) as archive:
            members = _corpus_members(archive, stem)
            cached = _read_cached(extract_dir, digest, members)
            if cached is not None:
                logger.info("Corpus already extracted: %s", extract_dir)
                return cached
            _extract_corpus(archive, extract_dir, digest, members)
        cached = _read_cached(extract_dir, digest, members)
        if cached is None:
            raise zipfile.BadZipFile("Extracted corpus cache failed verification")
        return cached
