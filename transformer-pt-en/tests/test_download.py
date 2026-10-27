"""Download cache verification using local model bytes and ZIP archives."""

import hashlib
import io
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

import pytest

import download


MODEL_BYTES = b"verified test model contents"
URL = "https://example.invalid/corpus.zip"
EN_MEMBER = "Books.en-pt.en"
PT_MEMBER = "Books.en-pt.pt"
EN_LINE = b"one test sentence in English\n"
PT_LINE = b"uma frase de teste em portugues\n"
EN_LINES = [EN_LINE.decode().rstrip()]
PT_LINES = [PT_LINE.decode().rstrip()]


def make_zip(members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def lid_model(monkeypatch):
    monkeypatch.setattr(download, "LID_MODEL_SIZE", len(MODEL_BYTES))
    monkeypatch.setattr(download, "LID_MODEL_SHA256", hashlib.sha256(MODEL_BYTES).hexdigest())
    return MODEL_BYTES


@pytest.fixture
def corpus_archives():
    valid = make_zip({EN_MEMBER: EN_LINE, PT_MEMBER: PT_LINE})
    corrupt = valid.replace(EN_LINE, b"X" + EN_LINE[1:], 1)
    assert corrupt != valid
    assert zipfile.is_zipfile(io.BytesIO(corrupt))
    return valid, corrupt


@pytest.fixture(params=[
    {},
    {EN_MEMBER: EN_LINE},
    {PT_MEMBER: PT_LINE},
    {EN_MEMBER: b"", PT_MEMBER: PT_LINE},
    {EN_MEMBER: EN_LINE, PT_MEMBER: b""},
    {"Other.en-pt.en": EN_LINE, "Other.en-pt.pt": PT_LINE},
], ids=["empty", "missing-pt", "missing-en", "empty-en", "empty-pt", "wrong-corpus"])
def invalid_corpus_archive(request):
    return make_zip(request.param)


def serve_bytes(monkeypatch, payload):
    def retrieve(url, filename, reporthook):
        Path(filename).write_bytes(payload)

    monkeypatch.setattr(download.urllib.request, "urlretrieve", retrieve)


def test_lid_model_reuses_verified_cache(tmp_path, monkeypatch, lid_model):
    path = tmp_path / "lid.176.bin"
    path.write_bytes(lid_model)
    monkeypatch.setattr(
        download.urllib.request, "urlretrieve", lambda *a, **kw: pytest.fail("unexpected download")
    )

    assert download.ensure_lid_model(tmp_path) == path


def test_lid_model_replaces_invalid_same_size_cache(tmp_path, monkeypatch, lid_model):
    path = tmp_path / "lid.176.bin"
    path.write_bytes(b"X" * len(lid_model))
    serve_bytes(monkeypatch, lid_model)

    assert download.ensure_lid_model(tmp_path) == path
    assert path.read_bytes() == lid_model


@pytest.mark.parametrize("payload,error", [
    (b"X", "Size mismatch"),
    (b"X" * len(MODEL_BYTES), "sha256 mismatch"),
])
def test_lid_model_rejects_invalid_download(tmp_path, monkeypatch, lid_model, payload, error):
    serve_bytes(monkeypatch, payload)

    with pytest.raises(RuntimeError, match=error):
        download.ensure_lid_model(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_lid_model_verification_interruption_is_retryable(tmp_path, monkeypatch, lid_model):
    serve_bytes(monkeypatch, b"X" * len(lid_model))

    def interrupt(path):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(download, "_sha256", interrupt)
        with pytest.raises(KeyboardInterrupt):
            download.ensure_lid_model(tmp_path)
    assert list(tmp_path.iterdir()) == []

    serve_bytes(monkeypatch, lid_model)
    path = download.ensure_lid_model(tmp_path)
    assert path.read_bytes() == lid_model


def test_corpus_reuses_verified_cache(tmp_path, monkeypatch, corpus_archives):
    valid, _ = corpus_archives
    path = tmp_path / "data.zip"
    path.write_bytes(valid)
    monkeypatch.setattr(
        download.urllib.request, "urlretrieve", lambda *a, **kw: pytest.fail("unexpected download")
    )

    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)


def test_corpus_replaces_corrupt_cached_zip(tmp_path, monkeypatch, corpus_archives):
    valid, corrupt = corpus_archives
    path = tmp_path / "data.zip"
    path.write_bytes(corrupt)
    serve_bytes(monkeypatch, valid)

    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    assert path.read_bytes() == valid
    raw = tmp_path / "raw"
    assert (raw / EN_MEMBER).read_bytes() == EN_LINE


@pytest.mark.parametrize("bad_crc", [False, True])
def test_corpus_rejects_invalid_download(tmp_path, monkeypatch, corpus_archives, bad_crc):
    _, corrupt = corpus_archives
    serve_bytes(monkeypatch, corrupt if bad_crc else b"invalid zip")

    with pytest.raises(zipfile.BadZipFile):
        download.read_corpus(URL, tmp_path, "Books")
    assert {path.name for path in tmp_path.iterdir()} == {".cache.lock"}


def test_corpus_rejects_invalid_members(tmp_path, monkeypatch, invalid_corpus_archive):
    serve_bytes(monkeypatch, invalid_corpus_archive)

    with pytest.raises(zipfile.BadZipFile):
        download.read_corpus(URL, tmp_path, "Books")
    assert {path.name for path in tmp_path.iterdir()} == {".cache.lock"}


def test_corpus_replaces_cache_with_invalid_members(
    tmp_path, monkeypatch, corpus_archives, invalid_corpus_archive
):
    valid, _ = corpus_archives
    path = tmp_path / "data.zip"
    path.write_bytes(invalid_corpus_archive)
    serve_bytes(monkeypatch, valid)

    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    assert path.read_bytes() == valid


def test_corpus_rebuilds_extraction_after_archive_replacement(
    tmp_path, monkeypatch, corpus_archives
):
    valid, corrupt = corpus_archives
    path = tmp_path / "data.zip"
    path.write_bytes(valid)
    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)

    replacement_en = b"two test sentences in English\n"
    replacement_pt = b"duas frases de teste em portugues\n"
    path.write_bytes(corrupt)
    serve_bytes(monkeypatch, make_zip({EN_MEMBER: replacement_en, PT_MEMBER: replacement_pt}))

    assert download.read_corpus(URL, tmp_path, "Books") == (
        [replacement_en.decode().rstrip()], [replacement_pt.decode().rstrip()]
    )


@pytest.mark.parametrize("member", [EN_MEMBER, PT_MEMBER])
@pytest.mark.parametrize("damage", ["missing", "corrupt", "truncated"])
def test_corpus_rebuilds_damaged_extraction(tmp_path, corpus_archives, member, damage):
    valid, _ = corpus_archives
    (tmp_path / "data.zip").write_bytes(valid)
    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    raw = tmp_path / "raw"
    path = raw / member
    if damage == "missing":
        path.unlink()
    elif damage == "corrupt":
        path.write_bytes(b"X" * path.stat().st_size)
    else:
        path.write_bytes(b"X")

    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    assert (raw / EN_MEMBER).read_bytes() == EN_LINE
    assert (raw / PT_MEMBER).read_bytes() == PT_LINE


def test_corpus_rebuilds_extraction_without_digest(tmp_path, corpus_archives):
    valid, _ = corpus_archives
    (tmp_path / "data.zip").write_bytes(valid)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / EN_MEMBER).write_bytes(b"outdated English text\n")
    (raw / PT_MEMBER).write_bytes(b"texto antigo em portugues\n")

    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    assert (raw / EN_MEMBER).read_bytes() == EN_LINE
    assert (raw / PT_MEMBER).read_bytes() == PT_LINE


def test_corpus_reuses_verified_extraction(tmp_path, monkeypatch, corpus_archives):
    valid, _ = corpus_archives
    (tmp_path / "data.zip").write_bytes(valid)
    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    monkeypatch.setattr(
        zipfile.ZipFile, "extractall", lambda *args, **kwargs: pytest.fail("unexpected extraction")
    )

    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    raw = tmp_path / "raw"
    assert (raw / EN_MEMBER).read_bytes() == EN_LINE
    assert (raw / PT_MEMBER).read_bytes() == PT_LINE


def test_corpus_interrupted_extraction_preserves_cache(tmp_path, monkeypatch, corpus_archives):
    valid, _ = corpus_archives
    archive = tmp_path / "data.zip"
    archive.write_bytes(valid)
    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    raw = tmp_path / "raw"
    replacement_en = b"two test sentences in English\n"
    archive.write_bytes(make_zip({EN_MEMBER: replacement_en, PT_MEMBER: PT_LINE}))

    def interrupt(zf, path):
        zf.extract(EN_MEMBER, path)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "extractall", interrupt)
        with pytest.raises(KeyboardInterrupt):
            download.read_corpus(URL, tmp_path, "Books")

    assert (raw / EN_MEMBER).read_bytes() == EN_LINE
    assert (raw / PT_MEMBER).read_bytes() == PT_LINE
    assert list(tmp_path.glob("raw.*.part")) == []
    assert download.read_corpus(URL, tmp_path, "Books") == (
        [replacement_en.decode().rstrip()], PT_LINES
    )
    assert (raw / EN_MEMBER).read_bytes() == replacement_en


def test_corpus_publication_failure_restores_cache(tmp_path, monkeypatch, corpus_archives):
    valid, _ = corpus_archives
    archive = tmp_path / "data.zip"
    archive.write_bytes(valid)
    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    raw = tmp_path / "raw"
    replacement_en = b"two test sentences in English\n"
    archive.write_bytes(make_zip({EN_MEMBER: replacement_en, PT_MEMBER: PT_LINE}))
    replace = Path.replace

    def fail_publish(path, dest):
        if path.name == "extracted" and dest == raw:
            raise OSError("publication failed")
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_publish)
        with pytest.raises(OSError, match="publication failed"):
            download.read_corpus(URL, tmp_path, "Books")

    assert (raw / EN_MEMBER).read_bytes() == EN_LINE
    assert (raw / PT_MEMBER).read_bytes() == PT_LINE
    assert list(tmp_path.glob("raw.*.part")) == []
    assert download.read_corpus(URL, tmp_path, "Books") == (
        [replacement_en.decode().rstrip()], PT_LINES
    )
    assert (raw / EN_MEMBER).read_bytes() == replacement_en


def test_concurrent_extractions_share_complete_cache(tmp_path, monkeypatch, corpus_archives):
    valid, _ = corpus_archives
    (tmp_path / "data.zip").write_bytes(valid)
    raw = tmp_path / "raw"
    first_member_written = threading.Event()
    second_started = threading.Event()
    finish_first = threading.Event()
    extraction_calls = []
    extractall = zipfile.ZipFile.extractall

    def paused_extraction(zf, path):
        extraction_calls.append(path)
        if len(extraction_calls) == 1:
            zf.extract(EN_MEMBER, path)
            first_member_written.set()
            assert finish_first.wait(timeout=5)
            zf.extract(PT_MEMBER, path)
        else:
            extractall(zf, path)

    def second_extraction():
        second_started.set()
        return download.read_corpus(URL, tmp_path, "Books")

    monkeypatch.setattr(zipfile.ZipFile, "extractall", paused_extraction)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(download.read_corpus, URL, tmp_path, "Books")
        try:
            assert first_member_written.wait(timeout=5)
            assert not raw.exists()
            second = pool.submit(second_extraction)
            assert second_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.2)
        finally:
            finish_first.set()

        assert first.result(timeout=5) == (EN_LINES, PT_LINES)
        assert second.result(timeout=5) == (EN_LINES, PT_LINES)

    assert len(extraction_calls) == 1
    assert (raw / EN_MEMBER).read_bytes() == EN_LINE
    assert (raw / PT_MEMBER).read_bytes() == PT_LINE
    assert list(tmp_path.glob("raw.*.part")) == []


def test_concurrent_reads_share_one_archive_version(tmp_path, monkeypatch, corpus_archives):
    valid, corrupt = corpus_archives
    archive = tmp_path / "data.zip"
    archive.write_bytes(valid)
    assert download.read_corpus(URL, tmp_path, "Books") == (EN_LINES, PT_LINES)
    first_side_read = threading.Event()
    second_started = threading.Event()
    finish_first = threading.Event()
    member_bytes = download._member_bytes

    def paused_read(path, member):
        data = member_bytes(path, member)
        if member.filename == EN_MEMBER and not first_side_read.is_set():
            first_side_read.set()
            assert finish_first.wait(timeout=5)
        return data

    def second_read():
        second_started.set()
        return download.read_corpus(URL, tmp_path, "Books")

    replacement_en = b"two test sentences in English\n"
    replacement_pt = b"duas frases de teste em portugues\n"
    monkeypatch.setattr(download, "_member_bytes", paused_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(download.read_corpus, URL, tmp_path, "Books")
        try:
            assert first_side_read.wait(timeout=5)
            archive.write_bytes(corrupt)
            serve_bytes(
                monkeypatch, make_zip({EN_MEMBER: replacement_en, PT_MEMBER: replacement_pt})
            )
            second = pool.submit(second_read)
            assert second_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.2)
        finally:
            finish_first.set()

        assert first.result(timeout=5) == (EN_LINES, PT_LINES)
        assert second.result(timeout=5) == (
            [replacement_en.decode().rstrip()], [replacement_pt.decode().rstrip()]
        )
