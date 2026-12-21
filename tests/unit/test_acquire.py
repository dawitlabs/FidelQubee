"""Acquisition: atomic downloads, failure reporting, and hostile archives.

Nothing here touches the network. Downloads are driven through a stub that
replaces ``urllib.request.urlopen``, so these tests run in CI unchanged.
"""

from __future__ import annotations

import io
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Protocol

import pytest

from fidelqubee.collection import acquire
from fidelqubee.collection.acquire import (
    Status,
    UnsafeArchiveError,
    download,
    read_lines,
    safe_extract,
)
from fidelqubee.hashing import sha256_file


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class Serve(Protocol):
    """Install a stub transport and hand back the list of URLs it was asked for."""

    def __call__(self, payload: bytes | Exception, *, fail_times: int = ...) -> list[str]: ...


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Serve:
    """Serve fixed bytes for any URL, counting attempts."""
    calls: list[str] = []

    def _serve(payload: bytes | Exception, *, fail_times: int = 0) -> list[str]:
        def fake_urlopen(
            request: object,
            timeout: float = 0.0,  # noqa: ARG001  # urlopen's signature
        ) -> _FakeResponse:
            url = getattr(request, "full_url", str(request))
            calls.append(url)
            if len(calls) <= fail_times:
                raise urllib.error.URLError("simulated transport failure")
            if isinstance(payload, Exception):
                raise payload
            return _FakeResponse(payload)

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        return calls

    return _serve


class TestDownload:
    def test_a_successful_download_records_its_checksum(self, serve: Serve, tmp_path: Path) -> None:
        serve(b"hello corpus")
        target = tmp_path / "corpus.txt"
        result = download("https://example.invalid/c.txt", target)
        assert result.ok
        assert result.status is Status.DOWNLOADED
        assert result.sha256 == sha256_file(target)
        assert target.read_bytes() == b"hello corpus"

    def test_a_checksum_mismatch_is_a_failure_not_a_success(
        self, serve: Serve, tmp_path: Path
    ) -> None:
        serve(b"hello corpus")
        result = download(
            "https://example.invalid/c.txt",
            tmp_path / "corpus.txt",
            expected_sha256="f" * 64,
        )
        assert not result.ok
        assert result.status is Status.FAILED
        assert result.error is not None
        assert "checksum" in result.error.lower()

    def test_a_failed_download_leaves_no_file_behind(self, serve: Serve, tmp_path: Path) -> None:
        """A half-written file must never be mistaken for an acquired corpus."""
        serve(urllib.error.HTTPError("u", 500, "boom", {}, None))  # type: ignore[arg-type]
        target = tmp_path / "corpus.txt"
        result = download("https://example.invalid/c.txt", target, retries=1)
        assert not result.ok
        assert not target.exists()
        assert not list(tmp_path.glob("*.partial"))

    def test_a_transient_failure_is_retried(self, serve: Serve, tmp_path: Path) -> None:
        calls = serve(b"second try", fail_times=1)
        result = download("https://example.invalid/c.txt", tmp_path / "c.txt", retries=3)
        assert result.ok
        assert len(calls) == 2

    def test_retries_are_bounded(self, serve: Serve, tmp_path: Path) -> None:
        calls = serve(b"never", fail_times=99)
        result = download("https://example.invalid/c.txt", tmp_path / "c.txt", retries=2)
        assert not result.ok
        assert len(calls) == 2

    def test_an_existing_file_is_reused_without_a_request(
        self, serve: Serve, tmp_path: Path
    ) -> None:
        target = tmp_path / "corpus.txt"
        target.write_bytes(b"already here")
        calls = serve(b"should not be fetched")
        result = download("https://example.invalid/c.txt", target)
        assert result.status is Status.REUSED
        assert calls == []

    def test_a_corrupt_cached_file_is_re_downloaded(self, serve: Serve, tmp_path: Path) -> None:
        target = tmp_path / "corpus.txt"
        target.write_bytes(b"corrupted")
        serve(b"good bytes")
        digest = sha256_file(
            _write(tmp_path / "reference", b"good bytes"),
        )
        result = download("https://example.invalid/c.txt", target, expected_sha256=digest)
        assert result.status is Status.DOWNLOADED
        assert target.read_bytes() == b"good bytes"


def _write(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


def _zip_with(tmp_path: Path, name: str, members: dict[str, bytes]) -> Path:
    archive = tmp_path / name
    with zipfile.ZipFile(archive, "w") as zf:
        for member, payload in members.items():
            zf.writestr(member, payload)
    return archive


class TestSafeExtraction:
    def test_a_normal_zip_extracts(self, tmp_path: Path) -> None:
        archive = _zip_with(tmp_path, "ok.zip", {"a.txt": b"one", "d/b.txt": b"two"})
        written = safe_extract(archive, tmp_path / "out")
        assert len(written) == 2
        assert (tmp_path / "out" / "d" / "b.txt").read_bytes() == b"two"

    @pytest.mark.parametrize(
        "member",
        [
            "../escaped.txt",
            "d/../../escaped.txt",
            "/absolute.txt",
            "a/b/../../../escaped.txt",
        ],
    )
    def test_path_traversal_is_refused(self, tmp_path: Path, member: str) -> None:
        archive = _zip_with(tmp_path, "evil.zip", {member: b"pwned"})
        with pytest.raises(UnsafeArchiveError):
            safe_extract(archive, tmp_path / "out")
        assert not (tmp_path / "escaped.txt").exists()

    def test_a_tar_symlink_is_refused(self, tmp_path: Path) -> None:
        archive = tmp_path / "link.tar"
        with tarfile.open(archive, "w") as tf:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
        with pytest.raises(UnsafeArchiveError, match="non-regular"):
            safe_extract(archive, tmp_path / "out")

    def test_a_tar_hard_link_is_refused(self, tmp_path: Path) -> None:
        archive = tmp_path / "hard.tar"
        with tarfile.open(archive, "w") as tf:
            payload = tarfile.TarInfo("real.txt")
            payload.size = 3
            tf.addfile(payload, io.BytesIO(b"abc"))
            link = tarfile.TarInfo("hard")
            link.type = tarfile.LNKTYPE
            link.linkname = "real.txt"
            tf.addfile(link)
        with pytest.raises(UnsafeArchiveError, match="non-regular"):
            safe_extract(archive, tmp_path / "out")

    def test_too_many_members_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(acquire, "MAX_ARCHIVE_MEMBERS", 3)
        archive = _zip_with(tmp_path, "many.zip", {f"f{i}.txt": b"x" for i in range(5)})
        with pytest.raises(UnsafeArchiveError, match="members"):
            safe_extract(archive, tmp_path / "out")

    def test_an_oversized_expansion_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A zip bomb declares a large uncompressed size; refuse before writing."""
        monkeypatch.setattr(acquire, "MAX_UNCOMPRESSED_BYTES", 16)
        archive = _zip_with(tmp_path, "bomb.zip", {"big.txt": b"0" * 1024})
        with pytest.raises(UnsafeArchiveError, match="expands to"):
            safe_extract(archive, tmp_path / "out")
        assert not (tmp_path / "out" / "big.txt").exists()

    def test_an_unrecognized_file_is_refused_rather_than_guessed(self, tmp_path: Path) -> None:
        plain = _write(tmp_path / "notes.txt", b"not an archive")
        with pytest.raises(UnsafeArchiveError, match="refusing to guess"):
            safe_extract(plain, tmp_path / "out")


class TestReadLines:
    def test_lines_are_returned_without_terminators(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "a.txt", b"one\ntwo\n")
        assert list(read_lines(path)) == ["one", "two"]

    def test_invalid_utf8_is_surfaced_not_silently_replaced(self, tmp_path: Path) -> None:
        """A corpus file that is not UTF-8 is a finding about the source."""
        path = _write(tmp_path / "bad.txt", b"valid\n\xff\xfe broken\n")
        with pytest.raises(UnicodeDecodeError):
            list(read_lines(path))
