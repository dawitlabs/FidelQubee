"""Download and extract corpus files reproducibly, or fail loudly.

Three rules drive the design:

**A failed download is never reported as an acquisition.** Every result carries
an explicit status, and :class:`AcquisitionReport` separates ``succeeded`` from
``failed``. Callers that write manifests write the failures too.

**Downloads are atomic.** Bytes land in a ``.partial`` file and are renamed only
after the stream completes and any checksum matches, so an interrupted run can
never leave a truncated file that a later run mistakes for complete.

**Archives are extracted defensively.** Archive members are untrusted input:
absolute paths, ``..`` traversal, symlinks and hard links are rejected, and both
the member count and the uncompressed total are bounded, so a zip bomb fails
instead of filling the disk.

Only the standard library is used. ``urllib.request`` covers streamed HTTP with
no added dependency.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import IO

from fidelqubee.collection.sources import Source

USER_AGENT = "FidelQubee-research-client/0.1 (university NMT research project)"

CHUNK_BYTES = 64 * 1024
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_RETRIES = 3
RETRY_BACKOFF_SECONDS = 5.0

MAX_ARCHIVE_MEMBERS = 10_000
MAX_UNCOMPRESSED_BYTES = 2 * 1024**3


class Status(StrEnum):
    DOWNLOADED = "downloaded"
    REUSED = "reused"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class FileResult:
    """The outcome for one file. ``ok`` is the only thing callers may trust."""

    url: str
    path: Path
    status: Status
    bytes_written: int = 0
    sha256: str | None = None
    error: str | None = None
    acquired_at: str = ""

    @property
    def ok(self) -> bool:
        return self.status is not Status.FAILED


@dataclass(frozen=True, slots=True)
class AcquisitionReport:
    """What one source's acquisition actually achieved."""

    dataset_id: str
    results: tuple[FileResult, ...] = field(default=())

    @property
    def succeeded(self) -> tuple[FileResult, ...]:
        return tuple(r for r in self.results if r.ok)

    @property
    def failed(self) -> tuple[FileResult, ...]:
        return tuple(r for r in self.results if not r.ok)

    @property
    def complete(self) -> bool:
        """True only if every requested file is present. Never inferred."""
        return bool(self.results) and not self.failed


class DownloadError(RuntimeError):
    """A download failed after exhausting its retries."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(
    url: str,
    destination: Path,
    *,
    expected_sha256: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    retries: int = DEFAULT_RETRIES,
    offline_reuse: bool = True,
) -> FileResult:
    """Stream ``url`` to ``destination``, atomically, with bounded retries.

    Reuses an existing file when ``offline_reuse`` is set and either no checksum
    was supplied or the file already matches it. A mismatched existing file is
    re-downloaded rather than trusted.
    """
    now = datetime.now(UTC).isoformat(timespec="seconds")
    if offline_reuse and destination.exists():
        actual = sha256_file(destination)
        if expected_sha256 is None or actual == expected_sha256:
            return FileResult(
                url=url,
                path=destination,
                status=Status.REUSED,
                bytes_written=destination.stat().st_size,
                sha256=actual,
                acquired_at=now,
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.partial")
    last_error = "no attempt was made"

    for attempt in range(1, retries + 1):
        try:
            written, digest = _stream_to(url, partial, timeout=timeout)
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            last_error = f"attempt {attempt}/{retries}: {type(error).__name__}: {error}"
            partial.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
            continue

        if expected_sha256 is not None and digest != expected_sha256:
            partial.unlink(missing_ok=True)
            return FileResult(
                url=url,
                path=destination,
                status=Status.FAILED,
                error=(
                    f"checksum mismatch: expected {expected_sha256}, got {digest}. "
                    "The remote file changed or the transfer was corrupted."
                ),
                acquired_at=now,
            )

        partial.replace(destination)
        return FileResult(
            url=url,
            path=destination,
            status=Status.DOWNLOADED,
            bytes_written=written,
            sha256=digest,
            acquired_at=now,
        )

    return FileResult(
        url=url,
        path=destination,
        status=Status.FAILED,
        error=last_error,
        acquired_at=now,
    )


def _stream_to(url: str, partial: Path, *, timeout: float) -> tuple[int, str]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    written = 0
    with (
        urllib.request.urlopen(request, timeout=timeout) as response,
        partial.open("wb") as handle,
    ):
        for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
            handle.write(chunk)
            digest.update(chunk)
            written += len(chunk)
    if written == 0:
        raise OSError("the server returned an empty body")
    return written, digest.hexdigest()


def acquire_source(source: Source, root: Path) -> AcquisitionReport:
    """Download every file of ``source`` into ``root / dataset_id``.

    A blocked or unreleased source yields a report whose single failure carries
    the registered blocker, so the reason reaches the manifest rather than being
    silently skipped.
    """
    if not source.files:
        return AcquisitionReport(
            dataset_id=source.dataset_id,
            results=(
                FileResult(
                    url=source.canonical_url,
                    path=root / source.dataset_id,
                    status=Status.FAILED,
                    error=source.blocker or "no files are registered for this source",
                    acquired_at=datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            ),
        )

    target = root / source.dataset_id
    results = [
        download(
            spec.url,
            target / spec.relative_path,
            expected_sha256=spec.expected_sha256,
        )
        for spec in source.files
    ]
    return AcquisitionReport(dataset_id=source.dataset_id, results=tuple(results))


def file_for(source: Source, root: Path, relative_path: str) -> Path:
    """Where a registered file of ``source`` lives on disk."""
    known = {spec.relative_path for spec in source.files}
    if relative_path not in known:
        raise ValueError(
            f"{relative_path!r} is not a registered file of {source.dataset_id!r}; "
            f"known: {sorted(known)}"
        )
    return root / source.dataset_id / relative_path


class UnsafeArchiveError(RuntimeError):
    """An archive member would have escaped the extraction directory."""


def safe_extract(archive: Path, destination: Path) -> tuple[Path, ...]:
    """Extract ``archive`` under ``destination``, rejecting unsafe members.

    Returns the extracted file paths. Raises :class:`UnsafeArchiveError` on any
    absolute path, parent-directory traversal, symlink, hard link, or device
    entry, and on exceeding the member-count or uncompressed-size bounds. The
    archive is treated as hostile input throughout.
    """
    destination.mkdir(parents=True, exist_ok=True)
    resolved_root = destination.resolve()

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            members = [(i.filename, i.file_size, False) for i in zf.infolist()]
            _check_members(members, resolved_root)
            return _extract_zip(zf, resolved_root)

    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            entries = tf.getmembers()
            unsafe = [m.name for m in entries if not (m.isfile() or m.isdir())]
            if unsafe:
                raise UnsafeArchiveError(
                    f"{archive.name}: archive contains non-regular members "
                    f"(symlink, device or hard link): {unsafe[:5]}"
                )
            _check_members([(m.name, m.size, m.isdir()) for m in entries], resolved_root)
            tf.extractall(destination, filter="data")
            return tuple(destination / m.name for m in entries if m.isfile())

    raise UnsafeArchiveError(
        f"{archive.name}: not a recognized zip or tar archive, refusing to guess"
    )


def _check_members(members: Sequence[tuple[str, int, bool]], resolved_root: Path) -> None:
    if len(members) > MAX_ARCHIVE_MEMBERS:
        raise UnsafeArchiveError(
            f"archive has {len(members)} members, limit is {MAX_ARCHIVE_MEMBERS}"
        )
    total = sum(size for _, size, _ in members)
    if total > MAX_UNCOMPRESSED_BYTES:
        raise UnsafeArchiveError(
            f"archive expands to {total} bytes, limit is {MAX_UNCOMPRESSED_BYTES}"
        )
    for name, _, _ in members:
        path = Path(name)
        if path.is_absolute() or name.startswith("/") or ".." in path.parts:
            raise UnsafeArchiveError(f"unsafe member path {name!r}: absolute or traverses outside")
        target = (resolved_root / path).resolve()
        if not target.is_relative_to(resolved_root):
            raise UnsafeArchiveError(f"member {name!r} resolves outside the extraction directory")


def _extract_zip(zf: zipfile.ZipFile, resolved_root: Path) -> tuple[Path, ...]:
    written: list[Path] = []
    for info in zf.infolist():
        target = (resolved_root / info.filename).resolve()
        if not target.is_relative_to(resolved_root):
            raise UnsafeArchiveError(f"member {info.filename!r} escaped during write")
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as member, target.open("wb") as handle:
            _copy_bounded(member, handle, info.file_size, info.filename)
        written.append(target)
    return tuple(written)


def _copy_bounded(source: IO[bytes], target: IO[bytes], declared: int, name: str) -> None:
    """Copy at most ``declared`` bytes, failing if the member lied about its size."""
    limit = declared + CHUNK_BYTES
    copied = 0
    for chunk in iter(lambda: source.read(CHUNK_BYTES), b""):
        copied += len(chunk)
        if copied > limit:
            raise UnsafeArchiveError(
                f"member {name!r} is larger than its declared {declared} bytes"
            )
        target.write(chunk)


def read_lines(path: Path) -> Iterator[str]:
    """Stream a text file's lines, decoding as UTF-8 and keeping raw content.

    Decoding errors are surfaced rather than silently replaced: a corpus file
    that is not valid UTF-8 is a finding about the source.
    """
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield line.rstrip("\n").rstrip("\r")


def disk_usage(root: Path) -> int:
    """Total bytes under ``root``, for reporting acquisition cost."""
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def free_space(root: Path) -> int:
    probe = root if root.exists() else root.parent
    return shutil.disk_usage(probe).free
