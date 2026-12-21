"""Remembered digests: reused only while a file is unchanged, never trusted blindly.

The cache exists because hashing the 2.46 GB weight file costs half of every CLI
run. What must not change is the guarantee: a file that differs from its
published digest is refused, whether or not a digest was remembered for it.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from fidelqubee.hashing import sha256_file
from fidelqubee.inference import artifacts
from fidelqubee.inference.artifacts import (
    CONFIG_FILES,
    REPO_ID,
    REVISION,
    WEIGHTS_FILE,
    ArtifactError,
    Digest,
    resolve,
    snapshot_path,
)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "hub"
    snapshot = snapshot_path(cache=root, repo_id=REPO_ID, revision=REVISION)
    snapshot.mkdir(parents=True)
    published: dict[str, Digest] = {}
    for name in (*CONFIG_FILES, WEIGHTS_FILE):
        content = (
            json.dumps({"architectures": ["M2M100ForConditionalGeneration"], "vocab_size": 7})
            if name == "config.json"
            else f"content of {name}"
        ).encode()
        (snapshot / name).write_bytes(content)
        published[name] = Digest("sha256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(artifacts, "PUBLISHED_DIGESTS", published)
    return root


@pytest.fixture
def hashed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def counting(path: Path) -> str:
        calls.append(path.name)
        return sha256_file(path)

    monkeypatch.setattr(artifacts, "sha256_file", counting)
    return calls


def test_an_unchanged_file_is_not_hashed_twice(
    hub: Path, hashed: list[str], tmp_path: Path
) -> None:
    cache = tmp_path / "verified.json"
    resolve(cache=hub, verification_cache=cache)
    assert WEIGHTS_FILE in hashed
    hashed.clear()

    again = resolve(cache=hub, verification_cache=cache)

    assert hashed == []
    assert all(f.verified for f in again.files)


def test_a_changed_file_is_hashed_again_and_refused(
    hub: Path, hashed: list[str], tmp_path: Path
) -> None:
    cache = tmp_path / "verified.json"
    resolve(cache=hub, verification_cache=cache)
    weights = snapshot_path(cache=hub, repo_id=REPO_ID, revision=REVISION) / WEIGHTS_FILE
    weights.write_bytes(b"tampered, and a different length")
    hashed.clear()

    with pytest.raises(ArtifactError, match="corrupt"):
        resolve(cache=hub, verification_cache=cache)
    assert hashed.count(WEIGHTS_FILE) == 1


def test_same_size_same_mtime_rewrite_is_still_caught_through_the_inode(
    hub: Path, tmp_path: Path
) -> None:
    cache = tmp_path / "verified.json"
    resolve(cache=hub, verification_cache=cache)
    weights = snapshot_path(cache=hub, repo_id=REPO_ID, revision=REVISION) / WEIGHTS_FILE
    stat = weights.stat()
    replacement = weights.with_name("replacement")
    replacement.write_bytes(b"X" * stat.st_size)
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    replacement.replace(weights)

    with pytest.raises(ArtifactError, match="corrupt"):
        resolve(cache=hub, verification_cache=cache)


def test_no_cache_means_every_byte_is_read(hub: Path, hashed: list[str], tmp_path: Path) -> None:
    resolve(cache=hub, verification_cache=tmp_path / "verified.json")
    hashed.clear()

    resolve(cache=hub, verification_cache=None)

    assert WEIGHTS_FILE in hashed


def test_an_unreadable_cache_falls_back_to_hashing(
    hub: Path, hashed: list[str], tmp_path: Path
) -> None:
    cache = tmp_path / "verified.json"
    cache.write_text("not json")

    resolve(cache=hub, verification_cache=cache)

    assert WEIGHTS_FILE in hashed
