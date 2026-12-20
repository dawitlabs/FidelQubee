"""Resolve and verify the pretrained checkpoint's files before anything loads them.

**Two digest kinds, and the difference matters.** The Hugging Face Hub serves
large files through LFS and small ones straight out of git, and it publishes a
different digest for each: ``x-linked-etag`` is a SHA-256 of the content for an
LFS file, while a small file's ``ETag`` is a *git blob SHA-1*, which is
``sha1("blob <size>\\0" + content)`` and not a hash of the content alone.
Comparing a locally computed SHA-256 against a git blob SHA-1 fails for every
small file in the repository, and comparing nothing at all is how a truncated
config gets loaded. :class:`ArtifactFile` records both, and
:data:`PUBLISHED_DIGESTS` carries whichever one the publisher actually serves
for that path.

**No network.** Everything here reads the local cache. Acquisition is a separate,
explicitly invoked step, because a function that silently downloads 2.5 GB when a
path is missing is a function that downloads 2.5 GB during a unit test.

**License.** NLLB-200 is CC-BY-NC-4.0: research and non-commercial use. Recorded
in :data:`LICENSE` and reported with every inventory, because a metric table is
exactly where that condition gets forgotten.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import dataclass
from pathlib import Path

REPO_ID = "facebook/nllb-200-distilled-600M"
REVISION = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
"""The pinned checkpoint revision. Every digest below is from this revision."""

LICENSE = "CC-BY-NC-4.0"
LICENSE_NOTE = (
    "NLLB-200 is released under CC-BY-NC-4.0 and is intended for research. "
    "Nothing measured with it supports a claim of commercial production "
    "readiness or of certified translation capability."
)

WEIGHTS_FILE = "pytorch_model.bin"
"""The only weight format published at this revision.

There is no ``model.safetensors`` here, which the acquisition step verified
against the repository listing rather than assuming. Transformers 5 still loads
a ``.bin`` through ``torch.load(weights_only=True)`` behind its own
``check_torch_load_is_safe`` guard, so the restricted unpickler applies; this is
nonetheless a pickle and not safetensors, and is recorded as such."""

CONFIG_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
)


@dataclass(frozen=True, slots=True)
class Digest:
    """A published digest, and which kind of digest it is.

    :param kind: ``"sha256"`` for an LFS file, ``"git_blob_sha1"`` for a small
        file served straight from git. Stored rather than inferred from length,
        because both hex forms are plausible-looking strings and guessing wrong
        turns a verification into a formality.
    """

    kind: str
    value: str


PUBLISHED_DIGESTS: dict[str, Digest] = {
    WEIGHTS_FILE: Digest(
        "sha256", "c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42"
    ),
    "tokenizer.json": Digest(
        "sha256", "e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665"
    ),
    "sentencepiece.bpe.model": Digest(
        "sha256", "14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a"
    ),
    "config.json": Digest("git_blob_sha1", "91ba54326eccfdb17a06a7d110df3d71f39b84b8"),
    "generation_config.json": Digest("git_blob_sha1", "4c6d168201607a22255bee55a6ed092b0e3ed7a1"),
    "tokenizer_config.json": Digest("git_blob_sha1", "742aa330eae62f661fe28ff3fdd1d216d1481294"),
    "special_tokens_map.json": Digest("git_blob_sha1", "02fba84e401dd2017999a39cac2c1278591c3a03"),
}
"""Digests as the Hub serves them for this revision, keyed by file name."""

LIBRARIES = ("torch", "transformers", "tokenizers", "huggingface-hub", "sentencepiece")

VERIFICATION_CACHE = Path.home() / ".cache" / "fidelqubee" / "verified-files.json"
"""Digests already measured, keyed by path and the file's stat identity.

Hashing the 2.46 GB weight file twice costs about 16 s, half of every CLI run.
A file whose size, modification time, inode and device are unchanged since it
was hashed is not hashed again: the stored digests are reused and still compared
against :data:`PUBLISHED_DIGESTS`. Passing ``verification_cache=None`` to
:func:`resolve` always re-reads every byte, which ``fq.py inspect`` does."""


class ArtifactError(RuntimeError):
    """A checkpoint file is absent, or does not match its published digest."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    """Git's object hash for a blob: the header is part of the hashed bytes."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


@dataclass(frozen=True, slots=True)
class ArtifactFile:
    """One checkpoint file, with both digest kinds and its verification verdict.

    :param verified_against: the digest kind actually compared against the
        publisher, or ``None`` when the publisher serves no digest for this path.
        Reported rather than defaulted so an unverifiable file cannot read as a
        verified one.
    """

    name: str
    size: int
    sha256: str
    git_blob_sha1: str
    verified_against: str | None

    @property
    def verified(self) -> bool:
        return self.verified_against is not None

    def describe(self) -> dict[str, object]:
        return {
            "name": self.name,
            "bytes": self.size,
            "sha256": self.sha256,
            "git_blob_sha1": self.git_blob_sha1,
            "verified_against_published": self.verified_against,
        }


@dataclass(frozen=True, slots=True)
class ModelArtifacts:
    """Everything a result table needs in order to be reproducible.

    :param weights_present: whether the 2.46 GB ``.bin`` has been acquired. The
        configuration and tokenizer are two orders of magnitude smaller and
        arrive first, so a partially acquired checkpoint is the normal state
        during acquisition and must be distinguishable from a complete one
        rather than crashing on load.
    """

    repo_id: str
    revision: str
    snapshot: Path
    files: tuple[ArtifactFile, ...]
    weights_present: bool
    config_sha256: str
    architecture: str
    vocabulary_size: int
    library_versions: dict[str, str]

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def describe(self) -> dict[str, object]:
        return {
            "model_identifier": self.repo_id,
            "model_revision": self.revision,
            "tokenizer_revision": self.revision,
            "tokenizer_revision_note": (
                "The tokenizer is part of this model repository, so model and "
                "tokenizer share one revision rather than being pinned separately."
            ),
            "snapshot": str(self.snapshot),
            "license": LICENSE,
            "license_note": LICENSE_NOTE,
            "weight_format": WEIGHTS_FILE,
            "safetensors_published_at_this_revision": False,
            "weights_present": self.weights_present,
            "configuration_sha256": self.config_sha256,
            "architecture": self.architecture,
            "configuration_vocabulary_size": self.vocabulary_size,
            "total_bytes": self.total_bytes,
            "files": [f.describe() for f in self.files],
            "unverified_files": [f.name for f in self.files if not f.verified],
            "library_versions": dict(self.library_versions),
        }


def snapshot_path(
    *,
    cache: Path | None = None,
    repo_id: str = REPO_ID,
    revision: str = REVISION,
) -> Path:
    """Where the Hub cache keeps this revision, without consulting the network."""
    root = cache or Path.home() / ".cache" / "huggingface" / "hub"
    return root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision


def resolve(
    *,
    cache: Path | None = None,
    repo_id: str = REPO_ID,
    revision: str = REVISION,
    require_weights: bool = True,
    verification_cache: Path | None = VERIFICATION_CACHE,
) -> ModelArtifacts:
    """Inventory and verify the local checkpoint files.

    :param verification_cache: where measured digests are remembered between
        runs; ``None`` hashes every file in full. See :data:`VERIFICATION_CACHE`.

    :param require_weights: raise if the weight file is absent. Set ``False`` to
        inventory a partially acquired checkpoint, which is what the acquisition
        report does while the download is still running.
    :raises ArtifactError: if the snapshot is missing, a configuration file is
        missing, a digest disagrees with :data:`PUBLISHED_DIGESTS`, or weights
        are required and absent.
    """
    snapshot = snapshot_path(cache=cache, repo_id=repo_id, revision=revision)
    if not snapshot.is_dir():
        raise ArtifactError(
            f"{snapshot} does not exist. The checkpoint has not been acquired at "
            f"revision {revision}; acquisition is a separate explicit step and is "
            "never triggered by resolving."
        )

    weights = snapshot / WEIGHTS_FILE
    if require_weights and not weights.exists():
        raise ArtifactError(
            f"{weights} is absent, so no translation can be produced. Acquisition "
            "of the 2.46 GB weight file is incomplete."
        )

    present = [name for name in (*CONFIG_FILES, WEIGHTS_FILE) if (snapshot / name).exists()]
    missing = [name for name in CONFIG_FILES if name not in present]
    if missing:
        raise ArtifactError(f"{snapshot}: missing {', '.join(missing)}")

    known = _read_cache(verification_cache)
    files = tuple(_inspect(snapshot / name, known) for name in present)
    if verification_cache is not None:
        _write_cache(verification_cache, known)
    config = json.loads((snapshot / "config.json").read_text())
    return ModelArtifacts(
        repo_id=repo_id,
        revision=revision,
        snapshot=snapshot,
        files=files,
        weights_present=weights.exists(),
        config_sha256=next(f.sha256 for f in files if f.name == "config.json"),
        architecture=str(config["architectures"][0]),
        vocabulary_size=int(config["vocab_size"]),
        library_versions=library_versions(),
    )


def _identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev]


def _read_cache(cache: Path | None) -> dict[str, dict[str, object]]:
    if cache is None:
        return {}
    try:
        loaded = json.loads(cache.read_text())
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _write_cache(cache: Path, known: dict[str, dict[str, object]]) -> None:
    # An unwritable cache only costs the next run a full hash; it never blocks this one.
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        partial = cache.with_suffix(".tmp")
        partial.write_text(json.dumps(known, indent=1, sort_keys=True))
        partial.replace(cache)
    except OSError:
        pass


def _inspect(path: Path, known: dict[str, dict[str, object]]) -> ArtifactFile:
    """Hash one file, or reuse its digests if it is unchanged since last hashed,
    and compare against whichever digest the publisher serves."""
    key = str(path.resolve())
    identity = _identity(path)
    entry = known.get(key)
    if isinstance(entry, dict) and entry.get("identity") == identity:
        sha256, blob = str(entry["sha256"]), str(entry["git_blob_sha1"])
    else:
        sha256, blob = _sha256(path), _git_blob_sha1(path)
    published = PUBLISHED_DIGESTS.get(path.name)
    if published is None:
        return ArtifactFile(path.name, path.stat().st_size, sha256, blob, None)

    actual = sha256 if published.kind == "sha256" else blob
    if actual != published.value:
        known.pop(key, None)
        raise ArtifactError(
            f"{path}: published {published.kind} is {published.value}, measured "
            f"{actual}. The file is corrupt, truncated, or from another revision; "
            "it is not loaded."
        )
    known[key] = {"identity": identity, "sha256": sha256, "git_blob_sha1": blob}
    return ArtifactFile(path.name, path.stat().st_size, sha256, blob, published.kind)


def library_versions() -> dict[str, str]:
    """Installed versions of every library a measurement depends on."""
    versions: dict[str, str] = {}
    for name in LIBRARIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "absent"
    return versions
