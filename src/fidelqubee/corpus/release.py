"""Immutable, reproducible corpus release candidates.

A release is the answer to one question: given this identifier, which exact
sentences, produced by which exact transformations, from which exact source
bytes? Everything here exists so that answer stays available after the working
tree has moved on.

**The manifest is metadata and goes into version control; the corpus data does
not.** The manifest names each source file and its SHA-256, so a reader who
obtains the sources under their own licences can rebuild the release and compare
content hashes. Several of this corpus's sources carry no redistribution
permission, so shipping the sentences themselves is not ours to do, and the
manifest is what makes the release reproducible without redistributing anything.

**Immutable means the identifier is never reused.** A release candidate with a
known defect does not get quietly fixed in place; it keeps its findings and the
next identifier carries the fix. That is what makes a recorded limitation
trustworthy rather than a note someone might have since addressed.

What is immutable is the **content**, and the content hash is what pins it. The
limitation register is **append-only**: discovering a seventh defect in a release
has to be recordable against that release, or the register stops being an honest
account of what is known and starts being an account of what was known first. A
manifest rewritten to add a limitation keeps its content hash, which is how a
reader can tell the two kinds of change apart.

**A release candidate is not a publication.** Nothing here uploads, publishes or
distributes a dataset or a model.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import ParallelRecord
from fidelqubee.collection.splits import SplitRatios

RELEASE_ID = "fidelqubee-corpus-v1-rc1"
SCHEMA_VERSION = 1


def _canonical(record: ParallelRecord) -> str:
    """One record as a stable string, for hashing.

    Keys sorted and separators fixed, so the hash depends on the content and not
    on dictionary order, Python version or whitespace in the writer.
    """
    return json.dumps(record.to_json(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def content_hash(records: Iterable[ParallelRecord]) -> str:
    """A hash of the corpus content that does not depend on record order.

    Each record is hashed, the hashes are sorted, and the sorted list is hashed.
    Hashing the concatenated file instead would make a reordered but identical
    corpus look like a different one, and two releases differing only in write
    order are the same release.
    """
    digests = sorted(hashlib.sha256(_canonical(record).encode()).hexdigest() for record in records)
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def ordered_content_hash(records: Sequence[ParallelRecord]) -> str:
    """A hash that does depend on order, for detecting a reordered rebuild.

    Reported beside the order-independent hash. When the two releases agree on
    the first and differ on the second, the difference is write order alone,
    which is worth being able to say rather than having to investigate.
    """
    digest = hashlib.sha256()
    for record in records:
        digest.update(_canonical(record).encode())
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One acquired file, identified by its bytes rather than its name."""

    dataset_id: str
    path: str
    sha256: str
    bytes_on_disk: int
    acquired_at: str
    canonical_url: str
    version: str
    license_id: str
    redistributable: bool

    def describe(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "path": self.path,
            "sha256": self.sha256,
            "bytes": self.bytes_on_disk,
            "acquired_at": self.acquired_at,
            "canonical_url": self.canonical_url,
            "version": self.version,
            "license_id": self.license_id,
            "redistributable": self.redistributable,
        }


def read_source_files(manifest_path: Path) -> tuple[SourceFile, ...]:
    """Every acquired file and its checksum, from the acquisition manifest."""
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    files: list[SourceFile] = []
    for source in payload.get("sources", []):
        for entry in source.get("files", []):
            if not entry.get("sha256"):
                continue
            files.append(
                SourceFile(
                    dataset_id=str(source["dataset_id"]),
                    path=str(entry["path"]),
                    sha256=str(entry["sha256"]),
                    bytes_on_disk=int(entry.get("bytes", 0)),
                    acquired_at=str(entry.get("acquired_at", "")),
                    canonical_url=str(source.get("canonical_url", "")),
                    version=str(source.get("version", "")),
                    license_id=str(source.get("license_id", "none")),
                    redistributable=bool(source.get("redistributable", False)),
                )
            )
    return tuple(sorted(files, key=lambda item: (item.dataset_id, item.path)))


@dataclass(frozen=True, slots=True)
class ChecksumBackfill:
    """The result of filling in provenance checksums the pipeline left empty."""

    records: int
    empty_before: int
    filled_by_path: int
    filled_by_archive: int
    still_empty: int
    unmatched_paths: tuple[str, ...]

    @property
    def filled(self) -> int:
        return self.filled_by_path + self.filled_by_archive

    @property
    def complete(self) -> bool:
        return self.still_empty == 0

    def describe(self) -> dict[str, object]:
        return {
            "records": self.records,
            "empty_before": self.empty_before,
            "filled": self.filled,
            "filled_by_exact_path": self.filled_by_path,
            "filled_by_source_archive": self.filled_by_archive,
            "archive_match_note": (
                "A record extracted from an archive records the directory it was "
                "unpacked into, which has no checksum of its own. Those records "
                "carry the archive's SHA-256, which is the authorized source bytes, "
                "and are counted separately so the two kinds of evidence are never "
                "conflated."
            ),
            "still_empty": self.still_empty,
            "unmatched_paths": list(self.unmatched_paths),
            "complete": self.complete,
        }


def backfill_checksums(
    records: Sequence[ParallelRecord], source_files: Sequence[SourceFile]
) -> tuple[list[ParallelRecord], ChecksumBackfill]:
    """Attach each record's source-file checksum, matching on the recorded path.

    Round 02 wrote ``provenance.file_checksum`` as an empty string on all 14,236
    records: the acquisition manifest had the SHA-256 of every file and the
    loader never copied it across. Provenance that names a file without
    identifying its bytes cannot answer whether a rebuild used the same input,
    which is the one thing provenance is for.

    Two ways a record is matched, kept apart in the report. Most name the exact
    file they were read from. Records extracted from an archive name the
    directory they were unpacked into, which has no checksum of its own, so they
    take the archive's: TICO-19's 2,985 records come from one 15.2 MB zip, and
    that zip is the authorized source bytes. The fallback applies only when the
    dataset has exactly one source file, because with two it would be a guess.
    """
    by_path = {source.path: source.sha256 for source in source_files}
    by_dataset: dict[str, list[SourceFile]] = {}
    for source in source_files:
        by_dataset.setdefault(source.dataset_id, []).append(source)

    empty_before = sum(1 for record in records if not record.provenance.file_checksum)
    filled_by_path = 0
    filled_by_archive = 0
    unmatched: set[str] = set()
    out: list[ParallelRecord] = []
    for record in records:
        provenance = record.provenance
        if provenance.file_checksum:
            out.append(record)
            continue
        checksum = by_path.get(provenance.file_path)
        if checksum is not None:
            filled_by_path += 1
        else:
            candidates = by_dataset.get(record.dataset, [])
            if len(candidates) == 1:
                checksum = candidates[0].sha256
                filled_by_archive += 1
            else:
                unmatched.add(provenance.file_path)
                out.append(record)
                continue
        out.append(replace(record, provenance=replace(provenance, file_checksum=checksum)))

    still_empty = sum(1 for record in out if not record.provenance.file_checksum)
    return out, ChecksumBackfill(
        records=len(records),
        empty_before=empty_before,
        filled_by_path=filled_by_path,
        filled_by_archive=filled_by_archive,
        still_empty=still_empty,
        unmatched_paths=tuple(sorted(unmatched)),
    )


def _counts(values: Iterable[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


@dataclass(frozen=True, slots=True)
class Release:
    """A complete, immutable description of one corpus state."""

    release_id: str
    created_at: str
    records: tuple[ParallelRecord, ...]
    source_files: tuple[SourceFile, ...]
    backfill: ChecksumBackfill
    configuration: Mapping[str, object]
    human_validation: Mapping[str, object]
    known_limitations: tuple[Mapping[str, object], ...]

    def manifest(self) -> dict[str, object]:
        """The release manifest: everything but the sentences."""
        records = self.records
        return {
            "release_id": self.release_id,
            "created_at": self.created_at,
            "is_release_candidate": True,
            "published": False,
            "publication_note": (
                "Not published and not distributed. Several sources carry no "
                "redistribution permission, so the corpus text stays local and this "
                "manifest is what makes the release reproducible from the sources."
            ),
            "schema_version": SCHEMA_VERSION,
            "counts": {
                "records": len(records),
                "by_split": _counts(record.split.value for record in records),
                "by_dataset": _counts(record.dataset for record in records),
                "by_domain": _counts(record.domain for record in records),
                "by_license": _counts(record.license_id for record in records),
                "by_alignment_method": _counts(record.align_method for record in records),
                "distinct_doc_ids": len({record.doc_id for record in records}),
            },
            "quality_flags": _counts(flag.value for record in records for flag in record.flags),
            "content_hashes": {
                "order_independent": content_hash(records),
                "ordered": ordered_content_hash(records),
                "method": (
                    "SHA-256 of each record's canonical JSON; the order-independent "
                    "hash sorts those digests before hashing them again."
                ),
            },
            "source_files": [source.describe() for source in self.source_files],
            "provenance_checksums": self.backfill.describe(),
            "configuration": dict(self.configuration),
            "human_validation": dict(self.human_validation),
            "known_limitations": [dict(item) for item in self.known_limitations],
            "reproduction": {
                "from": "the source files listed above, obtained under their own licences",
                "command": "uv run python pipeline/02_clean/build_release.py",
                "verify": (
                    "rebuild and compare content_hashes.order_independent; a match "
                    "proves the same sentences were produced by the same transformations"
                ),
            },
        }


def configuration(
    *,
    normalization_profile: str,
    amharic_rules: Sequence[str],
    oromo_rules: Sequence[str],
    lossy_steps: Sequence[str],
    lid_detector: str,
    alignment: Mapping[str, object],
    ratios: SplitRatios,
    split_seed: str,
    reserved: Sequence[str],
) -> dict[str, object]:
    """Every setting that determines the corpus content, in one place.

    A release whose configuration is spread across module defaults cannot be
    rebuilt from its manifest, so the values are copied here explicitly even
    where they duplicate a constant elsewhere.
    """
    return {
        "normalization": {
            "profile": normalization_profile,
            "amharic_rules": list(amharic_rules),
            "oromo_rules": list(oromo_rules),
            "lossy_steps": list(lossy_steps),
            "reversible": False,
            "raw_text_preserved": True,
        },
        "language_identification": {
            "detector": lid_detector,
            "human_verified_labels": False,
        },
        "alignment": dict(alignment),
        "splits": {
            "unit": "doc_id",
            "method": "SHA-256 of a named seed and the document group",
            "ratios": {
                "train": ratios.train,
                "validation": ratios.validation,
                "test": ratios.test,
            },
            "seed": split_seed,
            "reserved_by_construction": list(reserved),
        },
        "seeds": {
            "split": split_seed,
            "annotation_sampling": "fidelqubee-round-03-annotation",
            "negative_controls": 20261207,
            "embedding_initialization": 20261207,
        },
    }


def build(
    records: Sequence[ParallelRecord],
    *,
    release_id: str = RELEASE_ID,
    manifest_path: Path,
    config: Mapping[str, object],
    human_validation: Mapping[str, object],
    known_limitations: Sequence[Mapping[str, object]],
    created_at: str | None = None,
) -> Release:
    """Assemble a release candidate from the accepted corpus."""
    source_files = read_source_files(manifest_path)
    backfilled, backfill = backfill_checksums(records, source_files)
    return Release(
        release_id=release_id,
        created_at=created_at or datetime.now(UTC).isoformat(timespec="seconds"),
        records=tuple(backfilled),
        source_files=source_files,
        backfill=backfill,
        configuration=config,
        human_validation=human_validation,
        known_limitations=tuple(known_limitations),
    )


def write(release: Release, directory: Path) -> dict[str, Path]:
    """Write the release data and its manifest, refusing to overwrite a release.

    An existing directory is an error rather than something to replace. A
    release identifier that can be rebuilt over is not immutable, and the whole
    value of recording a defect against ``rc1`` is that ``rc1`` still has it.
    """
    target = directory / release.release_id
    if target.exists():
        raise FileExistsError(
            f"{target} already exists; a release identifier is never rebuilt in place. "
            f"Use the next candidate identifier instead."
        )
    target.mkdir(parents=True)

    corpus_path = target / "corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for record in release.records:
            handle.write(json.dumps(record.to_json(), ensure_ascii=False, sort_keys=True) + "\n")

    manifest_path = target / "manifest.json"
    manifest_path.write_text(
        json.dumps(release.manifest(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {"corpus": corpus_path, "manifest": manifest_path}


def verify(release: Release, manifest: Mapping[str, object]) -> dict[str, object]:
    """Compare a rebuilt release against a previously written manifest."""
    rebuilt = release.manifest()
    rebuilt_hashes = rebuilt["content_hashes"]
    if not isinstance(rebuilt_hashes, dict):
        raise TypeError("rebuilt manifest has no content_hashes mapping")
    actual = rebuilt_hashes["order_independent"]

    recorded_hashes = manifest.get("content_hashes")
    expected = (
        recorded_hashes.get("order_independent") if isinstance(recorded_hashes, dict) else None
    )
    recorded_counts = manifest.get("counts")
    recorded_records = recorded_counts.get("records") if isinstance(recorded_counts, dict) else None
    return {
        "release_id": manifest.get("release_id"),
        "expected_content_hash": expected,
        "rebuilt_content_hash": actual,
        "content_matches": expected == actual,
        "record_count_matches": recorded_records == len(release.records),
    }
