"""Tests for the corpus release candidate.

A release exists to answer one question later: which sentences, from which
source bytes, through which transformations? These tests cover the ways that
answer could quietly become wrong — a hash that depends on write order, a
checksum silently left empty, an identifier rebuilt in place.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from fidelqubee.collection.schema import ParallelRecord, Split
from fidelqubee.collection.splits import DEFAULT_SEED, SplitRatios
from fidelqubee.corpus import release as release_module
from tests.factories import MakeRecord

MANIFEST = {
    "sources": [
        {
            "dataset_id": "single_file",
            "canonical_url": "https://example.invalid/one",
            "version": "v1",
            "license_id": "CC0-1.0",
            "redistributable": True,
            "files": [
                {
                    "path": "data/raw/single_file/a.txt",
                    "sha256": "a" * 64,
                    "bytes": 10,
                    "acquired_at": "2026-12-07T00:00:00+00:00",
                }
            ],
        },
        {
            "dataset_id": "archive",
            "canonical_url": "https://example.invalid/zip",
            "version": "2020-10-28",
            "license_id": "CC0-1.0",
            "redistributable": True,
            "files": [
                {
                    "path": "data/raw/archive/bundle.zip",
                    "sha256": "b" * 64,
                    "bytes": 2048,
                    "acquired_at": "2026-12-07T00:00:00+00:00",
                }
            ],
        },
        {
            "dataset_id": "two_files",
            "canonical_url": "https://example.invalid/two",
            "version": "v1",
            "license_id": "none",
            "redistributable": False,
            "files": [
                {"path": "data/raw/two_files/a.txt", "sha256": "c" * 64, "bytes": 1},
                {"path": "data/raw/two_files/b.txt", "sha256": "d" * 64, "bytes": 1},
            ],
        },
    ]
}


@pytest.fixture
def manifest_path(tmp_path: Path) -> Path:
    path = tmp_path / "acquisition-manifest.json"
    path.write_text(json.dumps(MANIFEST), encoding="utf-8")
    return path


def _sourced(record: ParallelRecord, *, file_path: str, file_checksum: str = "") -> ParallelRecord:
    """A record whose provenance points at a given source file.

    The shared factory applies one default provenance to every record, so the
    checksum tests set it here rather than widening the factory for one module.
    """
    return replace(
        record,
        provenance=replace(record.provenance, file_path=file_path, file_checksum=file_checksum),
    )


def _config() -> dict[str, object]:
    return release_module.configuration(
        normalization_profile="default",
        amharic_rules=["nfc", "fold_homophones"],
        oromo_rules=["nfc", "normalize_hudhaa"],
        lossy_steps=["fold_homophones"],
        lid_detector="test-detector",
        alignment={"model": "IBM Model 1"},
        ratios=SplitRatios(),
        split_seed=DEFAULT_SEED,
        reserved=["flores200"],
    )


class TestContentHash:
    def test_the_same_corpus_hashes_the_same_way_twice(self, make_record: MakeRecord) -> None:
        records = [make_record(f"ሰላም {i}", f"nagaa {i}") for i in range(5)]
        assert release_module.content_hash(records) == release_module.content_hash(records)

    def test_reordering_does_not_change_the_order_independent_hash(
        self, make_record: MakeRecord
    ) -> None:
        """Two releases differing only in write order are the same release."""
        records = [make_record(f"ሰላም {i}", f"nagaa {i}") for i in range(5)]
        assert release_module.content_hash(records) == release_module.content_hash(
            list(reversed(records))
        )

    def test_reordering_does_change_the_ordered_hash(self, make_record: MakeRecord) -> None:
        """Reported beside the other so a reorder can be named rather than investigated."""
        records = [make_record(f"ሰላም {i}", f"nagaa {i}") for i in range(5)]
        assert release_module.ordered_content_hash(records) != release_module.ordered_content_hash(
            list(reversed(records))
        )

    def test_changing_one_sentence_changes_the_hash(self, make_record: MakeRecord) -> None:
        first = [make_record("ሰላም", "nagaa")]
        second = [make_record("ሰላም", "nagaa fi")]
        assert release_module.content_hash(first) != release_module.content_hash(second)

    def test_changing_only_a_split_changes_the_hash(self, make_record: MakeRecord) -> None:
        """A record moved between splits is a different corpus for our purposes."""
        first = [make_record("ሰላም", "nagaa", split=Split.TRAIN)]
        second = [make_record("ሰላም", "nagaa", split=Split.TEST)]
        assert release_module.content_hash(first) != release_module.content_hash(second)


class TestChecksumBackfill:
    def test_a_record_naming_its_exact_file_takes_that_file_s_checksum(
        self, make_record: MakeRecord, manifest_path: Path
    ) -> None:
        record = _sourced(
            make_record("ሰላም", "nagaa", dataset="single_file"),
            file_path="data/raw/single_file/a.txt",
        )
        sources = release_module.read_source_files(manifest_path)
        filled, report = release_module.backfill_checksums([record], sources)
        assert filled[0].provenance.file_checksum == "a" * 64
        assert report.filled_by_path == 1
        assert report.filled_by_archive == 0
        assert report.complete

    def test_a_record_extracted_from_an_archive_takes_the_archive_s_checksum(
        self, make_record: MakeRecord, manifest_path: Path
    ) -> None:
        """TICO-19's case: 2,985 records name the directory they were unpacked into.

        A directory has no checksum of its own, and the zip they came from is the
        authorized source bytes, so that is what identifies them.
        """
        record = _sourced(
            make_record("ሰላም", "nagaa", dataset="archive"),
            file_path="data/interim/archive/unpacked/dev",
        )
        sources = release_module.read_source_files(manifest_path)
        filled, report = release_module.backfill_checksums([record], sources)
        assert filled[0].provenance.file_checksum == "b" * 64
        assert report.filled_by_archive == 1
        assert report.filled_by_path == 0

    def test_the_two_kinds_of_match_are_counted_separately(
        self, make_record: MakeRecord, manifest_path: Path
    ) -> None:
        """They are different strengths of evidence and must not be conflated."""
        records = [
            _sourced(
                make_record("ሰላም", "nagaa", dataset="single_file"),
                file_path="data/raw/single_file/a.txt",
            ),
            _sourced(
                make_record("ጤና", "fayyaa", dataset="archive"),
                file_path="data/interim/x/dev",
            ),
        ]
        sources = release_module.read_source_files(manifest_path)
        _, report = release_module.backfill_checksums(records, sources)
        assert (report.filled_by_path, report.filled_by_archive) == (1, 1)
        assert report.filled == 2

    def test_a_dataset_with_two_source_files_is_not_guessed(
        self, make_record: MakeRecord, manifest_path: Path
    ) -> None:
        """With one candidate the archive fallback is sound; with two it is a guess."""
        record = _sourced(
            make_record("ሰላም", "nagaa", dataset="two_files"),
            file_path="data/interim/two_files/unpacked",
        )
        sources = release_module.read_source_files(manifest_path)
        filled, report = release_module.backfill_checksums([record], sources)
        assert filled[0].provenance.file_checksum == ""
        assert report.still_empty == 1
        assert not report.complete
        assert report.unmatched_paths == ("data/interim/two_files/unpacked",)

    def test_an_existing_checksum_is_never_overwritten(
        self, make_record: MakeRecord, manifest_path: Path
    ) -> None:
        record = _sourced(
            make_record("ሰላም", "nagaa", dataset="single_file"),
            file_path="data/raw/single_file/a.txt",
            file_checksum="e" * 64,
        )
        sources = release_module.read_source_files(manifest_path)
        filled, report = release_module.backfill_checksums([record], sources)
        assert filled[0].provenance.file_checksum == "e" * 64
        assert report.filled == 0
        assert report.empty_before == 0

    def test_a_file_with_no_checksum_in_the_manifest_is_not_offered(self, tmp_path: Path) -> None:
        path = tmp_path / "m.json"
        path.write_text(
            json.dumps({"sources": [{"dataset_id": "d", "files": [{"path": "p", "sha256": ""}]}]}),
            encoding="utf-8",
        )
        assert release_module.read_source_files(path) == ()


class TestManifest:
    @pytest.fixture
    def release(self, make_record: MakeRecord, manifest_path: Path) -> release_module.Release:
        records: list[ParallelRecord] = [
            _sourced(
                make_record(f"ሰላም {i}", f"nagaa {i}", dataset="single_file", split=Split.TRAIN),
                file_path="data/raw/single_file/a.txt",
            )
            for i in range(3)
        ]
        return release_module.build(
            records,
            manifest_path=manifest_path,
            config=_config(),
            human_validation={"human_validation_complete": False},
            known_limitations=[{"id": "x", "severity": "low", "measured": "0"}],
            created_at="2026-12-07T00:00:00+00:00",
        )

    def test_the_manifest_contains_no_sentences(self, release: release_module.Release) -> None:
        """The reason the manifest can be tracked in git at all.

        Some of this corpus's sources carry no redistribution permission, so the
        manifest has to identify the data without containing it.
        """
        serialized = json.dumps(release.manifest(), ensure_ascii=False)
        assert "ሰላም" not in serialized
        assert "nagaa" not in serialized

    def test_the_manifest_records_it_is_not_published(
        self, release: release_module.Release
    ) -> None:
        manifest = release.manifest()
        assert manifest["published"] is False
        assert manifest["is_release_candidate"] is True

    def test_the_manifest_carries_both_content_hashes(
        self, release: release_module.Release
    ) -> None:
        hashes = release.manifest()["content_hashes"]
        assert isinstance(hashes, dict)
        assert len(str(hashes["order_independent"])) == 64
        assert len(str(hashes["ordered"])) == 64

    def test_the_manifest_records_the_normalization_as_irreversible(
        self, release: release_module.Release
    ) -> None:
        config = release.manifest()["configuration"]
        assert isinstance(config, dict)
        normalization = config["normalization"]
        assert isinstance(normalization, dict)
        assert normalization["reversible"] is False
        assert normalization["raw_text_preserved"] is True

    def test_the_manifest_records_every_seed(self, release: release_module.Release) -> None:
        config = release.manifest()["configuration"]
        assert isinstance(config, dict)
        seeds = config["seeds"]
        assert isinstance(seeds, dict)
        assert seeds["split"] == DEFAULT_SEED
        assert seeds["annotation_sampling"]

    def test_the_manifest_records_licence_counts(self, release: release_module.Release) -> None:
        counts = release.manifest()["counts"]
        assert isinstance(counts, dict)
        assert counts["by_license"] == {"CC0-1.0": 3}

    def test_the_manifest_lists_the_source_files_with_their_checksums(
        self, release: release_module.Release
    ) -> None:
        sources = release.manifest()["source_files"]
        assert isinstance(sources, list)
        assert all(len(str(entry["sha256"])) == 64 for entry in sources)

    def test_the_manifest_keeps_the_open_limitations(self, release: release_module.Release) -> None:
        """A candidate earns the name by carrying these, not by having none."""
        limitations = release.manifest()["known_limitations"]
        assert isinstance(limitations, list)
        assert limitations


class TestWriteAndVerify:
    @pytest.fixture
    def release(self, make_record: MakeRecord, manifest_path: Path) -> release_module.Release:
        records = [
            _sourced(
                make_record("ሰላም", "nagaa", dataset="single_file"),
                file_path="data/raw/single_file/a.txt",
            )
        ]
        return release_module.build(
            records,
            release_id="test-rc1",
            manifest_path=manifest_path,
            config=_config(),
            human_validation={},
            known_limitations=[],
            created_at="2026-12-07T00:00:00+00:00",
        )

    def test_writing_produces_a_corpus_and_a_manifest(
        self, release: release_module.Release, tmp_path: Path
    ) -> None:
        written = release_module.write(release, tmp_path)
        assert written["corpus"].exists()
        assert written["manifest"].exists()
        assert len(written["corpus"].read_text(encoding="utf-8").strip().splitlines()) == 1

    def test_writing_over_an_existing_release_is_refused(
        self, release: release_module.Release, tmp_path: Path
    ) -> None:
        """What immutable means operationally.

        A candidate that can be rebuilt in place makes every recorded defect
        unverifiable: nobody can tell whether rc1 still has it.
        """
        release_module.write(release, tmp_path)
        with pytest.raises(FileExistsError, match="never rebuilt in place"):
            release_module.write(release, tmp_path)

    def test_a_rebuild_verifies_against_its_own_manifest(
        self, release: release_module.Release, tmp_path: Path
    ) -> None:
        written = release_module.write(release, tmp_path)
        recorded = json.loads(written["manifest"].read_text(encoding="utf-8"))
        result = release_module.verify(release, recorded)
        assert result["content_matches"]
        assert result["record_count_matches"]

    def test_a_changed_corpus_fails_verification(
        self, release: release_module.Release, tmp_path: Path, make_record: MakeRecord
    ) -> None:
        """The gate, proven to go red rather than assumed to.

        A verifier that has never failed is not a verifier.
        """
        written = release_module.write(release, tmp_path)
        recorded = json.loads(written["manifest"].read_text(encoding="utf-8"))
        tampered = release_module.Release(
            release_id=release.release_id,
            created_at=release.created_at,
            records=(*release.records, make_record("ተጨማሪ", "dabalata")),
            source_files=release.source_files,
            backfill=release.backfill,
            configuration=release.configuration,
            human_validation=release.human_validation,
            known_limitations=release.known_limitations,
        )
        result = release_module.verify(tampered, recorded)
        assert not result["content_matches"]
        assert not result["record_count_matches"]
