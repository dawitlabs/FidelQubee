"""Schema round-tripping, provenance preservation and validation."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from fidelqubee.collection.schema import (
    AMHARIC,
    OROMO,
    SCHEMA_VERSION,
    Flag,
    ParallelRecord,
    Split,
    compute_pair_id,
    read_jsonl,
    validate,
    write_jsonl,
)
from tests.factories import MakeRecord


class TestRoundTrip:
    def test_every_field_survives_json(self, make_record: MakeRecord) -> None:
        original = make_record(
            lid_am="amh", lid_om="gaz", flags=(Flag.TOO_SHORT,), split=Split.TRAIN
        )
        restored = ParallelRecord.from_json(original.to_json())
        assert restored == original

    def test_round_trip_through_a_file(self, make_record: MakeRecord, tmp_path: Path) -> None:
        records = [make_record(source_record_id=f"test_source:{i}") for i in range(3)]
        path = tmp_path / "corpus.jsonl"
        assert write_jsonl(records, path) == 3
        assert list(read_jsonl(path)) == records

    def test_provenance_is_not_lost_by_flagging(self, make_record: MakeRecord) -> None:
        original = make_record()
        flagged = original.with_flags(Flag.TOO_SHORT)
        assert flagged.provenance == original.provenance
        assert flagged.raw_am == original.raw_am
        assert flagged.pair_id == original.pair_id

    def test_a_partial_write_leaves_no_truncated_file(
        self, make_record: MakeRecord, tmp_path: Path
    ) -> None:
        path = tmp_path / "corpus.jsonl"
        write_jsonl([make_record()], path)
        assert not list(tmp_path.glob("*.partial"))


class TestMalformedInput:
    def test_a_truncated_line_names_its_file_and_line(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.jsonl"
        path.write_text('{"pair_id": "abc"\n', encoding="utf-8")
        with pytest.raises(ValueError, match=r"broken\.jsonl:1"):
            list(read_jsonl(path))

    def test_a_missing_required_field_is_rejected(
        self, make_record: MakeRecord, tmp_path: Path
    ) -> None:
        payload = make_record().to_json()
        del payload["raw_om"]
        path = tmp_path / "missing.jsonl"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="raw_om"):
            list(read_jsonl(path))

    def test_a_wrongly_typed_field_is_rejected(
        self, make_record: MakeRecord, tmp_path: Path
    ) -> None:
        payload = make_record().to_json()
        payload["raw_am"] = 42
        path = tmp_path / "typed.jsonl"
        path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="raw_am"):
            list(read_jsonl(path))

    def test_blank_lines_are_tolerated(self, make_record: MakeRecord, tmp_path: Path) -> None:
        path = tmp_path / "gappy.jsonl"
        payload = json.dumps(make_record().to_json())
        path.write_text(f"\n{payload}\n\n", encoding="utf-8")
        assert len(list(read_jsonl(path))) == 1


class TestPairId:
    def test_identical_content_in_one_dataset_gives_one_id(self) -> None:
        assert compute_pair_id("d", "a", "b") == compute_pair_id("d", "a", "b")

    def test_the_same_content_in_two_datasets_gives_two_ids(self) -> None:
        assert compute_pair_id("d1", "a", "b") != compute_pair_id("d2", "a", "b")

    def test_swapping_the_sides_changes_the_id(self) -> None:
        assert compute_pair_id("d", "a", "b") != compute_pair_id("d", "b", "a")


class TestValidation:
    def test_a_clean_corpus_passes(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}") for i in range(5)]
        assert validate(records).ok

    def test_unflagged_duplicate_content_fails(self, make_record: MakeRecord) -> None:
        """The planted defect deduplication is supposed to catch."""
        twin = make_record(source_record_id="test_source:1")
        other = make_record(source_record_id="test_source:2")
        report = validate([twin, other])
        assert not report.ok
        assert any("exact duplicate" in problem for problem in report.problems)

    def test_the_same_duplicate_passes_once_it_is_flagged(self, make_record: MakeRecord) -> None:
        twin = make_record(source_record_id="test_source:1")
        marked = make_record(source_record_id="test_source:2").with_flags(Flag.EXACT_DUPLICATE)
        assert validate([twin, marked]).ok

    def test_an_unknown_schema_version_fails(self, make_record: MakeRecord) -> None:
        record = replace(make_record(), schema_version=SCHEMA_VERSION + 1)
        report = validate([record])
        assert not report.ok
        assert any("schema_version" in problem for problem in report.problems)


class TestTextAccess:
    def test_normalized_text_is_preferred_when_present(self, make_record: MakeRecord) -> None:
        record = make_record(norm_am="normalized", norm_om="normalized-om")
        assert record.text(AMHARIC) == "normalized"
        assert record.text(OROMO) == "normalized-om"

    def test_raw_is_used_when_normalization_has_not_run(self, make_record: MakeRecord) -> None:
        record = replace(make_record(), norm_am=None, norm_om=None)
        assert record.text(AMHARIC) == record.raw_am

    def test_an_unknown_language_is_refused(self, make_record: MakeRecord) -> None:
        with pytest.raises(ValueError, match="eng_Latn"):
            make_record().text("eng_Latn")


class TestCleanliness:
    def test_an_unflagged_record_is_clean(self, make_record: MakeRecord) -> None:
        assert make_record().is_clean

    def test_any_flag_makes_a_record_unclean(self, make_record: MakeRecord) -> None:
        assert not make_record(flags=(Flag.TOO_SHORT,)).is_clean
