"""Tests for the Round 02 verification audit.

Each overlap test plants exactly one kind of contamination and asserts that the
matching counter, and only it, moves. An audit that reports a single aggregate
cannot be trusted to say *which* isolation property failed, so each property is
driven red on its own.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from fidelqubee.audit import reproduce
from fidelqubee.audit.checks import AuditReport, Check, Verdict, merge
from fidelqubee.collection.schema import Flag, Split
from tests.factories import MakeRecord


def test_check_verdicts_distinguish_absent_claims_from_wrong_ones() -> None:
    assert Check("a", 1, 1, "s").verdict is Verdict.REPRODUCED
    assert Check("a", 1, 2, "s").verdict is Verdict.CONTRADICTED
    assert Check("a", None, 2, "s").verdict is Verdict.UNVERIFIABLE


def test_audit_report_is_not_ok_when_any_claim_is_contradicted() -> None:
    report = AuditReport.of("r", [Check("a", 1, 1, "s"), Check("b", 1, 9, "s")])
    assert not report.ok
    assert [c.claim for c in report.contradicted] == ["b"]
    assert report.describe()["totals"] == {
        "reproduced": 1,
        "contradicted": 1,
        "unverifiable": 0,
    }


def test_merge_preserves_check_order() -> None:
    left = AuditReport.of("l", [Check("a", 1, 1, "s")])
    right = AuditReport.of("r", [Check("b", 2, 2, "s")])
    assert [c.claim for c in merge("both", [left, right]).checks] == ["a", "b"]


def test_corpus_wide_distribution_hides_a_training_split_skew(
    make_record: MakeRecord,
) -> None:
    """The defect this audit exists to catch: a true aggregate, a skewed split."""
    records = [
        make_record(f"am {i}", f"om {i}", domain="religious", split=Split.TRAIN) for i in range(5)
    ] + [
        make_record(f"am t{i}", f"om t{i}", domain="public_health", split=Split.TEST)
        for i in range(5)
    ]
    corpus, train, _validation, test = reproduce.distributions_by_split(records, field="domain")
    assert corpus.scope == "corpus"
    assert corpus.fraction("religious") == pytest.approx(0.5)
    assert train.fraction("religious") == pytest.approx(1.0)
    assert test.fraction("religious") == pytest.approx(0.0)


def test_distributions_report_a_split_with_no_records_as_zero(
    make_record: MakeRecord,
) -> None:
    dists = reproduce.distributions_by_split([make_record(split=Split.TRAIN)], field="domain")
    validation = next(d for d in dists if d.scope == "validation")
    assert validation.total == 0
    assert validation.fraction("general") == 0.0


def _view(
    make_record: MakeRecord,
    *,
    corpus: int = 2,
    quarantined: int = 1,
    excluded: int = 1,
) -> reproduce.CorpusView:
    return reproduce.CorpusView(
        corpus=tuple(make_record(f"am {i}", f"om {i}", split=Split.TRAIN) for i in range(corpus)),
        quarantined=tuple(
            make_record(f"am q{i}", f"om q{i}", flags=(Flag.DIGIT_MISMATCH,))
            for i in range(quarantined)
        ),
        excluded=tuple(
            make_record(f"am x{i}", f"om x{i}", flags=(Flag.EXACT_DUPLICATE,))
            for i in range(excluded)
        ),
        benchmark=(),
    )


def test_source_acceptance_accounts_for_every_loaded_record(
    make_record: MakeRecord,
) -> None:
    view = _view(make_record, corpus=3, quarantined=2, excluded=5)
    (row,) = reproduce.source_acceptance(view)
    assert row.loaded == 10
    assert (row.accepted, row.quarantined, row.excluded) == (3, 2, 5)
    assert row.acceptance_rate == pytest.approx(0.3)
    assert row.rejection_reasons == {"digit_mismatch": 2, "exact_duplicate": 5}
    assert view.candidates == 10


def test_candidate_total_excludes_reserved_benchmarks(make_record: MakeRecord) -> None:
    view = reproduce.CorpusView(
        corpus=(make_record(),),
        quarantined=(),
        excluded=(),
        benchmark=(make_record("b am", "b om", dataset="flores200"),),
    )
    assert view.candidates == 1


def test_overlap_is_clean_for_disjoint_sets(make_record: MakeRecord) -> None:
    candidates = [
        make_record(f"candidate amharic {i}", f"candidate oromo {i}", doc_id=f"d{i}")
        for i in range(3)
    ]
    reserved = [
        make_record(f"reserved amharic {i}", f"reserved oromo {i}", doc_id=f"r{i}")
        for i in range(3)
    ]
    report = reproduce.overlap("reserved", candidates, reserved)
    assert report.clean
    assert report.candidates == 3


def test_overlap_matching_ignores_case_and_whitespace(make_record: MakeRecord) -> None:
    """Cosmetic differences must not let a reserved sentence back into training."""
    reserved = [make_record("Reserved Amharic", "Reserved Oromo", doc_id="reserved-doc")]
    disguised = make_record("  reserved   amharic ", "RESERVED OROMO", doc_id="candidate-doc")
    report = reproduce.overlap("reserved", [disguised], reserved)
    assert report.exact_pairs == 1
    assert report.amharic_side_only == 1


def test_overlap_detects_an_exact_pair(make_record: MakeRecord) -> None:
    shared = make_record("shared am", "shared om", doc_id="candidate-doc")
    reserved = [make_record("shared am", "shared om", doc_id="reserved-doc")]
    report = reproduce.overlap("reserved", [shared], reserved)
    assert report.exact_pairs == 1
    assert report.direction_agnostic_pairs == 1
    assert not report.clean


def test_overlap_detects_a_reversed_pair(make_record: MakeRecord) -> None:
    reserved = [make_record("left side", "right side", doc_id="reserved-doc")]
    reversed_pair = make_record("right side", "left side", doc_id="candidate-doc")
    report = reproduce.overlap("reserved", [reversed_pair], reserved)
    assert report.exact_pairs == 0
    assert report.direction_agnostic_pairs == 1


def test_overlap_detects_amharic_side_reuse_alone(make_record: MakeRecord) -> None:
    reserved = [make_record("reused amharic", "reserved oromo", doc_id="reserved-doc")]
    candidate = make_record("reused amharic", "different oromo", doc_id="candidate-doc")
    report = reproduce.overlap("reserved", [candidate], reserved)
    assert report.exact_pairs == 0
    assert report.amharic_side_only == 1
    assert report.oromo_side_only == 0


def test_overlap_detects_oromo_side_reuse_alone(make_record: MakeRecord) -> None:
    reserved = [make_record("reserved amharic", "reused oromo", doc_id="reserved-doc")]
    candidate = make_record("different amharic", "reused oromo", doc_id="candidate-doc")
    report = reproduce.overlap("reserved", [candidate], reserved)
    assert report.amharic_side_only == 0
    assert report.oromo_side_only == 1


def test_overlap_detects_a_near_duplicate_below_exact_equality(
    make_record: MakeRecord,
) -> None:
    long_amharic = "ይህ በጣም ረጅም የአማርኛ ዓረፍተ ነገር ነው እና ለተመሳሳይነት መለኪያ ያገለግላል"
    reserved = [make_record(long_amharic, "reserved oromo", doc_id="reserved-doc")]
    candidate = make_record(long_amharic + " ጨ", "different oromo", doc_id="candidate-doc")
    report = reproduce.overlap("reserved", [candidate], reserved)
    assert report.exact_pairs == 0
    assert report.amharic_side_only == 0
    assert report.near_duplicate_amharic == 1


def test_overlap_detects_a_shared_document_group(make_record: MakeRecord) -> None:
    reserved = [make_record("reserved am", "reserved om", doc_id="shared-doc")]
    candidate = make_record("candidate am", "candidate om", doc_id="shared-doc")
    report = reproduce.overlap("reserved", [candidate], reserved)
    assert report.exact_pairs == 0
    assert report.shared_document_groups == 1
    assert not report.clean


def test_duplicate_rates_find_an_unflagged_duplicate(make_record: MakeRecord) -> None:
    duplicated = [make_record("same am", "same om"), make_record("same am", "same om")]
    rates = reproduce.duplicate_rates(duplicated)
    assert rates["duplicate_records_normalized"] == 1
    assert rates["duplicate_records_raw"] == 1


def test_duplicate_rates_are_zero_on_a_deduplicated_corpus(
    make_record: MakeRecord,
) -> None:
    rates = reproduce.duplicate_rates([make_record(f"am {i}", f"om {i}") for i in range(4)])
    assert rates["duplicate_records_normalized"] == 0


def test_repeated_sentence_sides_counts_a_shared_target(
    make_record: MakeRecord,
) -> None:
    records = [
        make_record("first amharic", "one oromo"),
        make_record("second amharic", "one oromo"),
    ]
    repeated = reproduce.repeated_sentence_sides(records)
    assert repeated["oromo_sentences_used_more_than_once"] == 1
    assert repeated["max_pairs_sharing_one_oromo_sentence"] == 2
    assert repeated["amharic_sentences_used_more_than_once"] == 0


def test_provenance_completeness_reports_an_empty_checksum(
    make_record: MakeRecord,
) -> None:
    record = make_record()
    blank = replace(record, provenance=replace(record.provenance, file_checksum=""))
    report = reproduce.provenance_completeness([blank])
    assert report["empty"] == {
        "source_url": 0,
        "acquired_at": 0,
        "file_checksum": 1,
        "file_path": 0,
    }
    assert report["datasets_without_checksum"] == ["test_source"]


def test_grouping_summary_flags_a_group_split_across_two_splits(
    make_record: MakeRecord,
) -> None:
    records = [
        make_record("am 1", "om 1", doc_id="d", split=Split.TRAIN),
        make_record("am 2", "om 2", doc_id="d", split=Split.TEST),
    ]
    summary = reproduce.grouping_summary(records)["test_source"]
    assert summary["groups_in_more_than_one_split"] == 1
    assert summary["example_straddling_groups"] == ["d"]


def test_manifest_verification_detects_a_tampered_file(tmp_path: Path) -> None:
    target = tmp_path / "corpus.txt"
    target.write_text("original", encoding="utf-8")
    manifest = {
        "sources": [
            {
                "files": [
                    {"path": str(target), "sha256": "0" * 64, "bytes": 8},
                ]
            }
        ]
    }
    (item,) = reproduce.verify_manifest_files(manifest)
    assert item.status == "checksum_mismatch"


def test_manifest_verification_detects_a_missing_file(tmp_path: Path) -> None:
    manifest = {
        "sources": [{"files": [{"path": str(tmp_path / "gone"), "sha256": "a", "bytes": 1}]}]
    }
    (item,) = reproduce.verify_manifest_files(manifest)
    assert item.status == "file_missing"


def test_manifest_verification_marks_a_failed_acquisition_as_unchecksummed(
    tmp_path: Path,
) -> None:
    manifest = {
        "sources": [{"files": [{"path": str(tmp_path / "blocked"), "sha256": None, "bytes": 0}]}]
    }
    (item,) = reproduce.verify_manifest_files(manifest)
    assert item.status == "no_checksum_recorded"


def test_manifest_verification_accepts_an_intact_file(tmp_path: Path) -> None:
    target = tmp_path / "corpus.txt"
    payload = b"intact"
    target.write_bytes(payload)
    manifest = {
        "sources": [
            {
                "files": [
                    {
                        "path": str(target),
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "bytes": len(payload),
                    }
                ]
            }
        ]
    }
    (item,) = reproduce.verify_manifest_files(manifest)
    assert item.status == "verified"


def test_manifest_without_sources_is_rejected() -> None:
    with pytest.raises(ValueError, match="no 'sources' list"):
        reproduce.verify_manifest_files({"generated_at": "now"})


def test_load_view_refuses_to_verify_a_missing_artifact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nothing can be verified"):
        reproduce.load_view(
            corpus=tmp_path / "a.jsonl",
            quarantine=tmp_path / "b.jsonl",
            excluded=tmp_path / "c.jsonl",
            benchmark=tmp_path / "d.jsonl",
        )


def test_reported_claims_rejects_a_non_object(tmp_path: Path) -> None:
    path = tmp_path / "claims.json"
    path.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        reproduce.reported_claims(path)


def test_verify_counts_records_an_unclaimed_measurement_as_unverifiable(
    make_record: MakeRecord,
) -> None:
    view = _view(make_record)
    report = reproduce.verify_counts(view, {"accepted_pairs": 2})
    accepted = next(c for c in report.checks if c.claim == "accepted_pairs")
    train_share = next(c for c in report.checks if c.claim == "religious_percent_train")
    assert accepted.verdict is Verdict.REPRODUCED
    assert train_share.verdict is Verdict.UNVERIFIABLE


def test_license_inventory_flags_a_dataset_with_two_licences(
    make_record: MakeRecord,
) -> None:
    records = [
        make_record("am 1", "om 1", license_id="CC0-1.0"),
        make_record("am 2", "om 2", license_id="none"),
    ]
    (row,) = reproduce.license_inventory(records)
    assert row["single_license"] is False
    assert row["license_ids"] == {"CC0-1.0": 1, "none": 1}
