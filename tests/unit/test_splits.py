"""Split assignment: determinism, document integrity, and upstream precedence."""

from __future__ import annotations

from dataclasses import replace

import pytest

from fidelqubee.collection.schema import Flag, Split
from fidelqubee.collection.splits import (
    DEFAULT_SEED,
    SplitRatios,
    assign_splits,
    group_bucket,
    grouping_quality,
    reserve,
    summarize,
)
from tests.factories import MakeRecord


class TestDeterminism:
    def test_the_same_document_always_lands_in_the_same_bucket(self) -> None:
        assert group_bucket("doc-7") == group_bucket("doc-7")

    def test_a_different_seed_moves_the_bucket(self) -> None:
        assert group_bucket("doc-7", "seed-a") != group_bucket("doc-7", "seed-b")

    def test_buckets_are_inside_the_unit_interval(self) -> None:
        values = [group_bucket(f"doc-{i}") for i in range(200)]
        assert all(0.0 <= v < 1.0 for v in values)

    def test_buckets_are_spread_not_clustered(self) -> None:
        """A degenerate hash would put everything in one split."""
        values = [group_bucket(f"doc-{i}") for i in range(500)]
        assert len({int(v * 10) for v in values}) >= 8

    def test_assignment_is_reproducible_across_calls(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}", doc_id=f"d{i}") for i in range(40)]
        first = [r.split for r in assign_splits(records)]
        second = [r.split for r in assign_splits(records)]
        assert first == second

    def test_assignment_does_not_depend_on_input_order(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}", doc_id=f"d{i}") for i in range(40)]
        forward = {r.pair_id: r.split for r in assign_splits(records)}
        backward = {r.pair_id: r.split for r in assign_splits(list(reversed(records)))}
        assert forward == backward

    def test_the_default_seed_is_a_fixed_string_not_a_random_value(self) -> None:
        """Python's built-in hash() is per-process salted; this must not be."""
        assert isinstance(DEFAULT_SEED, str)
        assert group_bucket("doc-1", DEFAULT_SEED) == group_bucket("doc-1")


class TestDocumentIntegrity:
    def test_every_record_of_one_document_shares_a_split(self, make_record: MakeRecord) -> None:
        """Splitting inside a document is the classic score-inflation bug."""
        records = [make_record(raw_am=f"ዓረፍተ ነገር {i}", doc_id="one-doc") for i in range(25)]
        assert len({r.split for r in assign_splits(records)}) == 1

    def test_several_documents_can_land_in_several_splits(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}", doc_id=f"doc-{i}") for i in range(300)]
        assert len({r.split for r in assign_splits(records)}) > 1


class TestUpstreamPrecedence:
    @pytest.mark.parametrize(
        "split", [Split.TEST, Split.VALIDATION, Split.QUARANTINE, Split.EXCLUDED]
    )
    def test_an_already_assigned_record_is_left_alone(
        self, make_record: MakeRecord, split: Split
    ) -> None:
        record = make_record(split=split)
        assert assign_splits([record])[0].split is split

    def test_reserve_overrides_everything(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}") for i in range(5)]
        assert all(r.split is Split.TEST for r in reserve(records, Split.TEST))

    def test_reserve_preserves_content_and_provenance(self, make_record: MakeRecord) -> None:
        original = make_record()
        held = reserve([original], Split.TEST)[0]
        assert held.raw_am == original.raw_am
        assert held.provenance == original.provenance
        assert held.pair_id == original.pair_id


class TestRatios:
    def test_ratios_must_sum_to_one(self) -> None:
        with pytest.raises(ValueError, match="sum"):
            SplitRatios(train=0.5, validation=0.2, test=0.2)

    def test_the_default_ratios_are_valid(self) -> None:
        assert SplitRatios().train + SplitRatios().validation + SplitRatios().test == 1.0

    def test_a_custom_ratio_shifts_the_distribution(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}", doc_id=f"doc-{i}") for i in range(600)]
        mostly_test = SplitRatios(train=0.1, validation=0.1, test=0.8)
        counts = summarize(assign_splits(records, ratios=mostly_test)).records
        assert counts[Split.TEST] > counts[Split.TRAIN]


class TestGroupingQuality:
    def test_a_corpus_without_documents_is_reported_as_such(self, make_record: MakeRecord) -> None:
        """Honesty requirement: AAU has no document structure at all."""
        records = [
            make_record(raw_am=f"ሰላም {i}", doc_id=f"solo-{i}", dataset="aau") for i in range(20)
        ]
        quality = grouping_quality(records)[0]
        assert quality.singleton_fraction == pytest.approx(1.0)
        assert not quality.has_document_structure

    def test_real_documents_are_reported_as_structured(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am=f"ዓረፍተ ነገር {i}", doc_id=f"doc-{i % 3}", dataset="tico19")
            for i in range(30)
        ]
        quality = grouping_quality(records)[0]
        assert quality.has_document_structure
        assert quality.largest_group == 10


class TestSummary:
    def test_the_summary_accounts_for_every_record(self, make_record: MakeRecord) -> None:
        records = assign_splits([make_record(raw_am=f"ሰላም {i}", doc_id=f"d{i}") for i in range(50)])
        assert sum(summarize(records).records.values()) == 50

    def test_flagged_records_are_not_counted_as_usable(self, make_record: MakeRecord) -> None:
        flagged = replace(make_record(flags=(Flag.LID_MISMATCH_AM,)), split=Split.QUARANTINE)
        summary = summarize([flagged])
        assert summary.records.get(Split.TRAIN, 0) == 0
