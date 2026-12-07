"""Deduplication and leakage gates, each shown failing on a planted defect.

Benchmark decontamination and reverse-direction leakage both report zero hits on
the real corpus. Zero is only meaningful if the check can go non-zero, so every
gate here is driven with contamination deliberately planted.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from fidelqubee.collection.dedup import (
    BenchmarkIndex,
    LeakageError,
    assert_no_leakage,
    cross_source_duplicates,
    demote_leaking_training_records,
    direction_agnostic_key,
    group_sizes,
    jaccard,
    mark_benchmark_overlap,
    mark_exact_duplicates,
    mark_near_duplicates,
    mark_reverse_leakage,
    normalized_key,
    raw_key,
    sentence_keys,
    shingles,
)
from fidelqubee.collection.schema import Flag, ParallelRecord, Split
from tests.factories import MakeRecord


class TestKeys:
    def test_raw_and_normalized_keys_differ_when_normalization_changed_text(
        self, make_record: MakeRecord
    ) -> None:
        record = make_record(raw_am="ሐበሻ", norm_am="ሀበሻ")
        assert raw_key(record) != normalized_key(record)

    def test_the_direction_agnostic_key_is_the_same_both_ways_round(
        self, make_record: MakeRecord
    ) -> None:
        forward = make_record(raw_am="A", raw_om="B")
        reverse = make_record(raw_am="B", raw_om="A", norm_am="B", norm_om="A")
        assert direction_agnostic_key(forward) == direction_agnostic_key(reverse)

    def test_different_pairs_get_different_direction_agnostic_keys(
        self, make_record: MakeRecord
    ) -> None:
        assert direction_agnostic_key(
            make_record(raw_am="A", raw_om="B")
        ) != direction_agnostic_key(make_record(raw_am="A", raw_om="C"))


class TestExactDuplicates:
    def test_the_first_copy_is_kept_and_the_rest_flagged(self, make_record: MakeRecord) -> None:
        records = [make_record(source_record_id=f"s:{i}") for i in range(3)]
        out, counts = mark_exact_duplicates(records)
        assert [Flag.EXACT_DUPLICATE in r.flags for r in out] == [False, True, True]
        assert counts.flagged[Flag.EXACT_DUPLICATE] == 2

    def test_a_duplicate_only_under_normalization_is_still_caught(
        self, make_record: MakeRecord
    ) -> None:
        """Different raw text, identical normalized text: the model sees one pair."""
        first = make_record(raw_am="ሐበሻ", norm_am="ሀበሻ", source_record_id="s:1")
        second = make_record(raw_am="ኃበሻ", norm_am="ሀበሻ", source_record_id="s:2")
        out, _ = mark_exact_duplicates([first, second])
        assert Flag.EXACT_DUPLICATE in out[1].flags

    def test_distinct_records_are_left_alone(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}") for i in range(4)]
        out, counts = mark_exact_duplicates(records)
        assert all(r.is_clean for r in out)
        assert counts.flagged == {}

    def test_duplicates_across_datasets_are_caught(self, make_record: MakeRecord) -> None:
        a = make_record(dataset="source_a")
        b = make_record(dataset="source_b")
        out, _ = mark_exact_duplicates([a, b])
        assert Flag.EXACT_DUPLICATE in out[1].flags


class TestNearDuplicates:
    def test_a_one_word_edit_is_flagged(self, make_record: MakeRecord) -> None:
        base = "ይህ ረጅም የአማርኛ ዓረፍተ ነገር ነው እና ለሙከራ ይጠቅማል"
        out, counts = mark_near_duplicates(
            [
                make_record(raw_am=base, source_record_id="s:1"),
                make_record(raw_am=base + " ጭምር", source_record_id="s:2"),
            ]
        )
        assert Flag.NEAR_DUPLICATE in out[1].flags
        assert counts.flagged[Flag.NEAR_DUPLICATE] == 1

    def test_unrelated_sentences_are_not_flagged(self, make_record: MakeRecord) -> None:
        out, _ = mark_near_duplicates(
            [
                make_record(raw_am="ኢትዮጵያ ሀገራችን ናት", source_record_id="s:1"),
                make_record(raw_am="ጤና ጥበቃ ሚኒስቴር መመሪያ አወጣ", source_record_id="s:2"),
            ]
        )
        assert all(r.is_clean for r in out)

    def test_jaccard_is_one_for_identical_text(self) -> None:
        a = shingles("the quick brown fox jumps")
        assert jaccard(a, a) == pytest.approx(1.0)

    def test_jaccard_is_zero_for_disjoint_text(self) -> None:
        assert jaccard(shingles("aaaaaaaaaa"), shingles("bbbbbbbbbb")) == 0.0


class TestBenchmarkDecontamination:
    @pytest.fixture
    def reserved(self, make_record: MakeRecord) -> ParallelRecord:
        """The pair a benchmark reserved, taken from the factory's own defaults."""
        return make_record()

    @pytest.fixture
    def index(self, reserved: ParallelRecord) -> BenchmarkIndex:
        return BenchmarkIndex.build("flores200", [reserved.raw_am], [reserved.raw_om])

    def test_a_planted_benchmark_sentence_is_caught(
        self,
        make_record: MakeRecord,
        index: BenchmarkIndex,
        reserved: ParallelRecord,
    ) -> None:
        """The gate must go red. It reports zero on the real corpus."""
        contaminated = make_record(raw_am=reserved.raw_am, raw_om="unrelated")
        clean = make_record(raw_am="ሌላ ዓረፍተ ነገር", raw_om="waan biraa")
        out, counts, per_benchmark = mark_benchmark_overlap([contaminated, clean], [index])
        assert Flag.BENCHMARK_OVERLAP in out[0].flags
        assert out[1].is_clean
        assert counts.flagged[Flag.BENCHMARK_OVERLAP] == 1
        assert per_benchmark == {"flores200": 1}

    def test_contamination_on_the_oromo_side_alone_is_caught(
        self, make_record: MakeRecord, index: BenchmarkIndex, reserved: ParallelRecord
    ) -> None:
        record = make_record(raw_am="ሌላ ዓረፍተ ነገር", raw_om=reserved.raw_om)
        out, _, _ = mark_benchmark_overlap([record], [index])
        assert Flag.BENCHMARK_OVERLAP in out[0].flags

    def test_whitespace_does_not_hide_contamination(
        self,
        make_record: MakeRecord,
        index: BenchmarkIndex,
        reserved: ParallelRecord,
    ) -> None:
        record = make_record(raw_am=f"  {reserved.raw_am}  ", raw_om="x")
        out, _, _ = mark_benchmark_overlap([record], [index])
        assert Flag.BENCHMARK_OVERLAP in out[0].flags

    def test_an_empty_benchmark_catches_nothing(self, make_record: MakeRecord) -> None:
        empty = BenchmarkIndex.build("empty", [], [])
        assert empty.size == 0
        out, counts, _ = mark_benchmark_overlap([make_record()], [empty])
        assert out[0].is_clean
        assert counts.flagged == {}


class TestReverseLeakage:
    def test_a_reversed_pair_cannot_sneak_into_training(self, make_record: MakeRecord) -> None:
        """The defining case: the same pair written the other way round."""
        reserved = make_record(raw_am="ሀ", raw_om="B", dataset="flores200")
        reversed_pair = make_record(
            raw_am="B", raw_om="ሀ", norm_am="B", norm_om="ሀ", dataset="candidates"
        )
        out, counts = mark_reverse_leakage([reversed_pair], [reserved])
        assert Flag.REVERSE_LEAKAGE in out[0].flags
        assert counts.flagged[Flag.REVERSE_LEAKAGE] == 1

    def test_the_same_pair_in_the_same_direction_is_also_caught(
        self, make_record: MakeRecord
    ) -> None:
        reserved = make_record(dataset="flores200")
        same = make_record(dataset="candidates")
        out, _ = mark_reverse_leakage([same], [reserved])
        assert Flag.REVERSE_LEAKAGE in out[0].flags

    def test_an_unrelated_pair_passes(self, make_record: MakeRecord) -> None:
        reserved = make_record(raw_am="ሀ", raw_om="B")
        other = make_record(raw_am="ለ", raw_om="C")
        out, counts = mark_reverse_leakage([other], [reserved])
        assert out[0].is_clean
        assert counts.flagged == {}


class TestLeakageAssertion:
    def test_content_leakage_raises(self, make_record: MakeRecord) -> None:
        held = [make_record(doc_id="held", split=Split.TEST)]
        train = [replace(make_record(doc_id="train"), split=Split.TRAIN)]
        with pytest.raises(LeakageError, match="share content"):
            assert_no_leakage(train, held)

    def test_a_shared_sentence_on_one_side_alone_raises(self, make_record: MakeRecord) -> None:
        """The model has seen the evaluation input even if the pairing differs."""
        held = [make_record(raw_am="ዓረፍተ ነገር አንድ", raw_om="hima tokko")]
        train = [make_record(raw_am="ዓረፍተ ነገር አንድ", raw_om="hima adda addaa")]
        with pytest.raises(LeakageError, match="one side"):
            assert_no_leakage(train, held)

    def test_document_leakage_raises_even_with_different_sentences(
        self, make_record: MakeRecord
    ) -> None:
        """Sentence-level splitting of one document is the classic inflation bug."""
        held = [make_record(raw_am="ዓረፍተ ነገር አንድ", raw_om="hima tokko", doc_id="shared")]
        train = [make_record(raw_am="ዓረፍተ ነገር ሁለት", raw_om="hima lama", doc_id="shared")]
        with pytest.raises(LeakageError, match="document group"):
            assert_no_leakage(train, held)

    def test_a_properly_separated_corpus_passes(self, make_record: MakeRecord) -> None:
        held = [make_record(raw_am="ዓረፍተ ነገር አንድ", raw_om="hima tokko", doc_id="doc-a")]
        train = [make_record(raw_am="ዓረፍተ ነገር ሁለት", raw_om="hima lama", doc_id="doc-b")]
        assert_no_leakage(train, held)


class TestHeldOutSentenceCollisions:
    """The real defect this stage was written for.

    Two different Amharic verses sharing one Afaan Oromoo translation are not a
    duplicate pair, so deduplication keeps both; splitting then assigns them
    independently and the Oromo target lands in training and in test.
    """

    def test_a_training_record_sharing_a_held_out_target_is_demoted(
        self, make_record: MakeRecord
    ) -> None:
        held = make_record(
            raw_am="ዓረፍተ ነገር አንድ",
            raw_om="hima walfakkaatu",
            split=Split.TEST,
            source_record_id="s:held",
        )
        training = make_record(
            raw_am="ፍጹም የተለየ ዓረፍተ ነገር",
            raw_om="hima walfakkaatu",
            split=Split.TRAIN,
            source_record_id="s:train",
        )
        out, counts = demote_leaking_training_records([held, training])
        demoted = next(r for r in out if r.source_record_id == training.source_record_id)
        assert demoted.split is Split.EXCLUDED
        assert Flag.BENCHMARK_OVERLAP in demoted.flags
        assert counts.flagged[Flag.BENCHMARK_OVERLAP] == 1

    def test_the_held_out_copy_is_kept_untouched(self, make_record: MakeRecord) -> None:
        """Evaluation integrity wins; the benchmark must not shrink."""
        held = make_record(
            raw_am="ዓረፍተ ነገር አንድ",
            raw_om="hima walfakkaatu",
            split=Split.TEST,
            source_record_id="s:held",
        )
        training = make_record(
            raw_am="ሌላ ዓረፍተ ነገር",
            raw_om="hima walfakkaatu",
            split=Split.TRAIN,
            source_record_id="s:train",
        )
        out, _ = demote_leaking_training_records([held, training])
        kept = next(r for r in out if r.split is Split.TEST)
        assert kept.is_clean
        assert kept.raw_om == "hima walfakkaatu"

    def test_a_shared_amharic_side_is_caught_too(self, make_record: MakeRecord) -> None:
        held = make_record(
            raw_am="የጋራ ዓረፍተ ነገር", raw_om="hima tokko", split=Split.TEST, source_record_id="s:held"
        )
        training = make_record(
            raw_am="የጋራ ዓረፍተ ነገር",
            raw_om="hima biraa",
            split=Split.TRAIN,
            source_record_id="s:train",
        )
        out, _ = demote_leaking_training_records([held, training])
        assert (
            next(r for r in out if r.source_record_id == training.source_record_id).split
            is Split.EXCLUDED
        )

    def test_a_validation_record_also_counts_as_held_out(self, make_record: MakeRecord) -> None:
        held = make_record(
            raw_am="ዓረፍተ ነገር",
            raw_om="hima walfakkaatu",
            split=Split.VALIDATION,
            source_record_id="s:held",
        )
        training = make_record(
            raw_am="ሌላ ዓረፍተ ነገር",
            raw_om="hima walfakkaatu",
            split=Split.TRAIN,
            source_record_id="s:train",
        )
        out, counts = demote_leaking_training_records([held, training])
        assert counts.flagged[Flag.BENCHMARK_OVERLAP] == 1
        assert out[1].split is Split.EXCLUDED

    def test_an_already_excluded_record_is_not_reconsidered(self, make_record: MakeRecord) -> None:
        held = make_record(raw_om="hima walfakkaatu", split=Split.TEST, source_record_id="s:held")
        dropped = make_record(
            raw_am="ሌላ",
            raw_om="hima walfakkaatu",
            split=Split.EXCLUDED,
            source_record_id="s:dropped",
        )
        out, counts = demote_leaking_training_records([held, dropped])
        assert counts.flagged == {}
        assert out[1].split is Split.EXCLUDED

    def test_a_clean_split_is_left_entirely_alone(self, make_record: MakeRecord) -> None:
        records = [
            make_record(
                raw_am="ዓረፍተ ነገር አንድ",
                raw_om="hima tokko",
                split=Split.TEST,
                source_record_id="s:held",
            ),
            make_record(
                raw_am="ዓረፍተ ነገር ሁለት",
                raw_om="hima lama",
                split=Split.TRAIN,
                source_record_id="s:train",
            ),
        ]
        out, counts = demote_leaking_training_records(records)
        assert out == records
        assert counts.flagged == {}

    def test_the_gate_passes_after_the_stage_runs(self, make_record: MakeRecord) -> None:
        """End to end: the stage must make assert_no_leakage pass."""
        records = [
            make_record(
                raw_am="ዓረፍተ ነገር አንድ",
                raw_om="hima walfakkaatu",
                split=Split.TEST,
                source_record_id="s:held",
            ),
            make_record(
                raw_am="ሌላ ዓረፍተ ነገር",
                raw_om="hima walfakkaatu",
                split=Split.TRAIN,
                source_record_id="s:train",
            ),
        ]
        with pytest.raises(LeakageError):
            assert_no_leakage(
                [r for r in records if r.split is Split.TRAIN],
                [r for r in records if r.split is Split.TEST],
            )
        resolved, _ = demote_leaking_training_records(records)
        assert_no_leakage(
            [r for r in resolved if r.split is Split.TRAIN],
            [r for r in resolved if r.split is Split.TEST],
        )

    def test_sentence_keys_collects_both_sides(self, make_record: MakeRecord) -> None:
        keys = sentence_keys([make_record(raw_am="ሀ ለ ሐ", raw_om="a b c")])
        assert len(keys) == 2

    def test_sentence_keys_ignores_blank_sides(self, make_record: MakeRecord) -> None:
        assert len(sentence_keys([make_record(raw_am="ሀ ለ ሐ", raw_om="   ")])) == 1


class TestCrossSourceAndGroups:
    def test_shared_content_between_two_datasets_is_counted(self, make_record: MakeRecord) -> None:
        overlap = cross_source_duplicates(
            [
                make_record(dataset="source_a"),
                make_record(dataset="source_b"),
                make_record(raw_am="unique", dataset="source_a"),
            ]
        )
        assert overlap == {("source_a", "source_b"): 1}

    def test_no_overlap_reports_nothing(self, make_record: MakeRecord) -> None:
        assert (
            cross_source_duplicates(
                [
                    make_record(raw_am="one", dataset="a"),
                    make_record(raw_am="two", dataset="b"),
                ]
            )
            == {}
        )

    def test_group_sizes_counts_records_per_document(self, make_record: MakeRecord) -> None:
        sizes = group_sizes(
            [
                make_record(raw_am="a", doc_id="d1"),
                make_record(raw_am="b", doc_id="d1"),
                make_record(raw_am="c", doc_id="d2"),
            ]
        )
        assert sizes == {"d1": 2, "d2": 1}
