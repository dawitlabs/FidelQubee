"""Tests for the benchmark accounting, grouping arithmetic and adjacency exposure.

Isolation tests already prove the reserved sets are not in the corpus. These
prove the harder claims: that every official row is accounted for, that the
split proportions are explained rather than excused, and that related
neighbouring sentences are found where document metadata is missing.
"""

from __future__ import annotations

import pytest

from fidelqubee.audit import benchmarks
from fidelqubee.audit.benchmarks import LossCause
from fidelqubee.collection.schema import Flag, ParallelRecord, Split
from tests.factories import MakeRecord


class TestOfficialSplitAccounting:
    def test_every_kept_row_is_attributed_to_the_split_it_landed_in(
        self, make_record: MakeRecord
    ) -> None:
        official = ["sentence one", "sentence two", "sentence three"]
        accepted = [
            make_record("sentence one", "hima tokko", split=Split.TRAIN),
            make_record("sentence two", "hima lama", split=Split.TEST),
            make_record("sentence three", "hima sadii", split=Split.VALIDATION),
        ]
        report = benchmarks.account_for_split("b", "test", official, accepted, [])
        assert report.kept == 3
        assert report.lost == 0
        assert report.kept_by_our_split == {"train": 1, "test": 1, "validation": 1}
        assert report.fully_accounted

    def test_a_quality_rejection_and_a_duplicate_removal_are_different_causes(
        self, make_record: MakeRecord
    ) -> None:
        """The decomposition the brief asks for.

        "Fifty-five rows missing" means something different if they failed a
        numeral check than if they were second copies, and only the first is a
        statement about the benchmark's usability.
        """
        official = ["bad numerals", "a duplicate row"]
        rejected = [
            make_record("bad numerals", "lakkoofsa", flags=(Flag.DIGIT_MISMATCH,)),
            make_record("a duplicate row", "irra deebii", flags=(Flag.EXACT_DUPLICATE,)),
        ]
        report = benchmarks.account_for_split("b", "test", official, [], rejected)
        assert report.lost_by_cause == {
            LossCause.QUALITY_FILTER.value: 1,
            LossCause.DUPLICATE_REMOVAL.value: 1,
        }
        assert report.lost_by_flag == {"digit_mismatch": 1, "exact_duplicate": 1}

    def test_a_dropped_duplicate_of_a_kept_sentence_is_not_a_loss(
        self, make_record: MakeRecord
    ) -> None:
        """The bug this audit found in itself.

        Exact duplicate removal keeps the first copy and drops the second, so
        the sentence is in the corpus. Counting the dropped copy as missing
        produced more causes than losses and surfaced as minus one unaccounted
        row, which is the only reason it was noticed.
        """
        official = ["a repeated sentence"]
        accepted = [make_record("a repeated sentence", "hima", split=Split.TRAIN)]
        rejected = [make_record("a repeated sentence", "hima biraa", flags=(Flag.EXACT_DUPLICATE,))]
        report = benchmarks.account_for_split("b", "dev", official, accepted, rejected)
        assert report.lost == 0
        assert report.lost_by_cause == {}
        assert report.fully_accounted

    def test_a_missing_row_with_no_recorded_reason_is_reported_as_unaccounted(
        self,
    ) -> None:
        """The failure that no isolation test would ever reveal.

        A record can only leave the pipeline silently if nothing recorded why,
        and a report that quietly balanced its own arithmetic would hide it.
        """
        report = benchmarks.account_for_split("b", "test", ["vanished"], [], [])
        assert report.lost == 1
        assert report.lost_by_cause == {LossCause.UNACCOUNTED.value: 1}
        assert not report.fully_accounted

    def test_official_dev_rows_reaching_our_test_split_are_counted_separately(
        self, make_record: MakeRecord
    ) -> None:
        """Measured: 119 official TICO-19 dev rows sit in our test split.

        Not training contamination, but it does mean our test split is a mixture
        and a score on it is not a score on the official benchmark.
        """
        official = ["dev row one", "dev row two"]
        accepted = [
            make_record("dev row one", "hima tokko", split=Split.TEST),
            make_record("dev row two", "hima lama", split=Split.TRAIN),
        ]
        report = benchmarks.account_for_split("b", "dev", official, accepted, [])
        assert report.leaked_into_our_test == 1

    def test_an_official_test_split_cannot_leak_into_itself(self, make_record: MakeRecord) -> None:
        accepted = [make_record("test row", "hima", split=Split.TEST)]
        report = benchmarks.account_for_split("b", "test", ["test row"], accepted, [])
        assert report.leaked_into_our_test == 0

    def test_whitespace_and_case_cannot_make_a_present_row_look_missing(
        self, make_record: MakeRecord
    ) -> None:
        accepted = [make_record("  A  Sentence   Here ", "hima", split=Split.TRAIN)]
        report = benchmarks.account_for_split("b", "test", ["a sentence here"], accepted, [])
        assert report.kept == 1


class TestGroupingArithmetic:
    def test_a_coarse_grouping_explains_a_tiny_split(self, make_record: MakeRecord) -> None:
        """Round 02's three TICO-19 validation records, as arithmetic.

        Measured: 2,985 records in 32 groups, largest 441. One group of 32 went
        to validation and it holds three records. The record count alone makes a
        sound splitter look broken; with the group count it is just coarse.
        """
        records = [
            make_record(f"big {i}", f"guddaa {i}", doc_id="big", split=Split.TRAIN)
            for i in range(40)
        ] + [make_record("small", "xiqqaa", doc_id="small", split=Split.VALIDATION)]
        stats = benchmarks.grouping_arithmetic("d", records)
        assert stats.groups == 2
        assert stats.largest_group == 40
        assert stats.records_by_split == {"train": 40, "validation": 1}
        assert stats.groups_by_split == {"train": 1, "validation": 1}
        assert stats.largest_group_share == pytest.approx(40 / 41)

    def test_a_group_straddling_two_splits_fails_the_gate(self, make_record: MakeRecord) -> None:
        records = [
            make_record("one", "tokko", doc_id="shared", split=Split.TRAIN),
            make_record("two", "lama", doc_id="shared", split=Split.TEST),
        ]
        stats = benchmarks.grouping_arithmetic("d", records)
        assert stats.straddling_groups == 1
        assert not stats.describe()["leakage_gate_holds"]

    def test_singleton_groups_report_a_largest_group_of_one(self, make_record: MakeRecord) -> None:
        """Measured on both AAU corpora: 7,834 and 3,417 groups of one each.

        The line-aligned source files carry no book, chapter, verse or document
        metadata, so the leakage gate was handed nothing to hold together.
        """
        records = [
            make_record(f"line {i}", f"sarara {i}", doc_id=f"d{i}", split=Split.TRAIN)
            for i in range(5)
        ]
        stats = benchmarks.grouping_arithmetic("d", records)
        assert stats.groups == stats.records == 5
        assert stats.largest_group == 1


class TestAdjacencyExposure:
    @staticmethod
    def line(index: int, amharic: str, split: Split, make_record: MakeRecord) -> ParallelRecord:
        return make_record(
            amharic,
            f"hima {index}",
            dataset="aau_jw_bible",
            source_record_id=f"aau_jw_bible:{index}",
            doc_id=f"aau_jw_bible:{index}",
            split=split,
        )

    def test_related_neighbours_in_different_splits_are_found(
        self, make_record: MakeRecord
    ) -> None:
        """The exposure the singleton grouping allows, measured not assumed.

        Found on the real corpus: four adjacent Bible pairs above 30% token
        overlap straddle the train boundary, two of them into test, at source
        lines 611/612 and 1242/1243.
        """
        shared = "ኢየሱስ ጴጥሮስን ያዕቆብንና ዮሐንስን ይዞ ወደ ተራራ"
        records = [
            self.line(1, f"{shared} ወጣ", Split.TRAIN, make_record),
            self.line(2, f"{shared} ወረደ", Split.TEST, make_record),
        ]
        exposure = benchmarks.adjacency_exposure("aau_jw_bible", records)
        assert exposure.adjacent_pairs == 1
        assert exposure.related_pairs == 1
        assert exposure.straddling == 1
        assert exposure.train_to_held_out == 1

    def test_related_neighbours_inside_one_split_are_not_an_exposure(
        self, make_record: MakeRecord
    ) -> None:
        shared = "ኢየሱስ ጴጥሮስን ያዕቆብንና ዮሐንስን ይዞ ወደ ተራራ"
        records = [
            self.line(1, f"{shared} ወጣ", Split.TRAIN, make_record),
            self.line(2, f"{shared} ወረደ", Split.TRAIN, make_record),
        ]
        exposure = benchmarks.adjacency_exposure("aau_jw_bible", records)
        assert exposure.related_pairs == 1
        assert exposure.straddling == 0

    def test_unrelated_neighbours_are_not_flagged_merely_for_being_adjacent(
        self, make_record: MakeRecord
    ) -> None:
        """Adjacency alone is far too weak to act on, and the data says so.

        Adjacent AAU lines average under 3% token overlap with a median of zero,
        only 3.5 times the random baseline. Flagging every neighbour would
        coarsen the splits for nothing.
        """
        records = [
            self.line(1, "ውሃ ንጹህ መሆን አለበት", Split.TRAIN, make_record),
            self.line(2, "ትምህርት ለሁሉም ሰው ነው", Split.TEST, make_record),
        ]
        exposure = benchmarks.adjacency_exposure("aau_jw_bible", records)
        assert exposure.adjacent_pairs == 1
        assert exposure.related_pairs == 0
        assert exposure.straddling == 0

    def test_a_gap_in_the_line_numbers_is_not_treated_as_adjacency(
        self, make_record: MakeRecord
    ) -> None:
        """A filtered-out line leaves a gap, and lines either side of it are not neighbours."""
        shared = "ኢየሱስ ጴጥሮስን ያዕቆብንና ዮሐንስን ይዞ ወደ ተራራ"
        records = [
            self.line(1, f"{shared} ወጣ", Split.TRAIN, make_record),
            self.line(7, f"{shared} ወረደ", Split.TEST, make_record),
        ]
        exposure = benchmarks.adjacency_exposure("aau_jw_bible", records)
        assert exposure.adjacent_pairs == 0
        assert exposure.related_pairs == 0


class TestConservativeGrouping:
    @staticmethod
    def line(index: int, amharic: str, make_record: MakeRecord) -> ParallelRecord:
        return make_record(
            amharic,
            f"hima {index}",
            source_record_id=f"aau_jw_bible:{index}",
            doc_id=f"aau_jw_bible:{index}",
        )

    def test_a_chain_of_related_neighbours_becomes_one_group(self, make_record: MakeRecord) -> None:
        shared = "ኢየሱስ ጴጥሮስን ያዕቆብንና ዮሐንስን ይዞ ወደ ተራራ"
        records = [
            self.line(1, f"{shared} ወጣ", make_record),
            self.line(2, f"{shared} ወረደ", make_record),
            self.line(3, f"{shared} ተመለሰ", make_record),
        ]
        groups = benchmarks.conservative_group_ids(records)
        assert len({groups[r.pair_id] for r in records}) == 1

    def test_unrelated_neighbours_keep_their_own_groups(self, make_record: MakeRecord) -> None:
        """What keeps this targeted rather than blanket.

        A blanket block grouping would collapse 7,834 groups to roughly 780 to
        fix a problem affecting 0.3% of adjacent pairs, buying the TICO-19
        failure mode where 32 indivisible groups cannot produce a 4% split.
        """
        records = [
            self.line(1, "ውሃ ንጹህ መሆን አለበት", make_record),
            self.line(2, "ትምህርት ለሁሉም ሰው ነው", make_record),
            self.line(3, "ግብርና የአገሪቱ መሰረት ነው", make_record),
        ]
        groups = benchmarks.conservative_group_ids(records)
        assert len({groups[r.pair_id] for r in records}) == 3

    def test_every_record_receives_a_group(self, make_record: MakeRecord) -> None:
        records = [self.line(i, f"ዓረፍተ ነገር {i}", make_record) for i in range(1, 6)]
        groups = benchmarks.conservative_group_ids(records)
        assert set(groups) == {r.pair_id for r in records}


class TestPolicy:
    def test_no_reserved_set_may_train_a_tokenizer_vocabulary(self) -> None:
        """A hard requirement of the brief, pinned so a future edit is a test failure."""
        assert all(not p.may_train_tokenizer_vocabulary for p in benchmarks.POLICY)

    def test_no_reserved_set_may_train_a_translation_model(self) -> None:
        assert all(not p.may_train_translation_model for p in benchmarks.POLICY)

    def test_the_flores_development_split_is_not_used_for_model_selection(self) -> None:
        """Recorded before training, which is the only time it can be recorded honestly."""
        flores = next(p for p in benchmarks.POLICY if p.reserved_set == "flores200_dev")
        assert not flores.may_be_used_for_model_selection
        assert flores.rationale

    def test_every_policy_entry_gives_a_reason(self) -> None:
        assert all(p.rationale.strip() for p in benchmarks.POLICY)

    def test_the_inherited_pretraining_contamination_is_not_claimed_away(self) -> None:
        assert "not_claimed" in benchmarks.PRETRAINED_CONTAMINATION
        assert "contamination-free" in benchmarks.PRETRAINED_CONTAMINATION["not_claimed"]
