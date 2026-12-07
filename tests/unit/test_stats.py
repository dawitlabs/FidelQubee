"""Statistics: counts must be arithmetically true, not approximately right."""

from __future__ import annotations

import pytest

from fidelqubee.collection.schema import Flag, Split
from fidelqubee.collection.stats import (
    LengthStats,
    corpus_report,
    dataset_stats,
    domain_distribution,
    flag_histogram_rows,
    flag_totals,
    flags_per_record_histogram,
    license_distribution,
    lid_label_distribution,
    whitespace_tokens,
)
from tests.factories import MakeRecord


class TestLengthStats:
    def test_percentiles_of_a_known_series(self) -> None:
        stats = LengthStats.of(list(range(1, 101)))
        assert stats.minimum == 1
        assert stats.maximum == 100
        assert stats.median == pytest.approx(50.5)
        assert stats.mean == pytest.approx(50.5)

    def test_a_single_value_series(self) -> None:
        stats = LengthStats.of([7])
        assert stats.minimum == stats.maximum == 7
        assert stats.mean == pytest.approx(7.0)

    def test_an_empty_series_does_not_crash(self) -> None:
        stats = LengthStats.of([])
        assert stats.total == 0

    def test_the_total_is_the_sum_not_the_count(self) -> None:
        assert LengthStats.of([2, 3, 5]).total == 10

    def test_whitespace_tokens_counts_words(self) -> None:
        assert whitespace_tokens("Mootummaan hawaasaaf tajaajila kennuuf") == 4

    def test_whitespace_tokens_ignores_extra_spacing(self) -> None:
        assert whitespace_tokens("  a   b  ") == 2


class TestDatasetStats:
    def test_dispositions_sum_to_the_record_count(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a"),
            make_record(raw_am="b", flags=(Flag.LID_MISMATCH_AM,), split=Split.QUARANTINE),
            make_record(raw_am="c", flags=(Flag.EXACT_DUPLICATE,), split=Split.EXCLUDED),
        ]
        stats = dataset_stats(records)[0]
        assert stats.records == 3
        assert stats.clean + stats.quarantined + stats.excluded == stats.records

    def test_each_dataset_is_reported_separately(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a", dataset="source_a"),
            make_record(raw_am="b", dataset="source_b"),
            make_record(raw_am="c", dataset="source_b"),
        ]
        by_name = {s.dataset: s.records for s in dataset_stats(records)}
        assert by_name == {"source_a": 1, "source_b": 2}

    def test_the_token_ratio_is_oromo_over_amharic(self, make_record: MakeRecord) -> None:
        """Four Oromo tokens to two Amharic tokens is a ratio of 2.0."""
        record = make_record(raw_am="ሰላም ነው", raw_om="Nagaa dha akkam jirtan")
        assert dataset_stats([record])[0].token_ratio == pytest.approx(2.0)

    def test_the_token_ratio_is_none_without_text(self, make_record: MakeRecord) -> None:
        assert dataset_stats([make_record(raw_am="", raw_om="")])[0].token_ratio is None

    def test_character_counts_are_measured_on_the_text_used(self, make_record: MakeRecord) -> None:
        record = make_record(raw_am="ሰላም", norm_am="ሰላም ነው")
        assert dataset_stats([record])[0].am_chars.total == len("ሰላም ነው")


class TestFlagReporting:
    def test_flag_totals_count_every_occurrence(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a", flags=(Flag.TOO_SHORT,)),
            make_record(raw_am="b", flags=(Flag.TOO_SHORT, Flag.MARKUP)),
        ]
        assert flag_totals(records) == {"too_short": 2, "markup": 1}

    def test_a_record_with_several_flags_is_counted_under_each(
        self, make_record: MakeRecord
    ) -> None:
        """Flags do not sum to the record count; this is why that is stated."""
        totals = flag_totals([make_record(flags=(Flag.TOO_SHORT, Flag.MARKUP))])
        assert sum(totals.values()) == 2

    def test_records_are_histogrammed_by_how_many_flags_they_carry(
        self, make_record: MakeRecord
    ) -> None:
        """Several flags on one record signals a broken source, not a close call."""
        records = [
            make_record(raw_am="a"),
            make_record(raw_am="b", flags=(Flag.MARKUP,)),
            make_record(raw_am="c", flags=(Flag.MARKUP, Flag.URL_OR_BOILERPLATE)),
        ]
        assert flags_per_record_histogram(records) == {"0": 1, "1": 1, "2": 1}

    def test_the_histogram_accounts_for_every_record(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}") for i in range(7)]
        assert sum(flags_per_record_histogram(records).values()) == 7

    def test_the_histogram_is_ordered_by_frequency(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a", flags=(Flag.MARKUP,)),
            make_record(raw_am="b", flags=(Flag.MARKUP,)),
            make_record(raw_am="c", flags=(Flag.TOO_SHORT,)),
        ]
        rows = flag_histogram_rows(records)
        assert rows[0] == ("markup", 2)


class TestDistributions:
    def test_domains_are_counted(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a", domain="religious"),
            make_record(raw_am="b", domain="health"),
            make_record(raw_am="c", domain="health"),
        ]
        assert domain_distribution(records) == {"health": 2, "religious": 1}

    def test_licenses_are_counted(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a", license_id="CC0-1.0"),
            make_record(raw_am="b", license_id="none"),
        ]
        assert license_distribution(records) == {"CC0-1.0": 1, "none": 1}

    def test_lid_labels_are_reported_per_side(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a", lid_am="amh", lid_om="gaz"),
            make_record(raw_am="b", lid_am="tir", lid_om="gaz"),
        ]
        distribution = lid_label_distribution(records)
        assert distribution["amharic_side"] == {"amh": 1, "tir": 1}
        assert distribution["oromo_side"] == {"gaz": 2}

    def test_records_without_lid_are_not_invented(self, make_record: MakeRecord) -> None:
        assert lid_label_distribution([make_record()])["amharic_side"] == {}


class TestCorpusReport:
    def test_the_report_totals_match_the_input(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}") for i in range(10)]
        report = corpus_report(records)
        assert report["records_total"] == 10
        assert report["records_clean"] == 10

    def test_a_flagged_record_is_not_counted_as_clean(self, make_record: MakeRecord) -> None:
        records = [
            make_record(raw_am="a"),
            make_record(raw_am="b", flags=(Flag.MARKUP,)),
        ]
        report = corpus_report(records)
        assert report["records_total"] == 2
        assert report["records_clean"] == 1

    def test_an_empty_corpus_reports_zero_rather_than_failing(self) -> None:
        """Acquisition failing must produce an honest zero, never a fabrication."""
        report = corpus_report([])
        assert report["records_total"] == 0
        assert report["datasets"] == []
