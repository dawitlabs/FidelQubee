"""Review sampling: reproducible, stratified, and never pre-judged."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from fidelqubee.collection.sampling import (
    REVIEW_COLUMNS,
    LengthBand,
    length_band,
    stratified_sample,
    stratum,
    write_worksheet,
)
from fidelqubee.collection.schema import Flag, ParallelRecord
from tests.factories import MakeRecord

JUDGEMENT_COLUMNS = (
    "amharic_is_amharic",
    "oromoo_is_afaan_oromoo",
    "alignment_quality",
    "adequacy_1_to_5",
    "fluency_1_to_5",
    "morphological_errors",
    "semantic_errors",
    "dialect_note",
    "reviewer_id",
    "reviewer_comment",
)


@pytest.fixture
def corpus(make_record: MakeRecord) -> list[ParallelRecord]:
    """A corpus spanning two datasets, both qualities and all length bands."""
    records = []
    for dataset in ("source_a", "source_b"):
        for index in range(30):
            flags = (Flag.MARKUP,) if index % 3 == 0 else ()
            words = 2 if index % 3 == 0 else (12 if index % 3 == 1 else 40)
            records.append(
                make_record(
                    raw_am=" ".join(f"ቃል{index}" for _ in range(words)),
                    raw_om=f"jecha {dataset} {index}",
                    dataset=dataset,
                    source_record_id=f"{dataset}:{index}",
                    flags=flags,
                )
            )
    return records


class TestLengthBands:
    def test_a_two_word_sentence_is_short(self, make_record: MakeRecord) -> None:
        assert length_band(make_record(raw_am="ሰላም ነው")) is LengthBand.SHORT

    def test_a_fifteen_word_sentence_is_medium(self, make_record: MakeRecord) -> None:
        text = " ".join(["ቃል"] * 15)
        assert length_band(make_record(raw_am=text)) is LengthBand.MEDIUM

    def test_a_fifty_word_sentence_is_long(self, make_record: MakeRecord) -> None:
        text = " ".join(["ቃል"] * 50)
        assert length_band(make_record(raw_am=text)) is LengthBand.LONG

    def test_the_stratum_names_dataset_quality_and_band(self, make_record: MakeRecord) -> None:
        key = stratum(make_record(dataset="tico19", flags=(Flag.MARKUP,)))
        assert key.startswith("tico19|flagged|")


class TestReproducibility:
    def test_the_same_seed_gives_the_same_rows(self, corpus: list[ParallelRecord]) -> None:
        first, _ = stratified_sample(corpus, size=20, seed="seed-1")
        second, _ = stratified_sample(corpus, size=20, seed="seed-1")
        assert [r.pair_id for r in first] == [r.pair_id for r in second]

    def test_a_different_seed_gives_different_rows(self, corpus: list[ParallelRecord]) -> None:
        first, _ = stratified_sample(corpus, size=20, seed="seed-1")
        second, _ = stratified_sample(corpus, size=20, seed="seed-2")
        assert [r.pair_id for r in first] != [r.pair_id for r in second]

    def test_input_order_does_not_change_the_sample(self, corpus: list[ParallelRecord]) -> None:
        forward, _ = stratified_sample(corpus, size=20, seed="s")
        backward, _ = stratified_sample(list(reversed(corpus)), size=20, seed="s")
        assert {r.pair_id for r in forward} == {r.pair_id for r in backward}


class TestStratification:
    def test_every_stratum_contributes(self, corpus: list[ParallelRecord]) -> None:
        _, plan = stratified_sample(corpus, size=24, seed="s")
        expected = {stratum(r) for r in corpus}
        assert set(plan.per_stratum) == expected

    def test_contributions_are_within_one_of_each_other(self, corpus: list[ParallelRecord]) -> None:
        """Round-robin filling, so no stratum can swamp the sample."""
        _, plan = stratified_sample(corpus, size=24, seed="s")
        counts = list(plan.per_stratum.values())
        assert max(counts) - min(counts) <= 1

    def test_a_small_stratum_is_not_dropped(self, make_record: MakeRecord) -> None:
        records = [make_record(raw_am=f"ሰላም {i}", dataset="big") for i in range(50)]
        records.append(make_record(raw_am="ብቸኛ", dataset="rare"))
        _, plan = stratified_sample(records, size=10, seed="s")
        assert any(key.startswith("rare|") for key in plan.per_stratum)

    def test_requesting_more_than_exists_returns_everything_once(
        self, corpus: list[ParallelRecord]
    ) -> None:
        sample, plan = stratified_sample(corpus, size=10_000, seed="s")
        assert len(sample) == len(corpus)
        assert len({r.pair_id for r in sample}) == len(sample)
        assert not plan.describe()["met_requested_size"]

    def test_the_plan_reports_what_each_stratum_held(self, corpus: list[ParallelRecord]) -> None:
        _, plan = stratified_sample(corpus, size=12, seed="s")
        assert sum(plan.available.values()) == len(corpus)
        assert plan.selected == 12


class TestWorksheet:
    def test_every_column_is_present(self, corpus: list[ParallelRecord], tmp_path: Path) -> None:
        sample, _ = stratified_sample(corpus, size=5, seed="s")
        path = tmp_path / "review.tsv"
        assert write_worksheet(sample, path) == 5
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            assert reader.fieldnames == list(REVIEW_COLUMNS)

    @pytest.mark.parametrize("column", JUDGEMENT_COLUMNS)
    def test_no_judgement_column_is_pre_filled(
        self, corpus: list[ParallelRecord], tmp_path: Path, column: str
    ) -> None:
        """Pre-filling would bias the reviewer toward agreeing with the pipeline."""
        sample, _ = stratified_sample(corpus, size=10, seed="s")
        path = tmp_path / "review.tsv"
        write_worksheet(sample, path)
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert rows
        assert all(row[column] == "" for row in rows)

    def test_the_automatic_flags_are_shown_beside_the_empty_columns(
        self, corpus: list[ParallelRecord], tmp_path: Path
    ) -> None:
        """A reviewer is entitled to know what the pipeline thought."""
        flagged = [r for r in corpus if not r.is_clean][:3]
        path = tmp_path / "review.tsv"
        write_worksheet(flagged, path)
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert all(row["automatic_flags"] for row in rows)

    def test_flags_can_be_withheld_for_a_blind_review(
        self, corpus: list[ParallelRecord], tmp_path: Path
    ) -> None:
        flagged = [r for r in corpus if not r.is_clean][:3]
        path = tmp_path / "blind.tsv"
        write_worksheet(flagged, path, include_flags=False)
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert all(row["automatic_flags"] == "" for row in rows)

    def test_each_row_is_traceable_back_to_the_corpus(
        self, corpus: list[ParallelRecord], tmp_path: Path
    ) -> None:
        sample, _ = stratified_sample(corpus, size=5, seed="s")
        path = tmp_path / "review.tsv"
        write_worksheet(sample, path)
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert [row["pair_id"] for row in rows] == [r.pair_id for r in sample]

    def test_a_tab_inside_the_text_cannot_break_the_columns(
        self, make_record: MakeRecord, tmp_path: Path
    ) -> None:
        record = make_record(raw_am="ሰላም\tነው", raw_om="Nagaa\tdha")
        path = tmp_path / "tabs.tsv"
        write_worksheet([record], path)
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        assert len(rows) == 1
        assert rows[0]["amharic"] == "ሰላም\tነው"

    def test_no_partial_file_is_left_behind(
        self, corpus: list[ParallelRecord], tmp_path: Path
    ) -> None:
        sample, _ = stratified_sample(corpus, size=3, seed="s")
        write_worksheet(sample, tmp_path / "review.tsv")
        assert not list(tmp_path.glob("*.partial"))
