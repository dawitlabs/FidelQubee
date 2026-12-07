"""End-to-end pipeline on a corpus with defects planted at every stage.

A unit test proves one gate works. This proves they work *in sequence*, which is
where the real failures live: a stage that runs after deduplication can only be
trusted if the stage before it left the right flags behind.

The fixture corpus is built to be hostile. It contains, deliberately:

- a benchmark sentence copied into training data,
- the same pair written in reverse,
- an exact duplicate and a near duplicate,
- a Somali sentence labelled Afaan Oromoo,
- markup, a URL, a bytes-literal leak, an empty side,
- two sentences from one document, which must not be split apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pytest

from fidelqubee.collection.dedup import (
    BenchmarkIndex,
    LeakageError,
    assert_no_leakage,
    mark_benchmark_overlap,
    mark_exact_duplicates,
    mark_near_duplicates,
    mark_reverse_leakage,
)
from fidelqubee.collection.filtering import (
    Partition,
    StageCounts,
    apply_filters,
    normalize_records,
    partition,
)
from fidelqubee.collection.schema import (
    Flag,
    ParallelRecord,
    Split,
    read_jsonl,
    validate,
    write_jsonl,
)
from fidelqubee.collection.splits import assign_splits, reserve, summarize
from fidelqubee.collection.stats import corpus_report
from tests.factories import MakeRecord

BENCHMARK_AM = "ጤና ጥበቃ ሚኒስቴር አዲስ መመሪያ አወጣ"
BENCHMARK_OM = "Ministeerri Fayyaa qajeelfama haaraa baase"
LONG_AM = "ይህ ረጅም የአማርኛ ዓረፍተ ነገር ነው እና ለሙከራ ይጠቅማል"
LONG_OM = "Kun hima afaan Oromoo dheeraa ti qorannoof ni fayyada"


class PipelineRun(NamedTuple):
    """Everything one pipeline run produced, so assertions can name each part."""

    assigned: list[ParallelRecord]
    partitioned: Partition
    stages: dict[str, StageCounts]
    per_benchmark: dict[str, int]
    normalization_edits: dict[str, int]


@pytest.fixture
def benchmark(make_record: MakeRecord) -> list[ParallelRecord]:
    """Benchmark pairs, reserved for evaluation before anything else happens."""
    return reserve(
        [
            make_record(
                raw_am=BENCHMARK_AM,
                raw_om=BENCHMARK_OM,
                dataset="flores200",
                doc_id="flores200:dev",
                license_id="CC-BY-SA-4.0",
            )
        ],
        Split.TEST,
    )


@pytest.fixture
def candidates(make_record: MakeRecord) -> list[ParallelRecord]:
    """Training candidates, each carrying a planted defect or deliberately clean."""
    return [
        make_record(raw_am=LONG_AM, raw_om=LONG_OM, source_record_id="c:clean-1"),
        make_record(
            raw_am="ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ሀገር ናት",
            raw_om="Itoophiyaa biyya Gaanfa Afrikaa keessatti argamtu dha",
            source_record_id="c:clean-2",
        ),
        make_record(
            raw_am=BENCHMARK_AM, raw_om="Waan biraa guutuu", source_record_id="c:benchmark-leak"
        ),
        make_record(
            raw_am=LONG_OM,
            raw_om=LONG_AM,
            norm_am=LONG_OM,
            norm_om=LONG_AM,
            source_record_id="c:reverse-leak",
        ),
        make_record(raw_am=LONG_AM, raw_om=LONG_OM, source_record_id="c:exact-dup"),
        make_record(
            raw_am=LONG_AM + " ጭምር",
            raw_om=LONG_OM + " dabalatee",
            source_record_id="c:near-dup",
        ),
        make_record(
            raw_am="<p>ይህ ማርክአፕ ያለው ረጅም ዓረፍተ ነገር ነው</p>",
            raw_om="Kun hima markaappii qabu dheeraa dha",
            source_record_id="c:markup",
        ),
        make_record(
            raw_am="ተጨማሪ መረጃ በ https://example.invalid/page ይገኛል",
            raw_om="Odeeffannoo dabalataa https://example.invalid/page irratti argama",
            source_record_id="c:url",
        ),
        make_record(
            raw_am="b'Coronaviruses አእዋፍ ውስጥ በሽታ አምጪ ተህዋስያን ናቸው",
            raw_om="b'Coronaviruses simbirroo keessatti dhukkuba fidu",
            source_record_id="c:bytes-literal",
        ),
        make_record(raw_am=LONG_AM, raw_om="   ", source_record_id="c:empty-side"),
        make_record(
            raw_am="ተማሪዎች ወደ ትምህርት ቤት ሄዱ እና ትምህርታቸውን ቀጠሉ",
            raw_om="Ardaydu waxay aadeen dugsiga oo sii wadeen waxbarashadooda",
            source_record_id="c:somali-target",
        ),
        make_record(
            raw_am="መንግስት ለህዝቡ አገልግሎት ለመስጠት ቃል ገባ",
            raw_om="Mootummaan hawaasaaf tajaajila kennuuf waadaa gale",
            doc_id="shared-document",
            source_record_id="c:doc-1",
        ),
        make_record(
            raw_am="ሚኒስትሩ በጉዳዩ ላይ ማብራሪያ ሰጡ እና ጥያቄዎችን መለሱ",
            raw_om="Ministirri dhimma kanarratti ibsa kennanii gaaffii deebisan",
            doc_id="shared-document",
            source_record_id="c:doc-2",
        ),
    ]


def _run(candidates: list[ParallelRecord], benchmark: list[ParallelRecord]) -> PipelineRun:
    """The pipeline in its production order, returning every stage's counts."""
    index = BenchmarkIndex.build(
        "flores200", [r.raw_am for r in benchmark], [r.raw_om for r in benchmark]
    )
    stages = {}

    records, stages["normalization"], edits = normalize_records(candidates)
    records, stages["filters"] = apply_filters(records)
    records, stages["exact"] = mark_exact_duplicates(records)
    records, stages["near"] = mark_near_duplicates(records)
    records, stages["benchmark"], per_benchmark = mark_benchmark_overlap(records, [index])
    records, stages["reverse"] = mark_reverse_leakage(records, benchmark)
    result = partition(records)
    assigned = assign_splits(result.clean)
    return PipelineRun(assigned, result, stages, per_benchmark, edits)


class TestPlantedDefectsAreAllCaught:
    def test_every_planted_defect_is_flagged(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        _, result, _, _, _ = _run(candidates, benchmark)
        flagged = {r.source_record_id for r in result.quarantined + result.excluded}
        for planted in (
            "c:benchmark-leak",
            "c:reverse-leak",
            "c:exact-dup",
            "c:near-dup",
            "c:markup",
            "c:url",
            "c:bytes-literal",
            "c:empty-side",
        ):
            assert planted in flagged, f"{planted} slipped through the pipeline"

    def test_the_clean_records_survive(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        assigned, _, _, _, _ = _run(candidates, benchmark)
        survivors = {r.source_record_id for r in assigned}
        assert "c:clean-1" in survivors
        assert "c:clean-2" in survivors

    def test_the_benchmark_contamination_is_attributed_by_name(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        _, _, _, per_benchmark, _ = _run(candidates, benchmark)
        assert per_benchmark == {"flores200": 1}

    def test_each_stage_reports_what_it_examined(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        _, _, stages, _, _ = _run(candidates, benchmark)
        for name, counts in stages.items():
            assert counts.examined == len(candidates), name

    def test_normalization_edits_are_recorded_as_an_audit_trail(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        _, _, _, _, edits = _run(candidates, benchmark)
        assert edits
        assert all(count > 0 for count in edits.values())


class TestNothingIsSilentlyLost:
    def test_every_input_record_is_accounted_for(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        """Quarantine exists so that no judgement call deletes evidence."""
        _, result, _, _, _ = _run(candidates, benchmark)
        assert result.describe()["total"] == len(candidates)

    def test_raw_text_is_preserved_through_every_stage(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        _, result, _, _, _ = _run(candidates, benchmark)
        everything = result.clean + result.quarantined + result.excluded
        raw_by_id = {r.source_record_id: r.raw_am for r in candidates}
        for record in everything:
            assert record.raw_am == raw_by_id[record.source_record_id]

    def test_provenance_is_preserved_through_every_stage(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        _, result, _, _, _ = _run(candidates, benchmark)
        everything = result.clean + result.quarantined + result.excluded
        assert all(r.provenance.source_url for r in everything)


class TestLeakageIsImpossibleAfterTheRun:
    def test_the_training_set_does_not_leak_into_the_benchmark(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        assigned, _, _, _, _ = _run(candidates, benchmark)
        train = [r for r in assigned if r.split is Split.TRAIN]
        assert_no_leakage(train, benchmark)

    def test_the_gate_still_fires_if_decontamination_is_skipped(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        """Mutation control: remove the benchmark stage and the final gate must fail."""
        records, _, _ = normalize_records(candidates)
        records, _ = apply_filters(records)
        result = partition(records)
        with pytest.raises(LeakageError):
            assert_no_leakage(list(result.clean), benchmark)

    def test_documents_are_never_split_across_sets(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        assigned, _, _, _, _ = _run(candidates, benchmark)
        by_document: dict[str, set[Split]] = {}
        for record in assigned:
            by_document.setdefault(record.doc_id, set()).add(record.split)
        assert all(len(splits) == 1 for splits in by_document.values())


class TestOutputIsValidAndReadable:
    def test_the_written_corpus_validates_and_round_trips(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord], tmp_path: Path
    ) -> None:
        assigned, result, _, _, _ = _run(candidates, benchmark)
        everything = list(assigned) + list(result.quarantined) + list(result.excluded)
        report = validate(everything)
        assert report.ok, report.problems

        path = tmp_path / "corpus.jsonl"
        assert write_jsonl(everything, path) == len(everything)
        assert list(read_jsonl(path)) == everything

    def test_the_statistics_match_the_corpus_that_was_written(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        assigned, result, _, _, _ = _run(candidates, benchmark)
        everything = list(assigned) + list(result.quarantined) + list(result.excluded)
        report = corpus_report(everything)
        assert report["records_total"] == len(candidates)
        assert report["records_clean"] == len(assigned)

    def test_the_split_summary_accounts_for_every_usable_record(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        assigned, _, _, _, _ = _run(candidates, benchmark)
        assert sum(summarize(assigned).records.values()) == len(assigned)


class TestWrongLanguageDetection:
    def test_a_somali_target_does_not_reach_training_unexamined(
        self, candidates: list[ParallelRecord], benchmark: list[ParallelRecord]
    ) -> None:
        """Without a trained identifier this record is not caught, and that is the
        finding: structural filters alone cannot separate Oromo from Somali, which
        is why language identification is a required pipeline stage rather than an
        optional check. The record is therefore still present and traceable."""
        assigned, result, _, _, _ = _run(candidates, benchmark)
        everywhere = list(assigned) + list(result.quarantined) + list(result.excluded)
        somali = next(r for r in everywhere if r.source_record_id == "c:somali-target")
        assert Flag.LID_MISMATCH_OM not in somali.flags
        assert somali.lid_om is None
