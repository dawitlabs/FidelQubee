"""Benchmark loading, resume correctness, alignment and metric configuration.

No model is loaded here. Every test uses fixed strings, so the numbers are
properties of the metric implementation rather than of any system, and the
controls' expected values are known in advance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import sacrebleu

from fidelqubee.evaluation import baselines, metrics
from fidelqubee.evaluation.runner import (
    Benchmark,
    BenchmarkError,
    Example,
    align,
    existing_predictions,
    load_benchmark,
    official_split,
    subset,
)
from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH

FLORES = Path("data/benchmarks/flores200.jsonl")
DEV_SENTENCES = 997
DEVTEST_SENTENCES = 1012


def _benchmark(pairs: list[tuple[str, str, str]]) -> Benchmark:
    examples = tuple(
        Example(
            example_id=example_id,
            source=source,
            reference=reference,
            direction_name=AMH_TO_GAZ.name,
            benchmark="fixture",
            split="dev",
        )
        for example_id, source, reference in pairs
    )
    return Benchmark(
        name="fixture",
        split="dev",
        direction=AMH_TO_GAZ,
        examples=examples,
        content_sha256="0" * 64,
        source_path="memory",
    )


FIXTURE = _benchmark(
    [
        ("a", "ሰላም", "Nagaa"),
        ("b", "ጤና ይስጥልኝ", "Akkam jirta"),
        ("c", "በጣም ጥሩ", "Baay'ee gaarii"),
    ]
)


def test_official_split_comes_from_doc_id_not_the_project_split() -> None:
    """``record["split"]`` is ``test`` for every benchmark row, dev and devtest alike."""
    assert official_split({"doc_id": "flores200:dev", "split": "test"}) == "dev"
    assert official_split({"doc_id": "flores200:devtest", "split": "test"}) == "devtest"
    assert official_split({"source_record_id": "dev:1"}) == "dev"
    assert official_split({}) == "unknown"


@pytest.mark.skipif(not FLORES.exists(), reason="benchmark data is never committed")
def test_the_two_official_splits_stay_distinct() -> None:
    dev = load_benchmark(FLORES, direction=AMH_TO_GAZ, split="dev")
    devtest = load_benchmark(FLORES, direction=AMH_TO_GAZ, split="devtest")
    assert len(dev.examples) == DEV_SENTENCES
    assert len(devtest.examples) == DEVTEST_SENTENCES
    assert dev.content_sha256 != devtest.content_sha256
    assert not {e.example_id for e in dev.examples} & {e.example_id for e in devtest.examples}


@pytest.mark.skipif(not FLORES.exists(), reason="benchmark data is never committed")
def test_both_directions_over_one_split_are_different_examples() -> None:
    forward = load_benchmark(FLORES, direction=AMH_TO_GAZ, split="dev")
    backward = load_benchmark(FLORES, direction=GAZ_TO_AMH, split="dev")
    assert forward.content_sha256 != backward.content_sha256
    assert forward.examples[0].source == backward.examples[0].reference
    assert forward.examples[0].reference == backward.examples[0].source


@pytest.mark.skipif(not FLORES.exists(), reason="benchmark data is never committed")
def test_loading_is_deterministic_and_a_limit_rehashes() -> None:
    first = load_benchmark(FLORES, direction=AMH_TO_GAZ, split="dev")
    again = load_benchmark(FLORES, direction=AMH_TO_GAZ, split="dev")
    small = load_benchmark(FLORES, direction=AMH_TO_GAZ, split="dev", limit=50)
    assert first.content_sha256 == again.content_sha256
    assert len(small.examples) == 50
    assert small.content_sha256 != first.content_sha256


def test_an_unknown_split_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "b.jsonl"
    path.write_text(
        json.dumps({"pair_id": "x", "doc_id": "flores200:dev", "raw_am": "a", "raw_om": "b"}) + "\n"
    )
    with pytest.raises(BenchmarkError, match="no records with official split 'devtest'"):
        load_benchmark(path, direction=AMH_TO_GAZ, split="devtest")


def test_an_empty_side_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "b.jsonl"
    path.write_text(
        json.dumps({"pair_id": "x", "doc_id": "flores200:dev", "raw_am": "a", "raw_om": "  "})
        + "\n"
    )
    with pytest.raises(BenchmarkError, match="empty side"):
        load_benchmark(path, direction=AMH_TO_GAZ, split="dev")


def test_align_matches_by_identifier_not_position() -> None:
    """Predictions in the wrong order still pair with their own references."""
    predictions: dict[str, dict[str, object]] = {
        "c": {"example_id": "c", "output": "Baay'ee gaarii"},
        "a": {"example_id": "a", "output": "Nagaa"},
        "b": {"example_id": "b", "output": "Akkam jirta"},
    }
    hypotheses, references = align(FIXTURE, predictions)
    assert hypotheses == ["Nagaa", "Akkam jirta", "Baay'ee gaarii"]
    assert references == ["Nagaa", "Akkam jirta", "Baay'ee gaarii"]


def test_a_missing_prediction_is_refused_rather_than_dropped() -> None:
    with pytest.raises(BenchmarkError, match="1 of 3 examples have no prediction"):
        incomplete: dict[str, dict[str, object]] = {"a": {"output": "x"}, "b": {"output": "y"}}
        align(FIXTURE, incomplete)


def test_a_foreign_prediction_is_refused() -> None:
    predictions: dict[str, dict[str, object]] = {
        e.example_id: {"output": e.reference} for e in FIXTURE.examples
    }
    predictions["from-another-run"] = {"output": "z"}
    with pytest.raises(BenchmarkError, match="do not belong to this benchmark"):
        align(FIXTURE, predictions)


def test_a_partial_run_can_be_scored_only_as_its_own_subset() -> None:
    answered: dict[str, dict[str, object]] = {
        "a": {"output": "Nagaa"},
        "b": {"output": "Akkam jirta"},
    }
    partial = subset(FIXTURE, answered)
    assert len(partial.examples) == 2
    assert partial.name == "fixture-subset"
    assert partial.content_sha256 != FIXTURE.content_sha256
    hypotheses, references = align(partial, answered)
    assert hypotheses == references


def test_a_truncated_prediction_file_loses_only_its_last_line(tmp_path: Path) -> None:
    """A run killed mid-write must not discard the predictions that landed."""
    path = tmp_path / "p.jsonl"
    path.write_text(
        json.dumps({"example_id": "a", "output": "x"})
        + "\n"
        + json.dumps({"example_id": "b", "output": "y"})
        + "\n"
        + '{"example_id": "c", "out'
    )
    found = existing_predictions(path)
    assert sorted(found) == ["a", "b"]


def test_no_predictions_file_is_not_an_error(tmp_path: Path) -> None:
    assert existing_predictions(tmp_path / "absent.jsonl") == {}


def test_the_controls_bracket_the_metric() -> None:
    """The reference control is the ceiling and the empty control is the floor."""
    references = [e.reference for e in FIXTURE.examples]
    scored = {}
    for base in baselines.build_all(FIXTURE):
        result = metrics.score(
            list(base.hypotheses),
            references,
            direction=FIXTURE.direction.name,
            benchmark=FIXTURE.name,
            split=FIXTURE.split,
            include_spbleu=False,
        )
        scored[base.name] = result.by_name("chrF++").score

    assert scored["reference"] == pytest.approx(100.0)
    assert scored["empty"] == pytest.approx(0.0)
    assert scored["source_copy"] < 5.0
    assert scored["shuffled_reference"] < scored["reference"]


def test_the_shuffled_control_never_pairs_an_example_with_itself() -> None:
    shuffled = baselines.build("shuffled_reference", FIXTURE)
    for example, hypothesis in zip(FIXTURE.examples, shuffled.hypotheses, strict=True):
        assert hypothesis != example.reference


def test_a_single_example_shuffle_degenerates_and_says_nothing() -> None:
    """Honesty about a control that cannot work on one sentence."""
    one = _benchmark([("a", "ሰላም", "Nagaa")])
    assert baselines.build("shuffled_reference", one).hypotheses == ("Nagaa",)


def test_an_unknown_control_is_refused() -> None:
    with pytest.raises(baselines.BaselineError, match="is not a control"):
        baselines.build("random_words", FIXTURE)


def test_chrf_plus_plus_is_configured_as_chrf_plus_plus() -> None:
    """``nw:2`` in the signature is the whole difference from chrF."""
    references = ["Nagaa jirtaa", "Baay'ee gaarii dha"]
    result = metrics.score(
        ["Nagaa jirtaa", "Baay'ee gaarii"],
        references,
        direction="x",
        benchmark="probe",
        split="dev",
        include_spbleu=False,
    )
    assert "nw:2" in result.by_name("chrF++").signature
    assert "nw:0" in result.by_name("chrF").signature
    assert result.by_name("chrF++").score != result.by_name("chrF").score
    assert result.by_name("chrF++").detail["word_order"] == metrics.CHRF_PLUS_WORD_ORDER


def test_bleu_records_its_tokenizer_and_case_handling() -> None:
    result = metrics.score(
        ["Nagaa"], ["Nagaa"], direction="x", benchmark="p", split="dev", include_spbleu=False
    )
    signature = result.by_name("BLEU").signature
    assert "tok:13a" in signature
    assert "case:mixed" in signature
    assert "nrefs:1" in signature
    assert f"version:{sacrebleu.__version__}" in signature


def test_lowercasing_changes_the_signature_not_just_the_score() -> None:
    lower = metrics.score(
        ["nagaa"],
        ["Nagaa"],
        direction="x",
        benchmark="p",
        split="dev",
        lowercase=True,
        include_spbleu=False,
    )
    assert "case:lc" in lower.by_name("BLEU").signature


def test_mismatched_lengths_are_refused() -> None:
    with pytest.raises(metrics.MetricError, match="2 hypotheses against 1 references"):
        metrics.score(["a", "b"], ["a"], direction="x", benchmark="p", split="dev")


def test_empty_hypothesis_list_is_refused() -> None:
    with pytest.raises(metrics.MetricError, match="no hypotheses"):
        metrics.score([], [], direction="x", benchmark="p", split="dev")


def test_an_empty_reference_is_refused() -> None:
    with pytest.raises(metrics.MetricError, match="cannot be matched"):
        metrics.score(["a"], ["  "], direction="x", benchmark="p", split="dev")


def test_the_bootstrap_brackets_the_point_estimate_and_is_reproducible() -> None:
    hypotheses = ["Nagaa jirtaa", "Baay'ee gaarii", "Ijoollee sadii", "Mana koo", "Akkam jirta"]
    references = [
        "Nagaa jirtaa?",
        "Baay'ee gaarii dha",
        "Ijoollee sadii qaba",
        "Manni koo",
        "Akkam",
    ]
    first = metrics.bootstrap(hypotheses, references, resamples=120, seed=7)
    again = metrics.bootstrap(hypotheses, references, resamples=120, seed=7)

    assert first.low <= first.point <= first.high
    assert (first.low, first.high) == (again.low, again.high)
    assert first.resamples == 120
    assert first.describe()["confidence_level"] == 0.95


def test_a_different_seed_gives_a_different_interval() -> None:
    hypotheses = ["Nagaa jirtaa", "Baay'ee gaarii", "Ijoollee sadii", "Mana koo"]
    references = ["Nagaa jirtaa?", "Baay'ee gaarii dha", "Ijoollee sadii qaba", "Manni koo"]
    assert metrics.bootstrap(hypotheses, references, resamples=80, seed=1) != metrics.bootstrap(
        hypotheses, references, resamples=80, seed=2
    )


def test_an_unbootstrappable_metric_is_refused() -> None:
    with pytest.raises(metrics.MetricError, match="no bootstrap implemented"):
        metrics.bootstrap(["a"], ["a"], metric_name="spBLEU", resamples=5)


def test_an_impossible_confidence_level_is_refused() -> None:
    with pytest.raises(metrics.MetricError, match="not in"):
        metrics.bootstrap(["a"], ["a"], level=1.5, resamples=5)


def test_scores_are_json_serializable_with_their_signatures() -> None:
    result = metrics.score(
        ["Nagaa"],
        ["Nagaa"],
        direction=AMH_TO_GAZ.name,
        benchmark="probe",
        split="dev",
        include_spbleu=False,
    )
    payload = json.loads(json.dumps(result.describe()))
    assert payload["direction"] == "amh_Ethi->gaz_Latn"
    assert payload["official_split"] == "dev"
    assert payload["hypotheses_scored"] == 1
    assert [m["metric"] for m in payload["metrics"]] == ["BLEU", "chrF++", "chrF"]
