"""Round 06 paired evaluation: example identifiers, alignment and the reported tables.

``comparison.compare`` is positional. It pairs the i-th baseline output with the
i-th candidate output and the i-th reference, and has no way to know whether
those three strings belong to the same sentence. Everything that makes the
comparison *paired* therefore happens before it is called, in the alignment by
example identifier. These tests hold that contract from both sides: what goes
wrong when identifiers do not line up, and what the code does about it.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

from fidelqubee.evaluation import comparison
from fidelqubee.evaluation.runner import Benchmark, BenchmarkError, Example, align
from fidelqubee.inference.session import AMH_TO_GAZ

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    # compare_models imports error_inventory by bare name, as it does when run
    # from its stage folder, so that folder has to be importable first.
    scripts = str(ROOT / "pipeline" / "05_eval")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "pipeline" / "05_eval" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


compare_models = _load_script("compare_models")

REFERENCES = (
    "Nagaa jirtaa? Baayee gaarii dha.",
    "Mana barumsaa deemuu qaba.",
    "Bishaan dhuguun fayyaaf barbaachisaa dha.",
    "Har'a qilleensi qorraa dha.",
)


def _benchmark(references: tuple[str, ...] = REFERENCES) -> Benchmark:
    examples = tuple(
        Example(
            example_id=f"flores200:devtest:{index:04d}:{AMH_TO_GAZ.name}",
            source=f"source {index}",
            reference=reference,
            direction_name=AMH_TO_GAZ.name,
            benchmark="flores200",
            split="devtest",
        )
        for index, reference in enumerate(references)
    )
    return Benchmark(
        name="flores200",
        split="devtest",
        direction=AMH_TO_GAZ,
        examples=examples,
        content_sha256="0" * 64,
        source_path="memory",
    )


def _predictions(benchmark: Benchmark, outputs: list[str]) -> dict[str, dict[str, object]]:
    return {
        example.example_id: {"example_id": example.example_id, "output": output}
        for example, output in zip(benchmark.examples, outputs, strict=True)
    }


# --- why the identifiers matter ------------------------------------------------


def test_the_paired_comparison_is_positional_so_misordered_outputs_change_the_answer() -> None:
    """A candidate identical to the references, scored out of order, looks worse.

    Same strings, same multiset, different pairing. ``compare`` cannot see the
    difference between these two calls; only alignment by identifier can.
    """
    baseline = ["Nagaa.", "Mana.", "Bishaan.", "Har'a."]
    aligned = list(REFERENCES)
    rotated = aligned[1:] + aligned[:1]

    in_order = comparison.compare(baseline, aligned, list(REFERENCES), resamples=20, trials=20)
    out_of_order = comparison.compare(baseline, rotated, list(REFERENCES), resamples=20, trials=20)

    assert in_order.candidate_score == pytest.approx(100.0)
    assert out_of_order.candidate_score < in_order.candidate_score
    assert out_of_order.wins < in_order.wins


# --- align(): the gate in front of compare() -----------------------------------


def test_align_returns_outputs_in_benchmark_order_whatever_the_file_order() -> None:
    benchmark = _benchmark()
    predictions = _predictions(benchmark, ["a", "b", "c", "d"])
    shuffled = dict(reversed(list(predictions.items())))

    hypotheses, references = align(benchmark, shuffled)

    assert hypotheses == ["a", "b", "c", "d"]
    assert references == list(REFERENCES)


def test_align_refuses_a_benchmark_example_with_no_prediction() -> None:
    benchmark = _benchmark()
    predictions = _predictions(benchmark, ["a", "b", "c", "d"])
    missing = benchmark.examples[2].example_id
    del predictions[missing]

    with pytest.raises(BenchmarkError, match="1 of 4 examples have no prediction") as error:
        align(benchmark, predictions)
    assert missing in str(error.value)


def test_align_refuses_a_prediction_that_belongs_to_no_benchmark_example() -> None:
    benchmark = _benchmark()
    predictions = _predictions(benchmark, ["a", "b", "c", "d"])
    stray = f"flores200:devtest:9999:{AMH_TO_GAZ.name}"
    predictions[stray] = {"example_id": stray, "output": "e"}

    with pytest.raises(BenchmarkError, match="do not belong to this benchmark") as error:
        align(benchmark, predictions)
    assert stray in str(error.value)


# --- compare_models.py: two prediction files that do not cover the same ids ----


def _write_benchmark(path: Path, references: tuple[str, ...] = REFERENCES) -> list[str]:
    """A FLORES-shaped file in the stored schema; returns the amh->gaz example ids."""
    lines = []
    ids = []
    for index, reference in enumerate(references):
        pair_id = f"flores200:devtest:{index:04d}"
        lines.append(
            json.dumps(
                {
                    "pair_id": pair_id,
                    "doc_id": "flores200:devtest",
                    "raw_am": f"source {index}",
                    "raw_om": reference,
                }
            )
        )
        ids.append(f"{pair_id}:{AMH_TO_GAZ.name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ids


def _write_predictions(path: Path, outputs: dict[str, str]) -> Path:
    path.write_text(
        "".join(
            json.dumps({"example_id": key, "output": value}) + "\n"
            for key, value in outputs.items()
        ),
        encoding="utf-8",
    )
    return path


def _run(tmp_path: Path, baseline: dict[str, str], candidate: dict[str, str], *extra: str) -> int:
    return int(
        compare_models.main(
            [
                "--benchmark",
                str(tmp_path / "benchmark.jsonl"),
                "--baseline",
                str(_write_predictions(tmp_path / "baseline.jsonl", baseline)),
                "--candidate",
                str(_write_predictions(tmp_path / "candidate.jsonl", candidate)),
                "--direction",
                AMH_TO_GAZ.name,
                "--resamples",
                "10",
                "--trials",
                "10",
                "--out",
                str(tmp_path / "out"),
                *extra,
            ]
        )
    )


def _payload(tmp_path: Path) -> dict[str, object]:
    written = tmp_path / "out" / "comparison.amh_Ethi-gaz_Latn.devtest.json"
    return dict(json.loads(written.read_text(encoding="utf-8")))


def test_mismatched_example_ids_are_compared_on_the_intersection_and_reported(
    tmp_path: Path,
) -> None:
    """One id only in the baseline, one only in the candidate, two shared.

    The payload already has fields for exactly this case; they must be reached,
    with the comparison run on the two shared sentences and the run marked
    PARTIAL rather than complete.
    """
    ids = _write_benchmark(tmp_path / "benchmark.jsonl")
    baseline = {key: REFERENCES[i] for i, key in enumerate(ids) if i != 3}
    candidate = {key: REFERENCES[i] for i, key in enumerate(ids) if i != 0}

    assert _run(tmp_path, baseline, candidate) == 0

    coverage = _payload(tmp_path)["coverage"]
    assert isinstance(coverage, dict)
    assert coverage["examples_compared"] == 2
    assert coverage["example_ids"] == [ids[1], ids[2]]
    assert coverage["only_in_baseline"] == [ids[0]]
    assert coverage["only_in_candidate"] == [ids[3]]
    assert coverage["status"] == "PARTIAL"


def test_ids_outside_the_benchmark_view_are_not_counted_as_compared(tmp_path: Path) -> None:
    """Predictions for four sentences, a ``--limit 2`` view: two are compared.

    The coverage block must describe the comparison that ran, so the two ids
    the view excludes are neither counted nor listed as compared.
    """
    ids = _write_benchmark(tmp_path / "benchmark.jsonl")
    outputs = {key: REFERENCES[i] for i, key in enumerate(ids)}

    assert _run(tmp_path, outputs, outputs, "--limit", "2") == 0

    coverage = _payload(tmp_path)["coverage"]
    assert isinstance(coverage, dict)
    assert coverage["examples_compared"] == 2
    assert coverage["example_ids"] == ids[:2]
    assert coverage["status"] == "complete"


def test_shared_ids_that_all_fall_outside_the_view_block_instead_of_crashing(
    tmp_path: Path,
) -> None:
    ids = _write_benchmark(tmp_path / "benchmark.jsonl")
    outputs = {key: REFERENCES[i] for i, key in enumerate(ids) if i >= 2}

    assert _run(tmp_path, outputs, outputs, "--limit", "2") == compare_models.BLOCKED
    assert not (tmp_path / "out").exists()


# --- the reported paired tables -------------------------------------------------
#
# artifacts/ is untracked, so the comparison JSON these tables were transcribed
# from is not in the repository. What can be held is that every place the
# result is printed says the same thing, and that each row is internally
# consistent: the difference is the two scores subtracted, and the interval
# contains the difference it is an interval for.

ROW = re.compile(
    r"^\|\s*(?:(?P<direction>amh->gaz|gaz->amh)\s*\|\s*)?\**(?P<metric>chrF\+\+|BLEU|chrF)\**\s*\|"
    r"\s*(?P<pretrained>[\d.]+)\s*\|\s*(?P<adapted>[\d.]+)\s*\|\s*\**(?P<difference>[+-][\d.]+)\**\s*\|"
    r"\s*\[(?P<low>[+-]?[\d.]+),\s*(?P<high>[+-]?[\d.]+)\]\s*\|\s*(?P<p>[\d.]+)\s*\|\s*$",
    re.MULTILINE,
)
FIGURE_ROW = re.compile(
    r'\("(?P<direction>amh|gaz)\S+\s+(?P<metric>chrF\+\+|BLEU|chrF)",\s*'
    r"(?P<difference>-?[\d.]+),\s*(?P<low>-?[\d.]+),\s*(?P<high>-?[\d.]+),\s*(?P<p>[\d.]+)\)"
)
TABLES = (
    "docs/rounds/ROUND_06_REPORT.md",
    "docs/rounds/ROUND_06_EVIDENCE.md",
    "docs/research/adaptation-results.md",
    "docs/final-academic/src/16-results.md",
)
DIRECTIONS = ("amh->gaz", "gaz->amh")

Row = dict[str, float]


def _paired_rows(relative: str) -> dict[tuple[str, str], Row]:
    """The six rows of one document's paired table, keyed by (direction, metric)."""
    text = (ROOT / relative).read_text(encoding="utf-8")
    rows: dict[tuple[str, str], Row] = {}
    for count, match in enumerate(ROW.finditer(text)):
        # Documents without a direction column print amh->gaz first, three metrics each.
        direction = match["direction"] or DIRECTIONS[count // 3]
        rows[(direction, match["metric"])] = {
            name: float(match[name])
            for name in ("pretrained", "adapted", "difference", "low", "high", "p")
        }
    return rows


def _figure_rows() -> dict[tuple[str, str], Row]:
    text = (ROOT / "docs/final-academic/make_figures.py").read_text(encoding="utf-8")
    return {
        (f"{m['direction']}->{'gaz' if m['direction'] == 'amh' else 'amh'}", m["metric"]): {
            name: float(m[name]) for name in ("difference", "low", "high", "p")
        }
        for m in FIGURE_ROW.finditer(text)
    }


@pytest.mark.parametrize("relative", TABLES)
def test_each_paired_table_has_all_six_rows(relative: str) -> None:
    assert sorted(_paired_rows(relative)) == sorted(
        (direction, metric) for direction in DIRECTIONS for metric in ("chrF++", "BLEU", "chrF")
    )


def test_every_document_and_the_figure_print_the_same_paired_result() -> None:
    reference = _paired_rows(TABLES[0])
    for relative in TABLES[1:]:
        assert _paired_rows(relative) == reference, relative
    figure = _figure_rows()
    assert sorted(figure) == sorted(reference)
    for key, row in figure.items():
        assert row == {name: reference[key][name] for name in row}, key


@pytest.mark.parametrize("relative", TABLES)
def test_each_difference_is_the_adapted_score_minus_the_pretrained_one(relative: str) -> None:
    # Each value is rounded to four places on its own, so the subtraction of
    # two rounded scores can differ from the rounded difference by one unit.
    for key, row in _paired_rows(relative).items():
        assert row["adapted"] - row["pretrained"] == pytest.approx(row["difference"], abs=1.1e-4), (
            key
        )


@pytest.mark.parametrize("relative", TABLES)
def test_each_interval_contains_its_own_point_estimate(relative: str) -> None:
    for key, row in _paired_rows(relative).items():
        assert row["low"] <= row["difference"] <= row["high"], key


# --- the sentences that summarise the tables ------------------------------------

SUMMARIES = (
    "docs/rounds/ROUND_06_REPORT.md",
    "docs/final-academic/src/16-results.md",
    "docs/final-academic/src/21-conclusion.md",
)


def test_all_six_intervals_include_zero_as_every_summary_says() -> None:
    rows = _paired_rows(TABLES[0]).values()
    assert all(row["low"] < 0.0 < row["high"] for row in rows)


@pytest.mark.parametrize("relative", SUMMARIES)
def test_the_quoted_p_range_is_the_smallest_and_largest_p_in_the_table(relative: str) -> None:
    ps = [row["p"] for row in _paired_rows(TABLES[0]).values()]
    text = " ".join((ROOT / relative).read_text(encoding="utf-8").split())
    assert f"p from {min(ps):.3f} to {max(ps):.3f}" in text


def test_the_abstract_floor_on_p_is_the_smallest_p_in_the_table() -> None:
    ps = [row["p"] for row in _paired_rows(TABLES[0]).values()]
    abstract = (ROOT / "docs/final-academic/src/00-abstract.md").read_text(encoding="utf-8")
    assert f"no p-value falls below {min(ps):.3f}" in " ".join(abstract.split())


def test_the_development_reversal_is_the_difference_in_the_chart_statistics() -> None:
    """+0.0563 on development became -0.0652 on devtest, for gaz->amh chrF++.

    The development half of that sentence is read from the tracked chart
    statistics, so the claim is checked against a value a script wrote.
    """
    statistics = json.loads(
        (ROOT / "docs/charts/round-06/statistics.json").read_text(encoding="utf-8")
    )
    scores = statistics["statistics"]["development-scores.svg"]
    direction = "gaz_Latn->amh_Ethi"
    development = scores["adapted"][direction]["chrF++"] - scores["pretrained"][direction]["chrF++"]
    devtest = _paired_rows(TABLES[0])[("gaz->amh", "chrF++")]["difference"]

    assert round(development, 4) == 0.0563
    assert devtest == -0.0652
    for relative in ("docs/rounds/ROUND_06_REPORT.md", "docs/research/adaptation-results.md"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        assert "+0.0563" in text and "-0.0652" in text, relative


def test_the_stated_width_of_the_largest_chrf_plus_plus_interval() -> None:
    """'1.26 points wide, more than five times the effect'.

    The earlier wording, 'almost four times its own width', matched the upper
    bound over the effect (3.7) and not the width over the effect (5.2).
    """
    row = _paired_rows(TABLES[0])[("amh->gaz", "chrF++")]
    width = row["high"] - row["low"]
    assert round(width, 2) == 1.26
    assert 5.0 < width / row["difference"] < 6.0
    for relative in (
        "docs/research/adaptation-results.md",
        "docs/final-academic/src/16-results.md",
    ):
        text = " ".join((ROOT / relative).read_text(encoding="utf-8").split())
        assert "1.26 points wide, more than five times the effect" in text, relative
