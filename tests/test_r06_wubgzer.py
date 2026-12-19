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
    # from scripts/, so that directory has to be importable first.
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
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
