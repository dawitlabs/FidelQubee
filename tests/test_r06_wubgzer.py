"""Round 06 paired evaluation: example identifiers, alignment and the reported tables.

``comparison.compare`` is positional. It pairs the i-th baseline output with the
i-th candidate output and the i-th reference, and has no way to know whether
those three strings belong to the same sentence. Everything that makes the
comparison *paired* therefore happens before it is called, in the alignment by
example identifier. These tests hold that contract from both sides: what goes
wrong when identifiers do not line up, and what the code does about it.
"""

from __future__ import annotations

import pytest

from fidelqubee.evaluation import comparison
from fidelqubee.evaluation.runner import Benchmark, BenchmarkError, Example, align
from fidelqubee.inference.session import AMH_TO_GAZ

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
