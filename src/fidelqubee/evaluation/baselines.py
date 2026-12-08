"""Degenerate systems whose scores say whether the evaluation works.

**These are controls, not competitors.** None of them translates anything. They
exist so that a number produced by the real model can be read against numbers
whose correct values are known in advance:

``source_copy``
    Emit the source sentence. Across scripts, Amharic copied as Afaan Oromoo
    shares almost no characters with the reference, so chrF++ should be close to
    zero. A high score here would mean the two sides of the benchmark are not
    actually in different scripts, or the references are the sources.

``empty``
    Emit nothing. BLEU and chrF++ must be 0. A non-zero score means the metric
    is being fed something other than what the system produced.

``shuffled_reference``
    Emit the *next* example's reference. Fluent, correct target language,
    correct domain, wrong sentence. This is the control that catches a
    misaligned evaluation, which is the failure mode that produces a
    believable-looking score from a broken pipeline, and the only one of the
    three that an eyeball cannot detect.

``reference``
    Emit the reference itself. The ceiling: BLEU 100, chrF++ 100. A score below
    100 means the scoring path is mangling text before comparing it.

**Why no lexical diagnostic here.** Phase M allows a corpus-internal IBM Model 1
lexical baseline. It is not built: the authorized training corpus is 1,034 pairs,
and a word-translation table estimated from 1,034 sentence pairs produces output
whose score would measure the corpus size rather than the method. The
infrastructure exists in :mod:`fidelqubee.corpus` and the omission is deliberate
and recorded rather than silent.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fidelqubee.evaluation.runner import Benchmark

EXPECTED: dict[str, str] = {
    "empty": "0 for every metric",
    "source_copy": "near 0 across scripts; a high value indicts the benchmark",
    "shuffled_reference": "low, and it is the control for misalignment",
    "reference": "100 for BLEU and chrF++; anything less indicts the scoring path",
}
"""What each control's score has to look like for the evaluation to be trusted."""


class BaselineError(ValueError):
    """An unknown control was requested."""


@dataclass(frozen=True, slots=True)
class Baseline:
    """A named control and the hypotheses it produces for a benchmark."""

    name: str
    expectation: str
    hypotheses: tuple[str, ...]

    def describe(self) -> dict[str, object]:
        return {
            "baseline": self.name,
            "expected_behaviour": self.expectation,
            "hypotheses": len(self.hypotheses),
            "is_a_translation_system": False,
        }


def _shift(references: Sequence[str]) -> list[str]:
    """Each example gets the next one's reference; the last gets the first's.

    A rotation rather than a random shuffle, so the control is deterministic and
    every hypothesis is guaranteed to be the wrong sentence. A random shuffle can
    leave an example paired with itself.
    """
    if len(references) == 1:
        return [references[0]]
    return [*references[1:], references[0]]


def build(name: str, benchmark: Benchmark) -> Baseline:
    """Produce one control's hypotheses for ``benchmark``.

    :raises BaselineError: for an unknown name, rather than returning an empty
        system that would score 0 and look like a meaningful result.
    """
    if name not in EXPECTED:
        raise BaselineError(f"{name!r} is not a control. Have: {sorted(EXPECTED)}.")
    references = [e.reference for e in benchmark.examples]
    if name == "empty":
        hypotheses: list[str] = ["" for _ in benchmark.examples]
    elif name == "source_copy":
        hypotheses = [e.source for e in benchmark.examples]
    elif name == "shuffled_reference":
        hypotheses = _shift(references)
    else:
        hypotheses = references
    return Baseline(name=name, expectation=EXPECTED[name], hypotheses=tuple(hypotheses))


def build_all(benchmark: Benchmark) -> tuple[Baseline, ...]:
    """Every control, in the order they are worth reading."""
    return tuple(
        build(name, benchmark)
        for name in ("reference", "source_copy", "shuffled_reference", "empty")
    )
