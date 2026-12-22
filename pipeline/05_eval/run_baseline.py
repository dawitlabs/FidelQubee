#!/usr/bin/env python3
"""Score existing predictions into the round's baseline artifact.

Translation and scoring are separate steps on purpose. Translating FLORES-200 on
this machine takes hours and is resumable; scoring takes seconds and is pure.
Keeping them apart means a scoring bug costs seconds to fix rather than a
re-run, and means this script loads no model at all.

**It scores what exists and says what that is.** For each direction and split it
looks for a prediction file, scores whatever subset is present, and records
`complete` plus both counts. A partial run is scored against its own re-hashed
subset and labelled `PARTIAL`; there is no path here that labels a subset score
with the full split's name.

Writes `artifacts/round05/baseline-scores.json`, which is what the chart builder
reads.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import sacrebleu

from fidelqubee.evaluation import baselines, metrics
from fidelqubee.evaluation.runner import (
    Benchmark,
    BenchmarkError,
    align,
    existing_predictions,
    load_benchmark,
    subset,
)
from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH, Direction

BENCHMARK = Path("data/benchmarks/flores200.jsonl")
HUDHAA_FORMS = "\u2019\u2018\u02bc\u02be"
"""Apostrophe-like codepoints that all write the Afaan Oromoo glottal stop.

Measured in this benchmark: U+2019 occurs 2,113 times on the Oromo side against
67 ASCII, while the checkpoint emits ASCII almost exclusively. chrF++ is
character-based, so that disagreement costs real score for no quality reason.
Unifying them is a *diagnostic*, never applied to a reported figure."""
PREDICTIONS = Path("artifacts/round05/predictions")
CONTROL_SPLIT = "dev"
CONTROL_LIMIT = 200
"""The controls are calibrated once, on dev, and reused as the reading floor."""


@dataclass(frozen=True, slots=True)
class Scored:
    """One direction and split, scored, with its coverage stated."""

    scores: metrics.Scores
    benchmark: Benchmark
    expected: int
    complete: bool
    intervals: tuple[metrics.Interval, ...]
    predictions_path: str
    orthography: dict[str, object]
    floor: float
    """This direction's own random-pairing chrF++, from the shuffled control."""

    def describe(self) -> dict[str, object]:
        return {
            **self.scores.describe(),
            "benchmark_content_sha256": self.benchmark.content_sha256,
            "expected_examples_in_split": self.expected,
            "complete": self.complete,
            "status": "complete" if self.complete else "PARTIAL",
            "coverage": round(self.scores.hypotheses / self.expected, 4),
            "predictions": self.predictions_path,
            "confidence_intervals": [i.describe() for i in self.intervals],
            "orthographic_sensitivity": self.orthography,
            "random_pairing_floor_chrf_plus": round(self.floor, 4),
            "chrf_plus_margin_over_floor": round(
                self.scores.by_name("chrF++").score - self.floor, 4
            ),
        }


def find_predictions(root: Path, split: str, direction: Direction) -> Path | None:
    """The one prediction file for this split and direction, if there is one.

    The CLI names files after every setting they depend on, so a glob can return
    several. More than one match is refused rather than resolved by sort order:
    picking the alphabetically first configuration's output would be picking a
    system at random.
    """
    pattern = f"{split}.{direction.source}-{direction.target}.*.jsonl"
    matches = sorted(root.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        raise BenchmarkError(
            f"{len(matches)} prediction files match {pattern}: "
            f"{[p.name for p in matches]}. Each is a different configuration; "
            "scoring one of them silently would be choosing a system by filename."
        )
    return matches[0]


def score_one(
    path: Path, split: str, direction: Direction, *, resamples: int, floor: float
) -> Scored:
    """Score one prediction file, as a subset if it is incomplete."""
    full = load_benchmark(BENCHMARK, direction=direction, split=split)
    predictions = existing_predictions(path)
    complete = len(predictions) >= len(full.examples)
    scored_benchmark = full if complete else subset(full, predictions)
    hypotheses, references = align(scored_benchmark, predictions)

    result = metrics.score(
        hypotheses,
        references,
        direction=direction.name,
        benchmark=scored_benchmark.name,
        split=split,
    )
    intervals = tuple(
        metrics.bootstrap(hypotheses, references, metric_name=name, resamples=resamples)
        for name in ("BLEU", "chrF++")
    )
    return Scored(
        floor=floor,
        orthography=orthographic_sensitivity(
            hypotheses,
            references,
            direction=direction,
            benchmark=scored_benchmark.name,
            split=split,
        ),
        scores=result,
        benchmark=scored_benchmark,
        expected=len(full.examples),
        complete=complete,
        intervals=intervals,
        predictions_path=str(path),
    )


def _unify_hudhaa(text: str) -> str:
    for form in HUDHAA_FORMS:
        text = text.replace(form, "'")
    return text


def orthographic_sensitivity(
    hypotheses: Sequence[str],
    references: Sequence[str],
    *,
    direction: Direction,
    benchmark: str,
    split: str,
) -> dict[str, object]:
    """How much of the chrF++ gap is one codepoint rather than translation.

    Scores the same pair twice: as-is, and with every apostrophe-like codepoint
    folded to ASCII on both sides. The difference is the orthographic component.

    The folded figure is **not** a result. It exists so a reader can tell a model
    that is not translating from a model that spells the glottal stop
    differently from the reference, which chrF++ alone cannot distinguish.
    """
    as_is = metrics.score(
        list(hypotheses),
        list(references),
        direction=direction.name,
        benchmark=benchmark,
        split=split,
    )
    folded = metrics.score(
        [_unify_hudhaa(h) for h in hypotheses],
        [_unify_hudhaa(r) for r in references],
        direction=direction.name,
        benchmark=benchmark,
        split=split,
    )
    affected = sum(1 for r in references if any(f in r for f in HUDHAA_FORMS))
    return {
        "what_this_is": (
            "a diagnostic, not a result. The reported score is the unmodified "
            "one; this measures how much of it is orthographic convention."
        ),
        "references_containing_an_apostrophe_form": affected,
        "references_scored": len(references),
        "as_reported": {m.name: m.score for m in as_is.metrics},
        "with_apostrophes_unified": {m.name: m.score for m in folded.metrics},
        "chrf_plus_attributable_to_the_codepoint": round(
            folded.by_name("chrF++").score - as_is.by_name("chrF++").score, 4
        ),
        "bleu_attributable_to_the_codepoint": round(
            folded.by_name("BLEU").score - as_is.by_name("BLEU").score, 4
        ),
    }


def control_scores(
    direction: Direction,
) -> list[tuple[baselines.Baseline, metrics.Scores]]:
    """The diagnostic controls for one direction, which need no predictions.

    **Run per direction, not once.** chrF++ counts character n-grams, so its
    random-pairing floor depends on the reference language's own character
    statistics: Ge'ez syllabary references and Latin-script Oromo references do
    not produce the same floor. A single floor measured on one direction and
    applied to both would make the two directions' scores look comparable when
    they are not.

    Returned as typed pairs rather than as serialized dictionaries so a caller
    can read a score without indexing into `object`.
    """
    bench = load_benchmark(BENCHMARK, direction=direction, split=CONTROL_SPLIT, limit=CONTROL_LIMIT)
    references = [e.reference for e in bench.examples]
    return [
        (
            base,
            metrics.score(
                list(base.hypotheses),
                references,
                direction=direction.name,
                benchmark=bench.name,
                split=bench.split,
            ),
        )
        for base in baselines.build_all(bench)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=PREDICTIONS)
    parser.add_argument("--resamples", type=int, default=metrics.DEFAULT_RESAMPLES)
    parser.add_argument("--out", type=Path, default=Path("artifacts/round05/baseline-scores.json"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    controls: dict[str, list[tuple[baselines.Baseline, metrics.Scores]]] = {}
    floors: dict[str, float] = {}
    for control_direction in (AMH_TO_GAZ, GAZ_TO_AMH):
        rows = control_scores(control_direction)
        controls[control_direction.name] = rows
        floors[control_direction.name] = next(
            result.by_name("chrF++").score
            for base, result in rows
            if base.name == "shuffled_reference"
        )
        print(f"diagnostic controls, FLORES-200 dev, {control_direction.name}")
        for base, result in rows:
            print(
                f"  {base.name:20s} BLEU {result.by_name('BLEU').score:7.3f}  "
                f"chrF++ {result.by_name('chrF++').score:7.3f}"
            )
        print(
            f"  random-pairing floor for this direction: "
            f"chrF++ {floors[control_direction.name]:.3f}\n"
        )

    scored: list[Scored] = []
    absent: list[str] = []
    for split in ("dev", "devtest"):
        for direction in (AMH_TO_GAZ, GAZ_TO_AMH):
            path = find_predictions(args.predictions, split, direction)
            if path is None:
                absent.append(f"{split} {direction.name}")
                continue
            entry = score_one(
                path,
                split,
                direction,
                resamples=args.resamples,
                floor=floors[direction.name],
            )
            scored.append(entry)
            status = "complete" if entry.complete else "PARTIAL"
            margin = entry.scores.by_name("chrF++").score - floors[direction.name]
            print(
                f"\n{split} {direction.name}  [{status}] {entry.scores.hypotheses}/{entry.expected}"
            )
            for metric in entry.scores.metrics:
                print(f"  {metric.name:8s} {metric.score:7.3f}  {metric.signature}")
            for interval in entry.intervals:
                print(f"  {interval.metric} 95% CI [{interval.low:.3f}, {interval.high:.3f}]")
            print(f"  chrF++ margin over this direction's random-pairing floor: {margin:+.3f}")
            delta = entry.orthography["chrf_plus_attributable_to_the_codepoint"]
            print(f"  chrF++ attributable to the hudhaa codepoint alone: {delta:+}")

    payload = {
        "model": "facebook/nllb-200-distilled-600M",
        "model_revision": "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
        "fine_tuned": False,
        "sacrebleu_version": sacrebleu.__version__,
        "random_pairing_floor_chrf_plus_by_direction": {
            name: round(value, 4) for name, value in floors.items()
        },
        "why_the_floor_is_per_direction": (
            "chrF++ counts character n-grams, so the score wrong sentences earn "
            "depends on the reference language's character statistics. A floor "
            "measured on Oromo references does not apply to Amharic ones, and "
            "using one for both would make the two directions look comparable."
        ),
        "diagnostic_controls": {
            name: [{**base.describe(), **result.describe()} for base, result in rows]
            for name, rows in controls.items()
        },
        "scores": [entry.describe() for entry in scored],
        "not_evaluated": absent,
        "how_to_read_these": (
            "Read every score against its own direction's shuffled_reference "
            "floor rather than against zero or against the other direction: "
            "that control scores wrong sentences in the right language, so a "
            "result near it has not been shown to translate. The two "
            "directions' chrF++ values are not comparable to each other, "
            "because their references are in different scripts. Scores marked "
            "PARTIAL are over a re-hashed subset and are not the split's score."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwritten: {args.out}")
    if absent:
        print(f"not evaluated: {', '.join(absent)}")
    return 0 if scored else 1


if __name__ == "__main__":
    raise SystemExit(main())
