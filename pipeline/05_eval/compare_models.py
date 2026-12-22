#!/usr/bin/env python3
"""Compare the pretrained checkpoint against an adapted one, paired, on identical examples.

Reads two existing prediction files, aligns both to the same benchmark by
example identifier, and reports the difference with a paired bootstrap interval
and a two-sided approximate randomization p-value. **The two independently
computed marginal intervals are not the test**, and this script says so in its
own payload: Round 05's baseline chrF++ interval on ``amh_Ethi->gaz_Latn`` spans
27.33 to 32.88 over 40 examples, wide enough to contain a system that beats the
baseline on nearly every sentence.

It also runs the mechanical error inventory over both systems side by side --
wrong target language, source copying, repetition, phrase cycling, digit
changes, truncation, length-ratio flags -- reusing
``pipeline/05_eval/error_inventory.py`` so the detectors are the same objects Round 05
validated, and emits a blinded reviewer worksheet in which the two systems'
outputs appear in a seed-shuffled order with the key written to a separate file.

**No output here is called a correct translation.** The mechanical classes are
properties of strings. The ``human_confirmed`` class is empty, because this
project still has no bilingual reviewer, and the emptiness is reported.

Usage::

    uv run python pipeline/05_eval/compare_models.py \\
        --baseline artifacts/round05/predictions/\\
devtest.amh_Ethi-gaz_Latn.conservative.beam2.jsonl \\
        --candidate artifacts/round06/predictions/<...>.jsonl \\
        --direction amh_Ethi->gaz_Latn --split devtest --limit 40
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from error_inventory import inspect as inspect_prediction

from fidelqubee.evaluation import comparison, metrics
from fidelqubee.evaluation.runner import (
    BenchmarkError,
    align,
    existing_predictions,
    load_benchmark,
    subset,
)
from fidelqubee.inference.session import AMH_TO_GAZ, GAZ_TO_AMH

BENCHMARK = Path("data/benchmarks/flores200.jsonl")
BLOCKED = 1
METRICS = ("chrF++", "BLEU", "chrF")


def _inventory(benchmark: object, predictions: dict[str, dict[str, object]]) -> dict[str, object]:
    findings = [
        finding
        for example in benchmark.examples  # type: ignore[attr-defined]
        if example.example_id in predictions
        for finding in inspect_prediction(example, predictions[example.example_id])
    ]
    counts: dict[str, dict[str, int]] = {}
    for finding in findings:
        bucket = counts.setdefault(finding.evidence_class, {})
        bucket[finding.category] = bucket.get(finding.category, 0) + 1
    return {
        "findings": len(findings),
        "by_evidence_class": counts,
        "examples_with_a_mechanical_finding": len(
            {f.example_id for f in findings if f.evidence_class == "mechanical"}
        ),
        "human_confirmed": 0,
        "human_confirmed_note": (
            "no bilingual reviewer has annotated anything. This class is empty by fact, "
            "not by the detectors finding nothing."
        ),
    }


def main(  # noqa: PLR0915 - one comparison, written in the order it has to
    # happen: load, intersect, align, test, inventory, blind, write.
    argv: Sequence[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK)
    parser.add_argument("--split", default="devtest", choices=("dev", "devtest"))
    parser.add_argument(
        "--direction", default=AMH_TO_GAZ.name, choices=(AMH_TO_GAZ.name, GAZ_TO_AMH.name)
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=metrics.DEFAULT_RESAMPLES)
    parser.add_argument("--trials", type=int, default=comparison.DEFAULT_TRIALS)
    parser.add_argument("--seed", type=int, default=metrics.DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=Path("artifacts/round06"))
    parser.add_argument("--label-baseline", default="pretrained")
    parser.add_argument("--label-candidate", default="adapted")
    args = parser.parse_args(list(argv) if argv is not None else None)

    direction = AMH_TO_GAZ if args.direction == AMH_TO_GAZ.name else GAZ_TO_AMH
    try:
        benchmark = load_benchmark(
            args.benchmark,
            direction=direction,
            split=args.split,
            limit=args.limit,
            offset=args.offset,
        )
    except BenchmarkError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return BLOCKED

    baseline_predictions = existing_predictions(args.baseline)
    candidate_predictions = existing_predictions(args.candidate)
    if not baseline_predictions or not candidate_predictions:
        print(
            f"blocked: {len(baseline_predictions)} baseline and "
            f"{len(candidate_predictions)} candidate predictions"
        )
        return BLOCKED

    shared = sorted(set(baseline_predictions) & set(candidate_predictions))
    only_baseline = sorted(set(baseline_predictions) - set(candidate_predictions))
    only_candidate = sorted(set(candidate_predictions) - set(baseline_predictions))
    if not shared:
        print("blocked: the two prediction files share no example identifier")
        return BLOCKED

    # Both files are restricted to the shared ids *before* alignment. align()
    # rightly rejects a prediction with no example in the benchmark it is given,
    # so handing it a whole file that holds ids outside the intersection would
    # end the run before the ids present in only one file could be reported.
    try:
        scored = subset(benchmark, {key: baseline_predictions[key] for key in shared})
    except BenchmarkError:
        print(
            f"blocked: none of the {len(shared)} shared example ids is in this benchmark view "
            f"({args.split}, offset {args.offset}, limit {args.limit})"
        )
        return BLOCKED
    # The ids actually compared: shared by both files *and* inside the view.
    compared = [example.example_id for example in scored.examples]
    baseline_hypotheses, references = align(
        scored, {key: baseline_predictions[key] for key in compared}
    )
    candidate_hypotheses, candidate_references = align(
        scored, {key: candidate_predictions[key] for key in compared}
    )
    if references != candidate_references:
        print("blocked: the two alignments produced different references")
        return BLOCKED

    tested = [
        comparison.compare(
            baseline_hypotheses,
            candidate_hypotheses,
            references,
            metric_name=name,
            resamples=args.resamples,
            trials=args.trials,
            seed=args.seed,
        )
        for name in METRICS
    ]
    differences = [result.describe() for result in tested]
    marginal = {
        label: metrics.score(
            hypotheses,
            references,
            direction=direction.name,
            benchmark=scored.name,
            split=scored.split,
        ).describe()
        for label, hypotheses in (
            (args.label_baseline, baseline_hypotheses),
            (args.label_candidate, candidate_hypotheses),
        )
    }

    rows: list[dict[str, object]] = []
    key: list[dict[str, str]] = []
    shuffler = random.Random(args.seed)
    for index, example in enumerate(scored.examples):
        systems = [
            (args.label_baseline, str(baseline_predictions[example.example_id].get("output", ""))),
            (
                args.label_candidate,
                str(candidate_predictions[example.example_id].get("output", "")),
            ),
        ]
        shuffler.shuffle(systems)
        assignment = f"{scored.split}-{direction.name}-{index:04d}"
        rows.append(
            {
                "assignment_id": assignment,
                "direction": example.direction_name,
                "source": example.source,
                "candidate_A": systems[0][1],
                "candidate_B": systems[1][1],
                "which_is_better_A_B_equal": None,
                "adequacy_A_1_to_5": None,
                "adequacy_B_1_to_5": None,
                "fluency_A_1_to_5": None,
                "fluency_B_1_to_5": None,
                "error_category": None,
                "notes": None,
            }
        )
        key.append({"assignment_id": assignment, "A": systems[0][0], "B": systems[1][0]})

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"comparison.{direction.source}-{direction.target}.{scored.split}"
    worksheet = args.out / f"{stem}.worksheet.tsv"
    columns = list(rows[0])
    worksheet.write_text(
        "\t".join(columns)
        + "\n"
        + "".join(
            "\t".join("" if row[c] is None else str(row[c]).replace("\t", " ") for c in columns)
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    key_path = args.out / f"{stem}.worksheet-key.json"
    key_path.write_text(json.dumps(key, indent=2) + "\n", encoding="utf-8")

    payload: dict[str, object] = {
        "compared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "direction": direction.name,
        "benchmark": scored.describe(),
        "coverage": {
            "examples_compared": len(compared),
            "examples_in_split": len(
                load_benchmark(args.benchmark, direction=direction, split=args.split).examples
            ),
            "examples_in_this_benchmark_view": len(benchmark.examples),
            "limit": args.limit,
            "offset": args.offset,
            "complete": len(compared) == len(benchmark.examples),
            "status": "complete" if len(compared) == len(benchmark.examples) else "PARTIAL",
            "selection_procedure": (
                "the first N example ids of the official split in sorted order, which is the "
                "subset Round 05 scored; the two systems are compared on exactly the ids "
                "present in both prediction files and inside this view"
            ),
            "example_ids": compared,
            "only_in_baseline": only_baseline,
            "only_in_candidate": only_candidate,
        },
        "systems": {
            args.label_baseline: str(args.baseline),
            args.label_candidate: str(args.candidate),
        },
        "marginal_scores": marginal,
        "paired_differences": differences,
        "how_to_read_this": (
            "The paired differences are the result. The marginal scores are reported because "
            "they are the numbers people expect, and their confidence intervals must not be "
            "used to judge whether the two systems differ."
        ),
        "error_inventory": {
            args.label_baseline: _inventory(scored, baseline_predictions),
            args.label_candidate: _inventory(scored, candidate_predictions),
        },
        "blinded_worksheet": {
            "path": str(worksheet),
            "key": str(key_path),
            "rows": len(rows),
            "presentation_order": f"shuffled per row with seed {args.seed}",
            "annotations_collected": 0,
            "note": (
                "The owner is responsible for recruiting bilingual reviewers. No AI-generated "
                "annotation may be entered here or reported as human evaluation."
            ),
        },
    }
    out = args.out / f"{stem}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"direction: {direction.name}  examples compared: {len(compared)}")
    for result in tested:
        print(
            f"  {result.metric:7} {args.label_baseline} {result.baseline_score:8.4f} -> "
            f"{args.label_candidate} {result.candidate_score:8.4f}  "
            f"diff {result.difference:+8.4f} "
            f"[{result.low:+.4f}, {result.high:+.4f}] p={result.p_value}"
        )
    print(f"written: {out}")
    print(f"worksheet: {worksheet} ({len(rows)} rows, key in {key_path.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
