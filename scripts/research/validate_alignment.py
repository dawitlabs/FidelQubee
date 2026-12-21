"""Fit the statistical aligner, diagnose every pair, and measure the diagnostics.

Three outputs, in the order that makes them interpretable:

1. **Negative controls first.** Fit IBM Model 1 on the training split, then score
   real pairs against seven kinds of deliberately wrong pair. Until that table
   exists, the per-pair scores in step 2 mean nothing.
2. **Per-pair diagnostics** for the whole corpus, with the concerns each pair
   raises and a quarantine recommendation.
3. **Quarantine candidates** written as a manifest of pair identifiers. Nothing
   is deleted and the corpus files are not modified.

The positives are reported twice, on the training split the model was fitted on
and on the held-out splits it never saw, because a separation measured only on
fitted data is the number most likely to flatter the method.

Usage::

    uv run python scripts/research/validate_alignment.py
    uv run python scripts/research/validate_alignment.py --control-sample 400 --iterations 3
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord, Split, read_jsonl
from fidelqubee.quality import controls, diagnostics
from fidelqubee.quality.ibm1 import DEFAULT_ITERATIONS, BidirectionalAligner

CORPUS = Path("data/processed/corpus.jsonl")
OUT = Path("artifacts/round03/alignment-validation.json")
QUARANTINE = Path("artifacts/round03/alignment-quarantine-candidates.json")
CONTROL_SAMPLE = 800
SEED = 20261207


def as_examples(records: Sequence[ParallelRecord]) -> list[controls.Example]:
    return [
        controls.Example(
            pair_id=r.pair_id,
            amharic=r.text(AMHARIC),
            oromo=r.text(OROMO),
            doc_id=r.doc_id,
        )
        for r in records
    ]


def run_controls(
    label: str,
    examples: Sequence[controls.Example],
    aligner: BidirectionalAligner,
    *,
    seed: int,
) -> dict[str, object]:
    """Score real pairs against every control kind and report AUC per kind."""
    positive = [aligner.score(e.amharic, e.oromo).symmetric for e in examples]
    rows: list[dict[str, object]] = []
    for kind, generate in controls.all_generators(seed=seed).items():
        candidates = generate(examples)
        if not candidates:
            rows.append(
                {
                    "negative_kind": kind,
                    "negatives": 0,
                    "note": "no candidate of this kind could be built from this sample",
                }
            )
            continue
        negative = [aligner.score(c.amharic, c.oromo).symmetric for c in candidates]
        rows.append(controls.separation(kind, positive, negative).describe())
    return {
        "positives_from": label,
        "positives": len(positive),
        "positive_median_score": round(statistics.median(positive), 4) if positive else None,
        "separation_by_negative_kind": rows,
    }


def report_corpus_diagnostics(
    records: Sequence[ParallelRecord], aligner: BidirectionalAligner
) -> tuple[
    diagnostics.CorpusContext,
    diagnostics.Thresholds,
    list[diagnostics.PairDiagnostics],
    dict[str, object],
]:
    """Build the corpus context, diagnose every pair, and print the concern tally."""
    print("\n== corpus diagnostics ==")
    context = diagnostics.CorpusContext.build(records)
    for key, value in context.describe().items():
        print(f"  {key}: {value}")
    thresholds = diagnostics.Thresholds()
    pair_diagnostics = diagnostics.diagnose(records, aligner, context, thresholds=thresholds)
    summary = diagnostics.summarize(pair_diagnostics)
    print(
        f"\n  {summary['pairs_with_at_least_one_concern']} of "
        f"{summary['pairs_diagnosed']} pairs raise at least one concern "
        f"({summary['fraction_flagged']})"
    )
    totals = summary["concern_totals"]
    assert isinstance(totals, dict)
    print("  concerns (these recommend quarantine):")
    for concern, count in totals.items():
        print(f"    {concern:<28} {count}")
    observed = summary["observation_totals"]
    assert isinstance(observed, dict)
    print("  observations (recorded, uncalibrated, never quarantine):")
    for observation, count in observed.items():
        print(f"    {observation:<28} {count}")
    return context, thresholds, pair_diagnostics, summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--control-sample", type=int, default=CONTROL_SAMPLE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--quarantine-out", type=Path, default=QUARANTINE)
    args = parser.parse_args(list(argv) if argv is not None else None)

    records = list(read_jsonl(args.corpus))
    train = [r for r in records if r.split is Split.TRAIN]
    held_out = [r for r in records if r.split is not Split.TRAIN]
    print(f"corpus {len(records)} pairs: train {len(train)}, held out {len(held_out)}")
    if not train:
        raise SystemExit("no training records: cannot fit the aligner")

    started = time.monotonic()
    aligner = BidirectionalAligner.train(
        [(r.text(AMHARIC), r.text(OROMO)) for r in train], iterations=args.iterations
    )
    fit_seconds = time.monotonic() - started
    forward = aligner.forward.perplexity_per_iteration
    print(
        f"fitted IBM Model 1 both directions on {len(train)} training pairs in {fit_seconds:.1f}s"
    )
    print(
        "  amharic->oromo perplexity: "
        + " ".join(f"{p:.1f}" for p in forward)
        + (
            "  (still falling: not converged)"
            if len(forward) > 1 and forward[-1] < forward[-2] * 0.98
            else "  (converged)"
        )
    )

    rng = random.Random(args.seed)
    train_sample = rng.sample(train, min(args.control_sample, len(train)))
    held_sample = rng.sample(held_out, min(args.control_sample, len(held_out)))

    print("\n== negative controls ==")
    control_reports = []
    for label, sample in (
        ("training split (the aligner was fitted on these)", train_sample),
        ("held-out splits (the aligner never saw these)", held_sample),
    ):
        if not sample:
            continue
        report = run_controls(label, as_examples(sample), aligner, seed=args.seed)
        control_reports.append(report)
        print(f"\n{label}: {report['positives']} positives")
        rows = report["separation_by_negative_kind"]
        assert isinstance(rows, list)
        for row in rows:
            if row.get("negatives") == 0:
                print(f"  {row['negative_kind']:<28} -- {row['note']}")
                continue
            print(
                f"  {row['negative_kind']:<28} auc={row['auc']:<7} "
                f"n={row['negatives']:<5} gap={row['median_gap']}"
            )

    context, thresholds, pair_diagnostics, summary = report_corpus_diagnostics(records, aligner)
    concern_totals = summary["concern_totals"]
    assert isinstance(concern_totals, dict)
    flagged = [d for d in pair_diagnostics if d.quarantine_recommended]
    worst = sorted(pair_diagnostics, key=lambda d: d.alignment.symmetric)[:25]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus": str(args.corpus),
        "pairs": len(records),
        "aligner": {
            "method": "IBM Model 1, expectation maximization, both directions",
            "fitted_on": "training split only",
            "training_pairs": len(train),
            "fit_seconds": round(fit_seconds, 1),
            "seed_independent": True,
            "model": aligner.describe(),
        },
        "interpretation": (
            "These scores rank pairs by lexical correspondence against the rest "
            "of this corpus. They are not measurements of semantic equivalence: "
            "the model is fitted on the same data it scores, so a systematic "
            "misalignment shared by the whole corpus is invisible to it, and no "
            "threshold here has been calibrated against a bilingual reviewer."
        ),
        "negative_controls": control_reports,
        "control_sample_size": args.control_sample,
        "seed": args.seed,
        "thresholds": thresholds.describe(),
        "corpus_context": context.describe(),
        "summary": summary,
        "lowest_scoring_pairs": [d.describe() for d in worst],
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    args.quarantine_out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "policy": (
                    "Candidates for review, not deletions. The corpus files are "
                    "unchanged. A pair leaves this list by being reviewed, not by "
                    "a threshold moving."
                ),
                "thresholds": thresholds.describe(),
                "candidates": len(flagged),
                "pair_ids": [d.pair_id for d in flagged],
                "by_concern": {
                    concern: [
                        d.pair_id for d in flagged if concern in {c.value for c in d.concerns}
                    ]
                    for concern in concern_totals
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwritten: {args.out}")
    print(f"written: {args.quarantine_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
