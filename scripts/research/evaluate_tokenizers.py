"""Compare every available tokenizer on the authorized development holdout.

Five candidate kinds, measured on identical text under the one accounting policy
in :mod:`fidelqubee.tokenization.evaluation`: the pretrained NLLB-200 and
mBART-50 vocabularies, the custom BPE and Unigram vocabularies Phase E produced,
and NLLB-200 extended with the 2,000 commonest authorized words.

**The development set is 166 pairs held out of the authorized training corpus.**
Not the project test split, which is read once at the end of the project, and
not the authorized validation split, which holds three pairs. No tokenizer
compared here was fitted on any of these sentences; Phase E fitted on the other
653.

**Throughput is measured with repeats and a spread**, because a single timing on
a four-core laptop under load is not a measurement.

Usage::

    uv run python scripts/research/evaluate_tokenizers.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.tokenization import workbench
from fidelqubee.tokenization.evaluation import (
    Candidate,
    Throughput,
    aggregate,
    compare,
    embedding_cost,
    time_operation,
)
from fidelqubee.tokenization.requirements import evaluate_all, summarize

THROUGHPUT_REPEATS = 5


def _throughput(candidates: Sequence[Candidate], sentences: Sequence[str]) -> list[Throughput]:
    """Time tokenization and detokenization for each candidate, with repeats.

    A named function rather than lambdas inside the reporting loop: a lambda
    that captures the loop variable through a default argument is both a closure
    trap and, in strict mode, untypeable.
    """
    results: list[Throughput] = []
    for candidate in candidates:

        def encode(c: Candidate = candidate) -> object:
            return [c.ids(s) for s in sentences]

        encoded = [candidate.ids(s) for s in sentences]

        def decode(c: Candidate = candidate, rows: Sequence[Sequence[int]] = encoded) -> object:
            return [c.decode(ids) for ids in rows]

        tokenize = time_operation(
            candidate.name, "tokenize", encode, len(sentences), THROUGHPUT_REPEATS
        )
        detokenize = time_operation(
            candidate.name, "detokenize", decode, len(sentences), THROUGHPUT_REPEATS
        )
        results.extend((tokenize, detokenize))
        print(
            f"  {candidate.name:34} tokenize {tokenize.sentences_per_second:>9.1f}/s "
            f"(sd {tokenize.stdev_seconds:.4f}s)  "
            f"detokenize {detokenize.sentences_per_second:>9.1f}/s"
        )
    return results


def _report_requirements(candidates: Sequence[Candidate]) -> dict[str, object]:
    """Hold each distinct candidate against the twenty linguistic requirements."""
    reports: dict[str, object] = {}
    for candidate in candidates:
        if candidate.name in reports:
            continue
        report = summarize(evaluate_all(candidate))
        reports[candidate.name] = report
        print(
            f"  {candidate.name:34} passed={report['passed']:3} failed={report['failed']:2} "
            f"undecidable={report['undecidable_by_measurement']:2} "
            f"usable={report['usable']} blocking={report['blocking_failures']} "
            f"cost={report['cost_failures']}"
        )
    return reports


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=workbench.CORPUS)
    parser.add_argument("--tokenizers", type=Path, default=workbench.TOKENIZER_ROOT)
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/tokenizer-comparison.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    generated_at = datetime.now(UTC).isoformat(timespec="seconds")
    bench = workbench.load(generated_at=generated_at, corpus=args.corpus)
    by_language = workbench.candidates(bench, root=args.tokenizers)
    development = bench.development_by_language

    print(
        f"development holdout: {bench.development.authorized_pairs} pairs "
        f"({bench.development.authorized_sentences} sides), "
        f"hash {bench.development.content_hash[:16]}"
    )
    print(f"fitted on a disjoint {bench.fit.authorized_pairs} pairs\n")

    comparisons = []
    for language, sentences in development.items():
        print(f"{language}: {len(sentences)} sentences")
        print(
            f"  {'candidate':34}{'vocab':>8}{'tok/word':>10}{'tok/char':>10}"
            f"{'unk':>6}{'p95':>6}{'util':>8}{'round-trip':>12}"
        )
        for candidate in by_language[language]:
            result = compare(candidate, language, sentences)
            comparisons.append(result)
            print(
                f"  {result.candidate:34}{result.vocabulary_size:>8}"
                f"{result.tokens_per_word:>10.4f}{result.tokens_per_character:>10.4f}"
                f"{result.unknown_tokens:>6}{result.length_p95:>6}"
                f"{result.vocabulary_utilization:>8.4f}"
                f"{result.character_preserving_round_trip_rate:>12.4f}"
            )
        print()

    print("aggregate across both languages")
    totals = aggregate(comparisons)
    for name in sorted(totals):
        row = totals[name]
        if not isinstance(row, dict):
            continue
        print(
            f"  {name:34} tok/word={row['tokens_per_word']:.4f} "
            f"unk_rate={row['unknown_rate']:.8f} "
            f"worst_round_trip={row['worst_character_preserving_round_trip_rate']}"
        )

    print("\nembedding cost at 1024 dimensions, tied input and output")
    costs = {}
    for name in sorted(totals):
        row = totals[name]
        if not isinstance(row, dict):
            continue
        size = row["vocabulary_size"]
        if not isinstance(size, int):
            continue
        cost = embedding_cost(size)
        costs[name] = cost
        print(
            f"  {name:34} {cost['embedding_parameters_millions']:>8.2f}M params "
            f"{cost['float32_megabytes']:>9.2f} MB"
        )

    print("\nlinguistic requirements, measured on the id path")
    requirement_reports = _report_requirements(by_language[next(iter(development))])

    print(f"\nthroughput, {THROUGHPUT_REPEATS} repeats after a warm-up")
    language = next(iter(development))
    throughputs = _throughput(by_language[language], development[language])

    payload = {
        "generated_at": generated_at,
        "development_set": {
            "pairs": bench.development.authorized_pairs,
            "sentences": bench.development.authorized_sentences,
            "content_hash": bench.development.content_hash,
            "disjoint_from_fitting_portion": True,
            "why_not_the_validation_split": (
                "The authorized validation split holds three pairs. Three pairs "
                "cannot distinguish two tokenizers."
            ),
            "why_not_the_test_split": (
                "The test split selects nothing in this project. It is read once, "
                "after the model and the data variant are fixed."
            ),
        },
        "fitting_portion_content_hash": bench.fit.content_hash,
        "per_language": [c.describe() for c in comparisons],
        "aggregate": totals,
        "embedding_cost": costs,
        "linguistic_requirements": requirement_reports,
        "throughput": [t.describe() for t in throughputs],
        "tradeoff": {
            "statement": (
                "A smaller vocabulary buys embedding parameters and pays in "
                "sequence length. The exchange rate is measurable and the "
                "exchange is not free in either direction."
            ),
            "embedding_side": (
                "NLLB-200's 256,204 pieces cost 262.35 million tied parameters at "
                "1024 dimensions, 43% of a 615-million-parameter checkpoint. A "
                "4,000-piece vocabulary costs 4.1 million."
            ),
            "sequence_side": (
                "Transformer attention is quadratic in sequence length and the "
                "feed-forward blocks are linear in it, so a tokenizer with higher "
                "fertility costs more per step on every layer, for every example, "
                "for the whole run."
            ),
            "what_this_does_not_decide": (
                "Translation quality. No measurement in this file supports an "
                "inference about BLEU or chrF++, and a custom vocabulary fitted "
                "on 653 pairs discards the pretrained checkpoint's entire "
                "advantage, which is the only reason this project can attempt "
                "the task at all."
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
