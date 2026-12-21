"""Produce a reproducible stratified worksheet for bilingual human review.

The worksheet's judgement columns are empty by design. Nothing in this repository
contains a human judgement about translation quality, and none will until a
bilingual reviewer fills one in. See ``docs/methodology/human-evaluation.md``.

Usage::

    uv run python scripts/research/review_sample.py --size 120
    uv run python scripts/research/review_sample.py --size 60 --include-quarantine
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.sampling import (
    REVIEW_COLUMNS,
    stratified_sample,
    write_worksheet,
)
from fidelqubee.collection.schema import read_jsonl

DEFAULT_SEED = "fidelqubee-review-round-02"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--quarantine", type=Path, default=Path("data/processed/quarantine.jsonl"))
    parser.add_argument("--size", type=int, default=120)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument(
        "--include-quarantine",
        action="store_true",
        help="also sample quarantined records, so filter precision can be judged",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/review"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.corpus.exists():
        print(f"no corpus at {args.corpus}")
        return 1

    sources = [read_jsonl(args.corpus)]
    if args.include_quarantine and args.quarantine.exists():
        sources.append(read_jsonl(args.quarantine))
    records = list(itertools.chain.from_iterable(sources))
    print(f"{len(records):,} records available for sampling")

    sample, plan = stratified_sample(records, size=args.size, seed=args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    worksheet = args.out / "review-worksheet.tsv"
    written = write_worksheet(sample, worksheet)

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "corpus": str(args.corpus),
        "included_quarantine": bool(args.include_quarantine),
        "rows": written,
        "columns": list(REVIEW_COLUMNS),
        "sample_plan": plan.describe(),
        "status": (
            "AWAITING HUMAN REVIEW. No judgement column is populated. No "
            "native-speaker validation has been performed for this project."
        ),
        "reproducibility": (
            f"Re-running with --seed {args.seed} and the same corpus file "
            "reproduces these rows exactly; selection is a hash of the seed and "
            "each pair_id, not a random draw."
        ),
    }
    (args.out / "review-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\nselected {plan.selected} rows across {len(plan.per_stratum)} strata")
    for key, count in sorted(plan.per_stratum.items()):
        print(f"  {key:52} {count:>4} of {plan.available[key]:>6}")
    print(f"\nworksheet: {worksheet}")
    print(f"manifest:  {args.out / 'review-manifest.json'}")
    print("\njudgement columns are EMPTY and must be filled by a bilingual reviewer")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
