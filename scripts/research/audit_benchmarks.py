"""Audit how the reserved benchmarks were split, filtered and kept apart.

Four questions, in the order that makes the answers mean something:

1. Does the isolation hold? Re-measured at six strictness levels against the
   reserved FLORES-200 set and between the training and held-out splits.
2. Where did every official benchmark row go? Each one is tracked to our split
   or to the reason it was rejected, with filter losses, duplicate removals and
   unaccounted rows kept apart.
3. Why do the split proportions look the way they do? Reported as the grouping
   arithmetic rather than as a record count on its own.
4. What may each reserved set be used for? Printed from the policy in code, so
   the answer is dated and diffable rather than asserted in prose.

Usage::

    uv run python scripts/research/audit_benchmarks.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.audit import benchmarks, reproduce
from fidelqubee.collection.loaders import read_tico_split
from fidelqubee.collection.schema import ParallelRecord, Split, read_jsonl

TICO = Path("data/interim/tico19/tico19-testset")
OUT = Path("artifacts/round03/benchmark-audit.json")
TICO_DATASET = "tico19"


def load(path: Path) -> list[ParallelRecord]:
    return list(read_jsonl(path)) if path.exists() else []


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--quarantine", type=Path, default=Path("data/processed/quarantine.jsonl"))
    parser.add_argument("--excluded", type=Path, default=Path("data/processed/excluded.jsonl"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument("--tico", type=Path, default=TICO)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    view = reproduce.load_view(
        corpus=args.corpus,
        quarantine=args.quarantine,
        excluded=args.excluded,
        benchmark=args.benchmark,
    )
    accepted = list(view.corpus)
    rejected = [*view.quarantined, *view.excluded]
    print(
        f"corpus {len(accepted)}, quarantined {len(view.quarantined)}, "
        f"excluded {len(view.excluded)}, reserved benchmark {len(view.benchmark)}"
    )

    print("\n== isolation, re-measured ==")
    held_out = [r for r in accepted if r.split is not Split.TRAIN]
    train = [r for r in accepted if r.split is Split.TRAIN]
    isolation = [
        reproduce.overlap("flores200_reserved", accepted, view.benchmark),
        reproduce.overlap("our_held_out_splits", train, held_out),
    ]
    for isolation_report in isolation:
        print(f"  {isolation_report.reserved}: clean={isolation_report.clean}")
        for key, value in isolation_report.describe().items():
            if isinstance(value, int) and value:
                print(f"    {key}: {value}")

    print("\n== official TICO-19 rows, tracked to their destination ==")
    accounting = []
    for split in ("dev", "test"):
        sentences = read_tico_split(args.tico, split)["amh"]
        tracked = benchmarks.account_for_split(
            TICO_DATASET,
            split,
            sentences,
            [r for r in accepted if r.dataset == TICO_DATASET],
            [r for r in rejected if r.dataset == TICO_DATASET],
        )
        accounting.append(tracked)
        print(
            f"  official {split}: {tracked.official_rows} rows -> kept {tracked.kept} "
            f"{dict(sorted(tracked.kept_by_our_split.items()))}, lost {tracked.lost}"
        )
        for cause, count in sorted(tracked.lost_by_cause.items()):
            print(f"      {cause}: {count}")
        print(f"      flags behind the losses: {dict(sorted(tracked.lost_by_flag.items()))}")
        print(f"      fully accounted: {tracked.fully_accounted}")
        if tracked.leaked_into_our_test:
            print(
                f"      official {split} rows now in our test split: {tracked.leaked_into_our_test}"
            )

    print("\n== grouping arithmetic ==")
    arithmetic = [
        benchmarks.grouping_arithmetic(dataset, [r for r in accepted if r.dataset == dataset])
        for dataset in sorted({r.dataset for r in accepted})
    ]
    for group_stats in arithmetic:
        described = group_stats.describe()
        print(
            f"  {group_stats.dataset}: {group_stats.records} records in "
            f"{group_stats.groups} groups, largest {group_stats.largest_group} "
            f"({described['largest_group_share_of_dataset']} of the dataset)"
        )
        print(
            f"      groups by split {described['groups_by_split']}, "
            f"records by split {described['records_by_split']}, "
            f"straddling {group_stats.straddling_groups}"
        )

    print("\n== related neighbours the missing document metadata allows ==")
    exposures = [
        benchmarks.adjacency_exposure(dataset, [r for r in accepted if r.dataset == dataset])
        for dataset in sorted({r.dataset for r in accepted})
    ]
    for exposure in exposures:
        print(
            f"  {exposure.dataset}: {exposure.adjacent_pairs} adjacent line pairs, "
            f"{exposure.related_pairs} above {exposure.threshold} token overlap, "
            f"{exposure.straddling} straddling a split, "
            f"{exposure.train_to_held_out} train-to-held-out"
        )
        described_exposure = exposure.describe()["examples"]
        assert isinstance(described_exposure, list)
        for sample in described_exposure:
            print(f"      {sample}")

    print("\n== reserved-data policy ==")
    for policy in benchmarks.POLICY:
        allowed = [
            name
            for name, flag in (
                ("train-model", policy.may_train_translation_model),
                ("train-tokenizer", policy.may_train_tokenizer_vocabulary),
                ("model-selection", policy.may_be_used_for_model_selection),
            )
            if flag
        ]
        print(f"  {policy.reserved_set}: permitted uses {allowed or ['none']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "counts": {
            "corpus": len(accepted),
            "quarantined": len(view.quarantined),
            "excluded": len(view.excluded),
            "reserved_benchmark": len(view.benchmark),
        },
        "isolation": [item.describe() for item in isolation],
        "isolation_holds": all(item.clean for item in isolation),
        "official_split_accounting": [item.describe() for item in accounting],
        "every_official_row_accounted": all(item.fully_accounted for item in accounting),
        "grouping_arithmetic": [stats.describe() for stats in arithmetic],
        "adjacency_exposure": [exposure.describe() for exposure in exposures],
        "conservative_grouping": {
            "threshold": benchmarks.ADJACENCY_OVERLAP_THRESHOLD,
            "available_as": "fidelqubee.audit.benchmarks.conservative_group_ids",
            "applied": False,
            "why_not_yet": (
                "Applying it moves records between splits, so it belongs to a corpus "
                "rebuild under a new version identifier, not to an edit of the "
                "existing splits. Round 02's splits stay exactly as reported."
            ),
        },
        "reserved_data_policy": [policy.describe() for policy in benchmarks.POLICY],
        "pretrained_model_contamination": benchmarks.PRETRAINED_CONTAMINATION,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0 if payload["isolation_holds"] and payload["every_official_row_accounted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
