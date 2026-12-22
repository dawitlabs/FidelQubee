"""Reproduce every Round 02 corpus claim from the artifacts on disk.

Reads nothing but the pipeline's outputs and the acquisition manifest, and
recomputes each reported number. A claim the artifacts do not support is
reported as ``contradicted``; a measurement Round 02 never reported is recorded
as ``unverifiable`` so that gaps are visible rather than absent.

The religious-domain share is deliberately computed per split as well as
corpus-wide, because Round 02 reported only the corpus-wide figure.

Usage::

    uv run python scripts/research/verify_round02.py
    uv run python scripts/research/verify_round02.py \\
        --out artifacts/round03/round02-verification.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.audit import reproduce
from fidelqubee.audit.checks import Verdict
from fidelqubee.collection.schema import Split


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--quarantine", type=Path, default=Path("data/processed/quarantine.jsonl"))
    parser.add_argument("--excluded", type=Path, default=Path("data/processed/excluded.jsonl"))
    parser.add_argument("--benchmark", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/acquisition-manifest.json"))
    parser.add_argument(
        "--claims", type=Path, default=Path("data/configs/round02-reported-claims.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round03/round02-verification.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    print("loading pipeline outputs")
    view = reproduce.load_view(
        corpus=args.corpus,
        quarantine=args.quarantine,
        excluded=args.excluded,
        benchmark=args.benchmark,
    )
    print(
        f"  corpus={len(view.corpus):,} quarantine={len(view.quarantined):,} "
        f"excluded={len(view.excluded):,} benchmark={len(view.benchmark):,}"
    )

    claims = reproduce.reported_claims(args.claims)
    report = reproduce.verify_counts(view, claims)
    print("\nreported claims")
    for check in report.checks:
        mark = {
            Verdict.REPRODUCED: "OK      ",
            Verdict.CONTRADICTED: "MISMATCH",
            Verdict.UNVERIFIABLE: "NEW     ",
        }[check.verdict]
        print(
            f"  {mark} {check.claim:34} expected={check.expected!s:>10} measured={check.measured}"
        )

    print("\nre-hashing acquired files")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    integrity = reproduce.verify_manifest_files(manifest)
    for file_check in integrity:
        print(f"  {file_check.status:22} {file_check.path}")

    print("\nbenchmark isolation")
    overlaps = [
        reproduce.overlap("flores200", view.corpus, view.benchmark),
        reproduce.overlap(
            "held_out_splits",
            view.split(Split.TRAIN),
            view.split(Split.VALIDATION) + view.split(Split.TEST),
        ),
    ]
    for report_item in overlaps:
        print(f"  {report_item.reserved:18} isolated={report_item.clean} {report_item.describe()}")

    domains = reproduce.distributions_by_split(list(view.corpus), field="domain")
    print("\ndomain distribution by split")
    for dist in domains:
        shares = ", ".join(
            f"{k} {100 * dist.fraction(k):.2f}%"
            for k in sorted(dist.counts, key=lambda x: -dist.counts[x])
        )
        print(f"  {dist.scope:11} n={dist.total:>6,}  {shares}")

    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": {
            "corpus": str(args.corpus),
            "quarantine": str(args.quarantine),
            "excluded": str(args.excluded),
            "benchmark": str(args.benchmark),
            "manifest": str(args.manifest),
            "claims": str(args.claims),
        },
        "reported_claim_verification": report.describe(),
        "file_integrity": [i.describe() for i in integrity],
        "split_counts": reproduce.split_counts(view.corpus),
        "dataset_split_matrix": reproduce.dataset_split_matrix(view.corpus),
        "domain_distribution_by_split": [d.describe() for d in domains],
        "license_distribution_by_split": [
            d.describe()
            for d in reproduce.distributions_by_split(list(view.corpus), field="license_id")
        ],
        "align_method_by_split": [
            d.describe()
            for d in reproduce.distributions_by_split(list(view.corpus), field="align_method")
        ],
        "source_acceptance": [s.describe() for s in reproduce.source_acceptance(view)],
        "provenance_completeness": reproduce.provenance_completeness(list(view.corpus)),
        "document_grouping": reproduce.grouping_summary(list(view.corpus)),
        "overlap_reports": [o.describe() for o in overlaps],
        "duplicate_rates_in_accepted_corpus": reproduce.duplicate_rates(list(view.corpus)),
        "repeated_sentence_sides": reproduce.repeated_sentence_sides(list(view.corpus)),
        "license_inventory_from_records": reproduce.license_inventory(list(view.corpus)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")

    contradicted = report.contradicted
    broken = [i for i in integrity if i.status not in ("verified", "no_checksum_recorded")]
    leaks = [o for o in overlaps if not o.clean]
    if contradicted or broken or leaks:
        print(
            f"\nFINDINGS: {len(contradicted)} contradicted claim(s), "
            f"{len(broken)} file integrity problem(s), {len(leaks)} leakage finding(s)"
        )
        return 1
    print("\nevery reported claim reproduced; every file verified; no leakage")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
