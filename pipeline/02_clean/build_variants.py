"""Build the four candidate corpus variants and write their manifests.

Variants are selections of pair identifiers with sampling weights, resolved
against the one accepted corpus. Nothing is copied or duplicated, and no variant
is chosen here: choosing one on test results would make the test split a
training signal.

Usage::

    uv run python pipeline/02_clean/build_variants.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import ParallelRecord, read_jsonl
from fidelqubee.corpus import variants

CORPUS = Path("data/processed/corpus.jsonl")
QUARANTINE = Path("artifacts/round03/alignment-quarantine-candidates.json")
OUT_DIR = Path("artifacts/round03/variants")


def load_quarantined(path: Path) -> list[str]:
    """Pair identifiers the Phase D diagnostics recommended quarantining."""
    if not path.exists():
        print(f"  no quarantine file at {path}; variant C will equal variant A")
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [str(pair_id) for pair_id in payload["pair_ids"]]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--quarantine", type=Path, default=QUARANTINE)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    records: list[ParallelRecord] = list(read_jsonl(args.corpus))
    quarantined = load_quarantined(args.quarantine)
    print(f"{len(records)} pairs, {len(quarantined)} quarantine candidate(s)")

    built = variants.build_all(records, quarantined)
    args.out.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    for variant in built:
        described = variant.describe()
        summaries.append(described)
        manifest_path = args.out / f"{variant.name}.jsonl"
        with manifest_path.open("w", encoding="utf-8") as handle:
            for entry in variant.manifest():
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

        print(f"\n== {variant.name} ==")
        print(f"  {variant.rationale}")
        print(
            f"  unique pairs {described['unique_pairs']}, "
            f"train {described['unique_train_pairs']}, "
            f"effective train exposure {described['effective_train_exposure']} "
            f"({described['exposure_to_unique_ratio']}x)"
        )
        print(f"  splits {described['split_counts']}")
        if variant.excluded_pairs:
            print(f"  excluded {variant.excluded_pairs}: {variant.exclusion_reason}")
        for exposure in variant.domain_exposure():
            print(
                f"    {exposure.domain:<16} {exposure.unique_pairs:>6} pairs "
                f"({exposure.unique_share:>6.2%} of text)  exposure "
                f"{exposure.effective_exposure:>9.1f} ({exposure.exposure_share:>6.2%}) "
                f"at mean weight {exposure.mean_weight:.2f}"
            )
        viability = "viable" if variant.viable_for_training else "NOT VIABLE"
        print(f"  {viability}: {variant.viability_note}")
        print(f"  manifest: {manifest_path}")

    integrity = variants.shared_identifier_check(built)
    one_corpus = integrity["all_variants_are_views_of_one_corpus"]
    print("\n== shared-identifier check ==")
    print(f"  all variants are views of one corpus: {one_corpus}")
    print(f"  base pairs: {integrity['base_pairs']}")

    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "corpus": str(args.corpus),
                "pairs": len(records),
                "quarantine_candidates": len(quarantined),
                "temperature": variants.TEMPERATURE,
                "max_weight": variants.MAX_WEIGHT,
                "variants": summaries,
                "shared_identifier_check": integrity,
                "selection_policy": variants.selection_policy(),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"written: {summary_path}")
    return 0 if integrity["all_variants_are_views_of_one_corpus"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
