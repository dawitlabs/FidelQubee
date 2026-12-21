"""Measure each normalization profile against the real corpus.

Runs the raw text of all 14,236 accepted pairs through three profiles and
reports, per profile and per language: the character inventory and vocabulary
before and after, how many sentences change, which characters leave or enter the
inventory, the largest frequency shifts, and the collisions where distinct raw
sentences stop being distinct.

The corpus is not rewritten. This measures what each profile would do, so the
choice can be made from numbers; applying a different profile means rebuilding
the corpus under a new version identifier.

Usage::

    uv run python scripts/research/normalization_study.py
    uv run python scripts/research/normalization_study.py --profile conservative
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import ParallelRecord, read_jsonl
from fidelqubee.normalization import study

CORPUS = Path("data/processed/corpus.jsonl")
OUT = Path("artifacts/round03/normalization-study.json")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--profile", action="append", metavar="NAME")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    records: list[ParallelRecord] = list(read_jsonl(args.corpus))
    amharic_raw = [record.raw_am for record in records]
    oromo_raw = [record.raw_om for record in records]
    pairs = [(record.raw_am, record.raw_om) for record in records]
    print(f"{len(records)} pairs read from {args.corpus}")

    chosen = study.profiles()
    if args.profile:
        names = set(args.profile)
        unknown = names - {profile.name for profile in chosen}
        if unknown:
            raise SystemExit(f"unknown profile(s): {sorted(unknown)}")
        chosen = tuple(profile for profile in chosen if profile.name in names)

    results: list[dict[str, object]] = []
    for profile in chosen:
        print(f"\n=== profile: {profile.name} ===")
        print(f"  claim: {profile.claim}")
        print(f"  lossy steps: {list(profile.lossy_steps) or ['none']}")

        sides = [
            study.study_side(
                "amh_Ethi", profile.name, amharic_raw, profile.amharic, script="ethiopic"
            ),
            study.study_side("gaz_Latn", profile.name, oromo_raw, profile.oromo, script="latin"),
        ]
        for side in sides:
            print(
                f"  {side.language}: changed {side.changed_sentences} "
                f"({side.changed_fraction:.2%}), "
                f"characters {side.before.distinct_characters} -> "
                f"{side.after.distinct_characters}, "
                f"vocabulary {side.before.distinct_tokens} -> {side.after.distinct_tokens} "
                f"(-{side.vocabulary_reduction})"
            )
            print(
                f"      collisions: {len(side.collisions)} group(s) covering "
                f"{side.colliding_sentences} distinct raw sentence(s)"
            )
            print(
                f"      unexpected characters: "
                f"{side.before.unexpected_total} -> {side.after.unexpected_total}"
            )
            for collision in side.collisions[:2]:
                print(f"      e.g. {collision.variants} variants of: {collision.normalized[:70]}")

        collapsed = study.pair_collisions(pairs, profile.amharic, profile.oromo)
        print(
            f"  pair-level collisions: {len(collapsed)} group(s) covering "
            f"{sum(len(c.raw_pairs) for c in collapsed)} distinct raw pair(s)"
        )

        results.append(
            {
                "profile": profile.describe(),
                "sides": [side.describe() for side in sides],
                "pair_collisions": {
                    "groups": len(collapsed),
                    "distinct_raw_pairs_affected": sum(len(c.raw_pairs) for c in collapsed),
                    "examples": [c.describe() for c in collapsed[:5]],
                    "consequence": (
                        "Deduplication was performed on raw text, so a pair collision "
                        "means two records that were distinct training examples become "
                        "the same example after normalization."
                    ),
                },
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "corpus": str(args.corpus),
                "pairs": len(records),
                "measured_on": "the raw acquired text of every accepted pair",
                "corpus_rewritten": False,
                "stemming": (
                    "None, in either language. Amharic is root-and-pattern and Afaan "
                    "Oromoo is agglutinative, and no validated segmenter for either is "
                    "available here, so affix stripping would be an unevidenced "
                    "linguistic claim. Morphology is left to subword tokenization."
                ),
                "profiles": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwritten: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
