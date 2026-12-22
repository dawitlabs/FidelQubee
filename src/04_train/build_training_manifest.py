"""Resolve the explicitly authorized training-only corpus and write its manifest.

Counts every corpus record by dataset, split and resolved model-training
permission, admits only what all three allow, and hashes the admitted text so a
tokenizer artifact can be traced to the exact data it was fitted on.

Exits non-zero when the authorized corpus is too small to fit the custom
vocabularies Round 04 investigates, because that is a blocker on the round's
scope and should read as one. It does not exit non-zero for the governance
failure itself: that failure is expected, recorded, and must stay recorded.

Usage::

    uv run python src/04_train/build_training_manifest.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.governance import licensing, training_manifest
from fidelqubee.governance.licensing import UsageRight
from fidelqubee.governance.registry import REGISTRY


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    # Round 05's Wikimedia expansion writes its accepted records to a separate
    # file rather than into corpus.jsonl, so that admitting them is a recorded
    # decision at manifest-build time instead of an edit to the corpus release.
    # Every gate in build() runs over them identically.
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument(
        "--decisions", type=Path, default=Path("data/configs/rights-decisions.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round04/training-manifest.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    decisions = licensing.parse_decisions(json.loads(args.decisions.read_text(encoding="utf-8")))
    records = list(read_jsonl(args.corpus))
    base_records = len(records)
    for extra in args.extra:
        added = list(read_jsonl(extra))
        records.extend(added)
        print(f"extra records from {extra}: {len(added)}")
    reserved = training_manifest.load_reserved_sentences(args.benchmarks)

    manifest = training_manifest.build(
        records,
        REGISTRY,
        reserved,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        corpus_path=str(args.corpus),
        decisions=decisions,
    )

    print(f"corpus records: {manifest.corpus_records} ({base_records} from {args.corpus})")
    print(
        f"reserved benchmark sentences the exclusion runs against: "
        f"{manifest.reserved_sentence_count}"
    )
    print("\nby dataset, split and resolved training permission")
    for source in manifest.accounting:
        splits = " ".join(f"{k}={v}" for k, v in sorted(source.records_by_split.items()))
        print(
            f"  {source.dataset:16} training={source.training_permission.value:11} "
            f"authorized_train={source.authorized_train_records:6}  {splits}"
        )
        print(f"      bound_by: {source.bound_by}")
        for reason, count in sorted(source.refusals.items()):
            print(f"      refused {reason}: {count}")

    print(f"\nauthorized pairs:     {manifest.authorized_pairs}")
    print(
        f"authorized sentences: {manifest.authorized_sentences} "
        f"({len(manifest.amharic)} amh_Ethi + {len(manifest.oromo)} gaz_Latn)"
    )
    print(f"content hash:         {manifest.content_hash}")
    print(f"refusal totals:       {manifest.refusal_totals()}")

    print("\nstanding research gate (unchanged by this script)")
    try:
        licensing.assert_training_rights(sorted({r.dataset for r in records}), REGISTRY, decisions)
        print("  academic-research gate: PASS")
    except licensing.RightsError as error:
        print(f"  academic-research gate: BLOCKED\n    {error}")

    print("\nmodel-training gate over the datasets present in the corpus")
    try:
        licensing.assert_model_training_rights(
            sorted({r.dataset for r in records}), REGISTRY, decisions
        )
        print("  model-training gate: PASS")
    except licensing.RightsError as error:
        print(f"  model-training gate: BLOCKED\n    {error}")

    sufficient = manifest.sufficient_for_custom_vocabulary
    print(f"\nsufficient for custom vocabulary engineering: {sufficient}")

    payload = manifest.describe()
    payload["base_corpus_records"] = base_records
    payload["extra_record_files"] = [str(path) for path in args.extra]
    payload["authorized_pair_ids"] = list(manifest.pair_ids)
    payload["permission_axes"] = [right.value for right in UsageRight]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    return 0 if sufficient else 1


if __name__ == "__main__":
    raise SystemExit(main())
