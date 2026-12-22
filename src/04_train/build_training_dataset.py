"""Build Round 06's immutable authorized training dataset and prove it is authorized.

Resolves the authorized corpus from source -- the corpus, the rights registry
and the recorded decisions -- rather than reading a previous round's artifact,
so the pair count in this round's report is re-derived and not inherited. Then
expands each authorized pair into both translation directions, partitions on
pair identifiers so no pair's reverse direction crosses the boundary, and runs
three gates over the result:

- every example's pair id is in the authorized manifest
- every authorized record's stored text is in the authorized manifest
- no training sentence appears in a reserved benchmark

The global governance gates are reported and **not** weakened: 11,251 records
remain permission-unresolved and that number is printed every time.

Usage::

    uv run python src/04_train/build_training_dataset.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import read_jsonl
from fidelqubee.governance import licensing, training_manifest
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.inference.session import PREPARATIONS
from fidelqubee.tokenization.pretrained import load_nllb
from fidelqubee.training.authorization import (
    assert_disjoint_from_benchmark,
    assert_examples_authorized,
)
from fidelqubee.training.config import ExperimentConfig
from fidelqubee.training.encoding import encode, truncation_report
from fidelqubee.training.examples import (
    build_examples,
    content_hash,
    dataset_counts,
    direction_counts,
    pair_ids,
    reverse_leakage,
    split_by_pair,
)

BLOCKED = 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument(
        "--extra",
        type=Path,
        action="append",
        default=[Path("data/processed/wikimedia-accepted.jsonl")],
    )
    parser.add_argument("--benchmarks", type=Path, default=Path("data/benchmarks/flores200.jsonl"))
    parser.add_argument(
        "--decisions", type=Path, default=Path("data/configs/rights-decisions.json")
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("artifacts/round06/training-dataset.json"))
    parser.add_argument(
        "--skip-encoding",
        action="store_true",
        help="skip the tokenizer pass, which is the only step needing the pinned artifacts",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    config = (
        ExperimentConfig.read(args.config)
        if args.config
        else ExperimentConfig(run_id="round06-nllb-lora-r8")
    )
    preparation = next(p for p in PREPARATIONS if p.name == config.preparation)

    decisions = licensing.parse_decisions(json.loads(args.decisions.read_text(encoding="utf-8")))
    records = list(read_jsonl(args.corpus))
    base_records = len(records)
    for extra in args.extra:
        records.extend(read_jsonl(extra))
    reserved = training_manifest.load_reserved_sentences(args.benchmarks)

    manifest = training_manifest.build(
        records,
        REGISTRY,
        reserved,
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        corpus_path=str(args.corpus),
        decisions=decisions,
    )
    authorized = {
        record.pair_id: record
        for record in records
        if record.pair_id in manifest.authorized_pair_id_set
    }
    print(f"corpus records: {manifest.corpus_records} ({base_records} from {args.corpus})")
    print(f"authorized pairs: {manifest.authorized_pairs}")
    print(f"authorized sentence sides: {manifest.authorized_sentences}")
    print(f"manifest content hash: {manifest.content_hash}")
    print(f"refusal totals: {manifest.refusal_totals()}")
    if len(authorized) != manifest.authorized_pairs:
        print(
            f"BLOCKED: {manifest.authorized_pairs} authorized pair ids but "
            f"{len(authorized)} records carry them"
        )
        return BLOCKED

    examples = build_examples(authorized.values(), preparation=preparation)
    train, development = split_by_pair(
        examples, development_fraction=config.development_fraction, seed=config.seed
    )

    leaked = reverse_leakage(train, development)
    if leaked:
        print(f"BLOCKED: {len(leaked)} pair id(s) on both sides of the split: {leaked[:5]}")
        return BLOCKED

    for name, portion in (("train", train), ("development", development)):
        assert_examples_authorized(
            portion, authorized, manifest, purpose=f"round06 {name} examples"
        )
        assert_disjoint_from_benchmark(portion, reserved, purpose=f"round06 {name} examples")
    print("training authorization gate: PASS (pair ids, stored text, benchmark disjointness)")

    print("\nstanding governance gates, unchanged by this script")
    for label, check in (
        ("academic-research", licensing.assert_training_rights),
        ("model-training", licensing.assert_model_training_rights),
    ):
        try:
            check(sorted({r.dataset for r in records}), REGISTRY, decisions)
            print(f"  {label} gate over every dataset present: PASS")
        except licensing.RightsError as error:
            print(f"  {label} gate over every dataset present: BLOCKED\n    {error}")

    truncation: dict[str, object] = {"skipped": True}
    if not args.skip_encoding:
        tokenizer, _ = load_nllb()
        encoded = encode(
            examples,
            tokenizer,
            max_source_tokens=config.max_source_tokens,
            max_target_tokens=config.max_target_tokens,
        )
        truncation = truncation_report(
            encoded,
            max_source_tokens=config.max_source_tokens,
            max_target_tokens=config.max_target_tokens,
        )
        print(
            f"\ntruncation at {config.max_source_tokens}/{config.max_target_tokens}: "
            f"{truncation['source_truncated']} source, {truncation['target_truncated']} target"
        )

    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "round": 6,
        "experiment_config_hash": config.content_hash(),
        "preparation": preparation.describe(),
        "target_preparation": (
            "strip_invisible and collapse_whitespace only; orthography preserved, because "
            "references are never normalized at scoring time"
        ),
        "manifest": manifest.describe(),
        "manifest_content_hash": manifest.content_hash,
        "authorized_pairs": manifest.authorized_pairs,
        "authorized_amharic_sentences": len(manifest.amharic),
        "authorized_oromo_sentences": len(manifest.oromo),
        "newly_eligible_wikimedia_pairs": sum(
            source.authorized_train_records
            for source in manifest.accounting
            if source.dataset == "opus_wikimedia"
        ),
        "excluded_by_licensing": manifest.refusal_totals()["training_permission_unresolved"],
        "excluded_by_held_out_split": manifest.refusal_totals()["held_out_split"],
        "excluded_by_reserved_benchmark": manifest.refusal_totals()["reserved_benchmark"],
        "directional_examples": {
            "total": len(examples),
            "by_direction": direction_counts(examples),
            "by_dataset": dataset_counts(examples),
            "content_hash": content_hash(examples),
            "one_pair_is_two_examples_not_two_pairs": True,
        },
        "splits": {
            name: {
                "pairs": len(pair_ids(portion)),
                "examples": len(portion),
                "by_direction": direction_counts(portion),
                "by_dataset": dataset_counts(portion),
                "content_hash": content_hash(portion),
                "pair_ids": sorted(pair_ids(portion)),
            }
            for name, portion in (("train", train), ("development", development))
        },
        "split_policy": {
            "unit": "pair",
            "development_fraction": config.development_fraction,
            "seed": config.seed,
            "reverse_direction_leakage": len(leaked),
            "why": (
                "Both directions of a pair are held out together. Splitting on examples "
                "would place a pair's forward direction in training and its exact reverse "
                "in development, where the development score measures memorization."
            ),
        },
        "truncation": truncation,
        "gates": {
            "pair_ids_authorized": True,
            "stored_text_authorized": True,
            "disjoint_from_reserved_benchmark": True,
            "reserved_sentences_checked_against": manifest.reserved_sentence_count,
        },
        "governance_unchanged": {
            "training_permission_unresolved_records": 11251,
            "measured_this_run": manifest.refusal_totals()["training_permission_unresolved"],
            "human_validation_annotations": 0,
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwritten: {args.out}")
    print(
        f"train {len(train)} examples over {len(pair_ids(train))} pairs; "
        f"development {len(development)} examples over {len(pair_ids(development))} pairs"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
