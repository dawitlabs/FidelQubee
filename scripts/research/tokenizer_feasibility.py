"""Measure NLLB-200's and mBART-50's tokenizers on our training data.

Measured on the **training split only**. Test and benchmark data are never read
here, so these numbers stay usable as a pre-training diagnostic.

Usage::

    uv run python scripts/research/tokenizer_feasibility.py
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord, Split, read_jsonl
from fidelqubee.tokenization import feasibility

POSITION_LIMIT = 1024
"""Maximum encoder positions for both NLLB-200 and mBART-50."""

MODELS = {
    "nllb-200-distilled-600M": "nllb200",
    "mbart-large-50": "mbart50",
}


def training_records(corpus: Path) -> list[ParallelRecord]:
    return [r for r in read_jsonl(corpus) if r.split is Split.TRAIN]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/processed/corpus.jsonl"))
    parser.add_argument("--tokenizers", type=Path, default=Path("data/raw/tokenizers"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/tokenizer"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    records = training_records(args.corpus)
    if not records:
        print(f"no training records in {args.corpus}")
        return 1

    amharic = [r.text(AMHARIC) for r in records]
    oromo = [r.text(OROMO) for r in records]
    print(f"measuring on {len(records):,} TRAINING records only")
    print(f"  Amharic sentences: {len(amharic):,}")
    print(f"  Oromo sentences:   {len(oromo):,}\n")

    report: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "measured_on": {
            "corpus": str(args.corpus),
            "split": "train",
            "records": len(records),
        },
        "models": [],
        "caveats": [
            "Tokenizer coverage does NOT prove translation feasibility. NLLB "
            "scores BLEU 1.31 to 4.53 on this pair (Mamo & Nigatu 2026) while "
            "representing both languages in its vocabulary. Coverage is "
            "necessary, never sufficient.",
            "Fertility is measured against whitespace-delimited words. Neither "
            "language has a validated tokenizer, so 'word' here means "
            "'whitespace token', not a morphological unit.",
            "Measured on religious and public-health text, the only domains the "
            "acquired corpus covers. Fertility on other domains is unmeasured.",
        ],
    }
    model_reports: list[dict[str, object]] = []

    for name, folder in MODELS.items():
        model_dir = args.tokenizers / folder
        spm_path = model_dir / "sentencepiece.bpe.model"
        if not spm_path.exists():
            print(f"{name}: NOT AVAILABLE at {spm_path}, skipping")
            continue

        processor, info = feasibility.load(name, spm_path)
        am_stats = feasibility.measure(processor, AMHARIC, amharic)
        om_stats = feasibility.measure(processor, OROMO, oromo)
        tokens = feasibility.language_tokens(
            name,
            {
                "tokenizer_config.json": model_dir / "tokenizer_config.json",
                "special_tokens_map.json": model_dir / "special_tokens_map.json",
            },
        )

        print(f"===== {name} =====")
        print(f"  sentencepiece vocabulary: {info.vocabulary_size:,}")
        print(
            f"  declared language codes: {tokens.declared_codes}  "
            f"amharic={list(tokens.amharic_codes)}  oromo={list(tokens.oromo_codes)}"
        )
        print(f"  supports both natively: {tokens.supports_both}")
        for stats in (am_stats, om_stats):
            print(
                f"  {stats.language}: tokens/word={stats.tokens_per_word:.3f}  "
                f"unk_rate={stats.unknown_rate:.6f}  "
                f"char_cov={stats.character_coverage:.6f}  "
                f"single_piece_words={stats.single_piece_word_rate:.3f}"
            )
            print(
                f"           seq_len mean={stats.tokens_per_sentence_mean:.1f} "
                f"median={stats.tokens_per_sentence_median:.1f} "
                f"p95={stats.tokens_per_sentence_p95} "
                f"max={stats.tokens_per_sentence_max}  "
                f"round_trip exact={stats.exact_round_trip_rate:.4f} "
                f"normalized={stats.normalized_round_trip_rate:.4f}"
            )
        ratio = (
            round(om_stats.tokens_per_word / am_stats.tokens_per_word, 4)
            if am_stats.tokens_per_word
            else None
        )
        print(f"  oromo/amharic fertility ratio: {ratio}\n")

        model_reports.append(
            {
                "tokenizer": info.describe(),
                "language_tokens": tokens.describe(),
                "amharic": am_stats.describe(),
                "oromo": om_stats.describe(),
                "oromo_over_amharic_fertility_ratio": ratio,
                "sequence_length_budget": _budget(am_stats, om_stats),
            }
        )

    report["models"] = model_reports
    report["amharic_character_categories"] = feasibility.script_character_inventory(amharic[:2000])
    report["oromo_character_categories"] = feasibility.script_character_inventory(oromo[:2000])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokenizer-feasibility.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out / 'tokenizer-feasibility.json'}")
    return 0


def _budget(
    amharic: feasibility.FragmentationStats, oromo: feasibility.FragmentationStats
) -> dict[str, object]:
    """How our sequences sit against the 1024-position limit of both models."""
    worst = max(amharic.tokens_per_sentence_max, oromo.tokens_per_sentence_max)
    return {
        "model_position_limit": POSITION_LIMIT,
        "longest_measured_sequence": worst,
        "fits_without_truncation": worst <= POSITION_LIMIT,
        "p95_amharic": amharic.tokens_per_sentence_p95,
        "p95_oromo": oromo.tokens_per_sentence_p95,
    }


if __name__ == "__main__":
    raise SystemExit(main())
