"""Audit the reported 0.9985 language-identification accuracy.

Reproduces the number, then measures the four things that decide what it means:
how much of the fitting data reappears in the evaluation data, how much of both
is already inside the parallel corpus, what every confusion looks like against
its own denominator, and how the detector behaves on the inputs a mined corpus
actually contains (fragments and mixed-language strings).

Usage::

    uv run python scripts/research/audit_langid.py
    uv run python scripts/research/audit_langid.py --tico data/interim/tico19/tico19-testset
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.audit import langid_audit
from fidelqubee.collection.langid import (
    AMHARIC,
    DETECTOR_NAME,
    ENGLISH,
    OROMO,
    SOMALI,
    TIGRINYA,
    LanguageIdentifier,
    evaluate,
)
from fidelqubee.collection.loaders import read_tico_split
from fidelqubee.collection.schema import AMHARIC as SIDE_AMHARIC
from fidelqubee.collection.schema import OROMO as SIDE_OROMO
from fidelqubee.collection.schema import read_jsonl

TICO = Path("data/interim/tico19/tico19-testset")
MODEL = Path("artifacts/langid/langid-model.json")
CORPUS = Path("data/processed/corpus.jsonl")
OUT = Path("artifacts/round03/langid-audit.json")

MIXED_PAIRS = (
    (OROMO, SOMALI),
    (OROMO, ENGLISH),
    (AMHARIC, TIGRINYA),
    (AMHARIC, ENGLISH),
)


def load_splits(tico: Path) -> tuple[Mapping[str, list[str]], Mapping[str, list[str]]]:
    """TICO-19's official dev and test splits, by language label.

    Read through the library loader rather than by reimplementing the file
    layout here, and deliberately not through ``scripts/research/evaluate_langid.py``:
    that script is the Round 02 artifact whose output Phase A reproduces, and it
    stays untouched so that reproduction keeps meaning something.
    """
    return read_tico_split(tico, "dev"), read_tico_split(tico, "test")


def corpus_index(corpus: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Corpus sentences mapped to their split, raw sides and normalized sides apart.

    Both are built because the two answer different questions, and conflating
    them produced a false asymmetry the first time this audit ran.
    """
    raw: dict[str, str] = {}
    normalized: dict[str, str] = {}
    for record in read_jsonl(corpus):
        raw[" ".join(record.raw_am.split()).casefold()] = record.split.value
        raw[" ".join(record.raw_om.split()).casefold()] = record.split.value
        for side in (SIDE_AMHARIC, SIDE_OROMO):
            normalized[" ".join(record.text(side).split()).casefold()] = record.split.value
    return raw, normalized


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tico", type=Path, default=TICO)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(list(argv) if argv is not None else None)

    fitted, evaluated = load_splits(args.tico)
    identifier = LanguageIdentifier.load(args.model)
    print(f"detector {DETECTOR_NAME}, labels {list(identifier.labels)}")
    print(f"fitted on TICO-19 dev: { {k: len(v) for k, v in sorted(fitted.items())} }")
    print(f"measured on TICO-19 test: { {k: len(v) for k, v in sorted(evaluated.items())} }")

    matrix = evaluate(identifier, evaluated)
    scores = langid_audit.macro_f1(matrix)
    print(f"\nreproduced accuracy: {matrix.accuracy:.4f} ({matrix.correct}/{matrix.total})")
    print(f"macro F1: {scores['macro_f1']}")

    print("\n== confusion rates against the support of the true label ==")
    rates = langid_audit.confusion_rates(matrix)
    for rate in rates:
        print(
            f"  {rate.true_label} -> {rate.predicted_label:<4} "
            f"{rate.count:>3} of {rate.support} = {rate.rate:.5f}"
        )
    if not rates:
        print("  none")

    print("\n== overlap between the fitting and evaluation sets ==")
    overlaps = [
        langid_audit.overlap(label, fitted.get(label, []), texts)
        for label, texts in sorted(evaluated.items())
    ]
    for shared in overlaps:
        print(
            f"  {shared.label}: exact {shared.exact}/{shared.evaluated} "
            f"({shared.exact_rate:.5f}), near-duplicate {shared.near_duplicate} "
            f"({shared.near_duplicate_rate:.5f})"
        )

    print("\n== how much of each set is already in the parallel corpus ==")
    raw_index, normalized_index = corpus_index(args.corpus)
    reuse = [
        langid_audit.corpus_reuse(role, label, texts, raw_index, normalized_index)
        for role, group in (("fitted_on", fitted), ("measured_on", evaluated))
        for label, texts in sorted(group.items())
        if label in {AMHARIC, OROMO}
    ]
    for reused in reuse:
        print(
            f"  {reused.role} {reused.label}: {reused.in_corpus}/{reused.sentences} "
            f"({reused.rate:.4f}) by split {dict(sorted(reused.by_split.items()))}; "
            f"{reused.matching_normalized_side} unchanged by normalization"
        )

    print("\n== short text, the length a mined corpus is full of ==")
    short = langid_audit.short_text_behaviour(identifier, evaluated)
    print(f"  first 3 words: accuracy {short['accuracy']}, abstention {short['abstention_rate']}")
    per_language = short["per_language"]
    assert isinstance(per_language, dict)
    for label, stats in per_language.items():
        print(f"    {label}: recall {stats['recall']} abstention {stats['abstention_rate']}")

    print("\n== genuinely mixed-language strings ==")
    mixed = [
        langid_audit.mixed_language(
            identifier, f"{left}+{right}", evaluated.get(left, []), evaluated.get(right, [])
        )
        for left, right in MIXED_PAIRS
    ]
    for blend in mixed:
        print(
            f"  {blend.recipe:<14} abstained {blend.abstention_rate:.4f}, "
            f"verdicts {dict(sorted(blend.verdicts.items()))}"
        )

    print("\n== confidence calibration ==")
    calibrated = langid_audit.calibration(identifier, evaluated)
    print(f"  expected calibration error: {calibrated['expected_calibration_error']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "detector": DETECTOR_NAME,
                "labels": list(identifier.labels),
                "provenance": {
                    "fitting_corpus": "TICO-19, official dev split",
                    "evaluation_corpus": "TICO-19, official test split",
                    "label_source": (
                        "TICO-19's own per-language files. The labels are the corpus's, "
                        "not ours, and are as reliable as TICO-19's own translation "
                        "pipeline. No native speaker of either language has verified "
                        "any label in this evaluation."
                    ),
                    "human_verified_labels": False,
                    "domain": "public health prose, translated from one English source",
                    "fitting_sizes": {k: len(v) for k, v in sorted(fitted.items())},
                    "evaluation_sizes": {k: len(v) for k, v in sorted(evaluated.items())},
                },
                "reproduced": {
                    "accuracy": round(matrix.accuracy, 4),
                    "correct": matrix.correct,
                    "total": matrix.total,
                    **scores,
                },
                "confusion_matrix": langid_audit.full_matrix(matrix),
                "confusion_rates": [rate.describe() for rate in rates],
                "fit_evaluation_overlap": [shared.describe() for shared in overlaps],
                "corpus_reuse": [reused.describe() for reused in reuse],
                "short_text": short,
                "mixed_language": [blend.describe() for blend in mixed],
                "calibration": calibrated,
                "dialect_coverage": {
                    "label_used": "gaz",
                    "what_it_names": (
                        "gaz_Latn is West Central Oromo in the NLLB-200 and ISO 639-3 "
                        "sense, one member of the Oromo macrolanguage (ISO 639-3 orm), "
                        "alongside orc, gax, hae and others."
                    ),
                    "what_this_evaluation_can_support": (
                        "That the detector separates Oromo-macrolanguage text from "
                        "Amharic, Somali, Tigrinya and English on TICO-19 prose."
                    ),
                    "what_it_cannot_support": (
                        "Any claim about which Oromo variety a sentence is in. No "
                        "evaluation sentence carries a dialect label, TICO-19 does not "
                        "record one, and the classifier was never given one, so it "
                        "cannot recognise a dialect it was never shown. Round 02's "
                        "'Oromo dialect coverage unknown' therefore stands unchanged."
                    ),
                },
                "limits": [
                    "Accuracy is measured in-domain: one corpus, one subject, one "
                    "translation pipeline, all five languages rendered from the same "
                    "English source sentences.",
                    "The evaluation sentences are corpus records, so this measures "
                    "behaviour on text the classifier already gatekept, not on new "
                    "acquisitions.",
                    "No result here rests on native-speaker judgement; see "
                    "docs/methodology/human-evaluation.md.",
                ],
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
