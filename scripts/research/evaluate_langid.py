"""Train the language identifier on TICO-19 and measure what it actually does.

TICO-19 is used because it is CC0, human-translated, and contains Amharic,
Afaan Oromoo, Somali, Tigrinya and English translations of the **same** source
sentences. Topic is therefore held constant across languages, so the classifier
learns language rather than subject matter, and the labels come from the corpus
rather than from us.

**Split discipline.** The classifier is fitted on TICO-19's official **dev**
split and measured on its official **test** split. The test split is never used
for fitting. This is LID fitting, not machine-translation training; TICO-19's
test split remains unused as MT data, and the use of its dev split for LID is
recorded here and in the round report.

**Scope limits, stated rather than implied.** Accuracy measured on TICO-19 is
accuracy on clean human-translated public-health prose. It is not a measurement
on mined web text, which is where the contamination we care about lives. No
result here involves native-speaker judgement; see
``docs/methodology/human-evaluation.md``.

Usage::

    uv run python scripts/research/evaluate_langid.py \
        --tico data/interim/tico19/tico19-testset \
        --out artifacts/langid
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from fidelqubee.collection.langid import (
    AMHARIC,
    ENGLISH,
    OROMO,
    SOMALI,
    TIGRINYA,
    ConfusionMatrix,
    LanguageIdentifier,
    evaluate,
    script_profile,
    truncate_words,
)

TICO_LANGUAGE_CODES: Mapping[str, str] = {
    AMHARIC: "am",
    OROMO: "om",
    SOMALI: "so",
    TIGRINYA: "ti",
}

TRUNCATION_LENGTHS = (1, 2, 3, 5, 10, 20)


@dataclass(frozen=True, slots=True)
class LabelledSet:
    """Sentences per language label, from one TICO-19 split."""

    split: str
    texts: Mapping[str, list[str]]

    def sizes(self) -> dict[str, int]:
        return {label: len(rows) for label, rows in sorted(self.texts.items())}


def read_target_column(path: Path) -> list[str]:
    """The ``targetString`` column of a TICO-19 TSV, in file order."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "targetString" not in reader.fieldnames:
            raise SystemExit(f"{path}: no targetString column; found {reader.fieldnames}")
        return [row["targetString"].strip() for row in reader if row["targetString"].strip()]


def read_source_column(path: Path) -> list[str]:
    """The ``sourceString`` column, which is English for every TICO-19 pair."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None or "sourceString" not in reader.fieldnames:
            raise SystemExit(f"{path}: no sourceString column")
        return [row["sourceString"].strip() for row in reader if row["sourceString"].strip()]


def load_split(tico_root: Path, split: str) -> LabelledSet:
    texts: dict[str, list[str]] = {}
    for label, code in TICO_LANGUAGE_CODES.items():
        path = tico_root / split / f"{split}.en-{code}.tsv"
        if not path.exists():
            raise SystemExit(f"missing TICO-19 file: {path}")
        texts[label] = read_target_column(path)
    english_path = tico_root / split / f"{split}.en-{TICO_LANGUAGE_CODES[AMHARIC]}.tsv"
    texts[ENGLISH] = read_source_column(english_path)
    return LabelledSet(split=split, texts=texts)


def matrix_report(matrix: ConfusionMatrix) -> dict[str, object]:
    return {
        "total": matrix.total,
        "correct": matrix.correct,
        "accuracy": round(matrix.accuracy, 4),
        "per_language": {
            label: {
                "precision": round(matrix.precision(label), 4),
                "recall": round(matrix.recall(label), 4),
            }
            for label in matrix.labels
        },
        "top_confusions": [
            {"true": true, "predicted": predicted, "count": count}
            for true, predicted, count in matrix.confusions()[:10]
        ],
    }


def truncation_report(
    identifier: LanguageIdentifier, held_out: LabelledSet
) -> list[dict[str, object]]:
    """Accuracy as a function of sentence length, measured by truncation.

    Short strings are where every n-gram classifier degrades, and mined corpora
    contain many of them, so this is the number that predicts real-world
    behaviour better than full-sentence accuracy does.
    """
    rows: list[dict[str, object]] = []
    for words in TRUNCATION_LENGTHS:
        truncated = {
            label: [t for t in (truncate_words(x, words) for x in texts) if t]
            for label, texts in held_out.texts.items()
        }
        matrix = evaluate(identifier, truncated)
        rows.append(
            {
                "max_words": words,
                "total": matrix.total,
                "accuracy": round(matrix.accuracy, 4),
                "oromo_recall": round(matrix.recall(OROMO), 4),
                "amharic_recall": round(matrix.recall(AMHARIC), 4),
                "top_confusions": [
                    {"true": t, "predicted": p, "count": c} for t, p, c in matrix.confusions()[:3]
                ],
            }
        )
    rows.append(
        {
            "max_words": "full",
            "total": evaluate(identifier, held_out.texts).total,
            "accuracy": round(evaluate(identifier, held_out.texts).accuracy, 4),
            "oromo_recall": round(evaluate(identifier, held_out.texts).recall(OROMO), 4),
            "amharic_recall": round(evaluate(identifier, held_out.texts).recall(AMHARIC), 4),
            "top_confusions": [],
        }
    )
    return rows


def script_only_baseline(held_out: LabelledSet) -> dict[str, object]:
    """What a Unicode script check alone would achieve.

    The negative control for this whole module. A script check cannot separate
    Afaan Oromoo from Somali or English, nor Amharic from Tigrinya, so its
    accuracy ceiling on a five-way task is low by construction. Measuring it
    makes the claim 'script checks are insufficient' a number rather than an
    assertion.
    """
    correct = 0
    total = 0
    for label, texts in held_out.texts.items():
        expected = "Ethi" if label in {AMHARIC, TIGRINYA} else "Latn"
        for text in texts:
            total += 1
            if script_profile(text).dominant_script == expected:
                correct += 1
    return {
        "task": "script detection only, 2-way Ethiopic vs Latin",
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "note": (
            "This is the accuracy of deciding SCRIPT, not LANGUAGE. It cannot "
            "distinguish Afaan Oromoo from Somali or English, nor Amharic from "
            "Tigrinya, which are exactly the confusions present in mined data. "
            "A perfect score here would still leave the five-way language task "
            "unsolved."
        ),
    }


def confidence_report(identifier: LanguageIdentifier, held_out: LabelledSet) -> dict[str, object]:
    """Does low confidence actually predict error? A threshold is useless if not."""
    buckets: dict[str, dict[str, int]] = {}
    for label, texts in held_out.texts.items():
        for text in texts:
            verdict = identifier.detect(text)
            key = f"{int(verdict.confidence * 10) / 10:.1f}"
            entry = buckets.setdefault(key, {"n": 0, "correct": 0})
            entry["n"] += 1
            if verdict.label == label:
                entry["correct"] += 1
    return {
        bucket: {
            "n": data["n"],
            "accuracy": round(data["correct"] / data["n"], 4) if data["n"] else 0.0,
        }
        for bucket, data in sorted(buckets.items())
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tico", type=Path, default=Path("data/interim/tico19/tico19-testset"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/langid"))
    args = parser.parse_args(list(argv) if argv is not None else None)

    train = load_split(args.tico, "dev")
    test = load_split(args.tico, "test")
    print(f"fitted on TICO-19 dev:  {train.sizes()}")
    print(f"measured on TICO-19 test: {test.sizes()}")

    identifier = LanguageIdentifier.train(train.texts)
    matrix = evaluate(identifier, test.texts)
    length_rows = truncation_report(identifier, test)

    report: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "detector": identifier.to_json()["detector"],
        "orders": list(identifier.orders),
        "languages": list(identifier.labels),
        "fitted_on": {"corpus": "tico19", "split": "dev", "sizes": train.sizes()},
        "measured_on": {"corpus": "tico19", "split": "test", "sizes": test.sizes()},
        "full_sentence": matrix_report(matrix),
        "by_sentence_length": length_rows,
        "script_only_baseline": script_only_baseline(test),
        "accuracy_by_confidence_bucket": confidence_report(identifier, test),
        "limitations": [
            "Measured on clean human-translated public-health prose, not on "
            "mined web text, which is where the contamination of concern lives.",
            "TICO-19 labels Oromo as the macrolanguage 'om'. Whether it is the "
            "West Central Oromo that NLLB's gaz_Latn targets is NOT established "
            "by this measurement and needs native-speaker judgement.",
            "No native-speaker validation has been performed. No label here is a "
            "linguistic ruling; each is this classifier's output.",
            "Somali and Tigrinya are included because they are the observed "
            "contaminants. Other languages may appear in mined data and would be "
            "forced into one of these five labels.",
        ],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    identifier.save(args.out / "langid-model.json")
    (args.out / "langid-evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\nfull-sentence accuracy: {matrix.accuracy:.4f} over {matrix.total} sentences")
    for label in matrix.labels:
        print(
            f"  {label}  precision={matrix.precision(label):.4f}  recall={matrix.recall(label):.4f}"
        )
    confusions = matrix.confusions()
    print(f"\ntop confusions ({len(confusions)} distinct):")
    for true, predicted, count in confusions[:8]:
        print(f"  {true} -> {predicted}: {count}")
    baseline = script_only_baseline(test)
    print(f"\nscript-only 2-way accuracy: {baseline['accuracy']}")
    print("\nby sentence length:")
    for row in length_rows:
        print(
            f"  <= {row['max_words']!s:>4} words  acc={row['accuracy']}  "
            f"om_recall={row['oromo_recall']}"
        )
    print(f"\nwrote {args.out}/langid-model.json and langid-evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
