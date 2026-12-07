"""Audit the reported language-identification accuracy, including its circularity.

Round 02 reports 99.85% accuracy. The number reproduces, and on its own it is
misleading in three ways this module measures rather than argues about.

**It is measured in-domain.** The classifier is fitted on TICO-19's dev split
and measured on TICO-19's test split: the same corpus, the same translators, the
same public-health subject matter, and the same five languages translated from
one English source. Nothing in that setting resembles the mined web text where
the contamination of concern lives.

**It is measured on sentences the classifier itself screened.** Those TICO-19
rows are also corpus records. A classifier evaluated on text that is in the
corpus it gatekept cannot be said to generalise to new acquisitions, and the
overlap is quantified here per split instead of being left implicit.

**A rate needs the right denominator.** "One Somali sentence misread as Afaan
Oromoo" out of 10,500 evaluation sentences is a different claim from the same
error out of the 2,100 Somali sentences that could have produced it. This module
reports every confusion against the support of its true label.

It also records what the detector cannot distinguish at all: ``gaz`` is one
member of the Oromo macrolanguage, and no evaluation data here carries a dialect
label, so no dialect claim is supportable in either direction.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fidelqubee.collection.dedup import jaccard, shingles
from fidelqubee.collection.langid import ConfusionMatrix, LanguageIdentifier

NEAR_DUPLICATE_THRESHOLD = 0.85
SHORT_TEXT_WORDS = 3
_BLOCK_SHINGLES = 2


def _canonical(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True, slots=True)
class Overlap:
    """How much of the fitting data reappears in the evaluation data.

    :param exact: canonical-form matches, so whitespace and case cannot hide one.
    :param near_duplicate: character-shingle Jaccard at or above the threshold,
        which catches the paraphrase and partial-edit cases an exact check misses.

    An evaluation set sharing rows with the fitting set reports memorisation as
    accuracy, so this is the first thing to measure and the easiest to omit.
    """

    label: str
    fitted: int
    evaluated: int
    exact: int
    near_duplicate: int
    threshold: float

    @property
    def exact_rate(self) -> float:
        return self.exact / self.evaluated if self.evaluated else 0.0

    @property
    def near_duplicate_rate(self) -> float:
        return self.near_duplicate / self.evaluated if self.evaluated else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "label": self.label,
            "fitting_sentences": self.fitted,
            "evaluation_sentences": self.evaluated,
            "exact_matches": self.exact,
            "exact_rate": round(self.exact_rate, 5),
            "near_duplicates": self.near_duplicate,
            "near_duplicate_rate": round(self.near_duplicate_rate, 5),
            "near_duplicate_threshold": self.threshold,
        }


def overlap(
    label: str,
    fitted: Sequence[str],
    evaluated: Sequence[str],
    *,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> Overlap:
    """Exact and near-duplicate overlap of one language's fit and eval sets."""
    fitted_keys = {_canonical(text) for text in fitted}
    exact = sum(1 for text in evaluated if _canonical(text) in fitted_keys)

    signatures = [shingles(text) for text in fitted]
    buckets: dict[str, list[int]] = {}
    for index, signature in enumerate(signatures):
        for key in sorted(signature)[:_BLOCK_SHINGLES] or [""]:
            buckets.setdefault(key, []).append(index)

    near = 0
    for text in evaluated:
        if _canonical(text) in fitted_keys:
            continue
        signature = shingles(text)
        candidates = {
            index
            for key in sorted(signature)[:_BLOCK_SHINGLES] or [""]
            for index in buckets.get(key, ())
        }
        if any(jaccard(signature, signatures[index]) >= threshold for index in candidates):
            near += 1

    return Overlap(
        label=label,
        fitted=len(fitted),
        evaluated=len(evaluated),
        exact=exact,
        near_duplicate=near,
        threshold=threshold,
    )


@dataclass(frozen=True, slots=True)
class CorpusReuse:
    """How many evaluation sentences are also records in the parallel corpus.

    Reported per split, because the consequence differs: a fitting sentence in
    the training split means the classifier was fitted on data the model will
    train on, and an evaluation sentence in the test split means the reported
    accuracy was measured on the held-out set itself.

    **Matched against the raw side, with the normalized side reported beside
    it.** The question is whether a sentence is in the corpus, which is a fact
    about the acquired record, and the raw side is what was acquired. Matching
    the normalized side instead answers a different question and answers it
    misleadingly: on the first run of this audit, comparing raw TICO-19 strings
    against normalized corpus text returned 62% for Amharic and 28% for Afaan
    Oromoo, an asymmetry that looked like a finding about the corpus and was
    entirely an artifact of the two normalizers changing different proportions
    of their input. Against the raw side both are 97%.
    """

    role: str
    label: str
    sentences: int
    in_corpus: int
    matching_normalized_side: int
    by_split: Mapping[str, int]

    @property
    def rate(self) -> float:
        return self.in_corpus / self.sentences if self.sentences else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "role": self.role,
            "label": self.label,
            "sentences": self.sentences,
            "also_in_parallel_corpus": self.in_corpus,
            "rate": round(self.rate, 4),
            "unchanged_by_normalization": self.matching_normalized_side,
            "matched_on": "the raw acquired side, not the normalized side",
            "by_corpus_split": dict(sorted(self.by_split.items())),
        }


def corpus_reuse(
    role: str,
    label: str,
    sentences: Sequence[str],
    raw_sides: Mapping[str, str],
    normalized_sides: Mapping[str, str],
) -> CorpusReuse:
    """Match sentences against the corpus by canonical form of the raw side.

    :param raw_sides: canonical raw sentence to the split it appears in.
    :param normalized_sides: the same for normalized sides, counted separately
        so the gap between the two is visible rather than confounding the
        overlap figure.
    """
    counts: dict[str, int] = {}
    hits = 0
    unchanged = 0
    for text in sentences:
        key = _canonical(text)
        split = raw_sides.get(key)
        if key in normalized_sides:
            unchanged += 1
        if split is None:
            continue
        hits += 1
        counts[split] = counts.get(split, 0) + 1
    return CorpusReuse(
        role=role,
        label=label,
        sentences=len(sentences),
        in_corpus=hits,
        matching_normalized_side=unchanged,
        by_split=counts,
    )


@dataclass(frozen=True, slots=True)
class ConfusionRate:
    """One confusion, with the support of its true label as the denominator."""

    true_label: str
    predicted_label: str
    count: int
    support: int

    @property
    def rate(self) -> float:
        return self.count / self.support if self.support else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "true": self.true_label,
            "predicted": self.predicted_label,
            "count": self.count,
            "support_of_true_label": self.support,
            "rate_against_true_label": round(self.rate, 5),
        }


def confusion_rates(matrix: ConfusionMatrix) -> list[ConfusionRate]:
    """Every off-diagonal cell, each divided by the support it came from."""
    support: dict[str, int] = {}
    for (true, _), count in matrix.counts.items():
        support[true] = support.get(true, 0) + count
    rates = [
        ConfusionRate(true, predicted, count, support.get(true, 0))
        for (true, predicted), count in matrix.counts.items()
        if true != predicted and count
    ]
    return sorted(rates, key=lambda row: -row.rate)


def full_matrix(matrix: ConfusionMatrix, *, include_abstention: str = "und") -> dict[str, object]:
    """The complete matrix as rows of true label to predicted counts.

    Abstention is a column like any other. Folding it into "wrong" would hide
    the one failure mode that is safe, which is the classifier declining to
    guess, and that distinction decides whether a filtering gate is too strict
    or actually mislabelling.
    """
    predicted_labels = sorted({pred for _, pred in matrix.counts})
    rows: dict[str, dict[str, int]] = {}
    for (true, pred), count in matrix.counts.items():
        rows.setdefault(true, {})[pred] = count
    return {
        "predicted_labels": predicted_labels,
        "abstention_label": include_abstention,
        "rows": {
            true: {label: rows.get(true, {}).get(label, 0) for label in predicted_labels}
            for true in sorted(rows)
        },
    }


def macro_f1(matrix: ConfusionMatrix) -> dict[str, object]:
    """Unweighted mean F1 over the true labels.

    Macro rather than micro because the languages are equally sized here by
    construction, so micro accuracy and macro F1 should agree, and a gap between
    them would mean the evaluation set is not as balanced as it is documented
    to be.
    """
    scores: dict[str, float] = {}
    for label in matrix.labels:
        precision, recall = matrix.precision(label), matrix.recall(label)
        scores[label] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "per_language_f1": {label: round(score, 4) for label, score in sorted(scores.items())},
        "macro_f1": round(statistics.fmean(scores.values()), 4) if scores else 0.0,
        "micro_accuracy": round(matrix.accuracy, 4),
    }


@dataclass(frozen=True, slots=True)
class MixedLanguageResult:
    """What the detector does with a sentence that is genuinely two languages.

    Mined corpora contain these, and a detector that confidently names one
    language for a half-and-half sentence is worse than one that abstains,
    because the confident answer passes a filtering gate.
    """

    recipe: str
    total: int
    verdicts: Mapping[str, int]
    abstentions: int
    median_confidence: float

    @property
    def abstention_rate(self) -> float:
        return self.abstentions / self.total if self.total else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "recipe": self.recipe,
            "sentences": self.total,
            "verdicts": dict(sorted(self.verdicts.items())),
            "abstentions": self.abstentions,
            "abstention_rate": round(self.abstention_rate, 4),
            "median_confidence_when_it_answered": round(self.median_confidence, 4),
        }


def mixed_language(
    identifier: LanguageIdentifier,
    recipe: str,
    left: Sequence[str],
    right: Sequence[str],
    *,
    abstention: str = "und",
) -> MixedLanguageResult:
    """Concatenate one language's sentence with another's and classify the result."""
    verdicts: dict[str, int] = {}
    confidences: list[float] = []
    abstained = 0
    for first, second in zip(left, right, strict=False):
        result = identifier.detect(f"{first} {second}")
        verdicts[result.label] = verdicts.get(result.label, 0) + 1
        if result.label == abstention:
            abstained += 1
        else:
            confidences.append(result.confidence)
    return MixedLanguageResult(
        recipe=recipe,
        total=sum(verdicts.values()),
        verdicts=verdicts,
        abstentions=abstained,
        median_confidence=statistics.median(confidences) if confidences else 0.0,
    )


def calibration(
    identifier: LanguageIdentifier, labelled: Mapping[str, Sequence[str]], *, buckets: int = 10
) -> dict[str, object]:
    """Expected calibration error, plus the per-bucket table it comes from.

    A detector whose confidence does not track its accuracy cannot be used to
    set a filtering threshold, which is exactly what this corpus uses it for.
    """
    rows: list[tuple[float, bool]] = []
    for label, texts in labelled.items():
        for text in texts:
            result = identifier.detect(text)
            rows.append((result.confidence, result.label == label))
    if not rows:
        return {"expected_calibration_error": None, "buckets": []}

    table: list[dict[str, object]] = []
    error = 0.0
    for index in range(buckets):
        low, high = index / buckets, (index + 1) / buckets
        chunk = [
            (confidence, correct)
            for confidence, correct in rows
            if (low < confidence <= high) or (index == 0 and confidence == 0.0)
        ]
        if not chunk:
            continue
        accuracy = sum(1 for _, correct in chunk if correct) / len(chunk)
        mean_confidence = statistics.fmean(confidence for confidence, _ in chunk)
        error += len(chunk) / len(rows) * abs(accuracy - mean_confidence)
        table.append(
            {
                "confidence_range": f"({low:.1f}, {high:.1f}]",
                "n": len(chunk),
                "mean_confidence": round(mean_confidence, 4),
                "accuracy": round(accuracy, 4),
                "gap": round(accuracy - mean_confidence, 4),
            }
        )
    return {
        "expected_calibration_error": round(error, 5),
        "samples": len(rows),
        "buckets": table,
    }


def short_text_behaviour(
    identifier: LanguageIdentifier,
    labelled: Mapping[str, Sequence[str]],
    *,
    max_words: int = SHORT_TEXT_WORDS,
) -> dict[str, object]:
    """Accuracy and abstention on the first ``max_words`` words of each sentence.

    Separated from the length sweep because this is the length that matters: a
    mined corpus is full of fragments, and a gate that is accurate on prose and
    blind on fragments will pass exactly the records worth rejecting.
    """
    correct = 0
    total = 0
    abstained = 0
    per_language: dict[str, dict[str, int]] = {}
    for label, texts in labelled.items():
        stats = per_language.setdefault(label, {"n": 0, "correct": 0, "abstained": 0})
        for text in texts:
            words = text.split()[:max_words]
            if not words:
                continue
            result = identifier.detect(" ".join(words))
            total += 1
            stats["n"] += 1
            if result.label == label:
                correct += 1
                stats["correct"] += 1
            elif result.label == "und":
                abstained += 1
                stats["abstained"] += 1
    return {
        "max_words": max_words,
        "total": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "abstention_rate": round(abstained / total, 4) if total else 0.0,
        "per_language": {
            label: {
                "n": stats["n"],
                "recall": round(stats["correct"] / stats["n"], 4) if stats["n"] else 0.0,
                "abstention_rate": (
                    round(stats["abstained"] / stats["n"], 4) if stats["n"] else 0.0
                ),
            }
            for label, stats in sorted(per_language.items())
        },
    }
