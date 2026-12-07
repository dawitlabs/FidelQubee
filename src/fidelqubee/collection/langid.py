"""Language identification for the languages this corpus actually confuses.

**Why a Unicode script check is not enough.** Script separates Amharic from
Afaan Oromoo trivially, because one is Ethiopic and the other Latin. It cannot
separate Afaan Oromoo from **Somali** or **English**, which share the Latin
script, and it cannot separate Amharic from **Tigrinya**, which share Ethiopic.
Round 01 found non-Afaan-Oromoo targets (apparently Somali) among the
*highest-scoring* rows of the mined corpus, so these are the confusions that
actually occur in our data, not hypothetical ones.

**The approach.** A character n-gram multinomial Naive Bayes classifier, with a
script pre-filter that restricts candidates to languages written in the script
observed. Character n-grams are the standard approach for short-text language
identification and need no tokenizer, which matters because we have no reliable
tokenizer for either target language.

**Why not an off-the-shelf detector.** NLLB's LID model and GlotLID are both
fastText binaries of roughly a gigabyte. Investigated and recorded in
``docs/research/language-identification.md``: both are candidates, neither was
downloaded in this round, and the measured accuracy of this classifier is
reported there so the trade-off is visible rather than assumed. This classifier
is trained on **TICO-19**, which is CC0 and contains Amharic, Afaan Oromoo,
Somali, Tigrinya and English translations of the *same* source sentences, so the
training material is topic-matched across languages and the labels come from the
corpus rather than from us.

**What this module does not establish.** Accuracy against our own held-out
TICO-19 text is not accuracy on mined web text, and no claim here rests on
native-speaker judgement. Every verdict is a measurement of this classifier, not
a linguistic ruling. See ``docs/methodology/human-evaluation.md``.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from fidelqubee.collection.schema import LidResult

DETECTOR_NAME = "fidelqubee-charngram-nb"

AMHARIC = "amh"
OROMO = "gaz"
SOMALI = "som"
TIGRINYA = "tir"
ENGLISH = "eng"
UNKNOWN = "und"

ETHIOPIC_LANGUAGES = frozenset({AMHARIC, TIGRINYA})
LATIN_LANGUAGES = frozenset({OROMO, SOMALI, ENGLISH})

DEFAULT_ORDERS = (1, 2, 3)
MIN_CHARS_FOR_VERDICT = 3

SCRIPT_DOMINANCE_THRESHOLD = 0.9
"""Letter fraction above which a string counts as single-script."""

_ETHIOPIC_RANGES = ((0x1200, 0x137F), (0x1380, 0x139F), (0x2D80, 0x2DDF))
_WORD_BOUNDARY = "\u0001"
_NON_LETTER = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def is_ethiopic(char: str) -> bool:
    point = ord(char)
    return any(low <= point <= high for low, high in _ETHIOPIC_RANGES)


def is_latin_letter(char: str) -> bool:
    return char.isalpha() and "LATIN" in unicodedata.name(char, "")


@dataclass(frozen=True, slots=True)
class ScriptProfile:
    """How a string's letters are distributed across scripts.

    Counts only letters. Digits, punctuation and whitespace are reported
    separately so that a mostly-numeric string is not mistaken for a script
    judgement.
    """

    ethiopic: int
    latin: int
    other_letters: int
    digits: int
    non_letters: int

    @property
    def letters(self) -> int:
        return self.ethiopic + self.latin + self.other_letters

    @property
    def ethiopic_fraction(self) -> float:
        return self.ethiopic / self.letters if self.letters else 0.0

    @property
    def latin_fraction(self) -> float:
        return self.latin / self.letters if self.letters else 0.0

    @property
    def dominant_script(self) -> str:
        """``"Ethi"``, ``"Latn"``, ``"mixed"``, or ``"none"`` when no letters."""
        if not self.letters:
            return "none"
        if self.ethiopic_fraction >= SCRIPT_DOMINANCE_THRESHOLD:
            return "Ethi"
        if self.latin_fraction >= SCRIPT_DOMINANCE_THRESHOLD:
            return "Latn"
        return "mixed"


def script_profile(text: str) -> ScriptProfile:
    ethiopic = latin = other = digits = non_letters = 0
    for char in text:
        if char.isdigit():
            digits += 1
        elif char.isalpha():
            if is_ethiopic(char):
                ethiopic += 1
            elif is_latin_letter(char):
                latin += 1
            else:
                other += 1
        elif not char.isspace():
            non_letters += 1
    return ScriptProfile(ethiopic, latin, other, digits, non_letters)


def normalize_for_lid(text: str) -> str:
    """Casefold, strip punctuation and collapse whitespace, keeping letters.

    Punctuation is removed because it is near-identical across our Latin-script
    languages and dilutes the n-gram signal. Case is folded because capitalization
    is a convention, not a language feature.
    """
    stripped = _NON_LETTER.sub(" ", text)
    return _WHITESPACE.sub(" ", stripped).strip().casefold()


def character_ngrams(text: str, orders: Sequence[int]) -> Iterator[str]:
    """Yield padded character n-grams for each order.

    Words are padded with a boundary marker so that word-initial and word-final
    sequences are distinguishable, which carries much of the signal for
    morphologically suffixing languages such as Afaan Oromoo.
    """
    for word in text.split(" "):
        if not word:
            continue
        padded = _WORD_BOUNDARY + word + _WORD_BOUNDARY
        for order in orders:
            if order > len(padded):
                continue
            for index in range(len(padded) - order + 1):
                yield padded[index : index + order]


@dataclass(frozen=True, slots=True)
class LanguageModel:
    """Smoothed character n-gram log-probabilities for one language."""

    label: str
    log_prior: float
    log_probs: Mapping[str, float]
    log_unknown: float

    def log_likelihood(self, ngrams: Sequence[str]) -> float:
        return sum(self.log_probs.get(gram, self.log_unknown) for gram in ngrams)


class LanguageIdentifier:
    """Character n-gram Naive Bayes over a fixed set of languages.

    :param models: one :class:`LanguageModel` per language.
    :param orders: n-gram orders used during training. Must match at inference.
    :param min_chars: below this many letters, the verdict is ``und`` with zero
        confidence rather than a guess. Short-string behaviour is measured in
        ``docs/research/language-identification.md`` rather than assumed.
    """

    def __init__(
        self,
        models: Sequence[LanguageModel],
        *,
        orders: Sequence[int] = DEFAULT_ORDERS,
        min_chars: int = MIN_CHARS_FOR_VERDICT,
    ) -> None:
        if not models:
            raise ValueError("a language identifier needs at least one language model")
        self._models = {model.label: model for model in models}
        self._orders = tuple(orders)
        self._min_chars = min_chars

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(self._models)

    @property
    def orders(self) -> tuple[int, ...]:
        return self._orders

    @classmethod
    def train(
        cls,
        samples: Mapping[str, Sequence[str]],
        *,
        orders: Sequence[int] = DEFAULT_ORDERS,
        min_count: int = 2,
        smoothing: float = 0.5,
    ) -> Self:
        """Fit one model per language from labelled sentences.

        :param samples: language label to its training sentences.
        :param min_count: n-grams rarer than this within a language are dropped,
            which keeps the models small and removes typo noise.
        :param smoothing: additive (Lidstone) smoothing mass for unseen n-grams.
        """
        empty = [label for label, texts in samples.items() if not texts]
        if empty:
            raise ValueError(f"no training text for language(s): {sorted(empty)}")

        models: list[LanguageModel] = []
        total_sentences = sum(len(texts) for texts in samples.values())
        for label, texts in sorted(samples.items()):
            counts: Counter[str] = Counter()
            for text in texts:
                counts.update(character_ngrams(normalize_for_lid(text), orders))
            kept = {gram: n for gram, n in counts.items() if n >= min_count}
            if not kept:
                raise ValueError(
                    f"{label}: no n-gram survived min_count={min_count}; "
                    "the training text is too small"
                )
            vocabulary = len(kept)
            denominator = sum(kept.values()) + smoothing * (vocabulary + 1)
            models.append(
                LanguageModel(
                    label=label,
                    log_prior=math.log(len(texts) / total_sentences),
                    log_probs={
                        gram: math.log((n + smoothing) / denominator) for gram, n in kept.items()
                    },
                    log_unknown=math.log(smoothing / denominator),
                )
            )
        return cls(models, orders=orders)

    def _candidates(self, profile: ScriptProfile) -> tuple[str, ...]:
        """Restrict to languages plausible for the observed script."""
        script = profile.dominant_script
        if script == "Ethi":
            allowed = ETHIOPIC_LANGUAGES
        elif script == "Latn":
            allowed = LATIN_LANGUAGES
        else:
            return self.labels
        restricted = tuple(label for label in self.labels if label in allowed)
        return restricted or self.labels

    def scores(self, text: str) -> dict[str, float]:
        """Per-language average log-likelihood per n-gram.

        Averaging makes the scale comparable across sentence lengths, which is
        what lets one confidence threshold work for a 4-word and a 40-word
        sentence.
        """
        grams = list(character_ngrams(normalize_for_lid(text), self._orders))
        if not grams:
            return {}
        return {
            label: (model.log_prior + model.log_likelihood(grams)) / len(grams)
            for label, model in self._models.items()
        }

    def detect(self, text: str) -> LidResult:
        """Identify ``text``'s language with a calibrated confidence in [0, 1]."""
        profile = script_profile(text)
        if profile.letters < self._min_chars:
            return LidResult(UNKNOWN, 0.0, DETECTOR_NAME)

        all_scores = self.scores(text)
        if not all_scores:
            return LidResult(UNKNOWN, 0.0, DETECTOR_NAME)

        candidates = self._candidates(profile)
        scores = {label: all_scores[label] for label in candidates}
        best = max(scores, key=lambda label: scores[label])

        if len(scores) == 1:
            return LidResult(best, 1.0, DETECTOR_NAME)

        grams = max(1, len(list(character_ngrams(normalize_for_lid(text), self._orders))))
        total = 0.0
        for score in scores.values():
            total += math.exp(min(0.0, (score - scores[best]) * grams))
        return LidResult(best, 1.0 / total, DETECTOR_NAME)

    def to_json(self) -> dict[str, object]:
        return {
            "detector": DETECTOR_NAME,
            "orders": list(self._orders),
            "min_chars": self._min_chars,
            "models": [
                {
                    "label": model.label,
                    "log_prior": model.log_prior,
                    "log_unknown": model.log_unknown,
                    "log_probs": dict(model.log_probs),
                }
                for model in self._models.values()
            ],
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> Self:
        raw_models = data["models"]
        if not isinstance(raw_models, list):
            raise ValueError("'models' must be a list")
        models: list[LanguageModel] = []
        for entry in raw_models:
            if not isinstance(entry, Mapping):
                raise ValueError("each model must be an object")
            probs = entry["log_probs"]
            if not isinstance(probs, Mapping):
                raise ValueError("'log_probs' must be an object")
            models.append(
                LanguageModel(
                    label=str(entry["label"]),
                    log_prior=_as_float(entry["log_prior"]),
                    log_probs={str(k): _as_float(v) for k, v in probs.items()},
                    log_unknown=_as_float(entry["log_unknown"]),
                )
            )
        orders = data.get("orders", list(DEFAULT_ORDERS))
        if not isinstance(orders, list):
            raise ValueError("'orders' must be a list")
        min_chars = data.get("min_chars", MIN_CHARS_FOR_VERDICT)
        if not isinstance(min_chars, int):
            raise ValueError("'min_chars' must be an integer")
        return cls(
            models,
            orders=[_as_int(o) for o in orders],
            min_chars=min_chars,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: expected a JSON object")
        return cls.from_json(payload)


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"expected a number, got {value!r}")
    return float(value)


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected an integer n-gram order, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class ConfusionMatrix:
    """Counts of true label against predicted label, plus derived rates."""

    labels: tuple[str, ...]
    counts: Mapping[tuple[str, str], int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def correct(self) -> int:
        return sum(n for (true, pred), n in self.counts.items() if true == pred)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def recall(self, label: str) -> float:
        support = sum(n for (true, _), n in self.counts.items() if true == label)
        if not support:
            return 0.0
        return self.counts.get((label, label), 0) / support

    def precision(self, label: str) -> float:
        predicted = sum(n for (_, pred), n in self.counts.items() if pred == label)
        if not predicted:
            return 0.0
        return self.counts.get((label, label), 0) / predicted

    def confusions(self, minimum: int = 1) -> list[tuple[str, str, int]]:
        """Off-diagonal cells, largest first. The errors that actually happen."""
        wrong = [
            (true, pred, n)
            for (true, pred), n in self.counts.items()
            if true != pred and n >= minimum
        ]
        return sorted(wrong, key=lambda row: -row[2])


def evaluate(
    identifier: LanguageIdentifier, labelled: Mapping[str, Sequence[str]]
) -> ConfusionMatrix:
    """Score ``identifier`` against held-out labelled text."""
    counts: Counter[tuple[str, str]] = Counter()
    for true_label, texts in labelled.items():
        for text in texts:
            counts[(true_label, identifier.detect(text).label)] += 1
    labels = tuple(sorted({label for pair in counts for label in pair}))
    return ConfusionMatrix(labels=labels, counts=dict(counts))


def truncate_words(text: str, words: int) -> str:
    """First ``words`` whitespace-separated tokens, for length sensitivity tests."""
    return " ".join(text.split()[:words])
