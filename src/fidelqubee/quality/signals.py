"""Per-pair surface signals that a misalignment tends to disturb.

Each function here measures one property that a correct translation pair should
share and a mismatched one usually does not. They are deliberately separate:
combining them into one number first would hide which property failed, and the
properties fail for different reasons.

**Every signal is a heuristic over surface form.** A failing signal is a reason
to look at a pair, never a verdict on it. Where a signal rests on a claim about
Amharic or Afaan Oromoo grammar, the grammatical claim and the pattern used to
detect it are labelled separately: the grammar is standard and cited, the
detection is a substring match and is not.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

ASCII_DIGITS = re.compile(r"\d+")

ETHIOPIC_NUMERALS = "".join(chr(cp) for cp in range(0x1369, 0x137D))
"""Geʽez numerals ፩ to ፼ (U+1369 to U+137C).

Amharic text writes numbers either in these or in ASCII digits, so a numeral
check that looks only at ASCII digits silently passes a pair whose Amharic side
spells the number in Geʽez and whose Oromo side gets it wrong.
"""

_ETHIOPIC_NUMERAL_VALUES = {
    **{chr(0x1369 + i): i + 1 for i in range(9)},
    **{chr(0x1372 + i): (i + 1) * 10 for i in range(9)},
    chr(0x137B): 100,
    chr(0x137C): 10_000,
}

_LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9'\-]{2,}")
_TERMINAL_AMHARIC = (
    chr(0x1362),  # ። Ethiopic full stop
    chr(0x1367),  # ፧ Ethiopic question mark
    chr(0x1368),  # ፨ Ethiopic paragraph separator
    "?",
    "!",
    ".",
)
_TERMINAL_OROMO = (".", "?", "!", ":")
_QUESTION_MARKS = ("?", chr(0x1367))

# Amharic negation. The morphology is standard: main-clause negation is marked
# by a prefixed al-/ay- together with a suffixed -m, the negative copula is
# aydelem and the negative existential is yelem (Leslau, Reference Grammar of
# Amharic, 1995). The surface patterns below are a substring heuristic over that
# morphology and are not themselves a grammatical analysis: a-prefixed forms
# overlap with non-negative words, so a hit is a candidate.
AMHARIC_NEGATION_PREFIXES: tuple[str, ...] = (
    "አል",  # al-, main-clause perfective negation
    "አይ",  # ay-, main-clause imperfective negation
)
AMHARIC_NEGATION_SUFFIX = "ም"  # -m, the companion suffix of the prefixes above
AMHARIC_NEGATION_WORDS: tuple[str, ...] = (
    "አይደለም",  # is not, negative copula
    "የለም",  # there is not, negative existential
    "አልሆነም",  # did not become
)

# Afaan Oromoo negation. Preverbal hin with a verb-final -u, the negative copula
# miti, and hin qabu for "does not have" are standard descriptions of Oromo
# negation (Owens, A Grammar of Harar Oromo, 1985; Griefenow-Mewis, A
# Grammatical Sketch of Written Oromo, 2001). Detection is again a token match.
OROMO_NEGATION_TOKENS: tuple[str, ...] = (
    "hin",
    "miti",
    "mitii",
    "hinqabu",
    "hinqabne",
    "dhabe",
    "lakki",
)


@dataclass(frozen=True, slots=True)
class LengthSignal:
    """Character and token ratios, with the corpus as the reference.

    A ratio alone says nothing: Afaan Oromoo is systematically longer than
    Amharic, measured at a median of 1.25 Oromo tokens per Amharic token across the
    14,236-pair corpus, with a median absolute deviation of 0.179. What matters
    is the distance from that norm, so the ratio is reported together with a
    robust z-score against the corpus median and median absolute deviation.
    Median and MAD rather than mean and standard deviation, because the outliers
    this signal exists to find would otherwise inflate the scale that is meant
    to detect them.
    """

    character_ratio: float
    token_ratio: float
    token_ratio_z: float

    def describe(self) -> dict[str, float]:
        return {
            "character_ratio": round(self.character_ratio, 4),
            "token_ratio": round(self.token_ratio, 4),
            "token_ratio_robust_z": round(self.token_ratio_z, 4),
        }


@dataclass(frozen=True, slots=True)
class LengthReference:
    """The corpus-level location and scale a length z-score is measured against."""

    median_token_ratio: float
    median_absolute_deviation: float
    pairs: int

    @classmethod
    def of(cls, pairs: Sequence[tuple[str, str]]) -> LengthReference:
        ratios = [
            len(om.split()) / len(am.split()) for am, om in pairs if am.split() and om.split()
        ]
        if not ratios:
            return cls(median_token_ratio=1.0, median_absolute_deviation=1.0, pairs=0)
        median = statistics.median(ratios)
        deviations = [abs(r - median) for r in ratios]
        mad = statistics.median(deviations) or 1e-9
        return cls(
            median_token_ratio=median,
            median_absolute_deviation=mad,
            pairs=len(ratios),
        )

    def signal(self, amharic: str, oromo: str) -> LengthSignal:
        am_tokens, om_tokens = len(amharic.split()), len(oromo.split())
        am_chars, om_chars = len(amharic.strip()), len(oromo.strip())
        token_ratio = om_tokens / am_tokens if am_tokens else float("inf")
        char_ratio = om_chars / am_chars if am_chars else float("inf")
        z = (
            (token_ratio - self.median_token_ratio) / self.median_absolute_deviation
            if am_tokens
            else float("inf")
        )
        return LengthSignal(character_ratio=char_ratio, token_ratio=token_ratio, token_ratio_z=z)

    def describe(self) -> dict[str, float | int]:
        return {
            "median_oromo_tokens_per_amharic_token": round(self.median_token_ratio, 4),
            "median_absolute_deviation": round(self.median_absolute_deviation, 4),
            "pairs_measured": self.pairs,
        }


def ethiopic_numeral_value(text: str) -> list[int]:
    """Values of any Geʽez numeral runs in ``text``.

    Geʽez numerals are additive-multiplicative and the general case is subtle, so
    this reads a run as a plain sum of its characters' values. That is correct
    for the small numbers that appear in prose, and the limitation is stated
    rather than hidden: a composed numeral above a hundred may be read wrongly,
    which would make the numeral signal noisier, never silently permissive.
    """
    values: list[int] = []
    current = 0
    for char in text:
        value = _ETHIOPIC_NUMERAL_VALUES.get(char)
        if value is None:
            if current:
                values.append(current)
            current = 0
            continue
        current += value
    if current:
        values.append(current)
    return values


@dataclass(frozen=True, slots=True)
class NumeralSignal:
    """Whether the two sides carry the same numbers.

    Numerals are the one content element that must survive translation
    unchanged, in both scripts. This is therefore the strongest surface signal
    available without a bilingual reader, and the reason it is kept separate
    from length: a dropped clause containing a number disturbs both, but a
    swapped number disturbs only this one.
    """

    amharic_numbers: tuple[int, ...]
    oromo_numbers: tuple[int, ...]
    matched: bool
    only_in_amharic: tuple[int, ...]
    only_in_oromo: tuple[int, ...]

    def describe(self) -> dict[str, object]:
        return {
            "amharic_numbers": list(self.amharic_numbers),
            "oromo_numbers": list(self.oromo_numbers),
            "matched": self.matched,
            "only_in_amharic": list(self.only_in_amharic),
            "only_in_oromo": list(self.only_in_oromo),
        }


def numeral_signal(amharic: str, oromo: str) -> NumeralSignal:
    """Compare the multisets of numbers on each side, across both numeral systems."""
    am = sorted([int(m) for m in ASCII_DIGITS.findall(amharic)] + ethiopic_numeral_value(amharic))
    om = sorted([int(m) for m in ASCII_DIGITS.findall(oromo)] + ethiopic_numeral_value(oromo))
    am_counts, om_counts = Counter(am), Counter(om)
    return NumeralSignal(
        amharic_numbers=tuple(am),
        oromo_numbers=tuple(om),
        matched=am_counts == om_counts,
        only_in_amharic=tuple(sorted((am_counts - om_counts).elements())),
        only_in_oromo=tuple(sorted((om_counts - am_counts).elements())),
    )


@dataclass(frozen=True, slots=True)
class EntitySignal:
    """Latin-script tokens shared across the two sides.

    **A weak signal, by the nature of the pair.** Amharic transliterates proper
    nouns into Fidel, so a name present on the Oromo side as Latin text is
    *expected* to be absent from the Amharic side as Latin text. What this can
    detect is the narrower case where the Amharic side does keep a Latin token,
    usually an acronym, a drug name or a Latin-script organisation name, and the
    Oromo side does not carry it. Absence of overlap is therefore not evidence
    of misalignment; a one-sided Latin token is.
    """

    amharic_latin_tokens: tuple[str, ...]
    oromo_latin_tokens: tuple[str, ...]
    shared: tuple[str, ...]
    only_in_amharic: tuple[str, ...]
    comparable: bool

    @property
    def overlap(self) -> float:
        if not self.amharic_latin_tokens:
            return 1.0
        return len(self.shared) / len(set(self.amharic_latin_tokens))

    def describe(self) -> dict[str, object]:
        return {
            "amharic_latin_tokens": list(self.amharic_latin_tokens),
            "shared_with_oromo": list(self.shared),
            "only_in_amharic": list(self.only_in_amharic),
            "overlap": round(self.overlap, 4),
            "comparable": self.comparable,
        }


def entity_signal(amharic: str, oromo: str) -> EntitySignal:
    """Latin tokens on the Amharic side, and whether the Oromo side keeps them."""
    am_tokens = tuple(m.group(0) for m in _LATIN_TOKEN.finditer(amharic))
    om_tokens = tuple(m.group(0) for m in _LATIN_TOKEN.finditer(oromo))
    om_folded = {t.casefold() for t in om_tokens}
    shared = tuple(sorted({t for t in am_tokens if t.casefold() in om_folded}))
    only_am = tuple(sorted({t for t in am_tokens if t.casefold() not in om_folded}))
    return EntitySignal(
        amharic_latin_tokens=am_tokens,
        oromo_latin_tokens=om_tokens,
        shared=shared,
        only_in_amharic=only_am,
        comparable=bool(am_tokens),
    )


@dataclass(frozen=True, slots=True)
class PunctuationSignal:
    """Sentence-level punctuation agreement.

    The two scripts punctuate differently, so this compares *functions* rather
    than characters: does each side end a sentence, do both ask a question, and
    do the paired delimiters balance. Counting ``።`` against ``.`` directly would
    report a difference on every correct pair.
    """

    amharic_terminates: bool
    oromo_terminates: bool
    amharic_question: bool
    oromo_question: bool
    amharic_sentence_marks: int
    oromo_sentence_marks: int
    unbalanced_delimiters: bool

    @property
    def question_agrees(self) -> bool:
        return self.amharic_question == self.oromo_question

    @property
    def termination_agrees(self) -> bool:
        return self.amharic_terminates == self.oromo_terminates

    def describe(self) -> dict[str, object]:
        return {
            "amharic_terminates": self.amharic_terminates,
            "oromo_terminates": self.oromo_terminates,
            "termination_agrees": self.termination_agrees,
            "question_agrees": self.question_agrees,
            "amharic_sentence_marks": self.amharic_sentence_marks,
            "oromo_sentence_marks": self.oromo_sentence_marks,
            "unbalanced_delimiters": self.unbalanced_delimiters,
        }


def _unbalanced(text: str) -> bool:
    return (
        text.count("(") != text.count(")")
        or text.count("[") != text.count("]")
        or text.count('"') % 2 == 1
    )


def punctuation_signal(amharic: str, oromo: str) -> PunctuationSignal:
    am, om = amharic.strip(), oromo.strip()
    return PunctuationSignal(
        amharic_terminates=am.endswith(_TERMINAL_AMHARIC),
        oromo_terminates=om.endswith(_TERMINAL_OROMO),
        amharic_question=any(mark in am for mark in _QUESTION_MARKS),
        oromo_question="?" in om,
        amharic_sentence_marks=am.count(chr(0x1362)) + am.count("."),
        oromo_sentence_marks=om.count("."),
        unbalanced_delimiters=_unbalanced(am) or _unbalanced(om),
    )


@dataclass(frozen=True, slots=True)
class NegationSignal:
    """Whether both sides appear to carry a negation.

    **A candidate signal, not a measurement.** Detecting negation by substring
    is unreliable in both languages: the Amharic negative prefix is two Fidel
    characters that also begin ordinary words, and Afaan Oromoo ``hin`` is both a
    negator and a fragment of other forms. A disagreement here means "a human
    should read this pair", and nothing stronger. No negation claim in this
    project is supportable until the annotation programme returns.
    """

    amharic_negation: bool
    oromo_negation: bool

    @property
    def agrees(self) -> bool:
        return self.amharic_negation == self.oromo_negation

    def describe(self) -> dict[str, bool]:
        return {
            "amharic_negation_candidate": self.amharic_negation,
            "oromo_negation_candidate": self.oromo_negation,
            "agrees": self.agrees,
        }


def negation_signal(amharic: str, oromo: str) -> NegationSignal:
    words = [w.strip(".,;:!?\"'()") for w in oromo.casefold().split()]
    oromo_negated = any(word in OROMO_NEGATION_TOKENS for word in words) or any(
        token in oromo.casefold().replace(" ", "") for token in ("hinqabu", "hinqabne")
    )
    amharic_negated = any(word in amharic for word in AMHARIC_NEGATION_WORDS) or any(
        token.startswith(AMHARIC_NEGATION_PREFIXES) and token.endswith(AMHARIC_NEGATION_SUFFIX)
        for token in amharic.split()
    )
    return NegationSignal(amharic_negation=amharic_negated, oromo_negation=oromo_negated)


def is_boilerplate_shaped(text: str) -> bool:
    """Whether a string looks like interface or navigation furniture.

    Three shapes, all observed in the acquired OPUS data: no letters at all, a
    run of placeholder question marks, and a string that is entirely Latin
    punctuation and option syntax such as ``--help``.
    """
    stripped = text.strip()
    if not stripped:
        return True
    if "???" in stripped:
        return True
    letters = sum(1 for c in stripped if c.isalpha())
    if letters == 0:
        return True
    return stripped.startswith("--") or all(
        unicodedata.category(c).startswith(("P", "S", "N", "Z")) for c in stripped
    )
