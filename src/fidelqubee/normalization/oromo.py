"""Afaan Oromoo (gaz_Latn) Qubee normalization.

Qubee writes contrastive vowel length and consonant gemination with doubled
letters, so ``lafa``/``laafaa`` and ``bade``/``baddee`` are different words.
Collapsing repeated characters therefore destroys lexical information: this
module never de-duplicates letters, and
:func:`assert_preserves_letter_doubling` exists so that property stays enforced
by the test suite.

What *is* normalized is genuine encoding variation: the hudhaa (glottal stop) is
typed with any of several apostrophe-like characters, and scraped text carries
curly quotes, zero-width characters and inconsistent whitespace.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

from fidelqubee.normalization.rules import (
    NormalizationResult,
    Rule,
    apply_rules,
    collapse_whitespace,
    strip_invisible,
)

QUBEE_DIGRAPHS: tuple[str, ...] = ("ch", "dh", "ny", "ph", "sh")
"""Qubee digraphs. Each denotes one phoneme and must survive tokenization intact."""

QUBEE_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")

HUDHAA = "'"
"""The glottal stop (hudhaa), normalized to a single ASCII apostrophe."""

# Apostrophe-like characters that stand in for the hudhaa in real-world text.
_APOSTROPHE_VARIANTS: Mapping[str, str] = {
    chr(0x2018): HUDHAA,  # left single quotation mark
    chr(0x2019): HUDHAA,  # right single quotation mark
    chr(0x02BC): HUDHAA,  # modifier letter apostrophe
    chr(0x02BB): HUDHAA,  # modifier letter turned comma
    chr(0x00B4): HUDHAA,  # acute accent
    chr(0x0060): HUDHAA,  # grave accent
    chr(0x2032): HUDHAA,  # prime
}

_PUNCTUATION_MAP: Mapping[str, str] = {
    chr(0x201C): '"',  # left double quotation mark
    chr(0x201D): '"',  # right double quotation mark
    chr(0x2013): "-",  # en dash
    chr(0x2014): "-",  # em dash
    chr(0x00AB): '"',  # left-pointing double angle quotation mark
    chr(0x00BB): '"',  # right-pointing double angle quotation mark
}

_LETTER_RUN = re.compile(r"([A-Za-z])\1+")


def _nfc(text: str) -> tuple[str, int]:
    normalized = unicodedata.normalize("NFC", text)
    return normalized, int(normalized != text)


def _strip_zero_width(text: str) -> tuple[str, int]:
    return strip_invisible(text)


def _collapse_whitespace(text: str) -> tuple[str, int]:
    return collapse_whitespace(text)


def _translator(mapping: Mapping[str, str]) -> tuple[dict[int, str], frozenset[str]]:
    return str.maketrans(dict(mapping)), frozenset(mapping)


def _make_translate_rule(name: str, description: str, mapping: Mapping[str, str]) -> Rule:
    table, members = _translator(mapping)

    def run(text: str) -> tuple[str, int]:
        edits = sum(1 for ch in text if ch in members)
        return (text.translate(table), edits) if edits else (text, 0)

    return Rule(name=name, description=description, apply=run)


def _lowercase(text: str) -> tuple[str, int]:
    lowered = text.lower()
    return lowered, int(lowered != text)


def letter_doubling_profile(text: str) -> list[tuple[str, int]]:
    """Return every run of a repeated ASCII letter as ``(letter, run_length)``.

    Used to prove that normalization leaves vowel length and gemination intact.

    **Case-folded before the runs are found, not after.** Vowel length is
    phonemic and case is not, so ``Eeyyee`` carries the same long vowel as
    ``eeyyee``. Matching case-sensitively and lowering the result afterwards
    looks equivalent and is not: it cannot see a run whose two characters differ
    in case, so it reported ``Eebbaa`` as having no long vowel at all and let
    ``Eebbaa`` to ``Ebbaa`` pass the gate, which is precisely the loss the gate
    exists to prevent. Measured on the corpus, 261 word occurrences across 253
    Afaan Oromoo sentences (1.78%) were invisible to it, among them ``Eeyyee``
    47 times, ``Uummataa``, ``Uumaa``, ``Eebla`` and ``Aanaa``.
    """
    return [(m.group(1), len(m.group(0))) for m in _LETTER_RUN.finditer(text.casefold())]


def assert_preserves_letter_doubling(raw: str, normalized: str) -> None:
    """Raise :class:`ValueError` if normalization changed any letter-doubling run.

    Vowel length and gemination are phonemic in Afaan Oromoo, so any change here
    is a loss of linguistic information rather than cleaning.
    """
    before = letter_doubling_profile(raw)
    after = letter_doubling_profile(normalized)
    if before != after:
        raise ValueError(
            "Qubee normalization altered letter doubling, which is phonemic: "
            f"{before!r} -> {after!r}"
        )


class OromoNormalizer:
    """Normalize Afaan Oromoo text without touching vowel length or gemination.

    :param lowercase: fold case. Off by default, because the NLLB-200 checkpoints
        we fine-tune are cased and lowercasing would discard proper-noun
        information the model can use.
    :param verify_doubling: re-check after every call that no letter-doubling run
        changed. Cheap, and it turns the central linguistic invariant into a
        runtime guarantee rather than a comment.
    """

    def __init__(self, *, lowercase: bool = False, verify_doubling: bool = True) -> None:
        rules: list[Rule] = [
            Rule("nfc", "Unicode NFC composition", _nfc),
            Rule(
                "strip_zero_width",
                "Remove zero-width and bidi control characters",
                _strip_zero_width,
            ),
            _make_translate_rule(
                "normalize_hudhaa",
                "Map apostrophe variants to a single ASCII apostrophe (hudhaa)",
                _APOSTROPHE_VARIANTS,
            ),
            _make_translate_rule(
                "normalize_punctuation",
                "Map curly quotes and dashes to ASCII equivalents",
                _PUNCTUATION_MAP,
            ),
        ]
        if lowercase:
            rules.append(Rule("lowercase", "Fold case", _lowercase))
        rules.append(
            Rule(
                "collapse_whitespace",
                "Collapse horizontal whitespace and trim",
                _collapse_whitespace,
            )
        )
        self._rules: tuple[Rule, ...] = tuple(rules)
        self._verify_doubling = verify_doubling

    @property
    def rules(self) -> tuple[Rule, ...]:
        return self._rules

    def normalize(self, text: str) -> NormalizationResult:
        """Normalize ``text``, returning the raw input and a per-rule audit trail."""
        result = apply_rules(text, self._rules)
        if self._verify_doubling:
            assert_preserves_letter_doubling(result.raw, result.text)
        return result

    def __call__(self, text: str) -> str:
        return self.normalize(text).text
