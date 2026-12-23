"""Amharic (amh_Ethi) Fidel normalization.

Ethiopic carries no Unicode canonical decomposition for its homophones: NFC and
NFKC leave ``ሐ``/``ሀ``, ``ሠ``/``ሰ``, ``ዐ``/``አ`` and ``ፀ``/``ጸ`` distinct
(verified against unicodedata; see ``docs/research/linguistic-analysis.md``).
Homophone folding is therefore an explicit, project-defined mapping rather than
something Unicode gives us for free.

Each homophone family below is aligned order-by-order across the Ethiopic
syllable rows, so ``ሐ→ሀ`` implies ``ሑ→ሁ``, ``ሒ→ሂ`` and so on. Only orders that
genuinely exist in both rows are mapped; no character is invented.

Folding is **many-to-one and therefore irreversible**. It is auditable and
idempotent, which are different properties; see
:class:`~fidelqubee.normalization.rules.NormalizationResult`. The *decision* to
fold can be revisited by re-deriving from preserved raw text, but a folded
string cannot be unfolded.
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

_HA = 0x1200  # ሀ ETHIOPIC SYLLABLE HA
_HHA = 0x1210  # ሐ ETHIOPIC SYLLABLE HHA  (pharyngeal)
_SZA = 0x1220  # ሠ ETHIOPIC SYLLABLE SZA
_SA = 0x1230  # ሰ ETHIOPIC SYLLABLE SA
_XA = 0x1280  # ኀ ETHIOPIC SYLLABLE XA   (velar)
_KXA = 0x12B8  # ኸ ETHIOPIC SYLLABLE KXA
_GLOTTAL_A = 0x12A0  # አ ETHIOPIC SYLLABLE GLOTTAL A
_PHARYNGEAL_A = 0x12D0  # ዐ ETHIOPIC SYLLABLE PHARYNGEAL A
_TSA = 0x1338  # ጸ ETHIOPIC SYLLABLE TSA
_TZA = 0x1340  # ፀ ETHIOPIC SYLLABLE TZA


def _row_map(source_base: int, target_base: int, orders: int) -> dict[str, str]:
    """Map ``orders`` consecutive syllable orders from one Ethiopic row onto another."""
    return {chr(source_base + i): chr(target_base + i) for i in range(orders)}


# Families whose members are pronounced identically in Modern Standard Amharic.
# Folding them is the standard preprocessing step in the Amharic MT literature
# (Belay et al., 2022, arXiv:2210.15224).
HOMOPHONE_MAP: Mapping[str, str] = {
    # h-family: ሐ.. and ኀ.. fold onto ሀ.. (orders 1-7), plus the order-8 "OA" forms.
    **_row_map(_HHA, _HA, 7),
    **_row_map(_XA, _HA, 7),
    chr(_XA + 7): chr(_HA + 7),  # ኇ XOA -> ሇ HOA
    # s-family: ሠ.. folds onto ሰ.. (orders 1-7 plus the labialized WA form).
    **_row_map(_SZA, _SA, 8),
    # glottal/pharyngeal: ዐ.. folds onto አ.. (orders 1-7; U+12D7 is unassigned).
    **_row_map(_PHARYNGEAL_A, _GLOTTAL_A, 7),
    # ts-family: ፀ.. folds onto ጸ.. (orders 1-7; the order-8 forms differ).
    **_row_map(_TZA, _TSA, 7),
}

# ኸ.. (KXA) is treated as a distinct phoneme by many analyses of Amharic, so
# folding it onto ሀ.. is more aggressive than the four families above and is
# opt-in. See docs/research/linguistic-analysis.md.
VELAR_H_MAP: Mapping[str, str] = _row_map(_KXA, _HA, 7)

ETHIOPIC_WORDSPACE = chr(0x1361)  # ፡ separates words in older/liturgical typography
ETHIOPIC_FULL_STOP = chr(0x1362)  # ።

# Latin look-alikes and legacy encodings sometimes leave these in scraped Amharic.
_PUNCTUATION_MAP: Mapping[str, str] = {
    chr(0x2018): "'",  # left single quotation mark
    chr(0x2019): "'",  # right single quotation mark
    chr(0x201C): '"',  # left double quotation mark
    chr(0x201D): '"',  # right double quotation mark
    chr(0x2013): "-",  # en dash
    chr(0x2014): "-",  # em dash
    chr(0x00AB): '"',  # left-pointing double angle quotation mark
    chr(0x00BB): '"',  # right-pointing double angle quotation mark
}

_REPEATED_FULL_STOP = re.compile(f"{ETHIOPIC_FULL_STOP}{{2,}}")
_DOUBLE_WORDSPACE = re.compile(f"{ETHIOPIC_WORDSPACE}{{2,}}")
_WORDSPACE_BETWEEN_DIGITS = re.compile(f"(?<=[0-9]){ETHIOPIC_WORDSPACE}(?=[0-9])")


def _translate(mapping: Mapping[str, str]) -> Rule:
    table = str.maketrans(dict(mapping))
    members = set(mapping)

    def run(text: str) -> tuple[str, int]:
        edits = sum(1 for ch in text if ch in members)
        return (text.translate(table), edits) if edits else (text, 0)

    return Rule(name="", description="", apply=run)


def _substitute(pattern: re.Pattern[str], replacement: str) -> Rule:
    def run(text: str) -> tuple[str, int]:
        new, n = pattern.subn(replacement, text)
        return new, n

    return Rule(name="", description="", apply=run)


def _named(rule: Rule, name: str, description: str) -> Rule:
    return Rule(name=name, description=description, apply=rule.apply)


def _nfc(text: str) -> tuple[str, int]:
    normalized = unicodedata.normalize("NFC", text)
    return normalized, int(normalized != text)


def _strip_zero_width(text: str) -> tuple[str, int]:
    return strip_invisible(text)


def _collapse_whitespace(text: str) -> tuple[str, int]:
    return collapse_whitespace(text)


def _wordspace_to_space(text: str) -> tuple[str, int]:
    count = text.count(ETHIOPIC_WORDSPACE)
    return (text.replace(ETHIOPIC_WORDSPACE, " "), count) if count else (text, 0)


class AmharicNormalizer:
    """Normalize Amharic text as an ordered, auditable sequence of rules.

    Homophone folding is **lossy and irreversible**: the mapping is many-to-one,
    so the folded output cannot be unfolded. The original is recoverable only
    from :attr:`NormalizationResult.raw`.

    :param fold_homophones: fold the four standard Fidel homophone families.
        Irreversible when enabled.
    :param fold_velar_h: additionally fold the ኸ.. (KXA) series onto ሀ.. This is
        contested and off by default.
    :param wordspace_to_space: rewrite ፡ (U+1361) as a space. ፡ is a *word*
        separator, not sentence punctuation, so it is converted rather than
        stripped.
    :param wordspace_punctuation: before that, read ፡፡ as the full stop ። it
        is typed in place of, and ፡ between two digits as the colon of a time
        (``9፡30`` is 9:30). Without it both become spaces: a sentence loses its
        end and a time becomes two numbers. FLORES-200 itself writes ፡፡ on 41 of
        its 997 Amharic dev lines. Off by default, so corpus building and the
        normalization study keep the rules they were measured with; inference
        turns it on.
    """

    def __init__(
        self,
        *,
        fold_homophones: bool = True,
        fold_velar_h: bool = False,
        wordspace_to_space: bool = True,
        wordspace_punctuation: bool = False,
    ) -> None:
        rules: list[Rule] = [
            Rule("nfc", "Unicode NFC composition", _nfc),
            Rule(
                "strip_zero_width",
                "Remove zero-width and bidi control characters",
                _strip_zero_width,
            ),
            _named(
                _translate(_PUNCTUATION_MAP),
                "normalize_punctuation",
                "Map curly quotes and dashes to ASCII equivalents",
            ),
        ]
        if wordspace_punctuation:
            rules.extend(
                [
                    _named(
                        _substitute(_DOUBLE_WORDSPACE, ETHIOPIC_FULL_STOP),
                        "double_wordspace_to_full_stop",
                        "Read ፡፡ as the full stop ።",
                    ),
                    _named(
                        _substitute(_WORDSPACE_BETWEEN_DIGITS, ":"),
                        "wordspace_in_time_to_colon",
                        "Read ፡ between digits as the colon of a time (9፡30 → 9:30)",
                    ),
                ]
            )
        if wordspace_to_space:
            rules.append(
                Rule("wordspace_to_space", "Rewrite ፡ (U+1361) as a space", _wordspace_to_space)
            )
        if fold_homophones:
            rules.append(
                _named(
                    _translate(HOMOPHONE_MAP),
                    "fold_homophones",
                    "Fold the ሐ/ኀ→ሀ, ሠ→ሰ, ዐ→አ and ፀ→ጸ homophone families",
                )
            )
        if fold_velar_h:
            rules.append(
                _named(
                    _translate(VELAR_H_MAP),
                    "fold_velar_h",
                    "Fold the ኸ.. (KXA) series onto ሀ.. (contested)",
                )
            )
        rules.extend(
            [
                _named(
                    _substitute(_REPEATED_FULL_STOP, ETHIOPIC_FULL_STOP),
                    "collapse_repeated_full_stop",
                    "Collapse runs of ። into one",
                ),
                Rule(
                    "collapse_whitespace",
                    "Collapse horizontal whitespace and trim",
                    _collapse_whitespace,
                ),
            ]
        )
        self._rules: tuple[Rule, ...] = tuple(rules)

    @property
    def rules(self) -> tuple[Rule, ...]:
        return self._rules

    def normalize(self, text: str) -> NormalizationResult:
        """Normalize ``text``, returning the raw input and a per-rule audit trail."""
        return apply_rules(text, self._rules)

    def __call__(self, text: str) -> str:
        return self.normalize(text).text
