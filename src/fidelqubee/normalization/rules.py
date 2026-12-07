"""Rule plumbing shared by the Amharic and Afaan Oromoo normalizers."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

RuleFn = Callable[[str], tuple[str, int]]
"""A rule takes text and returns the rewritten text plus how many edits it made."""


@dataclass(frozen=True, slots=True)
class Rule:
    """A single named, auditable text transformation."""

    name: str
    description: str
    apply: RuleFn


@dataclass(frozen=True, slots=True)
class RuleApplication:
    """How many edits one rule contributed to one normalization run."""

    rule: str
    edits: int


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """The raw input, the normalized output, and the audit trail between them.

    Three distinct properties are deliberately not conflated:

    **Auditable.** Which rules ran and how many edits each made is recorded, and
    ``raw`` is retained verbatim. This holds for every normalizer here.

    **Idempotent.** Re-normalizing an already-normalized string is a no-op for
    the normalizers in this package. Asserted by tests, not assumed.

    **Reversible.** *Not* provided, and not providable for character folding: a
    many-to-one map such as ``ሐ→ሀ`` destroys the information needed to invert
    it, because the output does not record which input produced it. Recovery of
    the original is possible only by reading :attr:`raw`, which is why ``raw``
    is carried rather than discarded.

    Concretely: ``AmharicNormalizer()("ሐ") == AmharicNormalizer()("ሀ") == "ሀ"``,
    so no function of the output alone can recover the input.
    """

    raw: str
    text: str
    applied: tuple[RuleApplication, ...]

    @property
    def changed(self) -> bool:
        return self.raw != self.text

    @property
    def total_edits(self) -> int:
        return sum(a.edits for a in self.applied)

    def edits_by_rule(self) -> dict[str, int]:
        """Edit counts keyed by rule name, including rules that made no change."""
        return {a.rule: a.edits for a in self.applied}


def apply_rules(text: str, rules: Sequence[Rule] | Iterable[Rule]) -> NormalizationResult:
    """Run ``rules`` in order, recording each rule's edit count."""
    raw = text
    current = text
    applied: list[RuleApplication] = []
    for rule in rules:
        current, edits = rule.apply(current)
        applied.append(RuleApplication(rule=rule.name, edits=edits))
    return NormalizationResult(raw=raw, text=current, applied=tuple(applied))


INVISIBLE_CODEPOINTS: tuple[int, ...] = (
    0x00AD,  # SOFT HYPHEN
    0x180E,  # MONGOLIAN VOWEL SEPARATOR
    0x200B,  # ZERO WIDTH SPACE
    0x200C,  # ZERO WIDTH NON-JOINER
    0x200D,  # ZERO WIDTH JOINER
    0x200E,  # LEFT-TO-RIGHT MARK
    0x200F,  # RIGHT-TO-LEFT MARK
    0x2060,  # WORD JOINER
    0x2061,  # FUNCTION APPLICATION
    0x2062,  # INVISIBLE TIMES
    0x2063,  # INVISIBLE SEPARATOR
    0x2064,  # INVISIBLE PLUS
    0x2066,  # LEFT-TO-RIGHT ISOLATE
    0x2067,  # RIGHT-TO-LEFT ISOLATE
    0x2068,  # FIRST STRONG ISOLATE
    0x2069,  # POP DIRECTIONAL ISOLATE
    0x206A,  # INHIBIT SYMMETRIC SWAPPING
    0x206B,  # ACTIVATE SYMMETRIC SWAPPING
    0x206C,  # INHIBIT ARABIC FORM SHAPING
    0x206D,  # ACTIVATE ARABIC FORM SHAPING
    0x206E,  # NATIONAL DIGIT SHAPES
    0x206F,  # NOMINAL DIGIT SHAPES
    0xFEFF,  # ZERO WIDTH NO-BREAK SPACE
)
"""Characters that occupy no width and must not survive into normalized text.

Written as code points with their Unicode names, because they are invisible in
source and would otherwise be unreviewable.

An invisible character inside a word produces a token that is byte-distinct from
and visually identical to another, which is precisely what normalization exists
to remove. Measured on the Round 02 corpus, the earlier set covered U+200B to
U+200F and U+FEFF and missed U+2060 WORD JOINER, which survived into the
normalized Amharic text of 8 records.
"""

_INVISIBLE = re.compile(f"[{''.join(chr(cp) for cp in INVISIBLE_CODEPOINTS)}]")
_HORIZONTAL_WHITESPACE = re.compile(r"[^\S\n]+")


def strip_invisible(text: str) -> tuple[str, int]:
    """Remove every character in :data:`INVISIBLE_CODEPOINTS`, counting removals."""
    return _INVISIBLE.subn("", text)


def collapse_whitespace(text: str) -> tuple[str, int]:
    """Collapse horizontal whitespace runs to one space and trim, counting real changes.

    The count is the number of runs that were actually different, plus one if
    trimming removed anything. A plain ``subn`` counts every run it rewrites,
    including a single space rewritten as a single space, which over-reported
    this rule by a factor of forty: it claimed to have touched 14,231 of 14,236
    Amharic sentences where it changed 358. An audit trail that inflates is
    worse than no audit trail, because it is quoted.
    """
    changes = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal changes
        if match.group(0) != " ":
            changes += 1
        return " "

    collapsed = _HORIZONTAL_WHITESPACE.sub(replace, text)
    stripped = collapsed.strip()
    return stripped, changes + int(stripped != collapsed)
