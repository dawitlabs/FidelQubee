"""Rule plumbing shared by the Amharic and Afaan Oromoo normalizers."""

from __future__ import annotations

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
