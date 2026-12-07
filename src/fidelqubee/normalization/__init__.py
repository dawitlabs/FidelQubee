"""Auditable, reproducible text normalization for Amharic and Afaan Oromoo.

Normalization never mutates the source corpus. Every normalizer returns a
:class:`~fidelqubee.normalization.rules.NormalizationResult` that carries the raw
input alongside the normalized output and a per-rule record of what changed, so
that any transformation can be inspected, counted and reproduced.
"""

from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer
from fidelqubee.normalization.rules import (
    NormalizationResult,
    Rule,
    RuleApplication,
    apply_rules,
)

__all__ = [
    "AmharicNormalizer",
    "NormalizationResult",
    "OromoNormalizer",
    "Rule",
    "RuleApplication",
    "apply_rules",
]
