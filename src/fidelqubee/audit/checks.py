"""The shared verdict type for every audit in this package.

An audit produces :class:`Check` values, never prose and never a boolean. A
check carries the claim it tested, what was expected, what was measured and
where the measurement came from, so a failing check names its own evidence.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

Scalar = str | int | float | bool | None


class Verdict(StrEnum):
    """Whether a measurement matched the claim it was tested against."""

    REPRODUCED = "reproduced"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


@dataclass(frozen=True, slots=True)
class Check:
    """One claim, one measurement, one verdict.

    :param claim: what a previous round reported, in machine-comparable form.
    :param expected: the reported value, or ``None`` when nothing was reported
        and this check only records a measurement.
    :param measured: what recomputing it from the artifact produced.
    :param source: the artifact or command the measurement came from.
    :param note: why the verdict is what it is, when the numbers alone do not
        say. Required for anything other than a plain reproduction.
    """

    claim: str
    expected: Scalar
    measured: Scalar
    source: str
    note: str = ""

    @property
    def verdict(self) -> Verdict:
        if self.expected is None:
            return Verdict.UNVERIFIABLE
        return Verdict.REPRODUCED if self.expected == self.measured else Verdict.CONTRADICTED

    def describe(self) -> dict[str, Scalar]:
        return {
            "claim": self.claim,
            "expected": self.expected,
            "measured": self.measured,
            "verdict": self.verdict.value,
            "source": self.source,
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Every check an audit ran, plus the counts by verdict."""

    name: str
    checks: tuple[Check, ...]

    @classmethod
    def of(cls, name: str, checks: Iterable[Check]) -> AuditReport:
        return cls(name=name, checks=tuple(checks))

    def by_verdict(self, verdict: Verdict) -> tuple[Check, ...]:
        return tuple(c for c in self.checks if c.verdict is verdict)

    @property
    def contradicted(self) -> tuple[Check, ...]:
        return self.by_verdict(Verdict.CONTRADICTED)

    @property
    def ok(self) -> bool:
        return not self.contradicted

    def describe(self) -> dict[str, object]:
        return {
            "audit": self.name,
            "totals": {verdict.value: len(self.by_verdict(verdict)) for verdict in Verdict},
            "all_claims_reproduced": self.ok,
            "checks": [c.describe() for c in self.checks],
        }


def merge(name: str, reports: Sequence[AuditReport]) -> AuditReport:
    """Combine several audits into one report, preserving check order."""
    return AuditReport.of(name, [check for report in reports for check in report.checks])
