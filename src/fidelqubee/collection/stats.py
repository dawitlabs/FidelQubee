"""Measured corpus statistics. Nothing here estimates anything.

Every function takes records and returns what it counted. When a corpus is
small, the numbers are small; when acquisition fails, there are no numbers rather
than invented ones. :func:`corpus_report` produces a machine-readable dictionary
so a round report can quote measurements instead of prose.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord, Split


@dataclass(frozen=True, slots=True)
class LengthStats:
    """Distribution of a length measure. Percentiles, not just a mean."""

    count: int
    total: int
    mean: float
    median: float
    p05: int
    p95: int
    minimum: int
    maximum: int

    @classmethod
    def of(cls, values: Sequence[int]) -> LengthStats:
        if not values:
            return cls(0, 0, 0.0, 0.0, 0, 0, 0, 0)
        ordered = sorted(values)
        return cls(
            count=len(ordered),
            total=sum(ordered),
            mean=round(statistics.fmean(ordered), 2),
            median=round(statistics.median(ordered), 2),
            p05=ordered[max(0, int(0.05 * (len(ordered) - 1)))],
            p95=ordered[int(0.95 * (len(ordered) - 1))],
            minimum=ordered[0],
            maximum=ordered[-1],
        )

    def describe(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "total": self.total,
            "mean": self.mean,
            "median": self.median,
            "p05": self.p05,
            "p95": self.p95,
            "min": self.minimum,
            "max": self.maximum,
        }


def whitespace_tokens(text: str) -> int:
    return len(text.split())


def character_count(text: str) -> int:
    return len(text)


@dataclass(frozen=True, slots=True)
class DatasetStats:
    """Everything measured about one dataset's contribution."""

    dataset: str
    records: int
    clean: int
    quarantined: int
    excluded: int
    domain: str
    license_id: str
    am_chars: LengthStats
    om_chars: LengthStats
    am_tokens: LengthStats
    om_tokens: LengthStats
    flag_counts: Mapping[str, int]

    @property
    def token_ratio(self) -> float | None:
        """Oromo tokens per Amharic token. ``None`` when either side is empty.

        Reported because it is an independently checkable property of the pair:
        Teferra Abate et al. (2018) measured 1.31 on their own corpus.
        """
        if not self.am_tokens.total:
            return None
        return round(self.om_tokens.total / self.am_tokens.total, 4)

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "domain": self.domain,
            "license_id": self.license_id,
            "records": self.records,
            "clean": self.clean,
            "quarantined": self.quarantined,
            "excluded": self.excluded,
            "amharic_characters": self.am_chars.describe(),
            "oromo_characters": self.om_chars.describe(),
            "amharic_tokens": self.am_tokens.describe(),
            "oromo_tokens": self.om_tokens.describe(),
            "oromo_tokens_per_amharic_token": self.token_ratio,
            "flag_counts": dict(self.flag_counts),
        }


def dataset_stats(
    records: Sequence[ParallelRecord],
    *,
    domains: Mapping[str, str] | None = None,
    licenses: Mapping[str, str] | None = None,
) -> list[DatasetStats]:
    """One row per dataset, measured from the records actually present."""
    grouped: dict[str, list[ParallelRecord]] = {}
    for record in records:
        grouped.setdefault(record.dataset, []).append(record)

    out: list[DatasetStats] = []
    for dataset, rows in sorted(grouped.items()):
        flags: Counter[str] = Counter()
        for row in rows:
            for flag in row.flags:
                flags[flag.value] += 1
        out.append(
            DatasetStats(
                dataset=dataset,
                records=len(rows),
                clean=sum(1 for r in rows if r.is_clean),
                quarantined=sum(1 for r in rows if r.split is Split.QUARANTINE),
                excluded=sum(1 for r in rows if r.split is Split.EXCLUDED),
                domain=(domains or {}).get(dataset, rows[0].domain),
                license_id=(licenses or {}).get(dataset, rows[0].license_id),
                am_chars=LengthStats.of([character_count(r.text(AMHARIC)) for r in rows]),
                om_chars=LengthStats.of([character_count(r.text(OROMO)) for r in rows]),
                am_tokens=LengthStats.of([whitespace_tokens(r.text(AMHARIC)) for r in rows]),
                om_tokens=LengthStats.of([whitespace_tokens(r.text(OROMO)) for r in rows]),
                flag_counts=dict(sorted(flags.items(), key=lambda kv: (-kv[1], kv[0]))),
            )
        )
    return out


def flag_totals(records: Sequence[ParallelRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        for flag in record.flags:
            counts[flag.value] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def flags_per_record_histogram(records: Sequence[ParallelRecord]) -> dict[str, int]:
    """How many records carry exactly N flags, keyed by N.

    A record with several flags usually signals a systematically broken source
    rather than a borderline case, which is worth seeing separately.
    """
    counts: Counter[int] = Counter(len(record.flags) for record in records)
    return {str(n): counts[n] for n in sorted(counts)}


def domain_distribution(records: Sequence[ParallelRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter(record.domain for record in records)
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def license_distribution(records: Sequence[ParallelRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter(record.license_id for record in records)
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def lid_label_distribution(records: Sequence[ParallelRecord]) -> dict[str, dict[str, int]]:
    """Observed language verdicts per side. Reveals contamination directly."""
    am: Counter[str] = Counter()
    om: Counter[str] = Counter()
    for record in records:
        if record.lid_am:
            am[record.lid_am.label] += 1
        if record.lid_om:
            om[record.lid_om.label] += 1
    return {
        "amharic_side": dict(sorted(am.items(), key=lambda kv: -kv[1])),
        "oromo_side": dict(sorted(om.items(), key=lambda kv: -kv[1])),
    }


def corpus_report(
    records: Sequence[ParallelRecord],
    *,
    stages: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    """The machine-readable corpus report. Measurements only."""
    clean = [r for r in records if r.is_clean]
    return {
        "records_total": len(records),
        "records_clean": len(clean),
        "records_flagged": len(records) - len(clean),
        "datasets": [s.describe() for s in dataset_stats(records)],
        "flag_totals": flag_totals(records),
        "flags_per_record": flags_per_record_histogram(records),
        "domain_distribution": domain_distribution(records),
        "license_distribution": license_distribution(records),
        "language_identification": lid_label_distribution(records),
        "pipeline_stages": list(stages),
        "corpus_wide_token_ratio": _overall_ratio(clean),
    }


def _overall_ratio(records: Sequence[ParallelRecord]) -> float | None:
    am = sum(whitespace_tokens(r.text(AMHARIC)) for r in records)
    om = sum(whitespace_tokens(r.text(OROMO)) for r in records)
    return round(om / am, 4) if am else None


def flag_histogram_rows(records: Sequence[ParallelRecord]) -> list[tuple[str, int]]:
    """Flag counts as sorted rows, for chart rendering."""
    return sorted(flag_totals(records).items(), key=lambda kv: -kv[1])
