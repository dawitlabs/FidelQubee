"""Deterministic train, validation and test assignment.

**Determinism comes from hashing, not from shuffling.** A record's split is a
function of its document group and a named seed, so the same corpus yields the
same split on any machine, in any Python version, with no stored random state.
Re-running acquisition and rebuilding the corpus cannot silently move a sentence
from test into training.

**The unit of assignment is the document group, never the sentence.** Sentences
from one document share vocabulary, names and phrasing, so splitting within a
document leaks. Where a source supplies no document structure, that is recorded
as a limitation of that source rather than papered over; see
:func:`grouping_quality`.

**Benchmarks are reserved before anything else is assigned.** A benchmark split
is not produced by this module; it is held out by construction and excluded from
the pool that this module divides.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from fidelqubee.collection.schema import ParallelRecord, Split

DEFAULT_SEED = "fidelqubee-round-02"
_HASH_SPACE = 1 << 32
_RATIO_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class SplitRatios:
    """Target proportions. Validated to sum to one."""

    train: float = 0.90
    validation: float = 0.05
    test: float = 0.05

    def __post_init__(self) -> None:
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > _RATIO_TOLERANCE:
            raise ValueError(f"split ratios must sum to 1.0, got {total}")
        if min(self.train, self.validation, self.test) <= 0:
            raise ValueError("every split must receive a positive share")


def group_bucket(doc_id: str, seed: str = DEFAULT_SEED) -> float:
    """Map a document group to a stable point in [0, 1).

    Uses SHA-256 rather than :func:`hash`, because Python's string hashing is
    randomized per process and would make splits irreproducible.
    """
    digest = hashlib.sha256(f"{seed}\x00{doc_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / _HASH_SPACE


def assign_splits(
    records: Iterable[ParallelRecord],
    *,
    ratios: SplitRatios | None = None,
    seed: str = DEFAULT_SEED,
) -> list[ParallelRecord]:
    """Assign every record a split by hashing its ``doc_id``.

    Records already assigned to a reserved split, quarantined or excluded are
    left untouched, so an upstream decision always wins over this one.
    """
    shares = ratios or SplitRatios()
    train_edge = shares.train
    validation_edge = shares.train + shares.validation

    out: list[ParallelRecord] = []
    for record in records:
        if record.split is not Split.UNASSIGNED:
            out.append(record)
            continue
        point = group_bucket(record.doc_id, seed)
        if point < train_edge:
            split = Split.TRAIN
        elif point < validation_edge:
            split = Split.VALIDATION
        else:
            split = Split.TEST
        out.append(replace(record, split=split))
    return out


def reserve(records: Iterable[ParallelRecord], split: Split) -> list[ParallelRecord]:
    """Force every record into ``split``, for benchmark data held out by construction."""
    return [replace(record, split=split) for record in records]


@dataclass(frozen=True, slots=True)
class SplitSummary:
    """Measured split sizes, in records and in document groups."""

    records: Mapping[Split, int]
    groups: Mapping[Split, int]

    @property
    def total_records(self) -> int:
        return sum(self.records.values())

    def fraction(self, split: Split) -> float:
        total = self.total_records
        return self.records.get(split, 0) / total if total else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "records": {
                s.value: n for s, n in sorted(self.records.items(), key=lambda kv: kv[0].value)
            },
            "document_groups": {
                s.value: n for s, n in sorted(self.groups.items(), key=lambda kv: kv[0].value)
            },
            "record_fractions": {
                s.value: round(self.fraction(s), 4)
                for s in sorted(self.records, key=lambda s: s.value)
            },
            "total_records": self.total_records,
        }


def summarize(records: Sequence[ParallelRecord]) -> SplitSummary:
    record_counts: Counter[Split] = Counter()
    group_sets: dict[Split, set[str]] = {}
    for record in records:
        record_counts[record.split] += 1
        group_sets.setdefault(record.split, set()).add(record.doc_id)
    return SplitSummary(
        records=dict(record_counts),
        groups={split: len(docs) for split, docs in group_sets.items()},
    )


@dataclass(frozen=True, slots=True)
class GroupingQuality:
    """Whether a dataset's document structure is good enough to split safely.

    When ``singleton_fraction`` is near one, the source gave us no document
    structure and every sentence is its own group. Splitting is then only as safe
    as near-duplicate detection, which is a weaker guarantee and must be reported
    as such.
    """

    dataset: str
    records: int
    groups: int
    singleton_groups: int
    largest_group: int

    @property
    def singleton_fraction(self) -> float:
        return self.singleton_groups / self.groups if self.groups else 0.0

    @property
    def has_document_structure(self) -> bool:
        return self.groups < self.records

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "records": self.records,
            "document_groups": self.groups,
            "singleton_groups": self.singleton_groups,
            "singleton_fraction": round(self.singleton_fraction, 4),
            "largest_group": self.largest_group,
            "has_document_structure": self.has_document_structure,
        }


def grouping_quality(records: Sequence[ParallelRecord]) -> list[GroupingQuality]:
    """Per-dataset report on document grouping, one row per dataset."""
    by_dataset: dict[str, Counter[str]] = {}
    for record in records:
        by_dataset.setdefault(record.dataset, Counter())[record.doc_id] += 1

    out: list[GroupingQuality] = []
    for dataset, groups in sorted(by_dataset.items()):
        out.append(
            GroupingQuality(
                dataset=dataset,
                records=sum(groups.values()),
                groups=len(groups),
                singleton_groups=sum(1 for n in groups.values() if n == 1),
                largest_group=max(groups.values()),
            )
        )
    return out
