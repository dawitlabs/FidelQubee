"""Reproducible stratified sampling for human review.

A review sample must be **reproducible** (the same seed gives the same rows, so a
second reviewer sees what the first saw), **stratified** (every dataset, quality
stratum and length band is represented, because a uniform sample of a corpus
dominated by one source tells you only about that source), and **traceable**
(each row carries its ``pair_id``, so a judgement can be joined back to the
corpus).

Nothing here produces a judgement. It produces a worksheet. Review results are
only ever entered by a human reviewer; see ``docs/methodology/human-evaluation.md``.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord

SHORT_TOKEN_LIMIT = 8
MEDIUM_TOKEN_LIMIT = 25


class LengthBand(StrEnum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


def length_band(record: ParallelRecord) -> LengthBand:
    tokens = len(record.text(AMHARIC).split())
    if tokens <= SHORT_TOKEN_LIMIT:
        return LengthBand.SHORT
    if tokens <= MEDIUM_TOKEN_LIMIT:
        return LengthBand.MEDIUM
    return LengthBand.LONG


def stratum(record: ParallelRecord) -> str:
    """The stratum key: dataset, quality, and length band."""
    quality = "clean" if record.is_clean else "flagged"
    return f"{record.dataset}|{quality}|{length_band(record).value}"


def _rank(record: ParallelRecord, seed: str) -> str:
    """A deterministic per-record sort key, stable across runs and machines."""
    return hashlib.sha256(f"{seed}\x00{record.pair_id}".encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class SamplePlan:
    """How many records each stratum contributed, and how many it held."""

    per_stratum: Mapping[str, int]
    available: Mapping[str, int]
    seed: str
    requested: int

    @property
    def selected(self) -> int:
        return sum(self.per_stratum.values())

    def describe(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "requested": self.requested,
            "selected": self.selected,
            "strata": len(self.per_stratum),
            "per_stratum": dict(sorted(self.per_stratum.items())),
            "available_per_stratum": dict(sorted(self.available.items())),
            "exhausted_strata": sorted(
                key for key, n in self.per_stratum.items() if n >= self.available.get(key, 0)
            ),
            "met_requested_size": self.selected >= self.requested,
        }


def stratified_sample(
    records: Sequence[ParallelRecord],
    *,
    size: int,
    seed: str,
) -> tuple[list[ParallelRecord], SamplePlan]:
    """Draw ``size`` records spread as evenly as possible across strata.

    Strata are filled round-robin from a deterministic ordering, so a stratum
    with few records contributes all of them rather than being dropped, and a
    large stratum does not swamp the sample.
    """
    buckets: dict[str, list[ParallelRecord]] = {}
    for record in records:
        buckets.setdefault(stratum(record), []).append(record)
    for rows in buckets.values():
        rows.sort(key=lambda r: _rank(r, seed))

    available = {key: len(rows) for key, rows in buckets.items()}
    chosen: list[ParallelRecord] = []
    taken: dict[str, int] = dict.fromkeys(buckets, 0)
    keys = sorted(buckets)

    while len(chosen) < size:
        progressed = False
        for key in keys:
            if len(chosen) >= size:
                break
            index = taken[key]
            if index < len(buckets[key]):
                chosen.append(buckets[key][index])
                taken[key] = index + 1
                progressed = True
        if not progressed:
            break

    chosen.sort(key=lambda r: _rank(r, seed))
    plan = SamplePlan(
        per_stratum={k: v for k, v in taken.items() if v},
        available=available,
        seed=seed,
        requested=size,
    )
    return chosen, plan


REVIEW_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "dataset",
    "stratum",
    "amharic",
    "afaan_oromoo",
    "automatic_flags",
    "amharic_is_amharic",
    "oromoo_is_afaan_oromoo",
    "alignment_quality",
    "adequacy_1_to_5",
    "fluency_1_to_5",
    "morphological_errors",
    "semantic_errors",
    "dialect_note",
    "reviewer_id",
    "reviewer_comment",
)
"""Worksheet columns. Judgement columns are deliberately left **empty**.

Pre-filling any of them, including from an automatic flag, would bias the
reviewer toward agreeing with the pipeline, which is the exact thing human review
is meant to check. ``automatic_flags`` is supplied because a reviewer is entitled
to know what the pipeline thought, and it sits beside the empty columns rather
than inside them.
"""


def write_worksheet(
    records: Sequence[ParallelRecord], path: Path, *, include_flags: bool = True
) -> int:
    """Write a review worksheet as TSV. Returns the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.partial")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(REVIEW_COLUMNS), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "pair_id": record.pair_id,
                    "dataset": record.dataset,
                    "stratum": stratum(record),
                    "amharic": record.text(AMHARIC),
                    "afaan_oromoo": record.text(OROMO),
                    "automatic_flags": (
                        ";".join(f.value for f in record.flags) if include_flags else ""
                    ),
                }
            )
    temp.replace(path)
    return len(records)
