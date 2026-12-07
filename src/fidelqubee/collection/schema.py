"""The canonical parallel-sentence record and its JSONL store.

One record is one Amharic-Afaan Oromoo sentence pair, carrying everything needed
to answer "where did this come from and may we train on it" without consulting
another file. Raw text is stored alongside normalized text so normalization can
be re-derived rather than reversed; see
:class:`~fidelqubee.normalization.rules.NormalizationResult`.

Storage is JSONL, deliberately. Parquet was considered and rejected for now: at
the measured corpus size (tens of thousands of records) a columnar format buys
nothing that matters, while line-oriented JSON stays greppable, diff-able and
readable with no dependency. The decision is recorded in
``docs/architecture/data-pipeline.md`` and should be revisited only if a measured
corpus exceeds roughly a million records.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Self, TextIO

SCHEMA_VERSION = 1

AMHARIC = "amh_Ethi"
OROMO = "gaz_Latn"


class Split(StrEnum):
    """Where a record may be used. ``UNASSIGNED`` means no decision yet."""

    UNASSIGNED = "unassigned"
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    QUARANTINE = "quarantine"
    EXCLUDED = "excluded"


class Flag(StrEnum):
    """Reason codes. A record carries every flag that fired, never just one.

    Flags record *why* a record was set aside. They are additive and never
    overwritten, so a record rejected for three reasons reports all three.
    """

    EMPTY_SIDE = "empty_side"
    TOO_SHORT = "too_short"
    TOO_LONG = "too_long"
    LENGTH_RATIO = "length_ratio"
    IDENTICAL_SIDES = "identical_sides"
    MARKUP = "markup"
    URL_OR_BOILERPLATE = "url_or_boilerplate"
    ENCODING_CORRUPTION = "encoding_corruption"
    WRONG_SCRIPT_AM = "wrong_script_am"
    WRONG_SCRIPT_OM = "wrong_script_om"
    LID_MISMATCH_AM = "lid_mismatch_am"
    LID_MISMATCH_OM = "lid_mismatch_om"
    LID_LOW_CONFIDENCE = "lid_low_confidence"
    DIGIT_MISMATCH = "digit_mismatch"
    EXACT_DUPLICATE = "exact_duplicate"
    NEAR_DUPLICATE = "near_duplicate"
    BENCHMARK_OVERLAP = "benchmark_overlap"
    REVERSE_LEAKAGE = "reverse_leakage"
    SUSPECTED_MISALIGNMENT = "suspected_misalignment"
    MACHINE_TRANSLATED_SOURCE = "machine_translated_source"
    POSSIBLE_PII = "possible_pii"


@dataclass(frozen=True, slots=True)
class LidResult:
    """One language-identification verdict for one side of a pair."""

    label: str
    confidence: float
    detector: str

    def to_json(self) -> dict[str, str | float]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "detector": self.detector,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, str | float]) -> Self:
        return cls(
            label=str(data["label"]),
            confidence=float(data["confidence"]),
            detector=str(data["detector"]),
        )


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a record came from, precisely enough to fetch it again."""

    source_url: str
    acquired_at: str
    file_checksum: str
    file_path: str

    def to_json(self) -> dict[str, str]:
        return {
            "source_url": self.source_url,
            "acquired_at": self.acquired_at,
            "file_checksum": self.file_checksum,
            "file_path": self.file_path,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, str]) -> Self:
        return cls(
            source_url=data["source_url"],
            acquired_at=data["acquired_at"],
            file_checksum=data["file_checksum"],
            file_path=data["file_path"],
        )


@dataclass(frozen=True, slots=True)
class ParallelRecord:
    """A single Amharic-Afaan Oromoo sentence pair with full provenance.

    :param pair_id: stable content-derived identifier; see :meth:`compute_pair_id`.
    :param dataset: dataset identifier, matching a registered source.
    :param source_record_id: identifier within the source, such as a line number
        or an upstream row id. Enough to find the record in the original file.
    :param raw_am: Amharic side exactly as acquired.
    :param raw_om: Afaan Oromoo side exactly as acquired.
    :param norm_am: normalized Amharic, or ``None`` before normalization runs.
    :param norm_om: normalized Afaan Oromoo, or ``None`` before normalization.
    :param doc_id: document or alignment-group identifier. Records sharing one
        ``doc_id`` must never be split across train and test.
    :param domain: text domain, such as ``religious`` or ``public_health``.
    :param license_id: licence identifier for the source, or ``none`` where the
        source carries no licence. Never guessed.
    :param lid_am: language identification for the Amharic side.
    :param lid_om: language identification for the Afaan Oromoo side.
    :param align_method: how the pair was aligned, such as ``human_translation``
        or ``laser_margin``.
    :param align_score: alignment confidence where the source supplies one.
    :param flags: every quality flag that fired, sorted and deduplicated.
    :param split: split assignment.
    :param provenance: acquisition record.
    """

    pair_id: str
    dataset: str
    source_record_id: str
    raw_am: str
    raw_om: str
    doc_id: str
    domain: str
    license_id: str
    align_method: str
    provenance: Provenance
    norm_am: str | None = None
    norm_om: str | None = None
    lid_am: LidResult | None = None
    lid_om: LidResult | None = None
    align_score: float | None = None
    flags: tuple[Flag, ...] = ()
    split: Split = Split.UNASSIGNED
    schema_version: int = SCHEMA_VERSION

    def with_flags(self, *added: Flag) -> ParallelRecord:
        """Return a copy carrying ``added`` in addition to existing flags."""
        merged = sorted({*self.flags, *added}, key=lambda f: f.value)
        return replace(self, flags=tuple(merged))

    @property
    def is_clean(self) -> bool:
        return not self.flags

    def text(self, language: str) -> str:
        """Normalized text if available, else raw, for ``language``."""
        if language == AMHARIC:
            return self.norm_am if self.norm_am is not None else self.raw_am
        if language == OROMO:
            return self.norm_om if self.norm_om is not None else self.raw_om
        raise ValueError(f"unknown language code: {language!r}")

    def to_json(self) -> dict[str, object]:
        out: dict[str, object] = {
            "schema_version": self.schema_version,
            "pair_id": self.pair_id,
            "dataset": self.dataset,
            "source_record_id": self.source_record_id,
            "raw_am": self.raw_am,
            "raw_om": self.raw_om,
            "norm_am": self.norm_am,
            "norm_om": self.norm_om,
            "doc_id": self.doc_id,
            "domain": self.domain,
            "license_id": self.license_id,
            "align_method": self.align_method,
            "align_score": self.align_score,
            "flags": [f.value for f in self.flags],
            "split": self.split.value,
            "provenance": self.provenance.to_json(),
        }
        out["lid_am"] = self.lid_am.to_json() if self.lid_am else None
        out["lid_om"] = self.lid_om.to_json() if self.lid_om else None
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> Self:
        version = int(_require(data, "schema_version", int))
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"record schema_version {version} but this code reads {SCHEMA_VERSION}"
            )
        lid_am = data.get("lid_am")
        lid_om = data.get("lid_om")
        align = data.get("align_score")
        return cls(
            pair_id=_require(data, "pair_id", str),
            dataset=_require(data, "dataset", str),
            source_record_id=_require(data, "source_record_id", str),
            raw_am=_require(data, "raw_am", str),
            raw_om=_require(data, "raw_om", str),
            doc_id=_require(data, "doc_id", str),
            domain=_require(data, "domain", str),
            license_id=_require(data, "license_id", str),
            align_method=_require(data, "align_method", str),
            provenance=Provenance.from_json(_as_str_mapping(data["provenance"])),
            norm_am=_optional_str(data.get("norm_am")),
            norm_om=_optional_str(data.get("norm_om")),
            lid_am=LidResult.from_json(_as_lid_mapping(lid_am)) if lid_am else None,
            lid_om=LidResult.from_json(_as_lid_mapping(lid_om)) if lid_om else None,
            align_score=float(align) if isinstance(align, (int, float)) else None,
            flags=tuple(Flag(f) for f in _as_str_sequence(data.get("flags", []))),
            split=Split(_require(data, "split", str)),
            schema_version=version,
        )


def _require[T](data: Mapping[str, object], key: str, kind: type[T]) -> T:
    if key not in data:
        raise ValueError(f"record is missing required field {key!r}")
    value = data[key]
    if not isinstance(value, kind):
        raise ValueError(f"field {key!r} must be {kind.__name__}, got {type(value).__name__}")
    return value


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"expected a string or null, got {type(value).__name__}")
    return value


def _as_str_mapping(value: object) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError("provenance must be an object")
    return {str(k): str(v) for k, v in value.items()}


def _as_lid_mapping(value: object) -> Mapping[str, str | float]:
    if not isinstance(value, Mapping):
        raise ValueError("lid result must be an object")
    out: dict[str, str | float] = {}
    for k, v in value.items():
        if isinstance(v, (str, int, float)):
            out[str(k)] = v if isinstance(v, str) else float(v)
        else:
            raise ValueError(f"lid field {k!r} has unsupported type")
    return out


def _as_str_sequence(value: object) -> Sequence[str]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("flags must be a list of strings")
    return [str(v) for v in value]


def compute_pair_id(dataset: str, raw_am: str, raw_om: str) -> str:
    """A stable identifier derived from the dataset and the raw text.

    Content-derived rather than positional, so re-running acquisition on the same
    source produces the same ids, and a record can be traced across pipeline
    stages without a counter. The dataset is included so that the same sentence
    pair appearing in two corpora yields two records, which is what makes
    cross-source duplication measurable rather than invisible.
    """
    digest = hashlib.sha256()
    for part in (dataset, raw_am, raw_om):
        digest.update(part.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def write_jsonl(records: Iterable[ParallelRecord], path: Path) -> int:
    """Write records to ``path`` atomically. Returns the count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.partial")
    count = 0
    with temp.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_json(), ensure_ascii=False))
            handle.write("\n")
            count += 1
    temp.replace(path)
    return count


def read_jsonl(path: Path) -> Iterator[ParallelRecord]:
    """Stream records from ``path``, reporting the line number on a bad record."""
    with path.open(encoding="utf-8") as handle:
        yield from _parse_lines(handle, str(path))


def _parse_lines(handle: TextIO, origin: str) -> Iterator[ParallelRecord]:
    for number, line in enumerate(handle, start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{origin}:{number}: invalid JSON: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"{origin}:{number}: expected a JSON object")
        try:
            yield ParallelRecord.from_json(payload)
        except ValueError as error:
            raise ValueError(f"{origin}:{number}: {error}") from error


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """What :func:`validate` found. Empty ``problems`` means the corpus is sound."""

    checked: int
    problems: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.problems


def validate(records: Sequence[ParallelRecord]) -> ValidationReport:
    """Check corpus-level invariants that a single record cannot check itself.

    Three invariants:

    **Content integrity.** ``pair_id`` must still match the text it was derived
    from, which catches a record edited after creation.

    **Deduplication actually happened.** ``pair_id`` is content-derived, so two
    records with identical text in the same dataset *legitimately* share an id.
    What must not happen is that such a collision goes unflagged: if two records
    share an id, all but one must carry
    :attr:`~fidelqubee.collection.schema.Flag.EXACT_DUPLICATE`. This is a direct
    test that duplicate detection did its job.

    **Split consistency.** Nothing flagged reaches a usable split, and nothing
    quarantined is unflagged.

    **Schema version.** A record written by a newer schema is rejected rather
    than read on a best-effort basis, because a field this version does not know
    about may carry a decision this version would otherwise ignore.
    """
    problems: list[str] = []
    by_id: dict[str, list[ParallelRecord]] = {}

    for record in records:
        if record.schema_version != SCHEMA_VERSION:
            problems.append(
                f"{record.pair_id}: schema_version {record.schema_version} is not "
                f"the version this code implements ({SCHEMA_VERSION})"
            )
        expected = compute_pair_id(record.dataset, record.raw_am, record.raw_om)
        if record.pair_id != expected:
            problems.append(
                f"{record.pair_id}: pair_id does not match its content "
                f"(expected {expected}); the record was edited after creation"
            )
        by_id.setdefault(record.pair_id, []).append(record)

        if record.split is Split.QUARANTINE and record.is_clean:
            problems.append(f"{record.pair_id}: quarantined but carries no flag")
        if record.split in (Split.TRAIN, Split.VALIDATION, Split.TEST) and record.flags:
            problems.append(
                f"{record.pair_id}: assigned to {record.split.value} while flagged "
                f"{[f.value for f in record.flags]}"
            )

    for pair_id, group in by_id.items():
        if len(group) == 1:
            continue
        unflagged = [r for r in group if Flag.EXACT_DUPLICATE not in r.flags]
        if len(unflagged) > 1:
            locations = [r.source_record_id for r in unflagged][:4]
            problems.append(
                f"{pair_id}: {len(unflagged)} records share this content but none "
                f"beyond the first is flagged as an exact duplicate; deduplication "
                f"missed them. Source records: {locations}"
            )

    return ValidationReport(checked=len(records), problems=tuple(problems))
