"""Recompute a previous round's corpus claims from the artifacts on disk.

**Why per-split distributions are separated from corpus-wide ones.** A corpus
aggregate can be true and still mislead. Round 02 reported "79% religious",
which is the whole-corpus figure; the training split is a different number and
it is the one a model actually sees. Every distribution here is therefore
computed per split as well as overall, and both are reported.

Nothing in this module reads a report. The inputs are the corpus, quarantine,
excluded and benchmark JSONL files and the acquisition manifest; the outputs are
:class:`~fidelqubee.audit.checks.Check` values comparing a reported claim against
a recomputed measurement.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from fidelqubee.audit.checks import AuditReport, Check
from fidelqubee.collection.dedup import (
    direction_agnostic_key,
    jaccard,
    normalized_key,
    shingles,
)
from fidelqubee.collection.schema import AMHARIC, OROMO, ParallelRecord, Split, read_jsonl

NEAR_DUPLICATE_THRESHOLD = 0.85
_NEAR_MISS_BUCKET_SHINGLES = 2


def _canonical(text: str) -> str:
    return " ".join(text.split()).casefold()


@dataclass(frozen=True, slots=True)
class CorpusView:
    """Every record the pipeline wrote, kept separate by destination."""

    corpus: tuple[ParallelRecord, ...]
    quarantined: tuple[ParallelRecord, ...]
    excluded: tuple[ParallelRecord, ...]
    benchmark: tuple[ParallelRecord, ...]

    @property
    def candidates(self) -> int:
        """Total records the pipeline considered, excluding reserved benchmarks."""
        return len(self.corpus) + len(self.quarantined) + len(self.excluded)

    def split(self, split: Split) -> tuple[ParallelRecord, ...]:
        return tuple(r for r in self.corpus if r.split is split)


def split_counts(records: Iterable[ParallelRecord]) -> dict[str, int]:
    counts: Counter[str] = Counter(r.split.value for r in records)
    return dict(sorted(counts.items()))


def dataset_split_matrix(records: Iterable[ParallelRecord]) -> dict[str, dict[str, int]]:
    """Record count per dataset per split."""
    matrix: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        matrix[record.dataset][record.split.value] += 1
    return {dataset: dict(sorted(counts.items())) for dataset, counts in sorted(matrix.items())}


@dataclass(frozen=True, slots=True)
class Distribution:
    """A categorical distribution with its denominator carried alongside it.

    The denominator is explicit because a percentage without one is the mistake
    this class exists to prevent.
    """

    scope: str
    total: int
    counts: Mapping[str, int]

    def fraction(self, key: str) -> float:
        return self.counts.get(key, 0) / self.total if self.total else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "scope": self.scope,
            "total": self.total,
            "counts": dict(sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "fractions": {
                key: round(self.fraction(key), 4)
                for key, _ in sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))
            },
        }


def _distribution(scope: str, records: Sequence[ParallelRecord], key: str) -> Distribution:
    counts: Counter[str] = Counter(str(getattr(r, key)) for r in records)
    return Distribution(scope=scope, total=len(records), counts=dict(counts))


def distributions_by_split(records: Sequence[ParallelRecord], *, field: str) -> list[Distribution]:
    """``field``'s distribution over the whole corpus and over each split.

    Split order is fixed rather than observed so a missing split shows up as a
    zero row instead of a vanished one.
    """
    out = [_distribution("corpus", records, field)]
    for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
        rows = [r for r in records if r.split is split]
        out.append(_distribution(split.value, rows, field))
    return out


@dataclass(frozen=True, slots=True)
class SourceAcceptance:
    """What happened to one source's records, with the reasons counted."""

    dataset: str
    loaded: int
    accepted: int
    quarantined: int
    excluded: int
    rejection_reasons: Mapping[str, int]

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.loaded if self.loaded else 0.0

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "loaded": self.loaded,
            "accepted": self.accepted,
            "quarantined": self.quarantined,
            "excluded": self.excluded,
            "acceptance_rate": round(self.acceptance_rate, 4),
            "rejection_reasons": dict(
                sorted(self.rejection_reasons.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
        }


def source_acceptance(view: CorpusView) -> list[SourceAcceptance]:
    """Per-source acceptance and rejection statistics, recomputed from records."""
    datasets = {r.dataset for r in (*view.corpus, *view.quarantined, *view.excluded)}
    out: list[SourceAcceptance] = []
    for dataset in sorted(datasets):
        accepted = sum(1 for r in view.corpus if r.dataset == dataset)
        quarantined = sum(1 for r in view.quarantined if r.dataset == dataset)
        excluded = sum(1 for r in view.excluded if r.dataset == dataset)
        reasons: Counter[str] = Counter()
        for record in (*view.quarantined, *view.excluded):
            if record.dataset != dataset:
                continue
            for flag in record.flags:
                reasons[flag.value] += 1
        out.append(
            SourceAcceptance(
                dataset=dataset,
                loaded=accepted + quarantined + excluded,
                accepted=accepted,
                quarantined=quarantined,
                excluded=excluded,
                rejection_reasons=dict(reasons),
            )
        )
    return out


@dataclass(frozen=True, slots=True)
class FileIntegrity:
    """Whether an acquired file still hashes to its recorded checksum."""

    path: str
    recorded_sha256: str | None
    measured_sha256: str | None
    recorded_bytes: int
    measured_bytes: int | None

    @property
    def status(self) -> str:
        if self.recorded_sha256 is None:
            return "no_checksum_recorded"
        if self.measured_sha256 is None:
            return "file_missing"
        if self.measured_sha256 != self.recorded_sha256:
            return "checksum_mismatch"
        if self.measured_bytes != self.recorded_bytes:
            return "size_mismatch"
        return "verified"

    def describe(self) -> dict[str, object]:
        return {
            "path": self.path,
            "status": self.status,
            "recorded_sha256": self.recorded_sha256,
            "measured_sha256": self.measured_sha256,
            "recorded_bytes": self.recorded_bytes,
            "measured_bytes": self.measured_bytes,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest_files(manifest: Mapping[str, object]) -> list[FileIntegrity]:
    """Re-hash every file the acquisition manifest claims to have downloaded."""
    sources = manifest.get("sources")
    if not isinstance(sources, list):
        raise ValueError("manifest has no 'sources' list")
    out: list[FileIntegrity] = []
    for source in sources:
        if not isinstance(source, Mapping):
            raise ValueError("each manifest source must be an object")
        files = source.get("files", [])
        if not isinstance(files, list):
            raise ValueError("a manifest source's 'files' must be a list")
        for entry in files:
            if not isinstance(entry, Mapping):
                raise ValueError("each manifest file must be an object")
            path = Path(str(entry["path"]))
            recorded = entry.get("sha256")
            exists = path.is_file()
            out.append(
                FileIntegrity(
                    path=str(path),
                    recorded_sha256=str(recorded) if isinstance(recorded, str) else None,
                    measured_sha256=_sha256(path) if exists else None,
                    recorded_bytes=int(str(entry.get("bytes", 0))),
                    measured_bytes=path.stat().st_size if exists else None,
                )
            )
    return out


def provenance_completeness(records: Sequence[ParallelRecord]) -> dict[str, object]:
    """How many records carry each provenance field, and how many leave it empty.

    ``file_checksum`` is called out separately because an empty checksum means a
    record cannot be traced to a byte-identical source file, however complete
    the acquisition manifest is.
    """
    fields = ("source_url", "acquired_at", "file_checksum", "file_path")
    populated = {
        field: sum(1 for r in records if getattr(r.provenance, field).strip()) for field in fields
    }
    return {
        "records": len(records),
        "populated": populated,
        "empty": {field: len(records) - n for field, n in populated.items()},
        "datasets_without_checksum": sorted(
            {r.dataset for r in records if not r.provenance.file_checksum.strip()}
        ),
    }


def grouping_summary(records: Sequence[ParallelRecord]) -> dict[str, dict[str, object]]:
    """Document-group structure per dataset, and how groups spread across splits."""
    by_dataset: defaultdict[str, Counter[str]] = defaultdict(Counter)
    group_splits: defaultdict[str, set[str]] = defaultdict(set)
    for record in records:
        by_dataset[record.dataset][record.doc_id] += 1
        group_splits[record.doc_id].add(record.split.value)

    out: dict[str, dict[str, object]] = {}
    for dataset, groups in sorted(by_dataset.items()):
        sizes = list(groups.values())
        straddling = sorted(doc for doc in groups if len(group_splits[doc]) > 1)
        out[dataset] = {
            "records": sum(sizes),
            "document_groups": len(sizes),
            "singleton_groups": sum(1 for n in sizes if n == 1),
            "singleton_fraction": round(sum(1 for n in sizes if n == 1) / len(sizes), 4),
            "largest_group": max(sizes),
            "groups_in_more_than_one_split": len(straddling),
            "example_straddling_groups": straddling[:5],
        }
    return out


@dataclass(frozen=True, slots=True)
class OverlapReport:
    """Overlap between a candidate set and a reserved set, by strictness."""

    reserved: str
    candidates: int
    exact_pairs: int
    direction_agnostic_pairs: int
    amharic_side_only: int
    oromo_side_only: int
    near_duplicate_amharic: int
    shared_document_groups: int

    @property
    def clean(self) -> bool:
        return (
            self.exact_pairs
            == self.direction_agnostic_pairs
            == self.amharic_side_only
            == self.oromo_side_only
            == self.near_duplicate_amharic
            == self.shared_document_groups
            == 0
        )

    def describe(self) -> dict[str, object]:
        return {
            "reserved_set": self.reserved,
            "candidates_checked": self.candidates,
            "exact_pair_overlap": self.exact_pairs,
            "direction_agnostic_pair_overlap": self.direction_agnostic_pairs,
            "amharic_sentence_overlap": self.amharic_side_only,
            "oromo_sentence_overlap": self.oromo_side_only,
            "near_duplicate_amharic_over_threshold": self.near_duplicate_amharic,
            "shared_document_groups": self.shared_document_groups,
            "isolated": self.clean,
            "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        }


def _near_duplicate_hits(
    candidates: Sequence[ParallelRecord],
    reserved: Sequence[ParallelRecord],
    *,
    threshold: float,
) -> int:
    """Candidates whose Amharic side is near-identical to a reserved sentence.

    Blocked by shared leading shingles, the same bounded method the pipeline
    uses. Recall is therefore not exhaustive, which is the point of reporting the
    threshold next to the count.
    """
    buckets: defaultdict[str, list[frozenset[str]]] = defaultdict(list)
    for record in reserved:
        signature = shingles(record.text(AMHARIC))
        if not signature:
            continue
        for key in sorted(signature)[:_NEAR_MISS_BUCKET_SHINGLES] or [""]:
            buckets[key].append(signature)

    hits = 0
    for record in candidates:
        signature = shingles(record.text(AMHARIC))
        if not signature:
            continue
        keys = sorted(signature)[:_NEAR_MISS_BUCKET_SHINGLES] or [""]
        if any(jaccard(signature, other) >= threshold for key in keys for other in buckets[key]):
            hits += 1
    return hits


def overlap(
    name: str,
    candidates: Sequence[ParallelRecord],
    reserved: Sequence[ParallelRecord],
    *,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> OverlapReport:
    """Measure every kind of overlap between ``candidates`` and ``reserved``.

    Five independent checks, because each can fire while the others are clean:
    the whole pair, the pair in either direction, each language's sentence alone,
    near duplication on the Amharic side, and document-group membership.
    """
    reserved_pairs = {normalized_key(r) for r in reserved}
    reserved_either = {direction_agnostic_key(r) for r in reserved}
    reserved_am = {_canonical(r.text(AMHARIC)) for r in reserved}
    reserved_om = {_canonical(r.text(OROMO)) for r in reserved}
    reserved_docs = {r.doc_id for r in reserved}

    return OverlapReport(
        reserved=name,
        candidates=len(candidates),
        exact_pairs=sum(1 for r in candidates if normalized_key(r) in reserved_pairs),
        direction_agnostic_pairs=sum(
            1 for r in candidates if direction_agnostic_key(r) in reserved_either
        ),
        amharic_side_only=sum(1 for r in candidates if _canonical(r.text(AMHARIC)) in reserved_am),
        oromo_side_only=sum(1 for r in candidates if _canonical(r.text(OROMO)) in reserved_om),
        near_duplicate_amharic=_near_duplicate_hits(candidates, reserved, threshold=threshold),
        shared_document_groups=len({r.doc_id for r in candidates} & reserved_docs),
    )


def duplicate_rates(records: Sequence[ParallelRecord]) -> dict[str, object]:
    """Recompute exact-duplicate rates inside the accepted corpus.

    The accepted corpus should contain no exact duplicate at all, under either
    the raw or the normalized key. A non-zero count here means deduplication did
    not do what the previous round reported.
    """
    normalized: Counter[str] = Counter(normalized_key(r) for r in records)
    raw: Counter[str] = Counter(
        hashlib.sha256(f"{r.raw_am}\x00{r.raw_om}".encode()).hexdigest() for r in records
    )
    either: Counter[str] = Counter(direction_agnostic_key(r) for r in records)
    return {
        "records": len(records),
        "duplicate_groups_normalized": sum(1 for n in normalized.values() if n > 1),
        "duplicate_records_normalized": sum(n - 1 for n in normalized.values() if n > 1),
        "duplicate_groups_raw": sum(1 for n in raw.values() if n > 1),
        "duplicate_records_raw": sum(n - 1 for n in raw.values() if n > 1),
        "duplicate_records_direction_agnostic": sum(n - 1 for n in either.values() if n > 1),
    }


def repeated_sentence_sides(records: Sequence[ParallelRecord]) -> dict[str, object]:
    """Sentences reused across different pairs, counted per side.

    A target sentence serving several distinct sources is the defect that
    produced Round 02's leakage failure. It is a corpus property worth measuring
    in its own right, not only at split boundaries.
    """
    am: Counter[str] = Counter(_canonical(r.text(AMHARIC)) for r in records)
    om: Counter[str] = Counter(_canonical(r.text(OROMO)) for r in records)
    return {
        "distinct_amharic_sentences": len(am),
        "distinct_oromo_sentences": len(om),
        "amharic_sentences_used_more_than_once": sum(1 for n in am.values() if n > 1),
        "oromo_sentences_used_more_than_once": sum(1 for n in om.values() if n > 1),
        "max_pairs_sharing_one_amharic_sentence": max(am.values(), default=0),
        "max_pairs_sharing_one_oromo_sentence": max(om.values(), default=0),
    }


def license_inventory(records: Sequence[ParallelRecord]) -> list[dict[str, object]]:
    """Licence identifier per dataset, as the records themselves record it."""
    by_dataset: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        by_dataset[record.dataset][record.license_id] += 1
    return [
        {
            "dataset": dataset,
            "license_ids": dict(sorted(licenses.items())),
            "records": sum(licenses.values()),
            "single_license": len(licenses) == 1,
        }
        for dataset, licenses in sorted(by_dataset.items())
    ]


def load_view(
    *,
    corpus: Path,
    quarantine: Path,
    excluded: Path,
    benchmark: Path,
) -> CorpusView:
    """Read every pipeline output. Missing files are an error, not an empty set."""
    for path in (corpus, quarantine, excluded, benchmark):
        if not path.is_file():
            raise FileNotFoundError(f"{path} does not exist; nothing can be verified")
    return CorpusView(
        corpus=tuple(read_jsonl(corpus)),
        quarantined=tuple(read_jsonl(quarantine)),
        excluded=tuple(read_jsonl(excluded)),
        benchmark=tuple(read_jsonl(benchmark)),
    )


def reported_claims(path: Path) -> dict[str, int]:
    """Read the reported Round 02 numbers this audit tests against.

    Kept in a file rather than in code so the claims being tested are visible
    and editable without touching the verification logic.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object of claim name to integer")
    return {str(k): int(str(v)) for k, v in payload.items()}


def verify_counts(view: CorpusView, claims: Mapping[str, int]) -> AuditReport:
    """Compare every reported count against the recomputed one."""
    counts = split_counts(view.corpus)
    matrix = dataset_split_matrix(view.corpus)
    religious = sum(1 for r in view.corpus if r.domain == "religious")
    train = view.split(Split.TRAIN)
    religious_train = sum(1 for r in train if r.domain == "religious")

    measured: dict[str, int] = {
        "accepted_pairs": len(view.corpus),
        "train_pairs": counts.get("train", 0),
        "validation_pairs": counts.get("validation", 0),
        "test_pairs": counts.get("test", 0),
        "reserved_flores_pairs": len(view.benchmark),
        "candidate_records": view.candidates,
        "quarantined_records": len(view.quarantined),
        "excluded_records": len(view.excluded),
        "religious_records_corpus": religious,
        "religious_percent_corpus": round(100 * religious / len(view.corpus)),
        "religious_percent_train": round(100 * religious_train / len(train)),
        "tico19_validation_records": matrix.get("tico19", {}).get("validation", 0),
    }

    checks = [
        Check(
            claim=name,
            expected=claims.get(name),
            measured=value,
            source="data/processed/*.jsonl, data/benchmarks/flores200.jsonl",
            note=(
                "Round 02 reported the whole-corpus religious share. The training "
                "split is a different number and is the one a model is exposed to."
                if name.startswith("religious_percent")
                else ""
            ),
        )
        for name, value in measured.items()
    ]
    return AuditReport.of("round02_counts", checks)
