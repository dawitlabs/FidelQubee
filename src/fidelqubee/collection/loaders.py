"""Parse each acquired source into canonical :class:`ParallelRecord` objects.

Every loader is responsible for three things beyond parsing: carrying the
source's licence and domain onto each record, recording a ``source_record_id``
precise enough to find the line again in the original file, and assigning a
``doc_id``.

**On ``doc_id`` honesty.** Where a source supplies document structure, it is
used. Where it does not, every record becomes its own group and
:func:`fidelqubee.collection.splits.grouping_quality` reports a singleton
fraction of 1.0 for that dataset. No pseudo-document structure is invented by
chunking consecutive lines: that would fabricate a guarantee the data cannot
support, and it would hide the fact that near-duplicate detection is doing all
the leakage work for that source.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from fidelqubee.collection.acquire import read_lines
from fidelqubee.collection.schema import (
    ParallelRecord,
    Provenance,
    compute_pair_id,
)
from fidelqubee.collection.sources import Source


class LoaderError(RuntimeError):
    """A source's files are not shaped the way the loader requires."""


@dataclass(frozen=True, slots=True)
class LoadResult:
    """Records parsed, and what was skipped while parsing.

    ``skipped_blank`` counts input lines that were empty on one or both sides.
    They are reported rather than silently absorbed, because a high count means
    the files are not aligned the way the loader assumed.
    """

    records: tuple[ParallelRecord, ...]
    lines_read: int
    skipped_blank: int

    def describe(self) -> dict[str, int]:
        return {
            "records": len(self.records),
            "lines_read": self.lines_read,
            "skipped_blank": self.skipped_blank,
        }


def _provenance(source: Source, path: Path, checksum: str, acquired_at: str) -> Provenance:
    return Provenance(
        source_url=source.canonical_url,
        acquired_at=acquired_at,
        file_checksum=checksum,
        file_path=str(path),
    )


def load_line_aligned(
    source: Source,
    amharic_path: Path,
    oromo_path: Path,
    *,
    checksum: str = "",
    acquired_at: str = "",
) -> LoadResult:
    """Load two files whose Nth lines are translations of each other.

    Raises :class:`LoaderError` if the files differ in length, because that means
    the alignment assumption is false and every record after the divergence would
    be silently mispaired.
    """
    am_lines = list(read_lines(amharic_path))
    om_lines = list(read_lines(oromo_path))
    if len(am_lines) != len(om_lines):
        raise LoaderError(
            f"{source.dataset_id}: {amharic_path.name} has {len(am_lines)} lines but "
            f"{oromo_path.name} has {len(om_lines)}. The files are not line-aligned, "
            "so no pairing can be trusted."
        )

    provenance = _provenance(source, amharic_path, checksum, acquired_at)
    records: list[ParallelRecord] = []
    skipped = 0

    for number, (am, om) in enumerate(zip(am_lines, om_lines, strict=True), start=1):
        if not am.strip() or not om.strip():
            skipped += 1
            continue
        record_id = f"{amharic_path.parent.name}:{number}"
        records.append(
            ParallelRecord(
                pair_id=compute_pair_id(source.dataset_id, am, om),
                dataset=source.dataset_id,
                source_record_id=record_id,
                raw_am=am,
                raw_om=om,
                doc_id=f"{source.dataset_id}:{record_id}",
                domain=source.domain,
                license_id=source.license_id,
                align_method=source.alignment_method,
                provenance=provenance,
            )
        )

    return LoadResult(tuple(records), len(am_lines), skipped)


def load_tsv_pairs(
    source: Source,
    path: Path,
    *,
    amharic_column: int = 0,
    oromo_column: int = 1,
    checksum: str = "",
    acquired_at: str = "",
) -> LoadResult:
    """Load a two-column TSV of Amharic and Afaan Oromoo text."""
    provenance = _provenance(source, path, checksum, acquired_at)
    records: list[ParallelRecord] = []
    skipped = 0
    lines = 0
    needed = max(amharic_column, oromo_column) + 1

    with path.open(encoding="utf-8", newline="") as handle:
        for number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            lines += 1
            if len(row) < needed:
                skipped += 1
                continue
            am, om = row[amharic_column], row[oromo_column]
            if not am.strip() or not om.strip():
                skipped += 1
                continue
            records.append(
                ParallelRecord(
                    pair_id=compute_pair_id(source.dataset_id, am, om),
                    dataset=source.dataset_id,
                    source_record_id=f"{path.name}:{number}",
                    raw_am=am,
                    raw_om=om,
                    doc_id=f"{source.dataset_id}:{path.name}:{number}",
                    domain=source.domain,
                    license_id=source.license_id,
                    align_method=source.alignment_method,
                    provenance=provenance,
                )
            )

    return LoadResult(tuple(records), lines, skipped)


@dataclass(frozen=True, slots=True)
class MultiParallelRow:
    """One source sentence and its translations, keyed by language.

    Used for corpora such as TICO-19 and FLORES-200 that translate a common
    source into many languages. Joining two target languages on the shared key
    yields a direct pair whose two sides are **both translations of the same
    third-language source**, which is a provenance fact that must travel with
    the data; see ``docs/research/dataset-registry.md``.
    """

    key: str
    document: str
    texts: dict[str, str]


def join_multiparallel(
    source: Source,
    rows: Sequence[MultiParallelRow],
    *,
    amharic_language: str,
    oromo_language: str,
    align_method: str,
    checksum: str = "",
    acquired_at: str = "",
    file_path: str = "",
) -> LoadResult:
    """Pair two target languages of a multi-parallel corpus on the shared key."""
    provenance = Provenance(
        source_url=source.canonical_url,
        acquired_at=acquired_at,
        file_checksum=checksum,
        file_path=file_path,
    )
    records: list[ParallelRecord] = []
    skipped = 0

    for row in rows:
        am = row.texts.get(amharic_language, "")
        om = row.texts.get(oromo_language, "")
        if not am.strip() or not om.strip():
            skipped += 1
            continue
        records.append(
            ParallelRecord(
                pair_id=compute_pair_id(source.dataset_id, am, om),
                dataset=source.dataset_id,
                source_record_id=row.key,
                raw_am=am,
                raw_om=om,
                doc_id=f"{source.dataset_id}:{row.document}",
                domain=source.domain,
                license_id=source.license_id,
                align_method=align_method,
                provenance=provenance,
            )
        )

    return LoadResult(tuple(records), len(rows), skipped)


def read_tico_tsv(path: Path) -> Iterator[tuple[str, str, str, str]]:
    """Yield ``(string_id, url, source_text, target_text)`` from a TICO-19 TSV.

    Column names are read from the header rather than assumed by position, so a
    change in column order upstream fails loudly instead of silently swapping the
    source and target sides.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise LoaderError(f"{path}: file has no header row")
        required = {"sourceString", "targetString", "stringID"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise LoaderError(
                f"{path}: missing expected column(s) {sorted(missing)}; found {reader.fieldnames}"
            )
        for row in reader:
            yield (
                row.get("stringID") or "",
                row.get("url") or "",
                row.get("sourceString") or "",
                row.get("targetString") or "",
            )


def document_from_url(url: str) -> str:
    """A document identifier derived from a source URL.

    TICO-19 records the URL of the document each sentence came from, which is
    real document structure and is used as the grouping key.
    """
    cleaned = url.strip()
    return cleaned or "unknown-document"


TICO_LANGUAGE_FILE_CODES: Mapping[str, str] = {
    "amh": "am",
    "gaz": "om",
    "som": "so",
    "tir": "ti",
}
"""Our language labels mapped to the two-letter codes in TICO-19's filenames."""


def read_tico_split(root: Path, split: str) -> dict[str, list[str]]:
    """Sentences per language label from one official TICO-19 split.

    TICO-19 ships one ``en-xx`` file per target language, all translated from the
    same English source sentences, so the English side is read from any one of
    them. Reading the split by its official directory name is deliberate: a
    claim about "the TICO-19 test split" has to come from the file the corpus
    calls the test split, not from a sample someone drew.

    Returns a plain dict so a caller can measure it; the sentences keep file
    order, which is what makes an overlap measurement against another split
    reproducible.
    """
    texts: dict[str, list[str]] = {}
    for label, code in TICO_LANGUAGE_FILE_CODES.items():
        path = root / split / f"{split}.en-{code}.tsv"
        if not path.exists():
            raise LoaderError(f"missing TICO-19 file: {path}")
        texts[label] = [target.strip() for _, _, _, target in read_tico_tsv(path) if target.strip()]
    english_source = root / split / f"{split}.en-{TICO_LANGUAGE_FILE_CODES['amh']}.tsv"
    texts["eng"] = [
        source.strip() for _, _, source, _ in read_tico_tsv(english_source) if source.strip()
    ]
    return texts
