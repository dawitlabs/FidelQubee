"""Typed record construction for tests.

Lives in its own module rather than in ``conftest.py`` so that the protocol can
be imported for annotation. ``mypy_path`` in ``pyproject.toml`` makes it
resolvable; pytest already puts ``tests/`` on the path because a conftest sits
there.
"""

from __future__ import annotations

from typing import Protocol

from fidelqubee.collection.schema import (
    Flag,
    LidResult,
    ParallelRecord,
    Provenance,
    Split,
    compute_pair_id,
)

AMHARIC_SENTENCE = "ይህ የአማርኛ ዓረፍተ ነገር ነው"
OROMO_SENTENCE = "Kun hima afaan Oromoo ti"

DEFAULT_PROVENANCE = Provenance(
    source_url="https://example.invalid/corpus.zip",
    acquired_at="2026-12-07T00:00:00+00:00",
    file_checksum="0" * 64,
    file_path="data/raw/example/corpus.zip",
)


class MakeRecord(Protocol):
    """The signature of the ``make_record`` fixture."""

    def __call__(
        self,
        raw_am: str = ...,
        raw_om: str = ...,
        *,
        dataset: str = ...,
        source_record_id: str | None = ...,
        doc_id: str = ...,
        domain: str = ...,
        license_id: str = ...,
        align_method: str = ...,
        norm_am: str | None = ...,
        norm_om: str | None = ...,
        lid_am: str | None = ...,
        lid_om: str | None = ...,
        lid_confidence: float = ...,
        flags: tuple[Flag, ...] = ...,
        split: Split = ...,
    ) -> ParallelRecord: ...


def build_record(
    raw_am: str = AMHARIC_SENTENCE,
    raw_om: str = OROMO_SENTENCE,
    *,
    dataset: str = "test_source",
    source_record_id: str | None = None,
    doc_id: str = "doc-1",
    domain: str = "general",
    license_id: str = "CC0-1.0",
    align_method: str = "human_translation",
    norm_am: str | None = None,
    norm_om: str | None = None,
    lid_am: str | None = None,
    lid_om: str | None = None,
    lid_confidence: float = 0.99,
    flags: tuple[Flag, ...] = (),
    split: Split = Split.UNASSIGNED,
) -> ParallelRecord:
    """Build a record, defaulting every field a test does not care about."""
    return ParallelRecord(
        pair_id=compute_pair_id(dataset, raw_am, raw_om),
        dataset=dataset,
        source_record_id=source_record_id or f"{dataset}:0",
        raw_am=raw_am,
        raw_om=raw_om,
        doc_id=doc_id,
        domain=domain,
        license_id=license_id,
        align_method=align_method,
        provenance=DEFAULT_PROVENANCE,
        norm_am=norm_am if norm_am is not None else raw_am,
        norm_om=norm_om if norm_om is not None else raw_om,
        lid_am=LidResult(lid_am, lid_confidence, "test-detector") if lid_am else None,
        lid_om=LidResult(lid_om, lid_confidence, "test-detector") if lid_om else None,
        flags=flags,
        split=split,
    )
