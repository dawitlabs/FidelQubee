"""Corpus acquisition, the parallel-sentence schema, and quality control.

The pipeline runs in stages, each of which records what it did rather than
mutating data in place:

``sources`` registers every corpus with its licence, provenance and blockers.
``acquire`` downloads and extracts it reproducibly, failing loudly.
``loaders`` parses each source into the canonical ``schema.ParallelRecord``.
``langid`` identifies the language of each side. ``filtering`` applies quality
rules that flag rather than delete. ``dedup`` removes duplicates and blocks
benchmark and reverse-direction leakage. ``splits`` assigns train, validation
and test deterministically at document granularity. ``stats`` measures the
result.
"""

from fidelqubee.collection import (
    acquire,
    dedup,
    filtering,
    langid,
    loaders,
    sampling,
    schema,
    scraping,
    sources,
    splits,
    stats,
)

__all__ = [
    "acquire",
    "dedup",
    "filtering",
    "langid",
    "loaders",
    "sampling",
    "schema",
    "scraping",
    "sources",
    "splits",
    "stats",
]
