"""Deduplication and leakage prevention.

Four distinct jobs, kept separate because they fail in different ways:

**Exact duplication**, within and across sources, on both raw and normalized
text. Normalized hashing catches pairs that differ only by whitespace or
homophone spelling, which raw hashing misses.

**Near duplication**, by character-shingle Jaccard similarity. Religious text
reuses phrasing heavily, so a random split of Bible verses puts paraphrases on
both sides of it. This is the most important check for our largest source.

**Benchmark exclusion.** No sentence from an evaluation benchmark may appear in
training data, in either language, under any normalization.

**Reverse-direction leakage.** A bidirectional system trains on each pair twice,
once per direction. If a pair is in training as Amharic to Oromo and in test as
Oromo to Amharic, the model has seen the test answer. Keying on *unordered*
content makes a reversed copy collide with its original, so it cannot cross a
split boundary.

The first occurrence of a duplicate is always kept and its provenance preserved;
later occurrences are flagged, never erased.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from fidelqubee.collection.filtering import StageCounts
from fidelqubee.collection.schema import Flag, ParallelRecord, Split

SHINGLE_SIZE = 5
DEFAULT_NEAR_DUPLICATE_THRESHOLD = 0.85
MIN_DATASETS_FOR_OVERLAP = 2


def _digest(*parts: str) -> str:
    sink = hashlib.sha256()
    for part in parts:
        sink.update(part.encode("utf-8"))
        sink.update(b"\x00")
    return sink.hexdigest()


def normalized_key(record: ParallelRecord) -> str:
    """Content key over normalized text where available, else raw.

    Whitespace is collapsed and case folded so that cosmetic differences do not
    hide a duplicate.
    """
    am = record.norm_am if record.norm_am is not None else record.raw_am
    om = record.norm_om if record.norm_om is not None else record.raw_om
    return _digest(_canonical(am), _canonical(om))


def raw_key(record: ParallelRecord) -> str:
    return _digest(record.raw_am, record.raw_om)


def direction_agnostic_key(record: ParallelRecord) -> str:
    """A key identical for a pair and for its reverse.

    The two sides are sorted before hashing, so ``(am, om)`` and ``(om, am)``
    produce the same key. This is what prevents a reversed training example from
    sitting opposite its own test pair.
    """
    am = _canonical(record.norm_am if record.norm_am is not None else record.raw_am)
    om = _canonical(record.norm_om if record.norm_om is not None else record.raw_om)
    first, second = sorted((am, om))
    return _digest(first, second)


def _canonical(text: str) -> str:
    return " ".join(text.split()).casefold()


def amharic_text(record: ParallelRecord) -> str:
    """The Amharic side as near-duplicate detection should see it.

    Normalized where available, because two verses differing only by homophone
    spelling are the same text for training purposes.
    """
    return record.norm_am if record.norm_am is not None else record.raw_am


def shingles(text: str, size: int = SHINGLE_SIZE) -> frozenset[str]:
    """Character shingles of ``text``, for Jaccard similarity."""
    canonical = _canonical(text)
    if len(canonical) < size:
        return frozenset({canonical} if canonical else set())
    return frozenset(canonical[i : i + size] for i in range(len(canonical) - size + 1))


def jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left and not right:
        return 1.0
    union = len(left | right)
    return len(left & right) / union if union else 0.0


def mark_exact_duplicates(
    records: Iterable[ParallelRecord],
) -> tuple[list[ParallelRecord], StageCounts]:
    """Flag every record whose content was already seen, keeping the first.

    Checks the raw key and the normalized key. A record that is a duplicate under
    normalization but not under raw text is still a duplicate for training
    purposes, because the model sees normalized text.
    """
    seen_raw: set[str] = set()
    seen_norm: set[str] = set()
    counts: Counter[Flag] = Counter()
    out: list[ParallelRecord] = []
    examined = 0

    for record in records:
        examined += 1
        rk, nk = raw_key(record), normalized_key(record)
        if rk in seen_raw or nk in seen_norm:
            counts[Flag.EXACT_DUPLICATE] += 1
            out.append(record.with_flags(Flag.EXACT_DUPLICATE))
        else:
            out.append(record)
        seen_raw.add(rk)
        seen_norm.add(nk)

    return out, StageCounts("exact_deduplication", examined, dict(counts))


def mark_near_duplicates(
    records: Sequence[ParallelRecord],
    *,
    threshold: float = DEFAULT_NEAR_DUPLICATE_THRESHOLD,
    bucket_shingles: int = 2,
) -> tuple[list[ParallelRecord], StageCounts]:
    """Flag records whose Amharic side is near-identical to an earlier record.

    Candidates are blocked by shared leading shingles so the comparison is not
    quadratic over the whole corpus. Blocking can miss a pair whose beginnings
    differ entirely; that is a recall limitation of the method and is recorded in
    ``docs/methodology/data-quality.md`` rather than described as exhaustive.
    """
    buckets: defaultdict[str, list[tuple[int, frozenset[str]]]] = defaultdict(list)
    counts: Counter[Flag] = Counter()
    out = list(records)

    for index, record in enumerate(records):
        if Flag.EXACT_DUPLICATE in record.flags:
            continue
        signature = shingles(amharic_text(record))
        if not signature:
            continue
        keys = sorted(signature)[:bucket_shingles] or [""]
        is_duplicate = False
        for key in keys:
            if any(jaccard(signature, other) >= threshold for _, other in buckets[key]):
                is_duplicate = True
                break
        if is_duplicate:
            counts[Flag.NEAR_DUPLICATE] += 1
            out[index] = record.with_flags(Flag.NEAR_DUPLICATE)
        else:
            for key in keys:
                buckets[key].append((index, signature))

    return out, StageCounts("near_deduplication", len(records), dict(counts))


@dataclass(frozen=True, slots=True)
class BenchmarkIndex:
    """Sentence keys reserved by evaluation benchmarks, in both languages.

    Built once, before any training data is assembled, from the benchmark splits
    themselves. Indexing single sentences rather than pairs is deliberate: a
    mined pair that reuses a FLORES sentence on one side only is still
    contamination.
    """

    name: str
    amharic: frozenset[str]
    oromo: frozenset[str]

    @classmethod
    def build(cls, name: str, amharic: Iterable[str], oromo: Iterable[str]) -> BenchmarkIndex:
        return cls(
            name=name,
            amharic=frozenset(_canonical(t) for t in amharic if t.strip()),
            oromo=frozenset(_canonical(t) for t in oromo if t.strip()),
        )

    def contains(self, record: ParallelRecord) -> bool:
        am = _canonical(record.norm_am or record.raw_am)
        om = _canonical(record.norm_om or record.raw_om)
        return am in self.amharic or om in self.oromo

    @property
    def size(self) -> int:
        return len(self.amharic) + len(self.oromo)


def mark_benchmark_overlap(
    records: Iterable[ParallelRecord], indexes: Sequence[BenchmarkIndex]
) -> tuple[list[ParallelRecord], StageCounts, dict[str, int]]:
    """Flag any record sharing a sentence with a reserved benchmark.

    Returns the records, the stage counts, and per-benchmark overlap counts, so a
    report can state which benchmark was contaminated and by how much rather than
    only that contamination occurred.
    """
    counts: Counter[Flag] = Counter()
    per_benchmark: Counter[str] = Counter()
    out: list[ParallelRecord] = []
    examined = 0

    for record in records:
        examined += 1
        hits = [index.name for index in indexes if index.contains(record)]
        if hits:
            counts[Flag.BENCHMARK_OVERLAP] += 1
            for name in hits:
                per_benchmark[name] += 1
            out.append(record.with_flags(Flag.BENCHMARK_OVERLAP))
        else:
            out.append(record)

    return (
        out,
        StageCounts("benchmark_decontamination", examined, dict(counts)),
        dict(per_benchmark),
    )


def mark_reverse_leakage(
    records: Iterable[ParallelRecord], reserved: Iterable[ParallelRecord]
) -> tuple[list[ParallelRecord], StageCounts]:
    """Flag records that collide with a reserved pair in either direction.

    ``reserved`` is the set of pairs already committed to evaluation. A training
    candidate matching one of them under :func:`direction_agnostic_key` would
    leak, whichever way round it is written.
    """
    reserved_keys = {direction_agnostic_key(record) for record in reserved}
    counts: Counter[Flag] = Counter()
    out: list[ParallelRecord] = []
    examined = 0

    for record in records:
        examined += 1
        if direction_agnostic_key(record) in reserved_keys:
            counts[Flag.REVERSE_LEAKAGE] += 1
            out.append(record.with_flags(Flag.REVERSE_LEAKAGE))
        else:
            out.append(record)

    return out, StageCounts("reverse_direction_leakage", examined, dict(counts))


def sentence_keys(records: Iterable[ParallelRecord]) -> set[str]:
    """Every distinct sentence in ``records``, from either side, canonicalized."""
    keys: set[str] = set()
    for record in records:
        for text in (record.norm_am or record.raw_am, record.norm_om or record.raw_om):
            if text.strip():
                keys.add(_canonical(text))
    return keys


def demote_leaking_training_records(
    records: Sequence[ParallelRecord],
) -> tuple[list[ParallelRecord], StageCounts]:
    """Move any training record that reuses a held-out sentence out of training.

    **Why this stage is needed.** Deduplication keys on the *pair*, so two records
    with different Amharic sentences but the **same** Afaan Oromoo translation are
    not duplicates and both survive. Splitting then assigns them independently,
    because each is its own document group in a corpus without document
    structure. The result is a training record whose target sentence is a
    held-out target sentence, which inflates any score computed on it.

    Measured on this project's corpus: two ``aau_jw_bible`` records, both cases of
    two distinct Amharic verses carrying one Oromo rendering.

    **The resolution favours the benchmark.** The training copy is excluded and
    the held-out copy is kept, because evaluation integrity is worth more than
    two training pairs. The excluded record keeps its text, flags and provenance,
    so the decision stays auditable.
    """
    held_out = [r for r in records if r.split in (Split.VALIDATION, Split.TEST)]
    held_keys = sentence_keys(held_out)
    counts: Counter[Flag] = Counter()
    out: list[ParallelRecord] = []

    for record in records:
        if record.split is not Split.TRAIN:
            out.append(record)
            continue
        own = {
            _canonical(text)
            for text in (
                record.norm_am or record.raw_am,
                record.norm_om or record.raw_om,
            )
            if text.strip()
        }
        if own & held_keys:
            counts[Flag.BENCHMARK_OVERLAP] += 1
            out.append(replace(record.with_flags(Flag.BENCHMARK_OVERLAP), split=Split.EXCLUDED))
        else:
            out.append(record)

    return out, StageCounts("held_out_sentence_collisions", len(records), dict(counts))


def cross_source_duplicates(
    records: Iterable[ParallelRecord],
) -> dict[tuple[str, str], int]:
    """Count content shared between each pair of datasets.

    Measures how much of each corpus is a repackaging of another, which Round 01
    found to be the case for one mined source. Reported rather than acted upon:
    which copy to keep is a licensing and provenance decision, not an automatic
    one.
    """
    by_key: defaultdict[str, set[str]] = defaultdict(set)
    for record in records:
        by_key[normalized_key(record)].add(record.dataset)

    overlaps: Counter[tuple[str, str]] = Counter()
    for datasets in by_key.values():
        if len(datasets) < MIN_DATASETS_FOR_OVERLAP:
            continue
        ordered = sorted(datasets)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1 :]:
                overlaps[(left, right)] += 1
    return dict(overlaps)


def group_sizes(records: Iterable[ParallelRecord]) -> Mapping[str, int]:
    """Record count per ``doc_id``, the unit that splitting must not break."""
    sizes: Counter[str] = Counter()
    for record in records:
        sizes[record.doc_id] += 1
    return dict(sizes)


def assert_no_leakage(
    train: Sequence[ParallelRecord],
    held_out: Sequence[ParallelRecord],
) -> None:
    """Raise if any training record collides with a held-out record.

    Three checks, in increasing breadth:

    **Whole pair, either direction.** The same pair, however it is written round.

    **Either side alone.** A training pair reusing a held-out *sentence* on one
    side only, with a different translation on the other, is still contamination:
    the model has seen the evaluation input. This check exists because the
    whole-pair check cannot see it, and this function is the last gate before
    training data is written, so it must be no weaker than
    :func:`mark_benchmark_overlap`, which indexes single sentences.

    **Document membership.** Two different sentences from one document on
    opposite sides of the split still leak context.
    """
    held_content = {direction_agnostic_key(r) for r in held_out}
    held_docs = {r.doc_id for r in held_out}
    held_sentences = {
        _canonical(text)
        for record in held_out
        for text in (
            record.norm_am or record.raw_am,
            record.norm_om or record.raw_om,
        )
        if text.strip()
    }

    content_leaks = [r.pair_id for r in train if direction_agnostic_key(r) in held_content]
    if content_leaks:
        raise LeakageError(
            f"{len(content_leaks)} training record(s) share content with held-out "
            f"data, in some direction; first: {content_leaks[:5]}"
        )

    sentence_leaks = [
        r.pair_id
        for r in train
        if _canonical(r.norm_am or r.raw_am) in held_sentences
        or _canonical(r.norm_om or r.raw_om) in held_sentences
    ]
    if sentence_leaks:
        raise LeakageError(
            f"{len(sentence_leaks)} training record(s) reuse a held-out sentence on "
            f"one side; first: {sentence_leaks[:5]}"
        )

    document_leaks = sorted({r.doc_id for r in train if r.doc_id in held_docs})
    if document_leaks:
        raise LeakageError(
            f"{len(document_leaks)} document group(s) appear in both training and "
            f"held-out data; first: {document_leaks[:5]}"
        )


class LeakageError(RuntimeError):
    """Training data overlaps data reserved for evaluation."""
