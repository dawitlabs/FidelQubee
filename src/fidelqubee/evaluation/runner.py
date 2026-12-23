"""Run a benchmark so that an interrupted run is recoverable and an incomplete one says so.

**Predictions are matched to references by identifier, never by position.** A
resumed run, a reordered batch or a dropped example all break positional
alignment, and the symptom of broken alignment is a plausible, wrong score.
:func:`align` therefore keys on ``example_id`` and raises on a missing or
duplicated prediction rather than scoring whatever lined up.

**A partial run is partial in the artifact, not just in the operator's memory.**
:class:`RunReport` carries the expected count, the predicted count and a
``complete`` flag; nothing downstream can read a 400-sentence run as a
1,012-sentence one.

**Writes are atomic and append-only.** Each batch is appended to a JSONL file
through a temporary file and ``os.replace``, so an interruption mid-write leaves
the previous complete state rather than a truncated last line. Resuming reads the
identifiers already present and skips exactly those, which means difficult
examples cannot be skipped to improve a score: skipping is driven by what has
been *answered*, never by what is hard.

**Nothing restricted is written inside the repository's tracked contents.**
Output paths default under ``artifacts/`` and ``data/``, both gitignored.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from fidelqubee.inference.session import (
    FULL_PRECISION,
    Direction,
    Translation,
    TranslationSession,
)

PROGRESS_EVERY = 5
"""Batches between progress reports. A silent long run is indistinguishable from
a hung one, which is how a working run gets killed."""


class BenchmarkError(RuntimeError):
    """A benchmark could not be loaded, or predictions do not match references."""


@dataclass(frozen=True, slots=True)
class Example:
    """One benchmark sentence pair in one direction.

    :param example_id: stable across runs and resumes, and derived from the
        benchmark's own pair identifier plus the direction rather than from
        position. Two directions over the same pair are two examples.
    """

    example_id: str
    source: str
    reference: str
    direction_name: str
    benchmark: str
    split: str


@dataclass(frozen=True, slots=True)
class Benchmark:
    """An immutable, content-addressed set of examples.

    :param content_sha256: hash of the exact scored content, so a score can be
        tied to the references it was computed against. Computed from the
        identifiers and both sides in sorted order, so it is invariant to file
        ordering and sensitive to any edit of any sentence.
    """

    name: str
    split: str
    direction: Direction
    examples: tuple[Example, ...]
    content_sha256: str
    source_path: str

    def describe(self) -> dict[str, object]:
        return {
            "benchmark": self.name,
            "official_split": self.split,
            "direction": self.direction.name,
            "examples": len(self.examples),
            "content_sha256": self.content_sha256,
            "source": self.source_path,
        }


def official_split(record: dict[str, object]) -> str:
    """Read the official FLORES-200 split from the record's document id.

    ``record["split"]`` is the project's train/validation/test assignment and
    reads ``test`` for every benchmark row, so keying on it collapses 997 dev
    and 1,012 devtest sentences into one set. The official distinction lives in
    ``doc_id`` and in ``source_record_id``, and Phase H requires it preserved.
    """
    doc = str(record.get("doc_id", ""))
    _, _, suffix = doc.partition(":")
    if suffix:
        return suffix
    return str(record.get("source_record_id", "")).partition(":")[0] or "unknown"


def load_benchmark(
    path: Path,
    *,
    direction: Direction,
    split: str,
    name: str = "flores200",
    limit: int | None = None,
    offset: int = 0,
) -> Benchmark:
    """Load one official split in one direction, in deterministic order.

    :param limit: take the first ``limit`` examples *after* sorting by
        identifier, for a development subset. A limited benchmark keeps its own
        content hash, so a subset score can never be mistaken for a full one.
    :param offset: skip the first ``offset`` examples, also after sorting.
        ``offset=40`` is the complement of ``limit=40``: the part of the split
        whose outputs have never been inspected, which can therefore still be
        read as a held-out diagnostic. It keeps its own content hash too.
    :raises BenchmarkError: if the file is missing, the split is empty, or a
        sentence side is blank.
    """
    if not path.exists():
        raise BenchmarkError(f"{path} does not exist")

    amharic_source = direction.source.startswith("amh")
    examples: list[Example] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if official_split(record) != split:
            continue
        source = str(record["raw_am"] if amharic_source else record["raw_om"])
        reference = str(record["raw_om"] if amharic_source else record["raw_am"])
        if not source.strip() or not reference.strip():
            raise BenchmarkError(
                f"{path}: pair {record['pair_id']} has an empty side and cannot be scored"
            )
        examples.append(
            Example(
                example_id=f"{record['pair_id']}:{direction.name}",
                source=source,
                reference=reference,
                direction_name=direction.name,
                benchmark=name,
                split=split,
            )
        )

    if not examples:
        raise BenchmarkError(f"{path}: no records with official split {split!r}")
    examples.sort(key=lambda e: e.example_id)
    if offset:
        examples = examples[offset:]
    if limit is not None:
        examples = examples[:limit]
    if not examples:
        raise BenchmarkError(
            f"{path}: offset {offset} and limit {limit} select no examples from {split!r}"
        )

    digest = hashlib.sha256()
    for example in examples:
        digest.update(example.example_id.encode())
        digest.update(b"\0")
        digest.update(example.source.encode())
        digest.update(b"\0")
        digest.update(example.reference.encode())
        digest.update(b"\n")
    return Benchmark(
        name=name,
        split=split,
        direction=direction,
        examples=tuple(examples),
        content_sha256=digest.hexdigest(),
        source_path=str(path),
    )


@dataclass(frozen=True, slots=True)
class RunReport:
    """What a run produced, and whether it finished.

    :param complete: every expected example has a prediction. Separate from
        ``predicted == expected`` only in that it is what callers read, so a
        score cannot be labelled final by forgetting to compare two numbers.
    """

    benchmark: Benchmark
    configuration_sha256: str
    model_revision: str
    expected: int
    predicted: int
    resumed: int
    batches: int
    seconds: float

    @property
    def complete(self) -> bool:
        return self.predicted == self.expected

    def describe(self) -> dict[str, object]:
        return {
            **self.benchmark.describe(),
            "configuration_sha256": self.configuration_sha256,
            "model_revision": self.model_revision,
            "expected_examples": self.expected,
            "predicted_examples": self.predicted,
            "resumed_from_existing": self.resumed,
            "batches": self.batches,
            "seconds": round(self.seconds, 2),
            "complete": self.complete,
            "status": "complete" if self.complete else "PARTIAL",
        }


def configuration_hash(session: TranslationSession, benchmark: Benchmark) -> str:
    """Hash the settings a score depends on, so a resume cannot change them midway.

    The adapter's identity is part of the hash. Without it the pretrained model
    and an adapted one produce the same hash over the same benchmark and
    settings, and a resumed adapted run would silently accept the baseline's
    predictions as its own.
    """
    # Quantized weights compute different numbers, so they are part of the
    # identity; they are named only when used, so every full-precision run keeps
    # the hash its predictions were stored under.
    weights = {} if session.weights == FULL_PRECISION else {"weights": session.weights}
    payload = json.dumps(
        {
            "model": session.artifacts.repo_id,
            "revision": session.artifacts.revision,
            "adapter": session.adapter,
            "generation": session.settings.describe(),
            "preparation": session.preparation.describe(),
            "benchmark": benchmark.content_sha256,
            "direction": benchmark.direction.name,
            **weights,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def existing_predictions(path: Path) -> dict[str, dict[str, object]]:
    """Read a previous run's predictions, tolerating a truncated final line.

    A run killed mid-append can leave a partial last line. It is dropped with
    the rest of the file kept, rather than the whole file being discarded or the
    partial line being parsed into a prediction.
    """
    if not path.exists():
        return {}
    found: dict[str, dict[str, object]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        found[str(record["example_id"])] = record
    return found


def _append_atomically(path: Path, records: Sequence[dict[str, object]]) -> None:
    """Rewrite the file through a temporary and ``os.replace``.

    Appending in place is cheaper and leaves a half-written line when
    interrupted. The whole file is small -- a few thousand short JSON objects --
    so correctness is worth the rewrite.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp", text=True)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(body)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _silent(message: str) -> None:
    """Default progress sink. Named rather than a lambda so it reads as a choice."""
    del message


def _batches(examples: Sequence[Example], size: int) -> Iterator[tuple[Example, ...]]:
    for start in range(0, len(examples), size):
        yield tuple(examples[start : start + size])


def run(
    session: TranslationSession,
    benchmark: Benchmark,
    output: Path,
    *,
    batch_size: int = 8,
    resume: bool = True,
    progress: Callable[[str], None] | None = None,
    max_batches: int | None = None,
) -> RunReport:
    """Translate a benchmark, checkpointing after every batch.

    :param resume: keep predictions already in ``output`` whose configuration
        hash matches, and translate only the rest.
    :param max_batches: stop early, on purpose. The report is then explicitly
        partial, which is the supported way to produce a subset result; silently
        truncating a full run is not.
    :raises BenchmarkError: if a resumed file was produced under a different
        configuration, which would mix two systems' output into one score.
    """
    report = progress or _silent
    config_hash = configuration_hash(session, benchmark)
    done = existing_predictions(output) if resume else {}
    mismatched = {
        str(record.get("configuration_sha256"))
        for record in done.values()
        if record.get("configuration_sha256") != config_hash
    }
    if mismatched:
        raise BenchmarkError(
            f"{output} holds predictions made under configuration(s) {sorted(mismatched)} "
            f"but this run is {config_hash}. Mixing them would score two systems as "
            "one. Move the file aside or pass resume=False."
        )

    records = [
        done[example.example_id] for example in benchmark.examples if example.example_id in done
    ]
    pending = [e for e in benchmark.examples if e.example_id not in done]
    report(
        f"{benchmark.name}/{benchmark.split} {benchmark.direction.name}: "
        f"{len(pending)} to translate, {len(records)} already done"
    )

    start = time.perf_counter()
    batches = 0
    for batch in _batches(pending, batch_size):
        if max_batches is not None and batches >= max_batches:
            report(f"stopping after {batches} batches as requested; run is PARTIAL")
            break
        translations = session.translate(
            [e.source for e in batch],
            benchmark.direction,
            example_ids=[e.example_id for e in batch],
        )
        records.extend(
            _record(example, translation, config_hash, session)
            for example, translation in zip(batch, translations, strict=True)
        )
        _append_atomically(output, records)
        batches += 1
        if batches % PROGRESS_EVERY == 0 or not batch:
            elapsed = time.perf_counter() - start
            report(
                f"  {len(records)}/{len(benchmark.examples)} in {elapsed:.1f}s "
                f"({len(records) / max(elapsed, 1e-9):.2f} sentences/s)"
            )

    return RunReport(
        benchmark=benchmark,
        configuration_sha256=config_hash,
        model_revision=session.artifacts.revision,
        expected=len(benchmark.examples),
        predicted=len(records),
        resumed=len(done),
        batches=batches,
        seconds=time.perf_counter() - start,
    )


def _record(
    example: Example,
    translation: Translation,
    config_hash: str,
    session: TranslationSession,
) -> dict[str, object]:
    return {
        "example_id": example.example_id,
        "benchmark": example.benchmark,
        "official_split": example.split,
        "configuration_sha256": config_hash,
        "model_revision": session.artifacts.revision,
        **translation.describe(),
    }


def align(
    benchmark: Benchmark, predictions: dict[str, dict[str, object]]
) -> tuple[list[str], list[str]]:
    """Pair every reference with its prediction, by identifier.

    :returns: hypotheses and references in the benchmark's own order.
    :raises BenchmarkError: if any example has no prediction. A missing
        prediction is a hole in the evaluation and is never silently dropped,
        because dropping it raises the score of whatever remains.
    """
    missing = [e.example_id for e in benchmark.examples if e.example_id not in predictions]
    if missing:
        raise BenchmarkError(
            f"{len(missing)} of {len(benchmark.examples)} examples have no prediction "
            f"(first: {missing[0]}). Score the run as partial against its own subset, or "
            "finish it; dropping these would score an easier benchmark."
        )
    extra = set(predictions) - {e.example_id for e in benchmark.examples}
    if extra:
        raise BenchmarkError(
            f"{len(extra)} predictions do not belong to this benchmark (first: "
            f"{sorted(extra)[0]}), so they were produced against other references"
        )
    hypotheses = [str(predictions[e.example_id]["output"]) for e in benchmark.examples]
    references = [e.reference for e in benchmark.examples]
    return hypotheses, references


def subset(benchmark: Benchmark, predictions: dict[str, dict[str, object]]) -> Benchmark:
    """The part of a benchmark a partial run actually answered.

    Scoring this is legitimate and scoring it *as the full benchmark* is not, so
    the result keeps its own content hash and example count.
    """
    answered = tuple(e for e in benchmark.examples if e.example_id in predictions)
    if not answered:
        raise BenchmarkError("no predictions belong to this benchmark")
    digest = hashlib.sha256()
    for example in answered:
        digest.update(example.example_id.encode())
        digest.update(b"\0")
        digest.update(example.source.encode())
        digest.update(b"\0")
        digest.update(example.reference.encode())
        digest.update(b"\n")
    return Benchmark(
        name=f"{benchmark.name}-subset",
        split=benchmark.split,
        direction=benchmark.direction,
        examples=answered,
        content_sha256=digest.hexdigest(),
        source_path=benchmark.source_path,
    )
