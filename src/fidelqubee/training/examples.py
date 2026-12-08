"""Bidirectional supervised examples, built from authorized pairs only.

One authorized pair becomes **two** training examples, not two pairs. The
distinction is recorded on every example and in every count this module
produces, because a corpus of 1,034 pairs read as 2,068 independent bilingual
pairs overstates the data by exactly a factor of two and would make a later
data-scaling claim false.

Both examples keep the pair's identifier, so :func:`split_by_pair` can hold a
pair's two directions on the same side of a split boundary. Splitting on
examples instead would put ``amh_Ethi->gaz_Latn`` in training and its exact
reverse in development, where the development score measures memorization of
the training set in mirror image.

**The source is prepared, the target is not.** The source passes through the
same :class:`~fidelqubee.inference.session.Preparation` inference uses, so the
model is trained on the distribution it will be asked about. The target keeps
its orthography and only loses invisible characters and irregular whitespace:
the target is what the model is being taught to emit, references are never
normalized at scoring time, and folding the hudhaa in training targets would
teach the model to disagree with the benchmark in the one place
:doc:`the protocol <../../docs/methodology/benchmark-protocol>` already measures
a penalty for.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from fidelqubee.collection.schema import ParallelRecord
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    GAZ_TO_AMH,
    Direction,
    Preparation,
)
from fidelqubee.normalization.rules import collapse_whitespace, strip_invisible
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ

AMHARIC_FIELD = "raw_am"
OROMO_FIELD = "raw_om"
"""Raw sides are read, never the corpus's stored ``norm_*``.

The stored normalization was produced by an earlier round's configuration.
Reading it would make a training set depend on a corpus build rather than on the
preparation named in the experiment's own registered configuration.
"""


class ExampleError(ValueError):
    """A record cannot become a training example."""


def clean_target(text: str) -> str:
    """Strip invisible characters and collapse whitespace. Nothing else.

    Deliberately not :class:`OromoNormalizer` or :class:`AmharicNormalizer`:
    both fold characters, and a folded target teaches the model an orthography
    the benchmark's references do not use.
    """
    stripped, _ = strip_invisible(text)
    collapsed, _ = collapse_whitespace(stripped)
    return collapsed


@dataclass(frozen=True, slots=True)
class DirectionalExample:
    """One direction of one authorized pair.

    :param example_id: ``<pair_id>:<direction>``. Unique across both
        directions and stable across runs, so a prediction can be matched to a
        reference by identifier rather than by position.
    :param source: after :meth:`Preparation.prepare`.
    :param target: after :func:`clean_target` only.
    """

    example_id: str
    pair_id: str
    dataset: str
    domain: str
    direction: Direction
    source: str
    target: str
    raw_source: str
    raw_target: str

    @property
    def direction_name(self) -> str:
        return self.direction.name

    def describe(self) -> dict[str, object]:
        return {
            "example_id": self.example_id,
            "pair_id": self.pair_id,
            "dataset": self.dataset,
            "domain": self.domain,
            "direction": self.direction.name,
            "source": self.source,
            "target": self.target,
            "source_was_prepared": self.source != self.raw_source,
            "target_was_cleaned": self.target != self.raw_target,
        }


def _side(record: ParallelRecord, field: str) -> str:
    value = getattr(record, field)
    if not isinstance(value, str) or not value.strip():
        raise ExampleError(f"record {record.pair_id!r} has no usable {field!r}")
    return value


def build_examples(
    records: Iterable[ParallelRecord],
    *,
    preparation: Preparation = CONSERVATIVE,
    directions: Sequence[Direction] = (AMH_TO_GAZ, GAZ_TO_AMH),
) -> tuple[DirectionalExample, ...]:
    """Expand each record into one example per direction.

    Ordering is by ``(pair_id, direction)`` and never by file order, so the
    example sequence, its content hash and therefore the shuffle a fixed seed
    produces are properties of the data rather than of how it was read.

    :raises ExampleError: if a record is missing either side. A pair with one
        usable side is not a translation example in either direction.
    """
    text_for = {AMHARIC: AMHARIC_FIELD, GAZ: OROMO_FIELD}
    built: list[DirectionalExample] = []
    for record in records:
        pair_id = record.pair_id
        sides = {language: _side(record, field) for language, field in text_for.items()}
        for direction in directions:
            raw_source = sides[direction.source]
            raw_target = sides[direction.target]
            built.append(
                DirectionalExample(
                    example_id=f"{pair_id}:{direction.name}",
                    pair_id=pair_id,
                    dataset=record.dataset,
                    domain=record.domain,
                    direction=direction,
                    source=preparation.prepare(raw_source, direction.source),
                    target=clean_target(raw_target),
                    raw_source=raw_source,
                    raw_target=raw_target,
                )
            )
    built.sort(key=lambda example: (example.pair_id, example.direction.name))
    return tuple(built)


def content_hash(examples: Sequence[DirectionalExample]) -> str:
    """SHA-256 over the exact text that will be fed to the model.

    Keyed on ``example_id`` in sorted order, so it is invariant to the order the
    examples were built in and sensitive to any edit of any side, to the
    preparation, and to a direction appearing or disappearing.
    """
    payload = json.dumps(
        sorted(
            [example.example_id, example.direction.name, example.source, example.target]
            for example in examples
        ),
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def direction_counts(examples: Sequence[DirectionalExample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for example in examples:
        counts[example.direction.name] = counts.get(example.direction.name, 0) + 1
    return counts


def dataset_counts(examples: Sequence[DirectionalExample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for example in examples:
        counts[example.dataset] = counts.get(example.dataset, 0) + 1
    return counts


def pair_ids(examples: Sequence[DirectionalExample]) -> frozenset[str]:
    return frozenset(example.pair_id for example in examples)


def split_by_pair(
    examples: Sequence[DirectionalExample],
    *,
    development_fraction: float,
    seed: int,
) -> tuple[tuple[DirectionalExample, ...], tuple[DirectionalExample, ...]]:
    """Partition on pair identifiers, so no pair straddles the boundary.

    The held-out pairs are chosen by a seeded shuffle of the sorted unique pair
    identifiers. Sorting first makes the choice depend on the seed and the pair
    set alone, not on the order the corpus files happened to be read in.

    :returns: ``(train, development)``.
    :raises ValueError: unless the fraction leaves at least one pair on each
        side. A development set of zero pairs cannot select a checkpoint, and a
        training set of zero pairs is not an experiment.
    """
    import random  # noqa: PLC0415

    if not 0.0 < development_fraction < 1.0:
        raise ValueError(f"development_fraction must lie in (0, 1); got {development_fraction}")
    identifiers = sorted(pair_ids(examples))
    held = round(len(identifiers) * development_fraction)
    if not 0 < held < len(identifiers):
        raise ValueError(
            f"development_fraction={development_fraction} over {len(identifiers)} pairs holds out "
            f"{held}; both sides must be non-empty"
        )
    shuffled = list(identifiers)
    random.Random(seed).shuffle(shuffled)
    development = frozenset(shuffled[:held])
    return (
        tuple(e for e in examples if e.pair_id not in development),
        tuple(e for e in examples if e.pair_id in development),
    )


def reverse_leakage(
    train: Sequence[DirectionalExample], development: Sequence[DirectionalExample]
) -> tuple[str, ...]:
    """Pair identifiers present on both sides of a split. Must be empty.

    Checked rather than trusted because :func:`split_by_pair` is not the only
    way a caller can arrive at two example sequences, and the failure it guards
    against -- a pair's reverse direction landing in development -- produces a
    development score that looks excellent for the wrong reason.
    """
    return tuple(sorted(pair_ids(train) & pair_ids(development)))
