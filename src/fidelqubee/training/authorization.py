"""The gate that stands between the authorized manifest and the trainer.

:func:`fidelqubee.governance.training_manifest.assert_authorized` compares
canonical *text* against the manifest's stored sides, which are the corpus's
``norm_am`` and ``norm_om``. A training example's source has been through
:meth:`Preparation.prepare` at runtime and its target through
:func:`clean_target`, so neither string is the one the manifest holds, and
handing them to that gate would raise on every example in a correctly
constructed set. Loosening the gate to make them match would make it stop
checking anything.

So the gate here is two gates over the same examples:

**Identity.** Every example's ``pair_id`` must be in the manifest. This is the
one that matters, because a licence attaches to a record and its provenance, not
to a string: a sentence retyped from an unauthorized source is unauthorized, and
its identifier is what says so.

**Text.** Every authorized record's own stored sides are passed to the existing
text gate unchanged. That catches the case identity cannot -- an authorized
identifier carrying substituted text -- and it does so through the governance
module's gate rather than a copy of it.

Both run. Either alone has a failure mode the other covers, and a training run
that proceeds past either is unauthorized regardless of what its loss curve
looks like.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from fidelqubee.collection.schema import ParallelRecord
from fidelqubee.governance.training_manifest import (
    TrainingManifest,
    UnauthorizedTrainingDataError,
    assert_authorized,
)
from fidelqubee.training.examples import DirectionalExample


def assert_examples_authorized(
    examples: Sequence[DirectionalExample],
    records: Mapping[str, ParallelRecord],
    manifest: TrainingManifest,
    *,
    purpose: str,
) -> None:
    """Refuse a training set containing anything the manifest does not admit.

    :param records: the corpus records the examples were built from, keyed by
        ``pair_id``. Their stored sides are what the text gate reads.
    :raises UnauthorizedTrainingDataError: naming the count and the first
        offending identifier. Never summarized away: a run that cannot state
        this gate passed has no authorization.
    """
    if not examples:
        raise UnauthorizedTrainingDataError(f"{purpose}: no examples to authorize")
    allowed = manifest.authorized_pair_id_set
    offenders = sorted({e.pair_id for e in examples} - allowed)
    if offenders:
        raise UnauthorizedTrainingDataError(
            f"{purpose}: {len(offenders)} pair id(s) are outside the authorized training "
            f"manifest (content hash {manifest.content_hash[:16]}, {len(allowed)} authorized "
            f"pairs). First offender: {offenders[0]!r}"
        )
    missing = sorted({e.pair_id for e in examples} - set(records))
    if missing:
        raise UnauthorizedTrainingDataError(
            f"{purpose}: {len(missing)} example pair id(s) have no corpus record to check "
            f"their text against. First: {missing[0]!r}"
        )
    sides: list[str] = []
    for pair_id in sorted({e.pair_id for e in examples}):
        record = records[pair_id]
        # The same fallback the manifest itself used when it hashed these
        # records: normalized where it exists, raw where it does not. Reading a
        # different side here would make the gate disagree with the manifest
        # about text that is identical in the corpus.
        sides.append(record.norm_am or record.raw_am)
        sides.append(record.norm_om or record.raw_om)
    assert_authorized(sides, manifest, purpose=purpose)


def assert_disjoint_from_benchmark(
    examples: Sequence[DirectionalExample], reserved: Sequence[str], *, purpose: str
) -> None:
    """Refuse a training set sharing any sentence with a reserved benchmark.

    Run on the examples rather than on the manifest, because the manifest's
    exclusion was computed over the corpus's stored sides and these examples
    carry runtime-prepared text. Comparison is on whitespace-collapsed,
    case-folded strings, the same canonical form the governance gate uses.

    :raises UnauthorizedTrainingDataError: naming how many sentences overlap.
    """
    from fidelqubee.audit.benchmarks import canonical  # noqa: PLC0415

    held = {canonical(sentence) for sentence in reserved if sentence.strip()}
    hits = sorted(
        {
            canonical(text)
            for example in examples
            for text in (example.source, example.target, example.raw_source, example.raw_target)
        }
        & held
    )
    if hits:
        raise UnauthorizedTrainingDataError(
            f"{purpose}: {len(hits)} training sentence(s) also appear in a reserved benchmark. "
            f"First, truncated: {hits[0][:80]!r}"
        )
