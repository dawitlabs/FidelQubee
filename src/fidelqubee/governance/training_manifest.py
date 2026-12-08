"""The explicitly authorized training-only corpus, and the gate that enforces it.

**Why this exists.** Round 03 left a governance gate failing: 11,251 of 14,236
accepted pairs come from two datasets whose underlying rights holder has not
said whether its text may be used for research at all. Round 04 needs to fit
tokenizer vocabularies, and fitting is not reading. So the question "which
records may enter a split" (answered by
:func:`fidelqubee.governance.licensing.assert_training_rights`) is not the
question "which records may be fitted into an artifact", and this module answers
the second one.

**Three independent reasons a record is refused**, each recorded separately so
no two of them can be confused in a report:

``training_permission_unresolved``
    Nobody with standing has permitted fitting this text into an artifact. See
    :class:`fidelqubee.governance.licensing.UsageRight.MODEL_TRAINING`.

``reserved_benchmark``
    The record belongs to a held-out evaluation set. This is a reservation
    policy of this project's own making, not a licence restriction: FLORES-200
    is CC-BY-SA-4.0 and its licence permits training. Mixing the two reasons
    would make a policy look like a permission.

``held_out_split``
    The record is in our validation or test split. Fitting a vocabulary on it
    would leak held-out text into every downstream measurement, including the
    tokenizer comparisons that pick a configuration.

**What the arithmetic is not.** ``14,236 - 11,251 = 2,985`` is the right answer
for the wrong reason. 11,251 is the count of *religious* records, and the two
unresolved datasets happen to be exactly the two religious ones, so domain and
permission coincide in this corpus and will stop coinciding the moment a fourth
source lands. :func:`build` therefore counts by dataset, split and resolved
permission, and never by domain.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from fidelqubee.audit.benchmarks import canonical
from fidelqubee.collection.schema import ParallelRecord, Split
from fidelqubee.governance.licensing import (
    USABLE_FOR_TRAINING,
    Permission,
    RightsDecision,
    SourceRights,
    UsageRight,
    training_permission,
)

TRAINING_SPLIT = Split.TRAIN
"""The only split a fitted artifact may read. Not configurable on purpose."""

SUFFICIENT_AUTHORIZED_SENTENCES = 10_000
"""Below this many authorized sentence sides, custom vocabulary engineering is
reporting on a sample rather than on a language. This project's own judgement,
not a measured threshold: at the vocabulary sizes Round 04 investigates, fewer
sentences than this yield fewer distinct word types than the vocabulary has
slots. :class:`fidelqubee.tokenization.spm.VocabularyUse` measures what each
configuration actually did."""


class Refusal(StrEnum):
    """Why one record is outside the authorized training corpus."""

    PERMISSION_UNRESOLVED = "training_permission_unresolved"
    RESERVED_BENCHMARK = "reserved_benchmark"
    HELD_OUT_SPLIT = "held_out_split"


@dataclass(frozen=True, slots=True)
class SourceAccounting:
    """One dataset's records, counted by split and by resolved permission.

    Reported for every registered dataset that appears in the corpus, authorized
    or not, so the manifest shows what it refused as plainly as what it admits.
    """

    dataset: str
    training_permission: Permission
    bound_by: str
    records_by_split: Mapping[str, int]
    authorized_train_records: int
    refusals: Mapping[str, int]

    @property
    def total_records(self) -> int:
        return sum(self.records_by_split.values())

    def describe(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "training_permission": self.training_permission.value,
            "bound_by": self.bound_by,
            "total_records": self.total_records,
            "records_by_split": dict(sorted(self.records_by_split.items())),
            "authorized_train_records": self.authorized_train_records,
            "refusals": dict(sorted(self.refusals.items())),
        }


@dataclass(frozen=True, slots=True)
class TrainingManifest:
    """The authorized training-only corpus, with its refusals and its hash.

    :param pair_ids: every authorized record, in pair-id order and aligned
        index-for-index with :attr:`amharic` and :attr:`oromo`. Ordered rather
        than a set so that a partition can carry the correspondence between an
        identifier and its two sentences; the gate compares against the set
        form, so a sentence that is not here cannot be trained on.
    :param content_hash: SHA-256 over the authorized text in a canonical order.
        Two runs that admit the same records produce the same hash, and a single
        changed sentence changes it, which is what makes a tokenizer artifact
        traceable to the exact data it was fitted on.
    :param reserved_sentence_count: how many held-out benchmark sentences the
        exclusion gate was built from. Zero would mean the gate is inert, so it
        is reported rather than assumed.
    """

    generated_at: str
    corpus_path: str
    corpus_records: int
    pair_ids: tuple[str, ...]
    amharic: tuple[str, ...]
    oromo: tuple[str, ...]
    accounting: tuple[SourceAccounting, ...]
    reserved_sentence_count: int
    content_hash: str
    decisions_applied: tuple[str, ...]
    portion: str = "all"

    @property
    def authorized_pairs(self) -> int:
        return len(self.pair_ids)

    @property
    def authorized_pair_id_set(self) -> frozenset[str]:
        return frozenset(self.pair_ids)

    @property
    def authorized_sentences(self) -> int:
        return len(self.amharic) + len(self.oromo)

    @property
    def sufficient_for_custom_vocabulary(self) -> bool:
        """Whether there is enough authorized text to fit a useful vocabulary.

        The threshold is this project's own and it is deliberately crude: below
        roughly ten thousand authorized sentence sides, a SentencePiece
        vocabulary of the sizes Round 04 investigates is fitted on fewer
        distinct word types than it has slots, and the result describes the
        sample rather than the language. It is reported as a judgement, not
        measured, and Phase E records what each configuration actually did.
        """
        return self.authorized_sentences >= SUFFICIENT_AUTHORIZED_SENTENCES

    def describe(self) -> dict[str, object]:
        return {
            "generated_at": self.generated_at,
            "corpus": self.corpus_path,
            "portion": self.portion,
            "corpus_records": self.corpus_records,
            "authorized_pairs": self.authorized_pairs,
            "authorized_sentences": self.authorized_sentences,
            "authorized_amharic_sentences": len(self.amharic),
            "authorized_oromo_sentences": len(self.oromo),
            "content_hash": self.content_hash,
            "reserved_sentences_excluded_against": self.reserved_sentence_count,
            "decisions_applied": list(self.decisions_applied),
            "sufficient_for_custom_vocabulary": self.sufficient_for_custom_vocabulary,
            "by_source": [a.describe() for a in self.accounting],
            "refusal_totals": self.refusal_totals(),
            "policy": {
                "training_split_only": TRAINING_SPLIT.value,
                "permission_required": "model_training in {permitted, conditional}",
                "domain_is_not_a_permission": (
                    "Records are admitted by resolved permission, never by domain. "
                    "That 11,251 religious records and 11,251 permission-unresolved "
                    "records are the same 11,251 is a property of this corpus, not a rule."
                ),
                "reservation_is_not_a_licence": (
                    "FLORES-200 is CC-BY-SA-4.0 and its licence permits training. It is "
                    "excluded by this project's reservation policy, counted separately."
                ),
            },
        }

    def refusal_totals(self) -> dict[str, int]:
        """Records refused, counted per reason.

        These do not sum to the number of refused records: a held-out record
        from a permission-unresolved dataset is counted under both reasons,
        because each reason has to be answerable on its own.
        """
        totals: dict[str, int] = {r.value: 0 for r in Refusal}
        for source in self.accounting:
            for reason, count in source.refusals.items():
                totals[reason] = totals.get(reason, 0) + count
        return totals


def _sides(record: ParallelRecord) -> tuple[str, str]:
    """The text a fitted artifact would read: normalized where it exists.

    Falling back to the raw side rather than skipping the record keeps the
    manifest's count equal to the corpus's count for the records it admits, so a
    missing normalization shows up as a difference in text rather than as a
    silently smaller training set.
    """
    return (record.norm_am or record.raw_am, record.norm_om or record.raw_om)


def build(
    records: Sequence[ParallelRecord],
    registry: Mapping[str, SourceRights],
    reserved: Iterable[str],
    *,
    generated_at: str,
    corpus_path: str,
    decisions: Sequence[RightsDecision] = (),
) -> TrainingManifest:
    """Resolve the authorized training corpus from the corpus and the registry.

    :param reserved: every held-out benchmark sentence, in any language. Compared
        after :func:`fidelqubee.audit.benchmarks.canonical`, so a whitespace or
        case difference does not smuggle a reserved sentence through.
    """
    reserved_canonical = {canonical(s) for s in reserved if s.strip()}

    by_dataset: dict[str, list[ParallelRecord]] = {}
    for record in records:
        by_dataset.setdefault(record.dataset, []).append(record)

    accounting: list[SourceAccounting] = []
    admitted: list[ParallelRecord] = []

    for dataset in sorted(by_dataset):
        rows = by_dataset[dataset]
        permission = training_permission(dataset, registry, decisions)
        permitted = permission in USABLE_FOR_TRAINING

        splits: dict[str, int] = {}
        refusals: dict[str, int] = {}
        authorized = 0
        for record in rows:
            splits[record.split.value] = splits.get(record.split.value, 0) + 1
            reasons = _refusals_for(record, permitted, reserved_canonical)
            if reasons:
                for reason in reasons:
                    refusals[reason.value] = refusals.get(reason.value, 0) + 1
                continue
            authorized += 1
            admitted.append(record)

        accounting.append(
            SourceAccounting(
                dataset=dataset,
                training_permission=permission,
                bound_by=_bound_by(dataset, registry),
                records_by_split=splits,
                authorized_train_records=authorized,
                refusals=refusals,
            )
        )

    admitted.sort(key=lambda r: r.pair_id)
    amharic = tuple(_sides(r)[0] for r in admitted)
    oromo = tuple(_sides(r)[1] for r in admitted)

    return TrainingManifest(
        generated_at=generated_at,
        corpus_path=corpus_path,
        corpus_records=len(records),
        pair_ids=tuple(r.pair_id for r in admitted),
        amharic=amharic,
        oromo=oromo,
        accounting=tuple(accounting),
        reserved_sentence_count=len(reserved_canonical),
        content_hash=content_hash(admitted),
        decisions_applied=tuple(
            f"{d.dataset_id}/{d.right.value}={d.status.value}" for d in decisions
        ),
    )


def _refusals_for(
    record: ParallelRecord,
    permitted: bool,
    reserved_canonical: frozenset[str] | set[str],
) -> tuple[Refusal, ...]:
    """Every independent reason to refuse one record, not just the first.

    All reasons are collected because the counts are reported per reason and a
    record refused twice must be visible in both totals; the caller admits a
    record only when this returns empty.
    """
    reasons: list[Refusal] = []
    if not permitted:
        reasons.append(Refusal.PERMISSION_UNRESOLVED)
    if record.split is not TRAINING_SPLIT:
        reasons.append(Refusal.HELD_OUT_SPLIT)
    am, om = _sides(record)
    if canonical(am) in reserved_canonical or canonical(om) in reserved_canonical:
        reasons.append(Refusal.RESERVED_BENCHMARK)
    return tuple(reasons)


def _bound_by(dataset: str, registry: Mapping[str, SourceRights]) -> str:
    if dataset not in registry:
        return "unregistered dataset"
    return registry[dataset].binding_party(UsageRight.MODEL_TRAINING)


def content_hash(records: Sequence[ParallelRecord]) -> str:
    """SHA-256 over the authorized text, in pair-id order.

    The pair id is included alongside the text so that two different records
    carrying identical sentences cannot collide into one hashed line, and the
    records are sorted so that the hash does not depend on read order.
    """
    digest = hashlib.sha256()
    for record in sorted(records, key=lambda r: r.pair_id):
        am, om = _sides(record)
        digest.update(f"{record.pair_id}\x1f{am}\x1f{om}\x1e".encode())
    return digest.hexdigest()


class UnauthorizedTrainingDataError(RuntimeError):
    """Text outside the authorized manifest reached a fitting routine."""


def assert_authorized(
    sentences: Iterable[str],
    manifest: TrainingManifest,
    *,
    purpose: str,
) -> None:
    """Raise unless every sentence is one the manifest authorizes.

    This is the gate the tokenizer trainer calls, and it is the reason the
    trainer cannot be handed a corpus file directly. Membership is checked on
    canonical text rather than identity, so a sentence that has been stripped or
    recased still has to be an authorized one.

    :param purpose: what is being fitted, quoted back in the error so a failure
        names the artifact that would have been contaminated.
    """
    allowed = {canonical(s) for s in manifest.amharic}
    allowed |= {canonical(s) for s in manifest.oromo}
    offenders = sorted({canonical(s) for s in sentences if s.strip()} - allowed)
    if offenders:
        raise UnauthorizedTrainingDataError(
            f"{purpose}: {len(offenders)} sentence(s) are not in the authorized "
            f"training manifest (content hash {manifest.content_hash[:16]}). "
            "The manifest admits the training split of licence-cleared datasets "
            "only; held-out splits, reserved benchmarks and permission-unresolved "
            f"sources are refused. First offender, truncated: {offenders[0][:80]!r}"
        )


def load_reserved_sentences(path: Path) -> tuple[str, ...]:
    """Every sentence of a reserved benchmark file, both sides.

    Read from the benchmark JSONL rather than from the corpus so that the
    exclusion gate keeps working if a future round stops copying benchmark rows
    into the corpus at all.
    """
    out: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("raw_am", "raw_om", "norm_am", "norm_om"):
                value = row.get(key)
                if isinstance(value, str) and value.strip():
                    out.append(value)
    return tuple(out)


TOKENIZER_DEVELOPMENT_FRACTION = 0.20
"""Share of the authorized training corpus held back for tokenizer comparison.

**Why a holdout inside the training split rather than the validation split.**
Phase F has to compare tokenizers on authorized text that no tokenizer was
fitted on, and the authorized validation split holds three pairs: TICO-19
contributes 819 training pairs, 3 validation pairs and 2,163 test pairs, because
Round 02's split assignment was made over the whole corpus and TICO-19 is a
small, late-arriving part of it. Three pairs cannot distinguish two tokenizers.
The test split can and must not be touched, so the holdout is carved out of the
819 authorized training pairs instead, which keeps the comparison honest at the
cost of fitting on 653 pairs rather than 819. 653 is what the hash leaves,
not a quota: an earlier draft of this docstring said 655, which no artifact
supports.
"""


def partition(
    manifest: TrainingManifest,
    *,
    fraction: float = TOKENIZER_DEVELOPMENT_FRACTION,
) -> tuple[TrainingManifest, TrainingManifest]:
    """Split an authorized manifest into a fitting portion and a holdout.

    Deterministic without a seed: assignment is by SHA-256 of the pair id, so
    the same corpus always produces the same split and no random state has to be
    recorded or reproduced. Hashing the identifier rather than taking a prefix
    of the sorted order also stops the holdout from being one contiguous region
    of the source document, which for a corpus aligned to a document would
    otherwise make the holdout a different topic from the fitting portion.

    :returns: ``(fit, development)``. Both are full manifests with their own
        content hashes, so a tokenizer artifact records which portion it saw.
    :raises ValueError: unless ``0 < fraction < 1``, since a partition that
        keeps everything or nothing is a caller bug that would silently make the
        comparison meaningless.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must lie strictly between 0 and 1, got {fraction}")

    threshold = int(fraction * (1 << 32))
    fit_indices: list[int] = []
    dev_indices: list[int] = []
    for index, pair_id in enumerate(manifest.pair_ids):
        bucket = int.from_bytes(hashlib.sha256(pair_id.encode()).digest()[:4], "big")
        (dev_indices if bucket < threshold else fit_indices).append(index)

    return (
        _subset(manifest, fit_indices, "tokenizer_fit"),
        _subset(manifest, dev_indices, "tokenizer_development"),
    )


def _subset(manifest: TrainingManifest, indices: Sequence[int], portion: str) -> TrainingManifest:
    """One side of a partition, with its own content hash.

    The hash is computed over the same ``pair_id`` and text fields
    :func:`content_hash` uses, so a portion hash is comparable with a whole
    manifest's hash and a partition that accidentally kept everything would be
    visible as an identical hash rather than invisible.
    """
    pair_ids = tuple(manifest.pair_ids[i] for i in indices)
    amharic = tuple(manifest.amharic[i] for i in indices)
    oromo = tuple(manifest.oromo[i] for i in indices)
    digest = hashlib.sha256()
    for pair_id, am, om in zip(pair_ids, amharic, oromo, strict=True):
        digest.update(f"{pair_id}\x1f{am}\x1f{om}\x1e".encode())
    return TrainingManifest(
        generated_at=manifest.generated_at,
        corpus_path=manifest.corpus_path,
        corpus_records=manifest.corpus_records,
        pair_ids=pair_ids,
        amharic=amharic,
        oromo=oromo,
        accounting=manifest.accounting,
        reserved_sentence_count=manifest.reserved_sentence_count,
        content_hash=digest.hexdigest(),
        decisions_applied=manifest.decisions_applied,
        portion=portion,
    )
