"""Per-source usage rights, resolved as a stack rather than a single label.

**Why a single licence field is not enough.** A corpus has at least two parties
with a say: whoever assembled and published it, and whoever owns the text it was
assembled from. The AAU Parallel Corpora repository asks that users cite its
papers for research and educational use; it is not the rights holder of the
underlying Jehovah's Witnesses publications it redistributes, so it cannot grant
permissions over them. Recording only ``license_id = "none"`` loses that
entirely, and loses the fact that the underlying terms prohibit exactly the
things a deployed web application would do.

**How a stack resolves.** Permissions intersect, and the most restrictive answer
wins. ``UNKNOWN`` is treated as more restrictive than ``CONDITIONAL`` and never
upgrades to ``PERMITTED``: a permission nobody has granted is not a permission.
See :func:`resolve`.

**What this module is not.** It is not legal advice and it does not clear
anything. Every entry carries the rights holder's own words and the URL they
were read from, so a reader can check the classification rather than trust it.
Where the words do not settle a question, the answer is ``UNKNOWN`` and the data
is quarantined. ``docs/methodology/ethics-and-licensing.md`` carries the full
reasoning.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum


class UsageRight(StrEnum):
    """The distinct permissions a corpus licence may or may not grant.

    Kept separate because real licences differ on exactly these axes: CC0 grants
    all of them, CC-BY-NC-4.0 grants research but not commerce, and a
    no-licence repository of third-party copyrighted text grants none of them on
    its own authority.

    :attr:`MODEL_TRAINING` is deliberately not folded into
    :attr:`ACADEMIC_RESEARCH`. Reading a corpus to measure it and fitting a
    tokenizer vocabulary or model weights on it are different acts: the second
    copies the text into an artifact that outlives the reading, and a permission
    to study a corpus does not on its own say anything about that. The
    separation is what lets Round 04 measure licence-unresolved text while
    refusing to train on it, which is exactly the position this project is in.
    """

    ACADEMIC_RESEARCH = "academic_research"
    MODEL_TRAINING = "model_training"
    COMMERCIAL_USE = "commercial_use"
    DATASET_REDISTRIBUTION = "dataset_redistribution"
    DERIVED_DATASET_REDISTRIBUTION = "derived_dataset_redistribution"
    MODEL_WEIGHT_PUBLICATION = "model_weight_publication"
    ATTRIBUTION_REQUIRED = "attribution_required"


class Permission(StrEnum):
    """Whether a right is granted, refused, conditional, or simply unstated."""

    PERMITTED = "permitted"
    CONDITIONAL = "conditional"
    UNKNOWN = "unknown"
    PROHIBITED = "prohibited"


TRANSFERABLE_TO_REMOTE = frozenset({Permission.PERMITTED, Permission.CONDITIONAL})
"""The redistribution permissions that allow data to be sent to a remote service.

``UNKNOWN`` is refused as firmly as ``PROHIBITED``: an unresolved licence is not
permission, and nine of the registry's twelve datasets sit at ``UNKNOWN``.
``CONDITIONAL`` is allowed because the condition can be discharged by the
destination -- CC-BY-SA-4.0 permits processing in a private session while
publication would carry attribution and share-alike obligations -- so whatever
consumes this set is responsible for stating the condition it relies on.
"""


_RESTRICTIVENESS: Mapping[Permission, int] = {
    Permission.PERMITTED: 0,
    Permission.CONDITIONAL: 1,
    Permission.UNKNOWN: 2,
    Permission.PROHIBITED: 3,
}
"""Order used by :func:`resolve`. ``UNKNOWN`` outranks ``CONDITIONAL`` so that an
unanswered question cannot be resolved in our own favour."""

USABLE_FOR_RESEARCH: frozenset[Permission] = frozenset(
    {Permission.PERMITTED, Permission.CONDITIONAL}
)
"""Permissions under which a source may enter a training, validation or test
split. ``UNKNOWN`` is excluded deliberately: the brief requires that data whose
intended use cannot be justified is quarantined, not used."""


@dataclass(frozen=True, slots=True)
class LicenceEvidence:
    """A rights holder's own words, and where they were read from.

    :param quote: verbatim text. Never a paraphrase, because the classification
        is an interpretation and the reader must be able to check it.
    :param url: the page the quote was read from.
    :param retrieved: ISO date the page was read. A licence can change; a
        classification without a date cannot be audited.
    """

    quote: str
    url: str
    retrieved: str

    def describe(self) -> dict[str, str]:
        return {"quote": self.quote, "url": self.url, "retrieved": self.retrieved}


@dataclass(frozen=True, slots=True)
class RightsRecord:
    """What one party permits for one body of text.

    :param party: whose terms these are. A redistributor and the underlying
        rights holder get one record each, and both appear in the stack.
    :param role: ``"rights_holder"``, ``"redistributor"`` or ``"aggregator"``.
    :param licence_label: the licence's own name, or ``"no licence stated"``.
        Never an SPDX identifier we chose for it.
    :param permissions: the rights this party grants. A right absent from the
        mapping is :attr:`Permission.UNKNOWN`.
    :param evidence: the quotes supporting the classification.
    """

    party: str
    role: str
    licence_label: str
    permissions: Mapping[UsageRight, Permission]
    evidence: tuple[LicenceEvidence, ...] = ()
    note: str = ""

    def permission(self, right: UsageRight) -> Permission:
        return self.permissions.get(right, Permission.UNKNOWN)

    def describe(self) -> dict[str, object]:
        return {
            "party": self.party,
            "role": self.role,
            "licence_label": self.licence_label,
            "permissions": {r.value: self.permission(r).value for r in UsageRight},
            "evidence": [e.describe() for e in self.evidence],
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class SourceRights:
    """The full rights stack for one dataset, plus the resolved answer."""

    dataset_id: str
    stack: tuple[RightsRecord, ...]
    quarantine_reason: str = ""
    extra_notes: tuple[str, ...] = field(default=())

    @property
    def resolved(self) -> Mapping[UsageRight, Permission]:
        return resolve(self.stack)

    @property
    def usable_for_research(self) -> bool:
        return self.resolved[UsageRight.ACADEMIC_RESEARCH] in USABLE_FOR_RESEARCH

    @property
    def quarantined(self) -> bool:
        return bool(self.quarantine_reason) or not self.usable_for_research

    def binding_party(self, right: UsageRight) -> str:
        """Which party in the stack produced the resolved answer for ``right``.

        Reported so a restriction can be traced to whoever imposed it, rather
        than appearing as a property of the dataset.
        """
        worst = self.resolved[right]
        for record in self.stack:
            if record.role != AGGREGATOR_ROLE and record.permission(right) is worst:
                return record.party
        return "nobody with standing has stated a position"

    def describe(self) -> dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "resolved_permissions": {
                r.value: {
                    "permission": self.resolved[r].value,
                    "bound_by": self.binding_party(r),
                }
                for r in UsageRight
            },
            "usable_for_research": self.usable_for_research,
            "quarantined": self.quarantined,
            "quarantine_reason": self.quarantine_reason,
            "rights_stack": [r.describe() for r in self.stack],
            "notes": list(self.extra_notes),
        }


AGGREGATOR_ROLE = "aggregator"
"""A party that republishes someone else's corpus without owning it.

An aggregator holds no rights, so it can neither grant nor withhold one.
:func:`resolve` therefore skips aggregator records when intersecting
permissions, while keeping them in the stack as provenance. The consequence is
deliberate: a source whose stack contains *only* an aggregator resolves to
``UNKNOWN`` on every right, because nobody with standing has said anything.
"""


def resolve(stack: Sequence[RightsRecord]) -> Mapping[UsageRight, Permission]:
    """Intersect a rights stack, most restrictive answer winning.

    Aggregator records are excluded from the intersection; see
    :data:`AGGREGATOR_ROLE`. An empty stack, or one holding only aggregators,
    resolves every right to :attr:`Permission.UNKNOWN`, which is the correct
    answer for a source nobody with standing has assessed.
    """
    grantors = [record for record in stack if record.role != AGGREGATOR_ROLE]
    out: dict[UsageRight, Permission] = {}
    for right in UsageRight:
        if not grantors:
            out[right] = Permission.UNKNOWN
            continue
        out[right] = max(
            (record.permission(right) for record in grantors),
            key=lambda p: _RESTRICTIVENESS[p],
        )
    return out


class DecisionStatus(StrEnum):
    """Whether a human has accepted responsibility for an unresolved right.

    ``PENDING`` is the default and the honest state for anything nobody has
    decided. It is not a synonym for ``APPROVED``, and the gate treats it as a
    refusal, so an undecided question blocks rather than drifts into use.
    """

    APPROVED = "approved"
    PENDING = "pending"
    REFUSED = "refused"


@dataclass(frozen=True, slots=True)
class RightsDecision:
    """A named person's recorded decision about one unresolved right.

    **Why decisions are not permissions.** The registry records what rights
    holders have written. It cannot record a statutory research exception, an
    institutional approval or an accepted risk, because none of those is a
    licence. Those belong here: attributable, dated, and kept apart from the
    evidence, so a reader can tell a granted permission from an accepted risk.

    :param dataset_id: the dataset the decision covers.
    :param right: the specific right it covers. One decision never covers all.
    :param status: see :class:`DecisionStatus`. ``PENDING`` blocks use.
    :param basis: the ground being relied on, in the decider's words.
    :param decided_by: who accepted it. Empty while ``PENDING``.
    :param decided_at: ISO date. Empty while ``PENDING``.
    :param question: what the owner or instructor must answer. Required for a
        ``PENDING`` decision, so a blocker states its own resolution.
    """

    dataset_id: str
    right: UsageRight
    status: DecisionStatus
    basis: str
    decided_by: str = ""
    decided_at: str = ""
    question: str = ""

    def __post_init__(self) -> None:
        if self.status is DecisionStatus.APPROVED and not (self.decided_by and self.decided_at):
            raise ValueError(
                f"{self.dataset_id}/{self.right.value}: an approved decision must name "
                "who decided it and when; an unattributed approval is not a decision"
            )
        if self.status is DecisionStatus.PENDING and not self.question:
            raise ValueError(
                f"{self.dataset_id}/{self.right.value}: a pending decision must state "
                "the question that would resolve it"
            )

    def describe(self) -> dict[str, str]:
        return {
            "dataset_id": self.dataset_id,
            "right": self.right.value,
            "status": self.status.value,
            "basis": self.basis,
            "decided_by": self.decided_by,
            "decided_at": self.decided_at,
            "question": self.question,
        }


def parse_decisions(payload: object) -> tuple[RightsDecision, ...]:
    """Read recorded decisions from parsed JSON, rejecting a malformed entry."""
    if not isinstance(payload, list):
        raise ValueError("rights decisions must be a JSON list of objects")
    out: list[RightsDecision] = []
    for entry in payload:
        if not isinstance(entry, Mapping):
            raise ValueError("each rights decision must be an object")
        out.append(
            RightsDecision(
                dataset_id=str(entry["dataset_id"]),
                right=UsageRight(str(entry["right"])),
                status=DecisionStatus(str(entry["status"])),
                basis=str(entry.get("basis", "")),
                decided_by=str(entry.get("decided_by", "")),
                decided_at=str(entry.get("decided_at", "")),
                question=str(entry.get("question", "")),
            )
        )
    return tuple(out)


class RightsError(RuntimeError):
    """A dataset is in a usable split without a right or a decision permitting it."""


def _approved(decisions: Sequence[RightsDecision], dataset: str, right: UsageRight) -> bool:
    return any(
        d.dataset_id == dataset and d.right is right and d.status is DecisionStatus.APPROVED
        for d in decisions
    )


def assert_training_rights(
    datasets: Iterable[str],
    registry: Mapping[str, SourceRights],
    decisions: Sequence[RightsDecision] = (),
) -> None:
    """Raise unless every dataset in use is covered by a right or a decision.

    This is the governance gate. It runs over the datasets actually present in
    the corpus, so adding a source without assessing its rights fails loudly
    instead of shipping. An unresolved right may be cleared only by an
    ``APPROVED`` :class:`RightsDecision` naming a person and a date; a
    ``PENDING`` decision is reported as a blocker, which is what it is.
    """
    in_use = sorted(set(datasets))
    unregistered = [d for d in in_use if d not in registry]
    if unregistered:
        raise RightsError(
            f"{len(unregistered)} dataset(s) are in use with no rights record: "
            f"{unregistered}. A source whose permissions have not been read "
            "cannot be used."
        )
    refused = [
        dataset
        for dataset in in_use
        if (registry[dataset].quarantined or not registry[dataset].usable_for_research)
        and not _approved(decisions, dataset, UsageRight.ACADEMIC_RESEARCH)
    ]
    if refused:
        detail = {
            dataset: {
                "resolved_research_permission": registry[dataset]
                .resolved[UsageRight.ACADEMIC_RESEARCH]
                .value,
                "bound_by": registry[dataset].binding_party(UsageRight.ACADEMIC_RESEARCH),
            }
            for dataset in refused
        }
        raise RightsError(
            f"{len(refused)} dataset(s) are in a usable split without an academic "
            f"research permission and without an approved decision: {detail}"
        )


def inventory(registry: Mapping[str, SourceRights]) -> dict[str, object]:
    """The whole registry as a machine-readable inventory, with per-right totals."""
    counts: dict[str, dict[str, int]] = {
        right.value: {p.value: 0 for p in Permission} for right in UsageRight
    }
    for source in registry.values():
        for right in UsageRight:
            counts[right.value][source.resolved[right].value] += 1
    return {
        "sources": [registry[k].describe() for k in sorted(registry)],
        "permission_totals": counts,
        "quarantined": sorted(k for k, v in registry.items() if v.quarantined),
        "usable_for_research": sorted(
            k for k, v in registry.items() if v.usable_for_research and not v.quarantined
        ),
    }


USABLE_FOR_TRAINING: frozenset[Permission] = frozenset(
    {Permission.PERMITTED, Permission.CONDITIONAL}
)
"""Permissions under which a source's text may be fitted into an artifact.

Deliberately the same two values :data:`USABLE_FOR_RESEARCH` admits, and
deliberately a separate constant: the two gates answer different questions and
one of them may tighten later without dragging the other with it.
"""


def training_permission(
    dataset_id: str,
    registry: Mapping[str, SourceRights],
    decisions: Sequence[RightsDecision] = (),
) -> Permission:
    """The resolved training permission for one dataset, after decisions.

    An ``APPROVED`` :class:`RightsDecision` on :attr:`UsageRight.MODEL_TRAINING`
    raises the answer to :attr:`Permission.CONDITIONAL` rather than to
    ``PERMITTED``: a human accepting responsibility for an unanswered question
    is a condition on the use, not a licence grant, and reporting it as one
    would erase the distinction the decision log exists to keep.
    """
    if dataset_id not in registry:
        return Permission.UNKNOWN
    resolved = registry[dataset_id].resolved[UsageRight.MODEL_TRAINING]
    if resolved in USABLE_FOR_TRAINING:
        return resolved
    if _approved(decisions, dataset_id, UsageRight.MODEL_TRAINING):
        return Permission.CONDITIONAL
    return resolved


def authorized_for_training(
    registry: Mapping[str, SourceRights],
    decisions: Sequence[RightsDecision] = (),
) -> frozenset[str]:
    """The dataset ids whose text may be fitted into a tokenizer or model."""
    return frozenset(
        dataset_id
        for dataset_id in registry
        if training_permission(dataset_id, registry, decisions) in USABLE_FOR_TRAINING
    )


def assert_model_training_rights(
    datasets: Iterable[str],
    registry: Mapping[str, SourceRights],
    decisions: Sequence[RightsDecision] = (),
) -> None:
    """Raise unless every dataset being trained on may be trained on.

    The training counterpart to :func:`assert_training_rights`, which gates
    entry into a split. Passing that gate is not passing this one: Round 03's
    corpus holds three datasets in usable splits, and on the retrieval date only
    one of them had a readable permission to fit text into an artifact.
    """
    in_use = sorted(set(datasets))
    unregistered = [d for d in in_use if d not in registry]
    if unregistered:
        raise RightsError(
            f"{len(unregistered)} dataset(s) would be trained on with no rights "
            f"record: {unregistered}. A source whose permissions have not been "
            "read cannot be trained on."
        )
    refused = {
        dataset: {
            "resolved_training_permission": training_permission(dataset, registry, decisions).value,
            "bound_by": registry[dataset].binding_party(UsageRight.MODEL_TRAINING),
        }
        for dataset in in_use
        if training_permission(dataset, registry, decisions) not in USABLE_FOR_TRAINING
    }
    if refused:
        raise RightsError(
            f"{len(refused)} dataset(s) would be trained on without a model-training "
            f"permission and without an approved decision: {refused}"
        )
