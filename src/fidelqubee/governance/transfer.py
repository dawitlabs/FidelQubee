"""Whether a source's text may be sent to a remote service at all.

Uploading corpus text to Kaggle or Colab is a redistribution question, not a
training question, so the right that decides it is
:attr:`~fidelqubee.governance.licensing.UsageRight.DATASET_REDISTRIBUTION` and
not ``MODEL_TRAINING``. The reasoning, and what a *private* notebook session
does and does not discharge, is in ``docs/methodology/ethics-and-licensing.md``
and in the header of ``pipeline/06_export/export_remote_package.py``.

**Why the rule lives here and not in that script.** Round 06 reported the gate
as held -- "checked before export" -- on the strength of a branch no test had
ever entered, because the branch sat inside a script and the script cannot be
imported without the training stack. ``docs/gotchas.md`` states the project's
own rule for that case: anything a test needs lives in ``src/fidelqubee/``, not
in a script. So the rule is here, the printing stays in the script, and
``tests/test_r06_chala.py`` makes the refusal fire on real registry entries.

**An unregistered dataset is refused, not an error.** ``REGISTRY[name]`` raised
``KeyError`` on a dataset nobody had assessed, which is a traceback where the
honest answer is a refusal: a source whose permissions have not been read has
not granted any. :func:`verdict` resolves it to
:attr:`~fidelqubee.governance.licensing.Permission.UNKNOWN` and says so, the
same position :func:`~fidelqubee.governance.licensing.training_permission`
takes.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from fidelqubee.governance.licensing import (
    TRANSFERABLE_TO_REMOTE,
    Permission,
    SourceRights,
    UsageRight,
)

UNREGISTERED = "not in the rights registry"
"""Appended to a refusal reason when nobody with standing has assessed the source."""


@dataclass(frozen=True, slots=True)
class TransferVerdict:
    """One dataset's answer, with the labels an upload's README has to carry.

    :param dataset_id: the dataset the answer is about.
    :param redistribution: the resolved
        :attr:`~fidelqubee.governance.licensing.UsageRight.DATASET_REDISTRIBUTION`
        permission, which is what decides :attr:`transferable`.
    :param attribution_required: carried alongside because a ``CONDITIONAL``
        clearance is only honest if the condition travels with the files.
    :param licence_labels: the rights holders' own labels, in stack order,
        deduplicated. Reported so the package states whose terms apply rather
        than only that someone's do.
    :param registered: ``False`` when the dataset has no rights record at all.
    """

    dataset_id: str
    redistribution: Permission
    attribution_required: Permission
    licence_labels: tuple[str, ...]
    registered: bool = True

    @property
    def transferable(self) -> bool:
        """Whether this dataset's text may leave the repository."""
        return self.redistribution in TRANSFERABLE_TO_REMOTE

    @property
    def reason(self) -> str:
        """One line naming the dataset and the permission that refused it."""
        reason = f"{self.dataset_id}: dataset_redistribution={self.redistribution.value}"
        return reason if self.registered else f"{reason} ({UNREGISTERED})"


def verdict(dataset_id: str, registry: Mapping[str, SourceRights]) -> TransferVerdict:
    """Resolve one dataset's transfer answer against ``registry``."""
    source = registry.get(dataset_id)
    if source is None:
        return TransferVerdict(
            dataset_id=dataset_id,
            redistribution=Permission.UNKNOWN,
            attribution_required=Permission.UNKNOWN,
            licence_labels=(),
            registered=False,
        )
    rights = source.resolved
    return TransferVerdict(
        dataset_id=dataset_id,
        redistribution=rights[UsageRight.DATASET_REDISTRIBUTION],
        attribution_required=rights[UsageRight.ATTRIBUTION_REQUIRED],
        licence_labels=tuple(dict.fromkeys(record.licence_label for record in source.stack)),
    )


def verdicts(
    dataset_ids: Iterable[str], registry: Mapping[str, SourceRights]
) -> tuple[TransferVerdict, ...]:
    """Resolve every named dataset, ordered by id so a report is stable."""
    return tuple(verdict(name, registry) for name in sorted(set(dataset_ids)))


def refused(answers: Iterable[TransferVerdict]) -> tuple[TransferVerdict, ...]:
    """The subset that may not be transferred. Empty means the export may proceed."""
    return tuple(answer for answer in answers if not answer.transferable)
