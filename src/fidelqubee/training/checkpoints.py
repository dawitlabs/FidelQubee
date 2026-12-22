"""Checkpoint discovery and the resume guard, with no dependency on torch.

Two rules live here, and both are rules whose failure is silent.

**A resumed run must match the configuration its checkpoints came from.**
``trainer.train`` restores the optimizer, the scheduler and the step counter
from the checkpoint and then runs under whatever arguments it was just given.
Resuming under a changed learning rate, batch size, accumulation setting or
epoch budget produces one adapter whose provenance is two configurations and
whose record names one. Nothing raises and the loss curve looks ordinary.

**A checkpoint directory is ordered by its step number, not by its name.**
``checkpoint-113`` sorts before ``checkpoint-40`` as a string, so "the last
checkpoint" read off a lexicographic sort is wrong as soon as the step count
crosses a digit boundary. Round 06's pilot wrote ``checkpoint-20`` and
``checkpoint-40``, both two digits, so the ordering was never exercised; the
committed ``data/configs/round06/nllb-lora-r8-pilot.json`` writes 40, 80 and 113 and
is the case that shows it.

Nothing here imports the training stack, which is the point.
:mod:`fidelqubee.training.loop` imports torch, transformers and peft at module
scope, so a rule that sits behind it cannot be gated on the environment
``make install`` produces. ``docs/gotchas.md`` states the general form: anything
a test needs lives under ``src/fidelqubee/``, and a gate that can only be
reached with the training stack installed wears a green tick in CI without ever
running. :mod:`fidelqubee.governance.transfer` was separated for the same
reason.

``loop`` re-exports every name below, so existing callers are unchanged.
"""

from __future__ import annotations

from pathlib import Path

from fidelqubee.training.config import ExperimentConfig
from fidelqubee.training.errors import TrainingError

CONFIGURATION_RECORD = "configuration.json"
"""Where a run stores the configuration it started under, for a later resume."""

CHECKPOINT_PREFIX = "checkpoint-"
"""The Trainer's own naming. ``save_strategy`` writes ``checkpoint-<global step>``."""


def record_configuration(run_dir: Path, config: ExperimentConfig) -> None:
    """Store the configuration this run is executing, for a later resume."""
    run_dir.mkdir(parents=True, exist_ok=True)
    config.write(run_dir / CONFIGURATION_RECORD)


def assert_resumable(run_dir: Path, config: ExperimentConfig) -> None:
    """Raise unless the configuration matches the one the run started under."""
    recorded_path = run_dir / CONFIGURATION_RECORD
    if not recorded_path.exists():
        raise TrainingError(
            f"--resume was given but {recorded_path} is absent, so the configuration "
            "the checkpoints were produced under cannot be verified. A run started "
            "before this check existed has to be restarted rather than resumed."
        )
    recorded = ExperimentConfig.read(recorded_path)
    if recorded.content_hash() == config.content_hash():
        return
    raise TrainingError(
        "--resume was given under a different configuration: the checkpoints were "
        f"produced under {recorded.content_hash()[:12]} and this run is "
        f"{config.content_hash()[:12]}. Differences: {recorded.differences(config)}. "
        "Resuming would produce one adapter from two configurations and record one."
    )


def checkpoint_step(path: Path) -> int:
    """The global step a checkpoint directory was written at.

    :raises TrainingError: if the name does not carry a step number. A directory
        matching ``checkpoint-*`` whose suffix is not an integer -- a partial
        copy, or a checkpoint renamed by hand -- would otherwise reach
        :func:`int` and abort a resume with a bare ``ValueError`` naming neither
        the path nor the reason.
    """
    suffix = path.name.removeprefix(CHECKPOINT_PREFIX)
    # ASCII digits, not `isdigit()` alone: "²".isdigit() is True and
    # int("²") raises, which is the bare ValueError this check exists to
    # replace. Elsewhere this project needs non-ASCII text; a global step does
    # not.
    if suffix == path.name or not (suffix.isascii() and suffix.isdigit()):
        raise TrainingError(
            f"{path} is not a checkpoint directory: a name of the form "
            f"{CHECKPOINT_PREFIX}<global step> is expected, with an integer step."
        )
    return int(suffix)


def sorted_checkpoints(checkpoints_dir: Path) -> tuple[Path, ...]:
    """Every checkpoint under ``checkpoints_dir``, in the order they were written.

    By step number. Sorting the names instead puts ``checkpoint-113`` first,
    which is the defect this function exists to remove: the ordering reaches a
    run's recorded metadata, and the last element of it is read as the final
    checkpoint.

    Directories only. The Trainer writes checkpoints as directories, so a file
    beside them is not one and does not make a failed run's metadata record
    unwritable; a *directory* that does not carry a step number is still
    refused, because that is a checkpoint this function cannot place in order.
    """
    if not checkpoints_dir.is_dir():
        return ()
    found = (path for path in checkpoints_dir.glob(f"{CHECKPOINT_PREFIX}*") if path.is_dir())
    return tuple(sorted(found, key=checkpoint_step))


def checkpoint_names(checkpoints_dir: Path) -> list[str]:
    """The checkpoint directory names in step order, for a run's metadata record."""
    return [path.name for path in sorted_checkpoints(checkpoints_dir)]


def latest_checkpoint(checkpoints_dir: Path) -> Path:
    """The checkpoint with the highest global step, which is the one to resume from.

    :raises TrainingError: if there is none, rather than returning ``None`` for a
        caller to pass to ``trainer.train`` as "start from the beginning". A
        resume that silently restarts is a run reported as resumed that is not.
    """
    found = sorted_checkpoints(checkpoints_dir)
    if not found:
        raise TrainingError(f"--resume was given but {checkpoints_dir} has none")
    return found[-1]
