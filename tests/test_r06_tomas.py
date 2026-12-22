"""Round 06: the loss-scaling settings and the checkpoint resume path.

Three gates this round claimed and did not have, and one defect found writing
them. Nothing here imports torch, transformers or peft, which is the point:
every existing gate over loss scaling and resume lives in
``tests/test_training.py`` behind a module-scope ``import torch``, so on the
environment ``make install`` produces -- the one CI runs -- the whole file
errors on collection and none of them runs. ``docs/gotchas.md`` records the
rule: anything a test needs lives under ``src/fidelqubee/``, not behind the
training stack and not in a script.

**The checkpoint ordering was lexicographic.** ``pipeline/04_train/train_adapter.py``,
``pipeline/04_train/train_smoke.py`` and ``pipeline/06_export/remote_train.py`` recorded a run's
checkpoints as ``sorted(path.name for path in ...)``, which puts
``checkpoint-113`` before ``checkpoint-40``.
Round 06's pilot wrote ``checkpoint-20`` and ``checkpoint-40``, both two digits,
so the ordering was never exercised and the recorded list happened to be right.
The committed ``configs/round06/nllb-lora-r8-pilot.json`` is the case that
breaks it: one epoch at 113 optimizer steps saving every 40 writes 40, 80 and
113, and the list a reader takes the final checkpoint from reads
``['checkpoint-113', 'checkpoint-40', 'checkpoint-80']``. The run is fine and
the record is wrong, which is the same shape as this round's 39-versus-40
finding.

**The committed configurations were never loaded by a test.** Three files under
``configs/round06/`` carry a recorded ``content_hash``, and
:meth:`ExperimentConfig.read` refuses a file whose hash does not match the
fields beside it. Nothing checked that the committed files pass their own gate.

**A ``checkpoint-*`` directory without a step number aborted a resume with a
bare ``ValueError``**, from ``int(path.name.split("-")[1])``, naming neither the
path nor the reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fidelqubee.training.checkpoints import (
    assert_resumable,
    checkpoint_names,
    checkpoint_step,
    latest_checkpoint,
    record_configuration,
    sorted_checkpoints,
)
from fidelqubee.training.config import ConfigError, ExperimentConfig, optimizer_steps
from fidelqubee.training.errors import TrainingError

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "round06"

TRAIN_EXAMPLES = 1_820
"""Directional training examples in the Round 06 manifest, from the round report."""


def _checkpoints(root: Path, *steps: int) -> Path:
    """A checkpoints directory holding one directory per step, created out of order."""
    directory = root / "checkpoints"
    directory.mkdir(parents=True)
    for step in steps:
        (directory / f"checkpoint-{step}").mkdir()
    return directory


# --- checkpoint ordering ----------------------------------------------------


def test_checkpoints_are_ordered_by_step_and_not_by_name(tmp_path: Path) -> None:
    """40, 80, 113 is the order they were written in; sorting the names is not.

    The negative control is the comparison itself: a lexicographic sort of the
    same three names is asserted to differ, so this test fails if someone
    reintroduces the string sort and also fails if the fixture stops crossing a
    digit boundary and therefore stops testing anything.
    """
    directory = _checkpoints(tmp_path, 113, 40, 80)

    assert checkpoint_names(directory) == ["checkpoint-40", "checkpoint-80", "checkpoint-113"]

    lexicographic = sorted(path.name for path in directory.glob("checkpoint-*"))
    assert lexicographic == ["checkpoint-113", "checkpoint-40", "checkpoint-80"]
    assert lexicographic != checkpoint_names(directory)


def test_the_latest_checkpoint_is_the_highest_step_not_the_last_name(tmp_path: Path) -> None:
    """The resume target. A string sort would resume from ``checkpoint-80``.

    ``trainer.train`` restores the optimizer, the scheduler and the step counter
    from whatever directory it is handed, so resuming from an earlier checkpoint
    repeats steps already taken and reports the run as resumed from the end.
    """
    directory = _checkpoints(tmp_path, 40, 80, 113)

    assert latest_checkpoint(directory).name == "checkpoint-113"
    assert sorted(path.name for path in directory.glob("checkpoint-*"))[-1] == "checkpoint-80"


def test_a_single_checkpoint_is_its_own_latest(tmp_path: Path) -> None:
    assert latest_checkpoint(_checkpoints(tmp_path, 20)).name == "checkpoint-20"


def test_a_resume_with_no_checkpoint_is_refused(tmp_path: Path) -> None:
    """Refused, rather than returning nothing for the caller to read as "from scratch".

    A resume that silently restarts is a run reported as resumed that is not.
    """
    with pytest.raises(TrainingError, match="has none"):
        latest_checkpoint(_checkpoints(tmp_path))
    with pytest.raises(TrainingError, match="has none"):
        latest_checkpoint(tmp_path / "absent")


def test_an_absent_checkpoint_directory_lists_nothing_rather_than_raising(tmp_path: Path) -> None:
    """Listing is for a run's metadata record, which a failed run still writes."""
    assert checkpoint_names(tmp_path / "absent") == []
    assert sorted_checkpoints(tmp_path / "absent") == ()


@pytest.mark.parametrize("name", ["checkpoint-best", "checkpoint-40-copy", "checkpoint-"])
def test_a_checkpoint_directory_without_a_step_number_is_refused(name: str, tmp_path: Path) -> None:
    """Named, instead of ``int()`` raising ValueError about neither path nor reason."""
    directory = tmp_path / "checkpoints"
    directory.mkdir()
    (directory / name).mkdir()

    with pytest.raises(TrainingError, match="not a checkpoint directory"):
        sorted_checkpoints(directory)


def test_a_step_written_in_non_ascii_digits_is_refused(tmp_path: Path) -> None:
    """``"²".isdigit()`` is True and ``int("²")`` raises, so the check is ASCII-only.

    A superscript two passes a bare ``isdigit()`` and then aborts the resume with
    the very ``ValueError`` the named refusal replaced.
    """
    with pytest.raises(TrainingError, match="not a checkpoint directory"):
        checkpoint_step(tmp_path / "checkpoint-²")


def test_a_file_beside_the_checkpoints_is_not_one(tmp_path: Path) -> None:
    """A stray file must not make a failed run's metadata record unwritable.

    The Trainer writes checkpoints as directories. A directory without a step
    number is still refused, which the parametrized test above holds.
    """
    directory = _checkpoints(tmp_path, 20, 40)
    (directory / "checkpoint-40.json").write_text("{}", encoding="utf-8")

    assert checkpoint_names(directory) == ["checkpoint-20", "checkpoint-40"]


def test_the_step_number_is_read_from_the_name(tmp_path: Path) -> None:
    assert checkpoint_step(tmp_path / "checkpoint-40") == 40
    with pytest.raises(TrainingError, match="not a checkpoint directory"):
        checkpoint_step(tmp_path / "adapter")


# --- resume under a changed training setting --------------------------------


def test_resuming_under_a_changed_accumulation_setting_is_refused(tmp_path: Path) -> None:
    """The setting this round's defect rides on, and the one a resume cannot change.

    ``gradient_accumulation_steps`` sets the divisor
    ``fidelqubee.training.loop.scale_loss_for_accumulation`` restores. Resuming
    under a changed value continues an optimizer and a schedule built for the
    old one while the loss is divided by the new one, so the effective learning
    rate changes mid-run and the single recorded configuration describes neither
    half. The control is first: the configuration it started under resumes.
    """
    started = ExperimentConfig(run_id="r06-tomas-resume", gradient_accumulation_steps=2)
    record_configuration(tmp_path, started)
    assert_resumable(tmp_path, started)

    changed = started.variant("r06-tomas-resume", gradient_accumulation_steps=4)
    with pytest.raises(TrainingError, match="different configuration"):
        assert_resumable(tmp_path, changed)


def test_the_refusal_names_the_setting_that_changed(tmp_path: Path) -> None:
    """The message carries the diff, so the refusal is actionable without a bisect."""
    started = ExperimentConfig(run_id="r06-tomas-diff", per_device_train_batch_size=8)
    record_configuration(tmp_path, started)
    changed = started.variant("r06-tomas-diff", per_device_train_batch_size=4)

    with pytest.raises(TrainingError) as refusal:
        assert_resumable(tmp_path, changed)
    assert "per_device_train_batch_size" in str(refusal.value)
    assert "[8, 4]" in str(refusal.value)


def test_an_effective_batch_held_constant_still_refuses_the_resume(tmp_path: Path) -> None:
    """Batch 8 x accumulation 2 and batch 4 x accumulation 4 are both 16, and differ.

    The pair Round 06 actually ran: the registered configuration is 8 x 2 and
    the pilot was 4 x 4. The effective batch is identical, so a check on that
    product alone would admit the swap -- and the two are not interchangeable,
    because the accumulation steps set the loss divisor and the micro-batch size
    sets the padding ``num_items_in_batch`` counts.
    """
    registered = ExperimentConfig(
        run_id="r06-tomas-batch", per_device_train_batch_size=8, gradient_accumulation_steps=2
    )
    pilot = registered.variant(
        "r06-tomas-batch", per_device_train_batch_size=4, gradient_accumulation_steps=4
    )
    assert registered.effective_batch_size == pilot.effective_batch_size == 16

    record_configuration(tmp_path, registered)
    with pytest.raises(TrainingError, match="different configuration"):
        assert_resumable(tmp_path, pilot)


# --- the committed configurations -------------------------------------------


def test_every_committed_round06_configuration_passes_its_own_hash_gate() -> None:
    """The files exist to be read by ``--config``; nothing had ever read them in a test.

    ``ExperimentConfig.read`` refuses a file whose recorded ``content_hash`` does
    not match the fields beside it, which is the project's one guard against a
    configuration edited by hand after the run it describes.
    """
    committed = sorted(CONFIG_DIR.glob("*.json"))
    assert len(committed) == 3, "the three Round 06 configurations are committed"
    for path in committed:
        config = ExperimentConfig.read(path)
        assert config.run_id == f"round06-{path.stem}"


def test_a_committed_configuration_with_an_edited_setting_is_refused(tmp_path: Path) -> None:
    """The negative control for the gate above, on a real committed file.

    Changing one setting and keeping the recorded hash is exactly the silent
    edit the hash exists to catch.
    """
    source = CONFIG_DIR / "nllb-lora-r8.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    assert payload["gradient_accumulation_steps"] == 2
    payload["gradient_accumulation_steps"] = 4

    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(ConfigError, match="does not match"):
        ExperimentConfig.read(edited)


def test_the_first_pilot_configuration_is_the_case_that_crosses_a_digit_boundary() -> None:
    """Ties the ordering gate to a configuration the repository actually holds.

    One epoch at 113 optimizer steps, saving every 40, writes 40, 80 and 113.
    This is why the lexicographic sort was a latent defect rather than a
    hypothetical one, and why ``checkpoint-20``/``checkpoint-40`` from the
    pilot that ran never showed it.
    """
    pilot = ExperimentConfig.read(CONFIG_DIR / "nllb-lora-r8-pilot.json")
    steps = optimizer_steps(pilot, TRAIN_EXAMPLES)

    assert (pilot.epochs, pilot.evaluation_interval_steps) == (1.0, 40)
    assert steps == 113
    written = [*range(pilot.evaluation_interval_steps, steps, pilot.evaluation_interval_steps)]
    assert written == [40, 80]
    assert sorted(f"checkpoint-{step}" for step in [*written, steps]) != [
        f"checkpoint-{step}" for step in [*written, steps]
    ]


# --- the standalone remote trainer carries its own copy ----------------------

REMOTE_TRAINER = Path("pipeline/06_export/remote_train.py")


def test_the_remote_trainer_records_its_checkpoints_in_step_order() -> None:
    """The third copy of the defect, gated the way its sibling already is.

    ``pipeline/06_export/remote_train.py`` is standalone on purpose -- it runs on a Kaggle
    or Colab box where this package is not installed -- so it cannot import
    ``fidelqubee.training.checkpoints`` and carries its own copy of the rule,
    exactly as it carries its own copy of the accumulation fix that
    ``tests/test_training.py`` gates the same way.

    The assertion is on the source text because importing the module would need
    torch, transformers and peft, and a gate that cannot run on the environment
    CI builds is the thing ``docs/gotchas.md`` warns about.
    """
    source = REMOTE_TRAINER.read_text(encoding="utf-8")

    assert "def checkpoints_by_step(" in source
    assert '"checkpoints": [p.name for p in checkpoints_by_step(' in source
    # The defect itself: a bare name sort over the glob. Absent in any form.
    assert 'sorted(p.name for p in (out / "checkpoints")' not in source


def test_the_remote_trainer_has_one_checkpoint_ordering_and_not_two() -> None:
    """Resume and the metadata record must not drift apart again.

    They disagreed before: the resume path parsed the integer step and was
    right, while the record beside it sorted names and was wrong, which is why
    no run ever resumed from the wrong weights and the defect still reached the
    report. One helper now serves both, so there is no second ordering left to
    be wrong on its own.
    """
    source = REMOTE_TRAINER.read_text(encoding="utf-8")

    assert source.count("def checkpoints_by_step(") == 1
    assert source.count('checkpoints_by_step(out / "checkpoints")') == 2
    assert 'key=lambda path: int(path.name.split("-")[1])' in source
    assert source.count('key=lambda path: int(path.name.split("-")[1])') == 1
