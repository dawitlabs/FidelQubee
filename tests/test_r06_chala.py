"""Round 06 review: the refused export, and the step count the pilot reported.

Two gates this round claimed and did not have.

**The remote transfer gate was never made to fire.** The round report records it
as "checked before export", and the only test covering it pinned the contents of
``TRANSFERABLE_TO_REMOTE``. Nothing drove the refusal: the branch that prints
``BLOCKED`` lived in ``src/06_export/export_remote_package.py``, which could not be
imported without torch, so the rule now lives in
:mod:`fidelqubee.governance.transfer` and the script's own refusal path is
exercised here end to end. ``docs/gotchas.md`` states the rule this follows --
a gate that has never been made to fail is not a gate -- and states why the
logic a test needs belongs under ``src/fidelqubee/``.

**The pilot's step count disagreed with its own artifacts.** The report prints 39
optimizer steps beside 0.3516 epochs, ``checkpoint-40``, and an evaluation at
step 40. Those cannot all be true: 0.3516 is 160 of 455 micro-batches, which is
40 optimizer steps at accumulation 4, and a checkpoint named 40 is written at
global step 40. 39 was the projection
:func:`fidelqubee.training.config.optimizer_steps` returned, which truncated
the epoch product where the Trainer rounds it up.

Nothing here needs torch, which is the point: both gates were unreachable on the
environment ``make install`` produces, one because it sat in a script and one
because it sat behind ``fidelqubee.training.loop``'s imports.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

from fidelqubee.collection.schema import ParallelRecord, write_jsonl
from fidelqubee.governance import transfer
from fidelqubee.governance.licensing import Permission
from fidelqubee.governance.registry import REGISTRY
from fidelqubee.training.config import ExperimentConfig, optimizer_steps

if TYPE_CHECKING:
    from tests.factories import MakeRecord

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "06_export" / "export_remote_package.py"
PILOT_CONFIG = ROOT / "data" / "configs" / "round06" / "nllb-lora-r8-pilot-b.json"
REGISTERED_CONFIG = ROOT / "data" / "configs" / "round06" / "nllb-lora-r8.json"

TRAIN_EXAMPLES = 1_820
"""Directional training examples in the Round 06 manifest, from the round report."""


def _load_export() -> ModuleType:
    """Load the export script under a name of its own.

    Not ``export_remote_package``: ``mypy_path`` includes the repository root and
    two modules of the same name make mypy check nothing at all, which is the
    trap ``docs/gotchas.md`` records against ``make check``.
    """
    spec = importlib.util.spec_from_file_location("r06_export_remote_package", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["r06_export_remote_package"] = module
    spec.loader.exec_module(module)
    return module


export = _load_export()


# --- the transfer gate, on real registry entries ----------------------------


def test_a_prohibited_redistribution_right_refuses_transfer() -> None:
    """The AAU corpora redistribute text their publisher does not own."""
    answer = transfer.verdict("aau_jw_bible", REGISTRY)
    assert answer.redistribution is Permission.PROHIBITED
    assert not answer.transferable
    assert answer.reason == "aau_jw_bible: dataset_redistribution=prohibited"


def test_an_unresolved_licence_is_refused_as_firmly_as_a_prohibition() -> None:
    """``unknown`` is not permission. It is the registry's commonest answer."""
    answer = transfer.verdict("ethiomt", REGISTRY)
    assert answer.redistribution is Permission.UNKNOWN
    assert not answer.transferable
    assert "unknown" in answer.reason


def test_the_two_datasets_in_the_export_clear_it_for_different_reasons() -> None:
    """One is CC0 and one is share-alike, and the package has to say which."""
    permitted = transfer.verdict("tico19", REGISTRY)
    conditional = transfer.verdict("opus_wikimedia", REGISTRY)
    assert permitted.redistribution is Permission.PERMITTED
    assert conditional.redistribution is Permission.CONDITIONAL
    assert permitted.transferable and conditional.transferable
    # The README's share-alike warning is derived from the registry, not typed
    # into the template from memory.
    assert conditional.attribution_required is not Permission.UNKNOWN
    assert any("CC-BY-SA-4.0" in label for label in conditional.licence_labels)


def test_a_dataset_nobody_has_assessed_is_refused_rather_than_a_traceback() -> None:
    """``REGISTRY[name]`` raised ``KeyError`` where the honest answer is a refusal.

    A source added to the corpus and not to the registry has granted nothing.
    That is a blocked export, not a crash, and the message has to name the gap
    rather than the missing key.
    """
    answer = transfer.verdict("a_corpus_nobody_assessed", REGISTRY)
    assert not answer.registered
    assert answer.redistribution is Permission.UNKNOWN
    assert not answer.transferable
    assert transfer.UNREGISTERED in answer.reason
    assert answer.licence_labels == ()


def test_the_gate_refuses_part_of_the_registry_it_is_pointed_at() -> None:
    """The negative control: a gate with nothing to refuse is not a gate."""
    answers = transfer.verdicts(REGISTRY, REGISTRY)
    blocked = {answer.dataset_id for answer in transfer.refused(answers)}
    cleared = {answer.dataset_id for answer in answers} - blocked
    assert {"aau_jw_bible", "aau_jw_daily", "ethiomt"} <= blocked
    assert {"tico19", "opus_wikimedia", "flores200"} <= cleared
    assert blocked and cleared


def test_verdicts_are_ordered_and_deduplicated() -> None:
    """A corpus names a dataset once per record; a report names it once."""
    answers = transfer.verdicts(["tico19", "aau_jw_bible", "tico19"], REGISTRY)
    assert [answer.dataset_id for answer in answers] == ["aau_jw_bible", "tico19"]


# --- a refused export, driven through the script ----------------------------


def _manifest(train: list[str], development: list[str]) -> dict[str, object]:
    """A training manifest shaped like ``artifacts/round06/training-dataset.json``.

    The hashes are deliberately wrong. Both refusals under test happen before
    any hash is compared, and a fixture that could only fail at the hash check
    would not prove which gate fired.
    """
    return {
        "manifest_content_hash": "0" * 64,
        "splits": {
            "train": {"pair_ids": train, "content_hash": "0" * 64},
            "development": {"pair_ids": development, "content_hash": "0" * 64},
        },
    }


def _corpus(tmp_path: Path, records: list[ParallelRecord]) -> Path:
    path = tmp_path / "corpus.jsonl"
    write_jsonl(records, path)
    return path


def test_export_refuses_a_corpus_holding_an_unredistributable_dataset(
    tmp_path: Path,
    make_record: MakeRecord,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The refusal the round reported and never ran.

    Both records are authorized to sit in a split and may be trained on locally.
    Neither may be uploaded, because redistribution is a separate right, and
    this is the case that distinguishes the two.
    """
    records = [
        make_record("የመጀመሪያው ዓረፍተ ነገር", "Hima jalqabaa", dataset="aau_jw_bible"),
        make_record("ሁለተኛው ዓረፍተ ነገር", "Hima lammaffaa", dataset="aau_jw_bible"),
    ]
    monkeypatch.setattr(export, "CORPUS_FILES", (_corpus(tmp_path, records),))
    manifest = tmp_path / "training-dataset.json"
    manifest.write_text(
        json.dumps(_manifest([records[0].pair_id], [records[1].pair_id])), encoding="utf-8"
    )
    out = tmp_path / "remote-package"

    code = export.main(
        ["--config", str(PILOT_CONFIG), "--dataset", str(manifest), "--out", str(out)]
    )

    assert code == export.BLOCKED
    printed = capsys.readouterr().out
    assert "BLOCKED: these datasets may not be transferred" in printed
    assert "aau_jw_bible: dataset_redistribution=prohibited" in printed
    # The point of refusing before writing: a reviewer who sees the message has
    # nothing on disk to delete, and nothing was ever uploadable.
    assert not out.exists()


def test_export_refuses_a_manifest_whose_pair_ids_have_no_corpus_record(
    tmp_path: Path,
    make_record: MakeRecord,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The earlier gate, so the licence refusal above is shown to be the one that fired."""
    record = make_record(dataset="tico19")
    monkeypatch.setattr(export, "CORPUS_FILES", (_corpus(tmp_path, [record]),))
    manifest = tmp_path / "training-dataset.json"
    manifest.write_text(
        json.dumps(_manifest([record.pair_id], ["a-pair-id-no-record-carries"])), encoding="utf-8"
    )
    out = tmp_path / "remote-package"

    code = export.main(
        ["--config", str(PILOT_CONFIG), "--dataset", str(manifest), "--out", str(out)]
    )

    assert code == export.BLOCKED
    assert "1 manifest pair id(s) have no corpus record" in capsys.readouterr().out
    assert not out.exists()


def test_a_refused_export_does_not_need_the_training_stack() -> None:
    """Why the gate moved out of the script.

    A refusal must be reachable on a clean environment: that is what lets the
    branch be tested at all, and the export script is the only caller. If torch
    becomes reachable from the module's import side again, this test still
    passes while the refusal tests above silently start requiring it, so the
    assertion is on the imports rather than on the behaviour.
    """
    source = SCRIPT.read_text(encoding="utf-8")
    header = source.split("def main(", 1)[0]
    assert "fidelqubee.inference.session" not in header
    assert "fidelqubee.training.examples" not in header
    assert "from fidelqubee.governance import transfer" in header


# --- the step count the pilot actually took ---------------------------------


def _optimizer_steps(config_path: Path) -> int:
    return optimizer_steps(ExperimentConfig.read(config_path), TRAIN_EXAMPLES)


def test_the_projected_step_count_matches_the_trainers_own_arithmetic() -> None:
    """``max_steps = ceil(epochs * updates per epoch)``, so the projection ceils too.

    The pilot is the case that separates the two: 1,820 examples at batch 4 is
    455 micro-batches, 455 // 4 is 113 updates per epoch, and 0.35 epochs of that
    is 39.55. Truncation says 39 and the Trainer ran 40. The registered
    configuration, at a whole 3.0 epochs, is 342 either way and is the control.
    """
    assert _optimizer_steps(PILOT_CONFIG) == 40
    assert _optimizer_steps(REGISTERED_CONFIG) == 342


def test_the_pilot_step_count_agrees_with_the_epoch_fraction_it_recorded() -> None:
    """0.3516 epochs is 40 steps and not 39, which is how the off-by-one was found.

    The Trainer records the epoch as micro-batches consumed over micro-batches
    per epoch. At batch 4 and accumulation 4 that is ``4 * steps / 455``. The
    round report, the results narrative and the final report each printed 0.3516
    beside a step count of 39 until this was found.
    """
    micro_batches_per_epoch = 455
    steps = _optimizer_steps(PILOT_CONFIG)
    assert round(steps * 4 / micro_batches_per_epoch, 4) == 0.3516
    assert round(39 * 4 / micro_batches_per_epoch, 4) == 0.3429
