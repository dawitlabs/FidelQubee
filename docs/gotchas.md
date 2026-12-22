# Gotchas

Traps found by running into them. Each entry says what broke, how it looked
while it was broken, and the command that proves it.

## Transformers skips the gradient-accumulation division for NLLB

**transformers 5.26.0.** `Seq2SeqTrainer` does not divide the loss by
`gradient_accumulation_steps` when it believes the model normalized the loss
itself. `trainer.py:518` decides that from one thing only: whether the model's
`forward` takes `**kwargs`. `M2M100ForConditionalGeneration` does, and it
normalizes per micro-batch rather than over the accumulation window, so the loss
and the gradient both carry a factor of the accumulation steps.

**How it looks:** a training loss three or four times too high that rises while
the learning-rate schedule decays. Generation stays healthy, every artifact
looks ordinary, and `max_grad_norm=1.0` does not mask it because the inflated
norm starts well below 1.

**Proof:** `uv run python scripts/research/diagnose_loss_scaling.py` -- at a fixed
effective batch of 8, the logged loss was 3.7421 at accumulation 1, 7.6645 at 2,
16.0362 at 4 and 31.5891 at 8.

**Fix:** `fidelqubee.training.loop.scale_loss_for_accumulation`, which sets the
`loss_is_scaled_for_ga` override. `pipeline/06_export/remote_train.py` is standalone and
carries its own copy; a test asserts that copy is present.

## Transformers 5.26 removed Seq2SeqTrainingArguments fields

`overwrite_output_dir`, `warmup_ratio` and `logging_dir` are gone.
`warmup_ratio` becomes a computed `warmup_steps`; the log directory is set
through the `TENSORBOARD_LOGGING_DIR` environment variable.
`gradient_checkpointing` is now `activation_checkpointing` and the old name
raises under this project's `filterwarnings = ["error"]`. `group_by_length`
became `train_sampling_strategy="group_by_length"`.

`mypy` catches these before a GPU session does, which is how the same three were
found in `pipeline/06_export/remote_train.py` after being fixed in the training package.

## Two modules of the same name make mypy check nothing

`mypy_path = ["."]` plus a generated copy of a script under `artifacts/`, or a
test importing `scripts.<module>` while `files` already collects `scripts/`,
makes mypy exit 1 with "Source file found twice under different module names"
and check **no** files. `make check` goes red for a reason that has nothing to
do with types.

Two consequences in the code: `pipeline/06_export/export_remote_package.py` writes its copy
as `fidelqubee_remote_train.py`, and anything a test needs lives in
`src/fidelqubee/`, not in a script.

## The Trainer rounds its step count up, and a projection that truncates lies

`Seq2SeqTrainer` computes `max_steps` as `ceil(num_train_epochs *
updates_per_epoch)`. `fidelqubee.training.config.optimizer_steps` predicts that
number -- it is where `warmup_steps` comes from, because transformers 5.26
removed `warmup_ratio` -- and it multiplied with `int()`. For a whole epoch
budget the two agree, so the disagreement only appears on a fractional one.

**How it looks:** nothing. The run is fine; the *report* is wrong. Round 06's
pilot projected 39 optimizer steps and the Trainer ran 40, and 39 was then
printed in the round report, the results narrative and twenty-six places in the
final report, beside the run's own `checkpoint-40`, its evaluation at step 40,
and 0.3516 epochs -- which is 160 of 455 micro-batches, and therefore 40 steps
at accumulation 4, not 39.

**Proof:** `uv run python -m pytest tests/test_r06_chala.py -k step` -- 113
updates per epoch at 0.35 epochs is 39.55. The registered configuration, at a
whole 3.0 epochs, is 342 either way and is the control.

**Fix:** `math.ceil` in `optimizer_steps`, and in the copy
`pipeline/06_export/remote_train.py` carries. The general form: a number that was computed
and never measured still reaches a report, and it reaches it with the authority
of the ones that were measured. The run's artifacts were saying 40 in three
places the whole time.

## A checkpoint list sorted by name puts step 113 before step 40

`checkpoint-<global step>` is a name, and `sorted()` over names compares them as
text. Three places recorded a run's checkpoints with
`sorted(p.name for p in (out / "checkpoints").glob("checkpoint-*"))`:
`pipeline/04_train/train_adapter.py`, `pipeline/04_train/train_smoke.py` and
`pipeline/06_export/remote_train.py`.

```python
>>> sorted(["checkpoint-40", "checkpoint-80", "checkpoint-113"])
['checkpoint-113', 'checkpoint-40', 'checkpoint-80']
```

**How it looks:** nothing, and for Round 06 it looked like nothing twice over.
The run is fine; the *record* of it is wrong. Both paths that pick a checkpoint
to resume from already parsed the integer step and sorted on that, so no run
ever resumed from the wrong weights -- the defect reaches the metadata a run
writes about itself and stops there. It also never fired: the pilot saved every
20 steps over 40, so `checkpoint-20` and `checkpoint-40` are both two digits and
sort the same either way. A name sort and a step sort disagree only once the
digit count changes.

**Proof:** `uv run python -m pytest tests/test_r06_tomas.py -k "checkpoint or step or latest"`.
`configs/round06/nllb-lora-r8-pilot.json` is the case that breaks it: one epoch
at batch 4 and accumulation 4 is 113 optimizer steps, saving every 40, so the
run writes 40, 80 and 113 and a name sort files the last one in the middle. The
committed pilot-b configuration is the control that agrees under both orders: 40
steps saving every 20 writes `checkpoint-20` and `checkpoint-40`, and two
two-digit names sort the same either way.

**Fix:** `fidelqubee.training.checkpoints.checkpoint_names`, which sorts on the
parsed step, and `latest_checkpoint`, which is defined as the highest step
rather than the last name. Both refuse a name they cannot parse rather than
raising a bare `ValueError`, and the parse tests `isascii()` alongside
`isdigit()`, because `"\u00b2".isdigit()` is `True` while `int("\u00b2")` raises --
the very error the guard exists to replace. Elsewhere this project needs
non-ASCII text; a global step does not.

`pipeline/04_train/train_adapter.py` and `pipeline/04_train/train_smoke.py` call `checkpoint_names`.
`pipeline/06_export/remote_train.py` carried the same copy, the way it carries the step-count
copy in the section above, and was fixed after them.

The general form is the one in the section above, arriving by a different route:
a value that was never measured still reaches a report. Here it is worse than a
wrong number, because the list *looks* sorted. Ordered output invites the reader
to trust the order, and a reader skimming `checkpoints` for the last one takes
whichever name is printed last.

## A gate whose refusal lives in a script is a gate no test can enter

`pipeline/06_export/export_remote_package.py` refuses to export a dataset without a
redistribution right, and Round 06 reported that check as held. Nothing had ever
run it. The branch was in a script, and the script imports
`fidelqubee.inference.session`, so importing it needs torch; the only test over
the rule asserted the contents of `TRANSFERABLE_TO_REMOTE` and never called
anything that refuses.

**How it looks:** a green suite, a governance table row reading "held", and an
exit code nobody has produced. A mutation campaign does not find it either: a
mutation is scored by whether named tests go red, and no test was looking.

**Fix:** the rule is `fidelqubee.governance.transfer`, and the script's two
heavy imports moved below the gate so a refusal needs no training stack and can
be driven end to end on a clean environment. Same rule as the duplicate-module
trap above, for a different reason: what a test needs lives in
`src/fidelqubee/`.

## pytest's "no tests collected" is not a failing test

`scripts/research/mutation_campaign.py` read any non-zero pytest exit code as "the tests
failed", so a mutation naming a test file that does not exist reported CAUGHT on
`no tests ran in 0.01s`. Exit codes 4 and 5 now report `NOT APPLIED`.

The general form: a gate that has never been made to fail is not a gate, and a
test written to prove a fix must be mutation-tested against removing the fix
**at its call site**. Both tests for the accumulation fix called
`scale_loss_for_accumulation` themselves, so deleting its call from
`build_trainer` left them green.

## `python -I` hides a script's own directory

`scripts/research/build_charts_round06.py` imports `build_charts`, its sibling. `-I`
implies `-P`, which removes the script's directory from `sys.path`, so the
import fails with `ModuleNotFoundError`. Run the project's own scripts without
`-I`.
