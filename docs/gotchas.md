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

**Proof:** `uv run python scripts/diagnose_loss_scaling.py` -- at a fixed
effective batch of 8, the logged loss was 3.7421 at accumulation 1, 7.6645 at 2,
16.0362 at 4 and 31.5891 at 8.

**Fix:** `fidelqubee.training.loop.scale_loss_for_accumulation`, which sets the
`loss_is_scaled_for_ga` override. `scripts/remote_train.py` is standalone and
carries its own copy; a test asserts that copy is present.

## Transformers 5.26 removed Seq2SeqTrainingArguments fields

`overwrite_output_dir`, `warmup_ratio` and `logging_dir` are gone.
`warmup_ratio` becomes a computed `warmup_steps`; the log directory is set
through the `TENSORBOARD_LOGGING_DIR` environment variable.
`gradient_checkpointing` is now `activation_checkpointing` and the old name
raises under this project's `filterwarnings = ["error"]`. `group_by_length`
became `train_sampling_strategy="group_by_length"`.

`mypy` catches these before a GPU session does, which is how the same three were
found in `scripts/remote_train.py` after being fixed in the training package.

## Two modules of the same name make mypy check nothing

`mypy_path = ["."]` plus a generated copy of a script under `artifacts/`, or a
test importing `scripts.<module>` while `files` already collects `scripts/`,
makes mypy exit 1 with "Source file found twice under different module names"
and check **no** files. `make check` goes red for a reason that has nothing to
do with types.

Two consequences in the code: `scripts/export_remote_package.py` writes its copy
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
`scripts/remote_train.py` carries. The general form: a number that was computed
and never measured still reaches a report, and it reaches it with the authority
of the ones that were measured. The run's artifacts were saying 40 in three
places the whole time.

## A gate whose refusal lives in a script is a gate no test can enter

`scripts/export_remote_package.py` refuses to export a dataset without a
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

`scripts/mutation_campaign.py` read any non-zero pytest exit code as "the tests
failed", so a mutation naming a test file that does not exist reported CAUGHT on
`no tests ran in 0.01s`. Exit codes 4 and 5 now report `NOT APPLIED`.

The general form: a gate that has never been made to fail is not a gate, and a
test written to prove a fix must be mutation-tested against removing the fix
**at its call site**. Both tests for the accumulation fix called
`scale_loss_for_accumulation` themselves, so deleting its call from
`build_trainer` left them green.

## `python -I` hides a script's own directory

`scripts/build_charts_round06.py` imports `build_charts`, its sibling. `-I`
implies `-P`, which removes the script's directory from `sys.path`, so the
import fails with `ModuleNotFoundError`. Run the project's own scripts without
`-I`.
