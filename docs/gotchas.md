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
effective batch of 8, the logged loss was 3.7421 at accumulation 1, 7.6645 at 2
and 16.0362 at 4.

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
