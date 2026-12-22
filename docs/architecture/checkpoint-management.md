# Checkpoint management

What a Round 06 run writes, where, what each artifact is for, and what an
interrupted run can and cannot recover. Every path and count here is taken from
a run that happened; where a figure was not measured, it says so.

## Layout

```
experiments/<run_id>/
  checkpoints/
    checkpoint-<step>/          one per save interval
      adapter_model.safetensors  the LoRA weights
      adapter_config.json        PEFT's own record of rank, alpha, targets
      optimizer.pt               Adam's two moments for the adapter only
      scheduler.pt               the learning-rate schedule's position
      trainer_state.json         global_step, epoch, the whole log history
      rng_state.pth              Python, NumPy and torch generator states
  logs/
    events.out.tfevents.*.0      this project's own development scalars
    events.out.tfevents.*.1      the trainer's loss, grad_norm, learning_rate
  adapter/
    adapter_model.safetensors    the selected checkpoint's weights
    adapter_config.json
    fidelqubee-adapter.json      the card: what this adapter is and is not

artifacts/round06/
  <run_id>-run.json              the run's own record, written atomically
  <run_id>-development.json      every development evaluation, in order
```

The base checkpoint is never copied. An adapter is 4.7 MB against the base's
2.46 GB, so a run's whole output is small enough to keep every checkpoint:
`save_total_limit` is `None` deliberately, because a limit silently deletes the
checkpoint a later selection might choose.

## Two TensorBoard writers in one directory, on purpose

The `.1` file is the trainer's: `train/loss`, `train/grad_norm`,
`train/learning_rate`, `train/epoch`, and `eval/loss`. The `.0` file is this
project's `DevelopmentEvaluationCallback`: `development/chrF++/<direction>`,
`development/BLEU/<direction>`, `development/balanced_chrF++` and
`development/seconds`.

They are separate because the trainer cannot produce the per-direction
generation scores: `predict_with_generate` would force one target language
across the whole evaluation set. They are in the same directory because
TensorBoard reads a directory, so one `tensorboard --logdir
experiments/<run_id>/logs` shows both curves against the same step axis.

In Transformers 5.26 the directory is set through the `TENSORBOARD_LOGGING_DIR`
environment variable, which is what `TensorBoardCallback` documents; the
`logging_dir` argument this project used to pass no longer exists.

## Resume

`pipeline/04_train/train_adapter.py --resume` passes the latest checkpoint to
`Trainer.train(resume_from_checkpoint=...)`, which restores the adapter weights,
the optimizer moments, the scheduler position, the RNG states and
`global_step`. What it does not restore is anything this project holds outside
the trainer, so the script re-derives all of it before resuming:

- the examples, rebuilt from the recorded pair ids and **checked** against the
  recorded content hash, so a corpus edited between the interruption and the
  resume is refused rather than silently trained on;
- the authorization gates, re-run in full;
- the configuration, loaded through `ExperimentConfig.read`, which refuses a
  file whose recorded hash does not match its fields.

A resume under an edited configuration is therefore not possible without the
edit being detected. That matters more than the convenience: a run resumed at a
different learning rate is two experiments reported as one.

"Latest" means the highest `global_step`, not the last directory name.
`checkpoint-113` sorts before `checkpoint-40` as a string, so an ordering taken
from the names is wrong as soon as the step count crosses a digit boundary. The
rule is `fidelqubee.training.checkpoints.latest_checkpoint`, with
`checkpoint_names` for the ordered list a run records, and it lives under
`src/fidelqubee/` rather than in the script so a test can reach it without the
training stack installed. Round 06's pilot wrote `checkpoint-20` and
`checkpoint-40`, both two digits, so the ordering it recorded was right by
accident; `configs/round06/nllb-lora-r8-pilot.json` writes 40, 80 and 113 and is
the case that is not. A resume with no checkpoint at all is refused rather than
starting from scratch under a run reported as resumed.

The development history in `<run_id>-development.json` is appended to, never
replaced, and each entry carries its own step and epoch. A resumed run's
evaluations continue the same series, so a reader can see the interruption in
the step sequence rather than having it smoothed away.

## What an interrupted run loses

The work since the last save interval. With `evaluation_interval_steps` set, a
save happens at that interval; with it unset, once per epoch. A one-epoch run
with per-epoch saving produces exactly one checkpoint, which is why the local
pilot sets an interval: it gives the resume test something to resume from and
the selection rule more than one candidate.

Nothing is deleted on failure. `pipeline/04_train/train_adapter.py` exits non-zero and
leaves every checkpoint, log and artifact in place, because a failed run's
checkpoints are the evidence about why it failed.

## The adapter card

`fidelqubee-adapter.json` exists because PEFT will attach any adapter to any
model. Loading a 600M-trained adapter onto `nllb-200-1.3B` raises nothing: the
shapes differ, so it either errors deep in a matmul or, worse, matches and
produces fluent nonsense. The card records what the adapter was trained against
and `assert_compatible` refuses a mismatch in the repository, the revision or
the base weight digest.

| field | what it pins |
|---|---|
| `base_model`, `base_revision`, `base_weight_sha256` | the exact checkpoint |
| `tokenizer_sha256` | the exact tokenizer, since ADR-008 |
| `adapter_sha256` | the weights in this directory |
| `training_manifest_hash` | which pairs were authorized |
| `training_examples_hash`, `development_examples_hash` | which examples, byte for byte |
| `experiment_config_hash` | every hyperparameter |
| `seed`, `checkpoint` | which run and which step |
| `trainable_parameters`, `total_parameters` | the measured counts |
| `base_parameters_unchanged` | the frozen-fingerprint verdict |
| `development_results` | the scores it was selected on |
| `licence`, `restrictions` | CC-BY-NC-4.0, inherited from the base |
| `limitations` | what it was not evaluated on |

The licence is not decoration. NLLB-200 is CC-BY-NC-4.0, so the adapter inherits
the non-commercial term, and the card says publication needs the owner's
approval and a licence review. Nothing in this round publishes it.

## Remote runs

`pipeline/06_export/remote_train.py` writes the same layout under its own output directory
and the same card, so an adapter trained on a Kaggle GPU is attachable and
auditable through exactly the path a local one is. It resumes from its own
checkpoints the same way.

That script has not been executed on a GPU. Its own docstring and its printed
output say so, and `docs/rounds/ROUND_06_REPORT.md` records it as an unexecuted
remote job rather than a completed one.
