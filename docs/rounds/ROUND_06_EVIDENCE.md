# Round 06 evidence

Every claim in `ROUND_06_REPORT.md` with the command that produced it and the
artifact that holds it. `artifacts/` is untracked, so each measured value is
transcribed here with its source; `docs/charts/round-06/statistics.json` is the
tracked machine-readable copy.

Conventions: **measured** means a program produced the number in this round and
the command is given. **estimated** means arithmetic over measured values, and
the arithmetic is shown. **asserted** means a judgement, and it is labelled.

## Commands, in the order they were run

| # | Command | Exit | Writes |
|---|---|---|---|
| 1 | `uv run python scripts/build_training_dataset.py` | 0 | `artifacts/round06/training-dataset.json` |
| 2 | `uv run python scripts/check_training_environment.py` | 0 | `artifacts/round06/training-environment.json` |
| 3 | `uv run python scripts/register_experiment.py` | 0 | `configs/round06/nllb-lora-r8.json`, `artifacts/round06/experiment-registration.json` |
| 4 | `nice -n 19 uv run python scripts/train_smoke.py --stage 1` | 0 | `artifacts/round06/smoke-tests.json` |
| 5 | `nice -n 19 uv run python scripts/train_smoke.py --stage 2` | 0 | same |
| 6 | `nice -n 19 uv run python scripts/train_smoke.py --stage 3` | 0 | same |
| 7 | `nice -n 19 uv run python scripts/train_adapter.py --config configs/round06/nllb-lora-r8-pilot.json` | **interrupted** | `experiments/round06-nllb-lora-r8-pilot/` |
| 7b | `nice -n 19 uv run python scripts/diagnose_loss_scaling.py` | 0 | `artifacts/round06/loss-accounting.json` |
| 7d | `nice -n 19 uv run python scripts/diagnose_loss_scaling.py --scaled --skip-cross-entropy` | 0 | `artifacts/round06/loss-accounting-scaled.json` |
| 7c | `nice -n 19 uv run python scripts/train_adapter.py --config configs/round06/nllb-lora-r8-pilot-b.json` | 0 | `experiments/round06-nllb-lora-r8-pilot-b/` |
| 7e | `nice -n 19 uv run python scripts/fq.py benchmark --direction <d> --split devtest --limit 40 --beams 2 --adapter <a>` | 0, both directions | `artifacts/round06/predictions/` |
| 7f | `nice -n 19 uv run python scripts/compare_models.py --baseline <b> --candidate <c> ...` | 0, both directions | `artifacts/round06/comparison.*.json` |
| 8 | `uv run python scripts/mbart_adaptation_assessment.py` | 0 | `artifacts/round06/mbart50-assessment.json` |
| 9 | `uv run python scripts/export_remote_package.py` | 0 | `artifacts/round06/remote-package/` |
| 10 | `ruff check scripts/ src/ tests/` | 0 | - |
| 11 | `ruff format --check scripts/ src/ tests/` | 0 | - |
| 12 | `mypy` | 0 | - |
| 13 | `nice -n 19 uv run python -m pytest tests/test_training.py` | 0 | - |
| 14 | `nice -n 19 uv run python scripts/mutation_campaign.py` | 0 | `artifacts/round03/mutation-campaign.json` |
| 15 | `uv run python scripts/build_charts_round06.py` | 0 | `docs/charts/round-06/` |

Run 7 was stopped deliberately at optimizer step 30 of 113. Why is in
[The diverging pilot](#the-diverging-pilot) below, and it is the central finding
of this round.

## Corpus and authorization

Measured by command 1.

| Quantity | Value |
|---|---|
| corpus records read | 14,455 |
| authorized pairs | 1,034 |
| authorized Amharic sides | 1,034 |
| authorized Afaan Oromoo sides | 1,034 |
| manifest content hash | `4519e10164fc09b96c4d0f13b1df1677b542400020e7f3e526aa4c5e91562e45` |
| refused: training permission unresolved | 11,251 |
| refused: held-out split | 3,308 |
| refused: reserved benchmark | 0 |
| directional examples | 2,068 |
| training examples / pairs | 1,820 / 910 |
| development examples / pairs | 248 / 124 |
| training examples content hash | `a2cabdad9083da13902296cb3e2a8c45ac5eeb0de7e5b276b3227deef484de6e` |
| development examples content hash | `04ae4ee05466c0e5a08b4f0085657021a0a3bdfe6e6b2acf6648cbc33f3a930e` |
| all directional examples content hash | `737171ccaf2905cc3dcb2272312a3e868e23410b0b0b96ad0d3e86bdee6eaaf6` |
| truncated at 256 source tokens | 0 |
| truncated at 256 target tokens | 0 |
| gate: pair ids authorized | PASS |
| gate: stored text authorized | PASS |
| gate: disjoint from reserved benchmark | PASS, 4,018 reserved sentences checked |
| datasets surviving | `tico19` (1,638 examples), `opus_wikimedia` (430) |

The manifest hash re-derived from source equals the value Round 05 recorded, so
the authorization was reproduced rather than inherited.

## Environment

Measured by command 2.

| Quantity | Value |
|---|---|
| CUDA available | **no** |
| `nvidia-smi` | absent |
| torch | 2.15.0+cpu |
| transformers | 5.26.0 |
| peft | 0.22.0 |
| logical cores | 4 |
| RAM total / available / swap | 15.49 / 7.75 / 30.98 GiB |
| free disk | 50.25 GiB |
| `datasets` installed | null |
| median step, batch 8, sequence 21 | 7.904 s |
| peak RSS during that measurement | 5,070.2 MiB |

## Registration

Measured by command 3. Config hash
`14b8db6f46af404ecd928633f7ca3b6404ba92d7c1830cb06f6903f84b0c958c`.

| Registered | Value |
|---|---|
| primary metric | chrF++, char_order 6, word_order 2, per direction |
| secondary | BLEU 13a, spBLEU flores200, chrF |
| final-test generation | beam 2, max_new_tokens 128, no sampling, identical for both models |
| development generation | greedy, 32 sentences per direction |
| seeds | training/order/split 20061208, bootstrap 20051208 |
| devtest subset `amh_Ethi->gaz_Latn` | 40 examples, `6f57ad41d00c515e2020704548742a6d35713f114cccf903721d9718c0b22871` |
| devtest subset `gaz_Latn->amh_Ethi` | 40 examples, `7fa077bad68eef520e5f99e5e1e0a68e3cdec0512b53f08db03847948e2fceb5` |
| uninspected complements | 972 examples each, `ad2e72615dda…`, `59dea4a68c52…`, registered and not evaluated |

The two devtest subset hashes equal Round 05's recorded
`benchmark_content_sha256`, so a paired comparison would reuse Round 05's
baseline predictions on byte-identical examples.

## Smoke tests

Measured by commands 4 to 6, all in `artifacts/round06/smoke-tests.json`.

### Stage 1, tiny random model

| Quantity | Value |
|---|---|
| passed | yes |
| seconds | 0.82 |
| loss, first to last of 2 steps | 3.7559 to 0.9252 |

### Stage 2, real checkpoint, parameters and gradients

| Quantity | Value |
|---|---|
| passed | yes |
| seconds | 416.71 |
| total parameters | 616,253,440 |
| trainable parameters | 1,179,648 |
| frozen parameters | 615,073,792 |
| trainable share | 0.191423% |
| adapter tensors | 144 |
| adapter tensors **without** a gradient | 0 |
| base tensors **with** a gradient | 0 |
| base weights bit-identical after 2 steps | yes |
| adapted modules | 72 |
| encoder self / decoder self / decoder cross | 24 / 24 / 24 |
| peak RSS | 11,734 MiB |

### Stage 3, bounded real-data pilot

| Quantity | Value |
|---|---|
| passed | yes |
| seconds | 70.35 |
| optimizer steps | 4, batch 2, **accumulation 1** |
| training loss | **3.955164**, finite |
| checkpoints written | `checkpoint-4` |
| TensorBoard event files | 2 |
| adapter reload reproduced identical predictions | yes |
| incompatible base refused | yes |
| peak RSS | 5,677.2 MiB |

The accumulation setting and the loss value in this table are the control for
the finding below.

## The diverging pilot

Run 7, `configs/round06/nllb-lora-r8-pilot.json`, config hash
`537c87c4034dc2bb21f325934425347c15d4006a9ae4dbae2f9623b80b02f6c9`.
Differences from the registered configuration, from
`ExperimentConfig.differences`:

```
{'run_id': ['round06-nllb-lora-r8', 'round06-nllb-lora-r8-pilot'],
 'per_device_train_batch_size': [8, 4],
 'gradient_accumulation_steps': [2, 4],
 'epochs': [3.0, 1.0],
 'evaluation_interval_steps': [0, 40]}
```

### Pretrained development reference, measured

Measured with `model.disable_adapter()`, cross-checked by asserting `lora_B` was
still zero. 32 sentences per direction, greedy, 128 new tokens, 562.03 seconds.

| Direction | chrF++ | chrF | BLEU | spBLEU |
|---|---|---|---|---|
| `amh_Ethi->gaz_Latn` | 34.4293 | 39.8012 | 6.4219 | 11.5829 |
| `gaz_Latn->amh_Ethi` | 23.1504 | 25.3721 | 5.8583 | 14.2681 |

Balanced (lower direction): 23.1504. These are healthy numbers for this pair and
they establish that the conditioning, the generation path and the metric
plumbing all work.

### The training loss, measured

From `experiments/round06-nllb-lora-r8-pilot/logs`, read with
`EventAccumulator`.

| Optimizer step | `train/loss` | `train/grad_norm` | `train/learning_rate` |
|---|---|---|---|
| 5 | 12.087 | 0.245 | 5.714e-05 |
| 10 | 12.013 | 0.329 | 9.813e-05 |
| 15 | 12.324 | 0.422 | 9.346e-05 |
| 20 | 12.381 | 0.713 | 8.879e-05 |
| 25 | 13.751 | 1.309 | 8.411e-05 |
| 30 | 15.450 | 0.379 | 7.944e-05 |

The learning-rate column confirms the 6% warmup and the linear decay are
working. The loss rises monotonically from step 10 while the learning rate
falls. The run was stopped at step 30.

### Why that is a defect and not hard data

Two independent measurements say the loss should start near 3.7, not 12.

**One.** The pretrained model's teacher-forced cross-entropy on this exact data,
measured example by example with the project's own encoding path:

| Data | Direction | n | mean CE | min | max | mean target tokens |
|---|---|---|---|---|---|---|
| corpus | `amh_Ethi->gaz_Latn` | 6 | 4.1253 | 3.2221 | 5.3549 | 69.0 |
| corpus | `gaz_Latn->amh_Ethi` | 6 | 3.3434 | 2.5579 | 4.8860 | 64.0 |
| FLORES dev | `amh_Ethi->gaz_Latn` | 6 | 3.7536 | 3.0117 | 4.7778 | 51.7 |
| FLORES dev | `gaz_Latn->amh_Ethi` | 6 | 2.4640 | 1.7926 | 3.2653 | 51.2 |

Corpus targets are only slightly harder than FLORES's professional
translations, which is the expected relationship. Nothing here is near 12.

**Two.** Smoke stage 3 ran the same model, the same collator, the same real
data and the same trainer with **`gradient_accumulation_steps=1`** and logged
**3.955164**, which agrees with the table above. The pilot differs in using
`gradient_accumulation_steps=4`, and 3.955 x 4 = 15.8.

### The mechanism, read from the library

`transformers/trainer.py` line 518:

```python
unwrapped_model = unwrap_peft_model(self.accelerator.unwrap_model(model))
if hasattr(unwrapped_model, "accepts_loss_kwargs"):
    self.model_accepts_loss_kwargs = unwrapped_model.accepts_loss_kwargs
else:
    forward_params = inspect.signature(unwrapped_model.forward).parameters
    self.model_accepts_loss_kwargs = any(
        k.kind == inspect.Parameter.VAR_KEYWORD for k in forward_params.values()
    )
```

`M2M100ForConditionalGeneration` has no `accepts_loss_kwargs` attribute and its
`forward` does take `**kwargs` (measured: `has_num_items_in_batch=False`,
`has_kwargs=True`, `loss_kwargs_attr='absent'`). So
`model_accepts_loss_kwargs` is **True** by signature inspection alone.

Then line 2152:

```python
loss_is_scaled_for_ga = (
    self.model_accepts_loss_kwargs and num_items_in_batch is not None
) or self.compute_loss_func is not None
if not loss_is_scaled_for_ga:
    loss = loss / self.current_gradient_accumulation_steps
```

So the Trainer assumes the model normalized the loss by `num_items_in_batch` and
skips the division by the accumulation steps. The assumption is reached from
the presence of `**kwargs`, not from the model doing it.

### Which half of that contract fails, measured

The grid below settles it. Same checkpoint, same collator, same eight real
examples, one epoch, effective batch 8 in every row; only the split between
micro-batch size and accumulation steps changes.

| batch x accumulation | logged `train_loss` | ratio to 1 |
|---|---|---|
| 8 x 1 | 3.7421 | 1.0000 |
| 4 x 2 | 7.6645 | 2.0482 |
| 2 x 4 | 16.0362 | 4.2853 |
| 1 x 8 | 31.5891 | 8.4415 |

The fourth row was in `artifacts/round06/loss-accounting.json` and in
`docs/charts/round-06/statistics.json` from the start and was missing from this
table, which then said "all four" over three rows. It is the strongest row in
the grid and the reason the largest deviation from flat is reported as +7.4415.

`model_accepts_loss_kwargs` was `True` in all four. The loss tracks the
accumulation factor, so the normalization by `num_items_in_batch` is applied
**per micro-batch**, not over the accumulation window, and the division the
Trainer skips is still needed. The ratios exceed the factor slightly because
`num_items_in_batch` counts each micro-batch's own non-pad labels and the
splits pad differently.

`scale_loss_for_accumulation` in `src/fidelqubee/training/loop.py` sets the
`loss_is_scaled_for_ga` override the Trainer documents at line 2148 for exactly
this case.

### The fix, confirmed on the real run

The corrected pilot is the same configuration as the diverged one except for the
epoch budget and the evaluation interval, so its first logged step is a direct
comparison.

| | diverged pilot | corrected pilot | ratio |
|---|---|---|---|
| `train/loss` at step 5 | 12.087 | 3.0216 | 4.00 |
| `train/grad_norm` at step 5 | 0.245 | 0.0624 | 3.93 |

`gradient_accumulation_steps` is 4 in both. The factor appears in the gradient
norm as well as in the loss, which is the evidence that it was never only a
logging artifact: the optimizer was taking steps four times too large.

3.0216 also sits just below the measured pretrained corpus cross-entropy of
3.3434 to 4.1253, which is where a correctly normalized loss on an adapting
model belongs.

**The consequence is on the gradients, not only the log.** The loss that is
backpropagated is the same tensor that is logged. If it carries a factor of the
accumulation steps, the effective learning rate is that factor times the
registered 1e-4. `max_grad_norm=1.0` did not mask it: the measured gradient norm
was 0.245 at step 5 and crossed 1.0 only at step 25, so clipping was inactive
for most of the run.

That is the most plausible reading of a loss that rises while the learning rate
falls, and it is why the pilot was stopped rather than left to finish.

## The corrected pilot

Measured by commands 7c, 7e and 7f. Its values are recorded in
`docs/research/adaptation-results.md` and in `ROUND_06_REPORT.md`; the tracked
machine-readable copy of the development scores and the selected step is
`docs/charts/round-06/statistics.json`. This document does not re-transcribe the
paired comparison, which lives in `artifacts/round06/comparison.*.json` and is
reported in full in the results narrative.

| Quantity | Value | Source |
|---|---|---|
| optimizer steps | **40** | `checkpoint-40`, the evaluation at step 40, and 0.3516 epochs, which is 160 of 455 micro-batches |
| epochs | 0.3516 | run record |
| checkpoints | `checkpoint-20`, `checkpoint-40` | `save_steps` 20 |
| `eval_loss` | 3.0248 at step 20, 3.0160 at step 40 | run record |
| selected candidate | `checkpoint-40` | `statistics.json`, `selected_step: 40` |
| training examples a gradient was computed on | 640 | 40 steps x 16 effective batch |

**Three bullets in the closing section used to deny this run.** Until this
review it still read "the pilot was stopped before its first checkpoint, so no
adapted checkpoint exists", "no paired statistical comparison" and "no model
selection" -- written while run 7 was the only pilot, and not revised when run
7c completed, was selected from and was compared. The command table above
records 7c, 7e and 7f at exit 0. An evidence file that contradicts its own table
is worse than one that is merely incomplete, because each half looks sourced.

**The step count was wrong in the other direction.** Every document in the
project said 39 optimizer steps, which was
`fidelqubee.training.config.optimizer_steps` truncating the epoch product where
the Trainer rounds it up. 113 updates per epoch at 0.35 epochs is 39.55; the
Trainer ran 40. Nothing measured changes, because the step count was never
measured: `warmup_steps` is `round(0.06 x steps)` and is 2 under either
projection. `tests/test_r06_chala.py` pins the projection against the Trainer's
arithmetic, with the registered configuration -- 342 steps at a whole 3.0
epochs, where truncation and ceiling agree -- as its control.

## mBART-50

Measured by command 8, `artifacts/round06/mbart50-assessment.json`. Full
discussion in `docs/research/mbart-adaptation-results.md`.

| Quantity | Value |
|---|---|
| verdict | BLOCKED on download and compute, not mechanism |
| revision | `4ef55a20b36c6903b832e38f0604ab4bdf22c7d6` |
| `pytorch_model.bin` | 2,444,714,899 bytes, sha256 `ee44fb4c607895f34b49c65091e62ba0b15b2cac5eac0c75f2c6c9dbce3cb10e` |
| PyTorch path / whole repository | 2.282 / 4.559 GiB |
| download at 705 KiB/s | 56.6 / 113.0 minutes |
| free disk / needed | 50.19 / 2.282 GiB, sufficient |
| total parameters | 610,879,488 (meta device, no weights read) |
| vocabulary | 250,054 |
| relative to NLLB 600M | 0.9932 |
| weights downloaded | **none** |
| usable strategy | LoRA plus masked tied embedding, new-rows gradient norm 2.340813 |
| trainer integration on tiny model | 4 steps, pretrained rows bit-identical, new rows changed, embeddings still tied |

## Remote package

Measured by command 9, `artifacts/round06/remote-package/`.

| Quantity | Value |
|---|---|
| examples written | 2,068 (`tico19` 1,638, `opus_wikimedia` 430) |
| train rows / hash | 1,820 / `a2cabdad9083da13` |
| development rows / hash | 248 / `04ae4ee05466c0e5` |
| datasets cleared for transfer | `opus_wikimedia` (conditional), `tico19` (permitted) |
| `remote_train.py` in the package | byte-identical to `scripts/remote_train.py` |
| uploaded anywhere | **no** |
| executed on a GPU | **no** |

The gate itself is `fidelqubee.governance.transfer`, and
`tests/test_r06_chala.py` drives the export script's refusal end to end on a
corpus of `aau_jw_bible` records: exit 1, the dataset and its permission named,
and the output directory never created. Round 06 reported this check as held on
a branch no test had entered.

Registry-wide `dataset_redistribution`, measured: permitted for `tico19`;
conditional for `flores200` and `opus_wikimedia`; prohibited for
`aau_jw_bible` and `aau_jw_daily`; unknown for `ethiomt`, `jeremaion_mt`,
`opus_multiccaligned`, `opus_nllb`, `opus_ubuntu`, `opus_xlent`,
`yeswa_stories`. The export's transferable set is `{permitted, conditional}`.

## Static gates

| Gate | Command | Result |
|---|---|---|
| lint | `ruff check scripts/ src/ tests/` | All checks passed |
| format | `ruff format --check scripts/ src/ tests/` | 170 files already formatted |
| types | `mypy .` | Success: no issues found in 170 source files |

`mypy` found the removed-argument defect in `scripts/remote_train.py` before any
GPU ran it: `warmup_ratio` and `logging_dir` are not fields of
`Seq2SeqTrainingArguments` in transformers 5.26, so the remote trainer would
have raised `TypeError` on a Kaggle session. Both are now computed the way
`src/fidelqubee/training/loop.py` computes them.

## Mutations over the training path

Four new mutations, each breaking one gate on purpose. The campaign copies the
file aside, runs the named tests, restores it and verifies the restore by
sha256. Measured by command 14.

| Mutation | Gate | First run | After |
|---|---|---|---|
| `accumulation-loss-unscaled` | the logged loss does not depend on the accumulation split | **SURVIVED** | CAUGHT, 1 failed / 37 passed |
| `target-conditioning-unchecked` | every label sequence starts with its own target language id | CAUGHT, 1 failed / 20 passed | CAUGHT |
| `unknown-licence-transferable` | an unresolved licence is not permission to transfer | CAUGHT, 1 failed / 73 passed | CAUGHT |
| `training-manifest-admits-anything` | only manifest sentences may be fitted on | **CAUGHT on "no tests ran"** | CAUGHT, 1 failed / 43 passed |

Two of the four failed usefully, and both failures were in the gates rather than
in the code.

**`accumulation-loss-unscaled` survived.** Both tests written for that fix call
`scale_loss_for_accumulation` themselves, so deleting its call from
`build_trainer` changed nothing they could observe. They proved the mechanism
and not that the training path uses it, which is a different claim.
`build_trainer` takes the model as an argument, so the gate that closes it
passes the tiny PEFT model and asserts `loss_is_scaled_for_ga is False` on the
trainer that comes back. This is the round's central fix, and without the
mutation campaign it would have shipped behind two green tests that could not
fail.

**`training-manifest-admits-anything` reported CAUGHT on "no tests ran in
0.01s".** The test file it named did not exist, pytest exited 4, and the
harness's `returncode == 0` read that as a failing test. `_run` now returns
`None` for pytest's exit codes 4 and 5 and the campaign reports `NOT APPLIED`,
because a run that collected nothing is an error about the mutation and never a
verdict about the code. Any future mutation aimed at a path that has moved would
have read as a protected gate.

A filtered run now also requires an explicit `--out`: two `--only` runs while
iterating here replaced the round-03 record's 16 results with 2, and the file
still looked like a campaign.

## The corrected pilot, selection and paired comparison

Commands 7c, 7e and 7f. **Transcribed, not re-measured**: the values below are
copied from [`ROUND_06_REPORT.md`](ROUND_06_REPORT.md), whose source artifacts
(`experiments/round06-nllb-lora-r8-pilot-b/`, `artifacts/round06/predictions/`,
`artifacts/round06/comparison.*.json`) are untracked. Until now this file listed
the commands and their exit codes but none of their results, and its "not
measured" list still said none of them had happened.

### Model selection, development only

32 sentences per direction, greedy, balanced on the weaker direction with a 0.5
regression tolerance. The final test played no part.

| Candidate | amh->gaz | gaz->amh | balanced |
|---|---|---|---|
| pretrained | 34.4293 | 23.1504 | 23.1504 |
| `checkpoint-20` | 34.6633 | 23.2017 | 23.2017 |
| **`checkpoint-40`** | 34.6633 | 23.2067 | **23.2067** |

The pretrained row equals the measured development reference above and
`docs/charts/round-06/statistics.json`; the `checkpoint-40` row equals the
`adapted` block of the same statistics file.

### Paired comparison, devtest

40 FLORES-200 devtest sentences per direction, beam 2, 1,000 bootstrap
resamples, p by approximate randomization over 1,000 trials, compared on the
example ids present in both prediction files.

| Direction | Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---|---|---|---|---|---|
| amh->gaz | **chrF++** | 29.8940 | 30.1369 | **+0.2429** | [-0.3566, +0.9057] | 0.458 |
| amh->gaz | BLEU | 3.1889 | 3.2082 | +0.0193 | [-0.0237, +0.1092] | 0.584 |
| amh->gaz | chrF | 35.4170 | 35.7118 | +0.2948 | [-0.4119, +1.0728] | 0.448 |
| gaz->amh | **chrF++** | 22.7260 | 22.6607 | **-0.0652** | [-0.4564, +0.2635] | 0.786 |
| gaz->amh | BLEU | 4.4187 | 4.4099 | -0.0088 | [-0.1242, +0.0208] | 0.636 |
| gaz->amh | chrF | 25.0932 | 25.0381 | -0.0551 | [-0.4629, +0.2739] | 0.826 |

Checked by `tests/test_r06_wubgzer.py`, which cannot see the artifacts but holds
what can be held without them: this table, the report's, the one in
`docs/research/adaptation-results.md`, chapter 16's and the figure data in
`docs/final-academic/make_figures.py` are identical; every difference equals
adapted minus pretrained to rounding (gaz->amh chrF++ is the one row where the
two rounded scores subtract to -0.0653, one unit off, as expected when each
value is rounded on its own); every interval contains its point estimate and
zero; and the quoted p range is the table's minimum and maximum.

### Open discrepancy: 39 or 40 optimizer steps

**Asserted, from arithmetic over reported values; not resolved, because the
event files are not on the machine this was reviewed on.** The report gives
the corrected pilot as **39** optimizer steps and the research note as 624 of
1,820 examples seen, but also:

| Reported value | Implies |
|---|---|
| epochs 0.3516 | 0.3516 x 1,820 / 16 = **40.0** steps; 39 steps would be 0.3429 epochs |
| a checkpoint named `checkpoint-40` | Transformers names a checkpoint by `global_step`, so step 40 was reached |
| `eval_loss` at step 40 | the same |
| configuration: 0.35 epochs, 455 micro-batches of 4, accumulation 4 | 113 updates per epoch, ceil(0.35 x 113) = **40** planned steps |

Every independent value says 40 steps and 640 examples. "39" and "624" should be
checked against `trainer_state.json` in `checkpoint-40` before the final report
is printed again; if they are 40 and 640, the correction runs through the
report, `adaptation-results.md`, chapters 16, 20 and 21 and the defense guides.

## Human validation

Unchanged and still blocking.

| | |
|---|---|
| single-system worksheet rows prepared | 360 |
| comparison worksheet rows prepared | 40 per direction |
| annotations returned | **0** |
| reviewers recruited | **0** of 2 required |
| `human_confirmed` findings | **0**, empty by fact |

## Not measured in this round

Stated so that absence is not read as a null result.

This list was first written when run 7 had been stopped and run 7c had not yet
started. Three items it then carried -- no adapted-model score, no paired
comparison, no model selection -- stopped being true when 7c, 7e and 7f ran,
and are removed; their results are in
[The corrected pilot, selection and paired comparison](#the-corrected-pilot-selection-and-paired-comparison).
What remains unmeasured:

- **No adapted-model score on the full devtest split.** 40 of 1,012 examples per
  direction were compared; the other 972 are registered and unevaluated.
- **No seed variance.** One seed, so no difference can be separated from
  run-to-run variation.
- **No remote run.** The package was built and not executed.
- **No mBART-50 training.** By the documented blocker.
- **No hyperparameter sweep.** One registered point.
- **No per-length breakdown of pretrained cross-entropy.** The probe was
  started and stopped when the accumulation control became the better
  explanation; it is listed as Round 07 work rather than reported half-done.
