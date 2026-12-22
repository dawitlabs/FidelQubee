# Training architecture

How Round 06 turns an authorized corpus into an adapted translation model, which
component is responsible for which guarantee, and where each guarantee is
checked rather than assumed. Every number in this file carries the command that
produced it; measured and estimated values are labelled differently.

## Why parameter-efficient adaptation, and not full fine-tuning

The checkpoint is `facebook/nllb-200-distilled-600M` at revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d`. Its measured parameter count is
615,073,792 (`artifacts/round06/smoke-tests.json`, stage 2). Full fine-tuning
would need optimizer state for every one of those parameters: with Adam's two
moments in fp32 that is roughly 7.3 GiB of optimizer state alone, on a machine
with 15.49 GiB of RAM and no CUDA device
(`artifacts/round06/training-environment.json`). It is not a preference. It does
not fit.

LoRA adds two low-rank matrices beside each adapted projection and trains only
those. The measured result is 1,179,648 trainable parameters, 0.191423% of the
model, over 144 adapter tensors in 72 modules, split evenly across the three
attention blocks:

| Role | Adapted modules |
|---|---|
| encoder self-attention | 24 |
| decoder self-attention | 24 |
| decoder cross-attention | 24 |

Source: `artifacts/round06/smoke-tests.json`, stage 2, which also records that
every one of the 144 adapter tensors received a gradient and that zero of the
base tensors did.

A second consequence matters more for this project than the memory: the base
model is bit-identical after training. The adapter is a 4.7 MB delta that can be
attached or detached at inference, so the pretrained baseline and the adapted
system are the same weights plus or minus one file. That is what makes the
paired comparison in `docs/methodology/statistical-comparison.md` a comparison
of one variable.

## The path from corpus to adapted model

```
data/processed/corpus.jsonl
  │  governance.training_manifest.build
  ▼
authorized pair ids (1,034 of 14,455 records)
  │  training.examples.build_examples
  ▼
2,068 directional examples
  │  training.examples.split_by_pair
  ▼
train 1,820 / development 248, no pair's reverse across the boundary
  │  training.encoding.encode  +  verify
  ▼
EncodedExample tuples, conditioning read back off the tensors
  │  training.loop.build  (NLLB + LoRA)  +  Seq2SeqTrainer
  ▼
checkpoints, TensorBoard events, per-direction development chrF++
  │  training.selection.select
  ▼
one selected checkpoint  +  training.adapter.build_card
  ▼
adapter directory with fidelqubee-adapter.json
```

Every arrow is a function with a test in `tests/test_training.py`. The counts
come from `artifacts/round06/training-dataset.json`, written by
`pipeline/04_train/build_training_dataset.py`.

## Each module and the one thing it guarantees

### `training.examples`

One parallel pair becomes **two** directional examples that share the pair's
identifier. That shared identifier is the whole point: it is what lets
`split_by_pair` keep a pair's forward and reverse direction on the same side of
the train/development boundary. Splitting on examples instead of pairs would put
`amh→gaz` in training and the same sentence pair's `gaz→amh` in development,
which is not a held-out sentence, it is the same sentence read backwards.
`reverse_leakage` reports any pair id present on both sides, and the test for it
is a negative control over a 50-pair split.

Source text is prepared with the **inference-time** `Preparation`, so training
sees exactly what translation will see. Target text is only stripped of
invisible characters and whitespace-collapsed. It is deliberately **not**
normalized: references are never normalized at scoring time, so a model trained
on folded targets would be taught to disagree with the benchmark it is scored
against. `clean_target` is the whole of the target-side transformation and it is
three lines.

Examples are built from `raw_am` / `raw_om`, not from `norm_*`. The normalized
columns are a historical artifact of corpus construction; the runtime
preparation is the contract.

### `training.encoding`

Each side is tokenized **twice**: once unbounded, to learn its true length, and
once bounded, for use. Truncation is therefore a measured fact, not an inference
from `length == limit`, which is wrong for any example that happens to be exactly
at the limit. `truncation_report` is what the 0-truncation claim at 256/256 rests
on.

`verify` then reads the conditioning back off the tensors it just built and
raises on: a wrong source-language prefix, a wrong label prefix, a missing EOS, a
mask that disagrees with the ids, or `-100` present before collation. The reason
it checks ids rather than trusting the tokenizer is ADR-008: Round 04 shipped
language ids that were every one of them off by one, and a uniformly shifted
vocabulary satisfies every check that does not compare an id against the
published checkpoint. The negative controls in the test suite use the real
historical wrong ids, 256010 (`apc_Arab`) and 256136 (`ory_Orya`), not invented
ones.

`TranslationDataset` has no `__iter__` by design, and a test says why:
Transformers' `LengthGroupedSampler` infers lengths by iterating the dataset and
indexing each item as a mapping, so a dataset whose iteration yields anything
else disables length grouping with a `TypeError` deep in the sampler.

### Target conditioning, and why generation is batched by direction

NLLB conditions the decoder on the target language through the **first label
token**. `M2M100ForConditionalGeneration.forward` builds `decoder_input_ids` from
the labels with `shift_tokens_right`, giving `[eos, target_language, ...]`, and
replaces any shifted `-100` with the pad id. Training is therefore per-example
bidirectional in a single batch: a batch can hold both directions because each
row carries its own target language in its own labels.

Generation is different. `forced_bos_token_id` is an argument to one `generate`
call, not a per-row value, so a mixed-direction generation batch would force one
target language on every row in it. `encoding.by_direction` groups examples by
direction and `loop.translate_for_development` makes one `generate` call per
group. This asymmetry between training and generation is the single easiest way
to produce a model that looks trained and translates into the wrong language, and
it is why the mixed-direction case has its own test.

A measured note on the collator: `DataCollatorForSeq2Seq` emits no
`decoder_input_ids` here, because `prepare_decoder_input_ids_from_labels` is
absent from both the base model and the `PeftModel` in Transformers 5.26. The
model's own `forward` does the shift. The collator's docstring records this as a
measurement rather than working around it.

### `training.loop`

`build(config)` verifies the resolved checkpoint revision against the
configuration before loading anything, loads the pinned tokenizer, runs
`verify_language_ids`, fixes the thread count and the seed, and only then
attaches LoRA. `classify(name)` maps each adapted module path to one of the three
attention roles and **raises** on anything it does not recognize, rather than
filing it under "other": a count that silently absorbs unknown module paths
cannot be used as evidence about where adaptation happened.

`gradient_evidence` takes **two** optimizer steps, not one. `lora_B` is
zero-initialized, so after a single step the adapter's contribution to the output
is still exactly zero and a one-step check cannot distinguish a working adapter
from an inert one.

`DevelopmentEvaluationCallback` does the per-direction generation and chrF++,
writes its own `SummaryWriter` events, detects NaN and inf in `on_log`, and early
stops on the balanced metric. `predict_with_generate` is deliberately **off**:
the trainer's own generation path would force one target language across the
whole evaluation set, so the trainer's evaluation stays teacher-forced and
generation happens in the callback where it can be done per direction.

Two trainer arguments are computed rather than passed through, because
Transformers 5.26 removed the fields this project's configuration states.
`warmup_ratio` no longer exists, so the ratio is multiplied out against the run's
own step count by `optimizer_steps`, which lives in `training.config` because it
is arithmetic over a configuration and a gate over it must run without torch; it
rounds the epoch product up, as the Trainer's own `max_steps` does.
`logging_dir` no longer exists either, so the TensorBoard directory is set
through the `TENSORBOARD_LOGGING_DIR` environment variable that
`TensorBoardCallback` documents. `overwrite_output_dir`
was removed and is simply not passed. `gradient_checkpointing` was renamed
`activation_checkpointing`; the old name still works and emits a `FutureWarning`,
which this project's pytest turns into an error.

### `frozen_parameter_fingerprint`

A SHA-256 over every parameter that does not require a gradient, taken before and
after training. Zero gradients are not proof that a parameter did not move:
weight decay and optimizer momentum both move parameters that received no
gradient in the current step, and a `modules_to_save` configuration unties a
shared embedding without reporting anything. The fingerprint is the check that
notices. It is computed zero-copy through a `memoryview` cast, because
`.numpy().tobytes()` on the tied 256,206 x 1,024 embedding copies about a
gigabyte.

### `training.config`

A frozen dataclass whose `content_hash` covers every field, written to disk
beside the hash, and `read()` refuses a file whose recorded hash does not match
its fields. A hand-edited learning rate therefore cannot be presented as the
registered configuration. `variant()` and `differences()` make the pilot's
divergence from the registered run a recorded diff rather than a claim.

### `training.checkpoints`

The resume guard and the checkpoint ordering, in one module that imports no part
of the training stack, for the same reason `optimizer_steps` sits in
`training.config`: a gate behind `training.loop`'s `import torch` cannot run on
the environment `make install` produces, so in CI it wears a green tick without
executing. `assert_resumable` compares the configuration a resume is given
against the one recorded in `configuration.json` when the run started, and
`latest_checkpoint` resolves "latest" by `global_step` rather than by directory
name, because `checkpoint-113` sorts before `checkpoint-40` as a string. `loop`
re-exports `record_configuration` and `assert_resumable`, so the training path is
still assembled in one place.

### `training.selection`

Direction-balanced, development-only. A checkpoint is admissible only if
**neither** direction falls more than 0.5 chrF++ below its own pretrained
development score; among admissible checkpoints the one with the highest **lower**
direction wins; if nothing is admissible, or nothing beats the pretrained
balanced score, the answer is the pretrained checkpoint. The reason is in
`docs/methodology/model-selection.md`: chrF++ is not comparable across these two
directions, because they are written in different scripts, so a mean over the
two directions is not a quantity, and a mean-improving configuration can hide a
collapse in one direction.

### `training.authorization`

Two independent gates. The first checks pair-id membership in the frozen
manifest. The second re-derives the governance decision from each record's stored
text and checks it against the manifest's own authorized text, because
runtime-prepared text would never match the manifest byte for byte and a gate
that compares the wrong strings is not a gate. `assert_disjoint_from_benchmark`
is the third check, and it is case- and whitespace-insensitive.

## Measured compute envelope

All figures from `artifacts/round06/training-environment.json` and
`artifacts/round06/smoke-tests.json` on an i5-6300U, 4 logical cores, 15.49 GiB
RAM, no CUDA device, torch 2.15.0+cpu, transformers 5.26.0.

| Quantity | Measured |
|---|---|
| median step time, batch 8, seq 21 | 7.904 s |
| real batch of 8, source length 92 | 35 to 44 s |
| real batch of 8, 234 tokens | about 95 s |
| padded tokens per example, random order, batch 8 | 176.1 |
| padded tokens per example, length-grouped, batch 8 | 102.0 |
| padded tokens per example, length-grouped, batch 4 | 97.9 |
| peak RSS, stage 2, batch 8 | 11,734 MiB |
| peak RSS, stage 3, batch 2 | 5,677 MiB |

Length grouping cuts padded tokens per example by 42% at batch 8, which is the
single largest effect available on this machine and the reason
`train_sampling_strategy="group_by_length"` is on. Batch 4 measures *less*
padding than batch 8 and about half the resident set, which is why the local
pilot uses batch 4 with four accumulation steps: the effective batch stays 16,
identical to the registered configuration.

## Remote execution

`pipeline/06_export/remote_train.py` is a self-contained trainer for a free Kaggle or Colab
GPU session. It inlines the published language ids and the weight and tokenizer
digests, verifies all of them before training, verifies the uploaded examples'
content hashes against the manifest, selects bf16 or fp16 by what the device
supports, resumes from its own checkpoints, and writes the same adapter card.
`pipeline/06_export/export_remote_package.py` builds the upload, and gates on
`UsageRight.DATASET_REDISTRIBUTION` before writing a single example out of the
repository. The gate is `fidelqubee.governance.transfer`, so the refusal can be
driven by a test and needs no training stack to say no; the script keeps the
printing and the exit code.

See `docs/architecture/checkpoint-management.md` for resume, artifact layout and
the adapter card's contents.
