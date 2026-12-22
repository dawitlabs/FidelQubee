# Fine-tuning methodology

The method Round 06 used to adapt NLLB-200 for direct Amharic to Afaan Oromoo
translation in both directions, stated so that someone else can run it and get
the same thing. Results are in `docs/research/adaptation-results.md`; this file
is the method and its justification.

## The question

Does parameter-efficient adaptation on 1,034 authorized parallel pairs improve
direct bidirectional translation over the frozen pretrained checkpoint, measured
on a registered benchmark subset with a paired test?

The answer may be no. That is stated before the method rather than after,
because a method designed to produce a yes is a different method.

## Base model

`facebook/nllb-200-distilled-600M`, revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d`, licence CC-BY-NC-4.0, M2M100
architecture, 615,073,792 parameters measured.

Chosen in Round 03 and unchanged. It already covers both languages:
`amh_Ethi` is token 256009 and `gaz_Latn` is 256135 in the published vocabulary
(ADR-008). No vocabulary extension is needed, which is the main reason this is
the cheaper of the two architectures the assignment names; mBART-50 covers
neither language and needs two new embedding rows, assessed in
`docs/research/mbart-adaptation-results.md`.

## Adaptation strategy: LoRA

Rank 8, alpha 16, dropout 0.05, no bias, on `q_proj` and `v_proj`.

| Measured | Value |
|---|---|
| total parameters | 616,253,440 |
| trainable parameters | 1,179,648 |
| trainable share | 0.191423% |
| adapter tensors | 144 |
| adapted modules | 72 |
| encoder self-attention / decoder self-attention / decoder cross-attention | 24 / 24 / 24 |

Source: `artifacts/round06/smoke-tests.json`, stage 2.

Full fine-tuning was not a choice. Adam keeps two fp32 moments per trainable
parameter, so 615M trainable parameters need about 7.3 GiB of optimizer state
alone on a machine with 15.49 GiB of RAM and no GPU
(`artifacts/round06/training-environment.json`).

The deliberate side effect is that the base weights are provably unchanged: the
frozen-parameter fingerprint is taken before and after training and compared.
That makes the pretrained-versus-adapted comparison a one-variable comparison,
which is what `docs/methodology/statistical-comparison.md` relies on.

`q_proj` and `v_proj` rather than all four projections: it is the configuration
the LoRA paper reports as the best accuracy-per-parameter point, and halving the
adapted projections halves the adapter's parameters on a machine where memory
was the binding constraint. This is a choice, not a measurement: Round 06 did
not run the ablation against `k_proj` and `o_proj`, and that is listed as a
limitation rather than defended.

## Data

1,034 authorized pairs from 14,455 corpus records. The 13,421 excluded break
down as: 11,251 with an unresolved training licence, 3,308 in a held-out split,
and 0 reserved benchmark sentences (the categories overlap). Two datasets
survive: `tico19` (CC0-1.0, every usage right permitted) and `opus_wikimedia`
(CC-BY-SA-4.0, model training permitted, redistribution conditional).

Each pair becomes two directional examples, giving 2,068. A 12% pair-level split
leaves 1,820 training and 248 development examples with no pair's reverse
crossing the boundary. Measured truncation at 256 source and 256 target tokens:
zero examples on either side.

The authorization is re-derived from source by
`pipeline/04_train/build_training_dataset.py` rather than read from Round 05's artifact,
and the re-derived manifest hash `4519e101…` matches Round 05's. See
`docs/methodology/training-data-authorization.md` for the rights model.

## Conditioning, which is the part that silently breaks

NLLB conditions the encoder on the source language through the first input token
and the decoder on the target language through the first label token. Both are
read back off the built tensors by `verify()` and checked against the published
ids, and the negative controls in the test suite use the real Round 04 wrong
ids, 256010 (`apc_Arab`) and 256136 (`ory_Orya`).

Training is bidirectional within a batch: each row carries its own target
language in its own labels, and the model builds `decoder_input_ids` with
`shift_tokens_right`, giving `[eos, target_language, ...]`.

Generation is not. `forced_bos_token_id` is an argument to one `generate` call,
so a mixed-direction generation batch forces one target language on every row in
it. Every development and benchmark generation batch is direction-homogeneous.

The loss alignment was measured rather than assumed: `logits[t]` is scored
against `labels[t]`, confirmed against a hand-computed cross-entropy on a tiny
M2M100 model, with the off-by-one alternative shown not to match. A loss that
shifted the labels a second time would train against targets one position out
and show up as a high, flat training loss on a model whose generation is fine,
which is a failure mode worth a standing test.

## Hyperparameters

Registered in `artifacts/round06/experiment-registration.json`, config hash
`14b8db6f…`.

| Setting | Registered | Local pilot |
|---|---|---|
| epochs | 3.0 | 1.0 |
| per-device batch | 8 | 4 |
| accumulation steps | 2 | 4 |
| effective batch | 16 | 16 |
| learning rate | 1e-4 | 1e-4 |
| schedule | linear, 6% warmup | linear, 6% warmup |
| optimizer | adamw_torch | adamw_torch |
| weight decay | 0.0 | 0.0 |
| max grad norm | 1.0 | 1.0 |
| label smoothing | 0.0 | 0.0 |
| length grouping | on | on |
| seed | 20061208 | 20061208 |

The pilot's divergence from the registered run is recorded as a machine-checked
diff, not prose, by `ExperimentConfig.differences`. Pilot config hash
`537c87c4…`.

Length grouping is on because it was measured to matter more than anything else
available here: padded tokens per example fall from 176.1 to 102.0 at batch 8,
a 42% reduction in wasted computation. At batch 4 the measured figure is 97.9.

## Training schedule and cost

Measured on an i5-6300U, 4 logical cores, 15.49 GiB RAM, no CUDA device, torch
2.15.0+cpu, transformers 5.26.0, 2 torch threads:

| Quantity | Measured |
|---|---|
| one micro-batch of 8 real examples, source length 92 | 35 to 44 s |
| one micro-batch of 8 at 234 tokens | about 95 s |
| median step, batch 8, sequence 21 | 7.904 s |
| development evaluation, 64 sentences, greedy, 128 new tokens | 562.03 s |
| peak RSS, batch 8 | 11,734 MiB |
| peak RSS, batch 4 | about 6,400 MiB |

One epoch of the pilot is 113 optimizer steps at four micro-batches each. The
run therefore costs hours, not minutes, and that is why the three-epoch
registered configuration is packaged for a remote GPU
(`pipeline/06_export/remote_train.py`) rather than run here.

## Gating before the expensive run

Three smoke stages, each required to pass before the next is attempted
(`artifacts/round06/smoke-tests.json`):

1. **Tiny random model, 2 steps.** Proves `Seq2SeqTrainer` integrates with this
   collator and dataset. Measured losses 3.7559 to 0.9252 in 0.82 s.
2. **Real checkpoint, parameters and gradients.** 416.71 s. All 144 adapter
   tensors received gradients, zero base tensors did, the base stayed
   bit-identical, and the adapted modules split 24/24/24.
3. **Bounded real-data pilot.** 70.35 s, 4 optimizer steps. Checkpoint written,
   two TensorBoard event files present, the reloaded adapter reproduced
   identical predictions, and an adapter carrying a mismatched base revision was
   refused.

Stage 3 also exercises the development evaluation and the adapter card, so the
expensive run adds scale rather than new code paths.

## What this method cannot establish

- **Generalization beyond the registered subset.** 40 examples per direction.
- **Translation quality.** chrF++ is character n-gram overlap against one
  reference. Round 05 measured what chance alone buys: 16.389 chrF++ for
  `amh_Ethi->gaz_Latn` from random pairing, 5.665 for the reverse.
- **Adequacy or fluency.** Those need bilingual readers. There are none, zero
  annotations have been collected, and
  `docs/methodology/human-evaluation.md` holds the blocker.
- **That these hyperparameters are good ones.** No sweep was run. The
  configuration is one registered point, and the round reports what it did.
