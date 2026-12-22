# Round 06 fine-tuning experiment design

Prepared in Round 05. **Not executed.** No fine-tuning job was initiated, no
optimizer step was taken on the real checkpoint, and no GPU measurement appears
anywhere in this document.

## The binding constraint, stated first

| | |
|---|---|
| Authorized training pairs | **1,034** |
| Authorized sentence sides | **2,068** |
| Refused: unresolved training permission | **11,251** |
| Project threshold for custom vocabulary work | 10,000 sides |
| Completed bilingual annotations | **0** of 360 prepared rows |

1,034 pairs is small enough that the result of any fine-tuning run will
characterize the corpus rather than the method. This is a licensing problem, not
an engineering one: 11,251 pairs exist and are refused because their
model-training permissions are unresolved. Every design choice below is a choice
about how to get a defensible result from 1,034 pairs, not how to get a good one.

Primary and secondary metrics are fixed **now**, before any training, so neither
can be chosen after seeing results:

- **Primary: chrF++** on FLORES-200 devtest, both directions, reported separately.
- **Secondary: BLEU** and spBLEU, same splits and directions.
- **Model selection: chrF++ on FLORES-200 dev only.** devtest is frozen.

## Hypothesis and success criteria

**Hypothesis.** LoRA fine-tuning NLLB-200-distilled-600M on 1,034 authorized
bidirectional pairs improves chrF++ over the frozen Round 05 baseline on
FLORES-200 devtest in at least one direction.

**Success.** An improvement whose bootstrap confidence interval excludes zero
change, in at least one direction, with no direction degrading beyond its
interval.

**Informative failure.** No improvement, with intervals tight enough to say so.
On 1,034 pairs that is a plausible and reportable outcome, and the design exists
so that outcome is distinguishable from a botched run.

**Not a success criterion.** Beating any published number. The historical
1.31 to 4.53 BLEU range reported for this pair elsewhere is not a target: without
matching checkpoints, benchmark versions, directions and tokenization it is not
the same measurement.

## Architecture: bidirectional LoRA on one model

One model handles both directions, conditioned by the forced target language
token, exactly as the baseline does. Two separate single-direction models would
double the compute and halve the data each sees.

Training examples are the 1,034 pairs in **both** directions, giving 2,068
training instances. The language-token verification from
`fidelqubee.inference.session` applies to training batches too: the encoder's
first token must be the source language's published id, checked on the tensor.
That check is not optional here. A training run conditioned on the wrong
language tokens would converge, report a falling loss, and be worthless, which is
precisely what Round 04's ids would have produced.

### Adapter placement

| Target | Reason |
|---|---|
| Encoder self-attention `q_proj`, `v_proj` | the standard LoRA placement; adapts how the source is read |
| Decoder self-attention `q_proj`, `v_proj` | adapts target-side generation |
| Decoder cross-attention `q_proj`, `v_proj` | the encoder-decoder interface, where a translation pair's specifics live |
| Feed-forward layers | **excluded initially** |
| Embeddings | **not trained** |

Encoder-only against encoder-plus-decoder is the one placement ablation worth
running. Everything else is held fixed: a grid over placement, rank and learning
rate on 1,034 pairs selects by noise.

Rank 16, alpha 32, dropout 0.05 as the starting point. **Trainable parameter
counts must be measured by attaching the adapter to the real checkpoint and
reading `print_trainable_parameters()`, not computed by hand** -- `d_model` is
1024 and there are 12 encoder and 12 decoder layers, so a hand count is easy to
get wrong by a factor of two and impossible to notice.

Embeddings stay frozen because the vocabulary is not extended
([ADR-005](../decisions/ADR-005-pretrained-tokenizer-retention.md)). The masked
gradient hook documented in [mbart-adaptation.md](../research/mbart-adaptation.md)
is needed only for the mBART arm, which adds rows.

## Training configuration

| Setting | Value | Why |
|---|---|---|
| Epochs | up to 20, early stopping | 1,034 pairs is a few hundred steps per epoch at most |
| Early stopping | patience 3 on dev chrF++ | the metric that will be reported, not loss |
| Effective batch size | 16 | small corpus; gradient accumulation to reach it |
| Learning rate | 1e-4 | LoRA tolerates more than full fine-tuning; 2e-4 as the one alternative |
| Schedule | linear warmup 10%, then decay | — |
| Mixed precision | fp16 on GPU | fp32 on CPU, which is not a supported training path here |
| Gradient checkpointing | on if memory requires it | trades compute for memory; measure before enabling |
| Max sequence length | 512 tokens | the inference limit; no corpus sentence approaches it |
| Evaluation | every half epoch on dev | frequent enough to early-stop meaningfully |
| Checkpointing | every evaluation, keep best 2 by dev chrF++ | a 12-hour run must survive a disconnect |
| Seeds | 3 runs, seeds 1/2/3 | a single run on 1,034 pairs reports seed variance as effect |

Three seeds is not optional. On a corpus this small the spread between seeds can
exceed the effect being measured, and a one-seed result cannot tell those apart.

## Risks, each with a detection method

| Risk | Why it is likely here | How it will be detected |
|---|---|---|
| **Overfitting** | 1,034 pairs, 600M parameters | dev chrF++ falls while training loss falls |
| **Catastrophic forgetting** | fine-tuning a 202-language model on one pair | evaluate `eng_Latn->amh_Ethi` before and after; a large drop means the adapter damaged general capability |
| **Seed variance exceeding the effect** | small corpus | three seeds; report the spread, not the best |
| **Benchmark contamination** | the usual way a good result is fake | the manifest refuses benchmark records; re-verified before the run |
| **Wrong language conditioning** | Round 04 shipped exactly this | tensor-level check on every training batch, as in inference |
| **Selecting on test** | the easiest mistake to make | devtest is read once, after the configuration is frozen |

Catastrophic forgetting is measured rather than assumed absent. It needs an
English-pair evaluation, which is the one legitimate use of English anywhere in
this project: as a control for damage, never as a pivot.

## Compute estimate, from measured properties

**Estimated, not measured.** No GPU has been timed and none is confirmed
available.

Derived from: 615M parameters, `d_model` 1024, 12+12 layers, 2,068 training
instances, effective batch 16, 20 epochs maximum, LoRA rank 16.

- ~130 optimizer steps per epoch, ~2,600 steps for a full 20-epoch run.
- A 600M encoder-decoder with LoRA at sequence length 512 and batch 16 is
  comfortably within a 16 GB accelerator in fp16.
- Dev evaluation of 997 sentences at beam 4 dominates the per-evaluation cost and
  is the reason evaluation is twice an epoch rather than every epoch.

**CPU training is ruled out, measured.** Inference alone costs 23.4 s/sentence
(amh→gaz) and 15.5 s/sentence (gaz→amh) at beam 4 on this 4-core machine; see
[baseline-results.md](../research/baseline-results.md). Training is
multiples of that per step. Round 06 requires a remote GPU, and
`pipeline/06_export/remote_benchmark.py` is the prepared, verified-offline path for the
evaluation half of it.

**No GPU access is claimed.** Free-tier Colab and Kaggle availability has not
been verified and no GPU has been purchased.

## What must be true before Round 06 starts

1. The baseline configuration is frozen and its devtest scores recorded.
2. The authorized corpus manifest version is pinned and its content hash recorded.
3. Benchmark decontamination is re-verified against that manifest version.
4. LoRA trainable parameter counts are measured on the real checkpoint.
5. A remote GPU environment is confirmed to exist, with the checkpoint's sha256
   verified there.
6. The three-seed protocol and the early-stopping metric are written down
   before the first step, which this document does.

Items 1 to 3 are done or in progress in Round 05. Items 4 and 5 are not, and
item 5 is a blocker rather than a task.

## LoRA parameter counts, measured on the real checkpoint

Read from `print_trainable_parameters()`-equivalent counts over a built PEFT
model, not computed from `d_model` by hand. peft 0.22.0, torch 2.15.0+cpu.
Artifact: `artifacts/round05/lora-parameter-counts.json`.

Target modules `q_proj` and `v_proj`, `task_type="SEQ_2_SEQ_LM"`, `bias="none"`,
dropout 0.05.

| rank | alpha | trainable | share of model | adapter tensors | AdamW state (fp32) |
|---|---|---|---|---|---|
| 8 | 16 | 1,179,648 | 0.1914% | 144 | 9.0 MiB |
| **16** | **32** | **2,359,296** | **0.3821%** | **144** | **18.0 MiB** |
| 32 | 64 | 4,718,592 | 0.7613% | 144 | 36.0 MiB |

Base model total: **615,073,792** parameters.

**144 adapter tensors at every rank**, which is the check that the placement is
what the plan says. From the checkpoint's own config -- `encoder_layers: 12`,
`decoder_layers: 12`, `d_model: 1024` -- the attention blocks carrying `q_proj`
and `v_proj` are 12 encoder self-attention, 12 decoder self-attention and 12
decoder cross-attention, so 36. Then 2 projections x 2 LoRA matrices x 36 blocks
= **144 tensors**, and 2 x 36 x 2 x 16 x 1024 = **2,359,296 parameters** at rank
16.

Both figures match the measurement exactly. That agreement is the point: the
count was measured off a built model, and the independent arithmetic from the
config confirms the adapters landed on the 36 blocks intended and nowhere else.
A target pattern that matched the FFN projections too would have produced a
larger number with no other visible symptom.

### Why the embeddings are frozen, in one number

| | |
|---|---|
| Tied embedding shape | **(256,206, 1024)** |
| Parameters | **262,354,944** |
| Share of the base model | **42.65%** |

Nearly half of this checkpoint is its embedding table. Unfreezing it would turn a
2.4 M-parameter adaptation into a 265 M-parameter one, and it would do so on
**1,034 authorized sentence pairs** -- roughly 256,000 embedding rows per
thousand training examples. Round 04 already measured that pretrained rows
receive a gradient norm of 0.0000 under the masked-hook approach while new rows
receive 1.9170, so the mechanism for training *only* new rows works; the reason
not to use it here is the data, not the mechanism.

Note the shape: the checkpoint's `config.vocab_size` is **256,206** while the
tokenizer holds **256,204** tokens, so two embedding rows have no corresponding
token. They are addressable and meaningless, which is one more reason the
published-id table in
[ADR-008](../decisions/ADR-008-published-language-ids.md) verifies against exact
values rather than against an id being in range: 256,205 is a perfectly valid
index into this table and denotes nothing.

### What this settles for Round 06

Rank 16 is the plan's choice at 2,359,296 trainable parameters and 18 MiB of
optimizer state. **Memory is not the binding constraint on fine-tuning this
model** -- the measured peak for inference is 5,043 MiB against 15.49 GiB
available, and LoRA adds tens of MiB, not GiB. The binding constraints are
compute time, which [ROUND_05_EVIDENCE.md](../rounds/ROUND_05_EVIDENCE.md) §6
measures, and authorized data, which the governance gate reports as 1,034 pairs
against 11,251 refused.

## A confound Round 05 found, measured, and bounded

**A fine-tune on this corpus will raise chrF++ partly for orthographic reasons,
and that part is not a translation improvement. Measured on the Round 05
baseline it is worth about 0.6 chrF++ points, so it matters for a small
reported gain and not for a large one.**

The mechanism, from measurements in this round:

| | |
|---|---|
| Hudhaa as U+2019 in the training corpus (raw Oromo sides) | **1,214** occurrences |
| Hudhaa as U+2019 in the FLORES-200 benchmark (Oromo side) | **2,113** of 2,199 (96.1%) |
| Hudhaa in the checkpoint's output, 40 benchmark rows | **78** ASCII, **17** U+02BC, 0 U+2019 |

The training corpus and the reserved benchmark share a convention that the
checkpoint does not. Fine-tuning on the corpus therefore teaches the model the
benchmark's codepoint as a side effect, and chrF++ -- a character-level metric --
will reward that on **62.8% of benchmark rows** regardless of whether any
translation got better.

**The size of that reward, measured on the 40-sentence Round 05 baseline:
+0.6338 chrF++ for `amh_Ethi->gaz_Latn`, and 0.0 for `gaz_Latn->amh_Ethi`.**
That is roughly the most a Round 06 fine-tune can gain from orthography alone on
the forward direction, and nothing at all on the reverse. A reported gain of +4
chrF++ is therefore not materially explained by spelling; a reported gain of
+0.8 largely is.

### How to separate it

Report every before/after comparison **twice**:

1. **As-is**, against unmodified references. This stays the headline figure.
2. **With apostrophe-like codepoints unified on both sides**, for both the
   baseline and the fine-tuned model.

The orthographic component of the gain is the difference between the two deltas.
If the as-is improvement is +4.0 chrF++ and the unified improvement is +3.4, then
0.6 points were spelling and 3.4 points were translation, and the abstract says
3.4.

`pipeline/05_eval/run_baseline.py` already computes the unified score as
`orthographic_sensitivity` for any prediction set, so the Round 06 comparison
needs no new machinery -- only the discipline to report both numbers.

**The risk is bounded, not dismissed.** Reporting as-is only would overstate a
forward-direction gain by roughly 0.6 chrF++ points on this subset. That is
immaterial to a large gain and decisive for a marginal one, which is exactly why
both numbers get reported rather than a judgement call being made about whether
it matters. The figure is from a 20-sentence subset and should be re-measured on
a full split before it is relied on.
