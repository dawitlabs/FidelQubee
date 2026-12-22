# mBART-50 adaptation: assessment and blocker

The university assignment names mBART-50. Round 06 did not adapt it. This file
records what was measured, what the blocker is in numbers, and what would
discharge it, so that an instructor can judge the decision rather than take it
on trust.

Every figure here comes from `artifacts/round06/mbart50-assessment.json`,
written by `scripts/research/mbart_adaptation_assessment.py`. **No mBART weights were
downloaded.**

## Verdict

**BLOCKED on download and compute budget, not on mechanism.**

The adaptation mechanics are implemented, tested and currently passing. What is
missing is a GPU and about an hour of bandwidth, on a round whose compute budget
went to the NLLB-200 run the same assignment requires.

## The checkpoint, measured

`facebook/mbart-large-50` at revision `4ef55a20b36c6903b832e38f0604ab4bdf22c7d6`.

| Quantity | Measured |
|---|---|
| `pytorch_model.bin` | 2,444,714,899 bytes, sha256 `ee44fb4c6078…` |
| PyTorch path (weights, tokenizer, configs) | 2.282 GiB |
| whole repository | 4.559 GiB |
| total parameters | 610,879,488 |
| vocabulary | 250,054 |
| `d_model` | 1024, 12 encoder and 12 decoder layers |
| `tie_word_embeddings` | true |

The parameter count was measured, not quoted: the architecture is instantiated
from `config.json` (1.4 KB) on torch's `meta` device, so the module tree is real
and no storage is allocated. A figure taken from a paper would be neither
measured nor checkable against this revision.

At 0.9932 of NLLB-200-distilled-600M's 615,073,792 parameters, mBART-large-50 is
the same size for practical purposes, so this round's measured per-step costs
apply to it directly.

## The blocker, in numbers

| Cost | Measured |
|---|---|
| this machine's sustained download rate | 705 KiB/s |
| PyTorch path download | 56.6 minutes |
| whole repository download | 113.0 minutes |
| free disk | 50.19 GiB |
| disk needed | 2.282 GiB |
| disk sufficient | **yes** |
| CUDA device | **absent** |

So storage is **not** a blocker and should not be claimed as one. The two real
costs are 57 minutes of download before any computation, and then a CPU-only
training run: at the measured 35 to 44 seconds for one micro-batch of eight real
examples on four cores, one epoch over the 1,820 authorized training examples is
another one to one and a half hours, on top of the NLLB run that was already
going to take hours on the same cores.

A bare `snapshot_download` makes it worse: the repository also ships
`tf_model.h5`, a TensorFlow copy of the same weights, so the unrestricted
download is 113 minutes. `allow_patterns` restricted to the PyTorch path halves
it, and that is the only affordable form.

On a free T4 the same pilot is minutes.

## What the mechanics establish, and what they do not

Round 03 proved the adaptation mechanics on a **tiny randomly initialized
mBART**, and the assessment re-runs them so the claim is current rather than
remembered. These are statements about the architecture and the libraries. They
say nothing about translation.

| Strategy | Trainable parameters | Embedding requires grad | New-rows gradient norm |
|---|---|---|---|
| LoRA on attention only | 768 | false | none |
| LoRA plus `modules_to_save` | 2,688 | false | none |
| LoRA plus masked tied embedding | 1,408 | **true** | **2.340813** |

Only the third reaches the two new language rows. `Seq2SeqTrainer` integration on
the same tiny model: 4 steps run, a training loss recorded, the pretrained rows
**bit-identical**, the new rows changed, and the embeddings **still tied**.

### Why not `modules_to_save`

`modules_to_save` replaces each named module with an independently trainable
copy. For mBART that silently unties the shared embedding from the output
projection, so each token acquires separate input and output representations
that drift apart during training. In a bidirectional model over one vocabulary
that is a different model from the one the checkpoint was trained as, and
nothing reports it. The masked tied embedding keeps the tie and lets gradients
reach only the two new rows.

## What a real pilot must verify before any training step

The gate list, carried in the assessment artifact:

1. explicit `amh_Ethi` and `gaz_Latn` token registration;
2. every pretrained token id preserved after the resize;
3. embedding resizing with the input embedding and output projection still tied;
4. initialization of the two new rows from existing language tokens;
5. gradients on the new rows and on nothing else in the table;
6. weight decay and optimizer momentum not moving the frozen rows;
7. the new rows present in the saved artifact, not only the LoRA matrices;
8. serialization, reload and bidirectional generation;
9. `Seq2SeqTrainer` driving all of it end to end.

## What is not claimed

- **No zero-shot mBART-50 baseline.** mBART-50 covers neither Amharic nor
  Afaan Oromoo, so there is no zero-shot number to report. A table row for it
  would be fabricated.
- **A tiny synthetic test is not an mBART-50 training run.** The 1,408-parameter
  figures above are from a model with a 40-token vocabulary and a 16-dimensional
  hidden state. They are reported as mechanism, labelled as mechanism, and the
  distinction is why this file exists instead of a results table.

## Round 07 plan

1. Add an `mbart50` path to the remote package: the same
   `pipeline/06_export/remote_train.py` with an `--architecture` flag selecting the
   vocabulary-extension route, which is already implemented and tested in
   `src/fidelqubee/models/parameter_efficient.py`.
2. On the GPU host, download the PyTorch path only with `allow_patterns`, verify
   the weight digest `ee44fb4c6078…` recorded above, extend the vocabulary by
   two tokens, and run the nine checks as a hard gate before the first step.
3. One bounded pilot on the same authorized corpus, the same split, the same
   seed, scored on the same registered benchmark subsets, so that the mBART and
   NLLB numbers differ in the base model and nothing else.
4. Report it as a second adaptation experiment, keeping both. It is not a
   replacement for the NLLB result.

See `docs/research/mbart-adaptation.md` for the Round 03 vocabulary analysis
this builds on.
