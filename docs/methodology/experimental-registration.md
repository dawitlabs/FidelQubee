# Experimental registration

Round 06 registers its experiment before it runs it. The registration is a file,
`artifacts/round06/experiment-registration.json`, written by
`pipeline/04_train/register_experiment.py`, and the commit that adds it precedes the commit
that adds any adapted-model score.

## Why a registration, not a protocol section

A protocol section can be edited after the result is known, and nothing in the
repository would show it. The registration is content-addressed: it records
hashes of the training manifest, the training and development examples, the
experiment configuration, and the two final-test benchmark subsets. Any change
to the plan after the fact changes a hash, and the hash is in a commit with a
date.

What that buys, concretely, is that the three ways a result like this is usually
inflated become visible rather than deniable:

1. **Choosing the metric after seeing the scores.** The primary metric, its
   parameters, and the rule that it is never compared across directions are
   fixed in the file.
2. **Choosing the checkpoint on the test set.** The selection rule, the data it
   may read, and the regression tolerance are fixed in the file.
3. **Choosing the test subset.** The two devtest subsets are pinned by content
   hash, and they are the same 40 examples per direction Round 05 scored.

## What the file fixes

| Section | Content |
|---|---|
| `metrics.primary` | chrF++, `char_order` 6, `word_order` 2, reported per direction |
| `metrics.secondary` | BLEU 13a, spBLEU flores200, chrF |
| `checksums` | manifest `4519e101…`, train `a2cabdad…`, development `04ae4ee0…`, all examples `737171cc…`, config `14b8db6f…` |
| `checksums.final_test_content_hashes` | `amh_Ethi->gaz_Latn` `6f57ad41d00c…`, `gaz_Latn->amh_Ethi` `7fa077bad68e…` |
| `checkpoint` | `facebook/nllb-200-distilled-600M` at `f8d333a098d19b4fd9a8b18f94170487ad3f821d`, CC-BY-NC-4.0 |
| `normalization` | source `conservative`; target `strip_invisible` and `collapse_whitespace` only; references never modified |
| `generation.final_test` | beam 2, `max_new_tokens` 128, length penalty 1.0, no sampling, **identical for both models** |
| `generation.development` | greedy, 32 sentences per direction, direction-homogeneous batches |
| `seeds` | training, data order and split 20061208; bootstrap 20051208 |

## The comparison subsets are Round 05's, byte for byte

The registered `final_test_content_hashes` are `6f57ad41d00c…` and
`7fa077bad68e…`. Round 05 recorded the same two values as the
`benchmark_content_sha256` of the subsets it scored. The paired comparison
therefore reuses Round 05's baseline predictions rather than regenerating them,
and the difference it measures has one variable in it: the adapter.

Had the subsets differed by one example, the hashes would differ and the
baseline predictions would have had to be recomputed, at the CPU cost recorded
in `artifacts/round05/inference-cost.json`.

The complements, 972 examples per direction, are registered with hashes
`ad2e7261…` and `59dea4a6…` and are **not** evaluated in this round. They are
the part of devtest whose outputs have never been inspected by anyone on this
project, and they are recorded so that a future round can use them as a
genuinely uninspected test set. `fq.py --offset 40` addresses them.

## Development data, and why it is not FLORES dev

The protocol sanctions FLORES-200 `dev` as a development set, and the
registration records its hashes. This round does not use it for model selection.

The reason is contamination of a different kind: FLORES dev has been read during
this project's decoding experiments and normalization study, so it has informed
choices already. The adapted model's checkpoints are instead selected on a
**12% pair-level split of the authorized training pool**, 124 pairs and 248
directional examples, carved out by `split_by_pair` with seed 20061208 and never
trained on. Its content hash is `04ae4ee0…`.

That split is held out from training and from every benchmark: the manifest
already excludes reserved benchmark sentences, and
`assert_disjoint_from_benchmark` checks 4,018 reserved sentences against every
training and development example.

The honest cost of this choice: 248 in-domain examples are a weaker development
signal than 2,009 FLORES sentences would be, and the local pilot scores only 64
of them per evaluation because generation on four CPU cores costs 9.4 minutes
per evaluation (measured: 562.03 s for 64 sentences, greedy, 128 new tokens).
A development chrF++ over 32 sentences per direction is noisy. It is used to
rank checkpoints, never reported as a result.

## What the registration does not fix

It does not fix the outcome. A negative result is an acceptable result here: the
selection rule's defined answer when nothing beats the pretrained checkpoint is
the pretrained checkpoint, and `Selection.adapted_was_selected` records which
happened. The round reports whichever occurred.

It also does not fix the compute. The registered configuration is three epochs
at batch 8 with two accumulation steps; the local pilot is one epoch at batch 4
with four accumulation steps, an identical effective batch of 16. The
difference is recorded as a machine-checked diff rather than prose:

```
{'run_id': ['round06-nllb-lora-r8', 'round06-nllb-lora-r8-pilot'],
 'per_device_train_batch_size': [8, 4],
 'gradient_accumulation_steps': [2, 4],
 'epochs': [3.0, 1.0],
 'evaluation_interval_steps': [0, 40]}
```

produced by `ExperimentConfig.differences`. Config hash `14b8db6f…` for the
registered run, `537c87c4…` for the pilot. Any result from the pilot is a
one-epoch result and is labelled as one.
