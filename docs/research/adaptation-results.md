# Adaptation results

What the first adapted FidelQubee model scored, against the frozen pretrained
checkpoint, on held-out data it was never selected on.

**The result is negative.** Six paired differences were measured, three metrics
in each direction. All six confidence intervals include zero. No direction
improved measurably, and the two directions moved in opposite nominal
directions. The training path works and the adaptation did not help at the
budget that was affordable.

Every number here carries the command that produced it in
[`ROUND_06_EVIDENCE.md`](../rounds/ROUND_06_EVIDENCE.md).

## What was trained

| | |
|---|---|
| base | `facebook/nllb-200-distilled-600M`, revision `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| method | LoRA, r=8, alpha=16, dropout 0.05, `q_proj` and `v_proj` |
| trainable | 1,179,648 of 616,253,440 parameters, **0.191423%** |
| adapted modules | 72: 24 encoder self, 24 decoder self, 24 decoder cross |
| training examples | 1,820 directional, 910 pairs, `tico19` and `opus_wikimedia` training splits only |
| optimizer steps | **39**, effective batch 16, **0.3516 epochs** |
| wall clock | 3,673 s on 4 CPU cores, no GPU |
| selected | `checkpoint-40`, by development score only |

The registered experiment is 3 epochs, 113 steps per epoch. **It was not run.**
This is the 1-epoch-budget pilot reduced further to fit the evening's CPU, and
it saw 624 of the 1,820 training examples once. Nothing below should be read as
the registered experiment's result.

## The paired comparison

40 FLORES-200 devtest sentences per direction, beam 2, 128 new tokens, identical
decoding for both systems, aligned by example identifier so every difference is
measured on the same sentence. 1,000 bootstrap resamples; `p` is approximate
randomization.

### `amh_Ethi -> gaz_Latn`

| Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---|---|---|---|---|
| **chrF++** | 29.8940 | 30.1369 | **+0.2429** | [-0.3566, +0.9057] | 0.458 |
| BLEU | 3.1889 | 3.2082 | +0.0193 | [-0.0237, +0.1092] | 0.584 |
| chrF | 35.4170 | 35.7118 | +0.2948 | [-0.4119, +1.0728] | 0.448 |

### `gaz_Latn -> amh_Ethi`

| Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---|---|---|---|---|
| **chrF++** | 22.7260 | 22.6607 | **-0.0652** | [-0.4564, +0.2635] | 0.786 |
| BLEU | 4.4187 | 4.4099 | -0.0088 | [-0.1242, +0.0208] | 0.636 |
| chrF | 25.0932 | 25.0381 | -0.0551 | [-0.4629, +0.2739] | 0.826 |

Six intervals, six containing zero. The largest chrF++ effect is +0.24 with an
interval 1.26 points wide, more than five times the effect, reaching -0.36 on
one side and +0.91 on the other. There is no measurable improvement
here, and there is no measurable regression either.

## The development set said something different

| | amh->gaz | gaz->amh | balanced |
|---|---|---|---|
| pretrained | 34.4293 | 23.1504 | 23.1504 |
| `checkpoint-20` | 34.6633 | 23.2017 | 23.2017 |
| `checkpoint-40` | 34.6633 | 23.2067 | 23.2067 |

On development, **both** directions improved and the selection rule chose
`checkpoint-40` over `checkpoint-20` and over the pretrained baseline. On
held-out devtest, `gaz_Latn->amh_Ethi` **reversed sign**: +0.0563 became
-0.0652.

That reversal is the useful part of this round's negative result. Two
differences of this size, measured on 32 and 40 sentences with one seed, are
both noise, and they disagree because noise does. Had the final test been
allowed to influence selection, `checkpoint-20` and `checkpoint-40` would have
looked separable in one direction and the round would have reported a direction
that does not exist. The frozen registration forbade exactly that, and this is
the first round where the prohibition had something to prevent.

## Why no improvement is the expected outcome here

Stated so that the negative result is not mistaken for evidence that LoRA
adaptation cannot work on this pair.

- **0.3516 epochs.** The model saw 624 of 1,820 training examples, once.
- **1,820 directional examples** is a very small adaptation corpus, from two
  datasets, one of them a single domain (`tico19`, health).
- **0.19% of parameters trainable**, and `lora_B` starts at zero, so the model
  begins exactly at the pretrained checkpoint and has 39 steps to move.
- **One seed.** The registration records this limitation; variance across seeds
  was not measured, so a difference of a point or two could not have been
  attributed to adaptation even if one had appeared.
- **40 sentences per direction.** With this sample the paired bootstrap cannot
  resolve anything smaller than roughly half a chrF++ point.

The loss behaved correctly throughout: 3.0216 at step 5 and 3.208 as the final
training average, against a measured pretrained teacher-forced cross-entropy of
3.3434 to 4.1253 on the same corpus. Evaluation loss fell from 3.0248 to 3.0160.
The model was learning something; 39 steps of it is not visible in chrF++.

## Why the pilot result is inconclusive, not negative

"No measurable difference" is a statement about this measurement, not about
the adapter. The six intervals including zero is **absence of evidence of an
effect**, and none of what follows makes it evidence of absence.

1. **The intervals include effects worth having.** `amh_Ethi->gaz_Latn` chrF++
   runs from -0.36 to +0.91. The data are as consistent with an adapter that
   gains most of a chrF++ point as with one that loses a third of a point. A
   result that cannot tell those apart has not shown that adaptation does
   nothing; it has shown that this test cannot see what it did.
2. **The test could not have seen a small effect.** On 40 sentences with
   pairing, a chrF++ difference under roughly 0.4 to 0.6 points does not
   exclude zero (measured widths in
   [`statistical-comparison.md`](../methodology/statistical-comparison.md)).
   A pilot of about 40 optimizer steps at 0.19% trainable parameters, starting
   exactly at the pretrained weights, was never expected to move further than
   that. The question asked was smaller than the instrument's resolution.
3. **The intervals are too narrow, not too wide.** They resample sentences, but
   FLORES-200 sentences come in documents and the stored benchmark has no
   document ids. Correlated sentences make a sentence-level interval
   optimistic. A properly grouped interval would be wider still, which moves
   the result further from any conclusion, in either direction.
4. **One seed.** Run-to-run variation from initialisation, dropout and data
   order was not measured. A difference smaller than that variation cannot be
   attributed to adaptation even if its interval excluded zero.
5. **Development and devtest disagree on the sign.** `gaz_Latn->amh_Ethi`
   chrF++ moved +0.0563 on 32 development sentences and -0.0652 on 40 devtest
   sentences. Two estimates of the same quantity with opposite signs, both well
   inside their noise, are what an unresolved measurement looks like.
6. **Nothing else separates the two systems.** The mechanical error inventory
   finds the same counts and classes before and after, and no bilingual reader
   has looked at either output. There is no second instrument that sees what
   chrF++ cannot.

**What would make it conclusive.** In either direction, an interval that no
longer straddles zero: the registered three-epoch run, 339 optimizer steps against
this pilot's 39 or 40; more devtest sentences, since the interval narrows
with the square root of the sample; and seeds, so a difference can be compared
with its own variation. A claim that adaptation does **not** help would need
more than an interval containing zero: it would need an interval that sits
entirely inside a margin agreed in advance as too small to matter, and no such
margin was registered for this round.

The step count reported for this pilot, 39, is itself under question (see
[`ROUND_06_EVIDENCE.md`](../rounds/ROUND_06_EVIDENCE.md), "Open discrepancy");
39 or 40 changes none of the above.

## Error analysis

Automated inspection of both prediction sets, same examples.

| Direction | System | Findings | Classes |
|---|---|---|---|
| amh->gaz | pretrained | 4 | 2 digit-sequence changed, 1 phrase cycling, 1 addition |
| amh->gaz | adapted | 4 | 2 digit-sequence changed, 1 phrase cycling, 1 addition |
| gaz->amh | pretrained | 0 | - |
| gaz->amh | adapted | 0 | - |

The counts and classes are identical before and after adaptation, which is
consistent with a model that moved very little.

**One observation that the metrics cannot see.** On the first devtest sentence,
whose source is an instruction, the pretrained output renders the imperative
(`of eeggadhaa`, "take care") and the adapted output drops it, producing a flat
declarative instead. If that pattern held across the set it would be a meaning
loss that chrF++ would not penalise and might even reward. This is **one
example, inspected by a machine**, and it is recorded as a hypothesis for a
bilingual reviewer, not as a finding.

**`human_confirmed` is 0 in every cell.** 40 blinded worksheet rows per
direction are prepared, with a separate key and a randomised presentation order.
No bilingual reviewer has annotated anything, and 0 of the 2 required reviewers
are recruited. No automated inspection in this round is represented as human
evaluation.

## What this round does not claim

- That the registered 3-epoch experiment would also show no improvement. It was
  not run; no GPU was available and none was purchased.
- That mBART-50 adaptation would do better or worse. Its weights were never
  downloaded; see [`mbart-adaptation-results.md`](mbart-adaptation-results.md).
- That the adapter is fit for any use. It is a 39-step pilot artifact, not
  published, and its base checkpoint is CC-BY-NC-4.0.
- Anything about the 972 uninspected devtest examples per direction. They remain
  registered and unevaluated.
