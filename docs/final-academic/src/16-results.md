# Experimental Results and Analysis

This chapter reports every measurement the project has of translation quality, in the order
it was made: the baseline, the development-set scores that selected a checkpoint, the
held-out comparison that is the round's actual result, and the error analysis. The result is
negative and is reported as such.

## The baseline, B0

@@fig baseline | Baseline chrF++ and BLEU for the frozen pretrained model on FLORES-200 devtest, both directions, with each direction's random-pairing floor. **MEASURED**, Round 05. **PARTIAL**: 40 of 1,012 devtest rows, 3.95%. | charts/round-05/baseline-scores.svg | 92%

@@tbl baseline | B0, the frozen pretrained model on FLORES-200 devtest. **MEASURED, PARTIAL**: 40 hypotheses per direction of 1,012 available. The margin column is the score minus that direction's own floor, from {{tbl:controls}}.
| Direction | chrF++ | BLEU | Floor (chrF++) | Margin over floor |
|---|---:|---:|---:|---:|
| amh to gaz | 29.8940 | 3.1889 | 16.3885 | **+13.5055** |
| gaz to amh | 22.7260 | 4.4187 | 5.6655 | **+17.0605** |

Three readings.

**The model is doing real translation, not producing noise.** Both margins over the floor are
large, and the source-copy control is under 1.2. Whatever the absolute numbers mean, the
system is not scoring by accident.

**The scores are low, and they agree with the literature.** Chapter 3's external check, a
published zero-shot evaluation of the same model family on this pair, reports BLEU 1.31 to
4.53. This project measures 3.19 and 4.42. Landing in the same range is evidence the
evaluation path is correct; landing far above it would have been evidence of contamination.

**The direction asymmetry reproduces.** 29.89 into Afaan Oromoo against 22.73 into Amharic,
the same ordering every study reviewed in Chapter 3 reports, including the two whose
magnitudes are not credible.

**It is PARTIAL and the reason is compute.** One full devtest pass in both directions is an
estimated 26.08 hours on four CPU cores. 40 rows is what was affordable, and the subset's
content hash is recorded so the same rows can be used again.

## The development set, and the checkpoint it selected

@@fig dev-scores | Development-set scores for the pretrained model and the two checkpoints, both directions. **MEASURED**, Round 06, 32 sentences per direction. | charts/round-06/development-scores.svg | 92%

@@tbl dev-scores | Development-set scores, 32 sentences per direction. **MEASURED**: `docs/charts/round-06/statistics.json`. On this set both directions improved, which is why `checkpoint-40` was selected.
| System | Direction | BLEU | chrF | chrF++ | spBLEU |
|---|---|---:|---:|---:|---:|
| pretrained | amh to gaz | 6.4219 | 39.8012 | 34.4293 | 11.5829 |
| adapted, `checkpoint-40` | amh to gaz | 6.4904 | 39.9078 | 34.6633 | 12.2206 |
| pretrained | gaz to amh | 5.8583 | 25.3721 | 23.1504 | 14.2681 |
| adapted, `checkpoint-40` | gaz to amh | 5.8653 | 25.4265 | 23.2067 | 14.2808 |

The registered selection rule, applied to the development set only, chose `checkpoint-40`
over `checkpoint-20` and over the pretrained baseline. Both directions improved here. That is
the last point in this chapter at which the result looks positive.

## The held-out comparison: the result

40 FLORES-200 devtest sentences per direction, beam 2, 128 new tokens, identical decoding for
both systems, aligned by example identifier, 1,000 bootstrap resamples, p by approximate
randomization.

@@fig paired | The six paired differences with their 95% bootstrap confidence intervals. **MEASURED**, Round 06. Every interval contains zero. | paired-differences.svg | 97%

@@tbl paired-amh | `amh_Ethi` to `gaz_Latn`: adapted against pretrained. **MEASURED, PARTIAL** (40 of 1,012). All three intervals include zero.
| Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| **chrF++** | 29.8940 | 30.1369 | **+0.2429** | [-0.3566, +0.9057] | 0.458 |
| BLEU | 3.1889 | 3.2082 | +0.0193 | [-0.0237, +0.1092] | 0.584 |
| chrF | 35.4170 | 35.7118 | +0.2948 | [-0.4119, +1.0728] | 0.448 |

@@tbl paired-gaz | `gaz_Latn` to `amh_Ethi`: adapted against pretrained. **MEASURED, PARTIAL** (40 of 1,012). All three intervals include zero, and all three point estimates are negative.
| Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| **chrF++** | 22.7260 | 22.6607 | **-0.0652** | [-0.4564, +0.2635] | 0.786 |
| BLEU | 4.4187 | 4.4099 | -0.0088 | [-0.1242, +0.0208] | 0.636 |
| chrF | 25.0932 | 25.0381 | -0.0551 | [-0.4629, +0.2739] | 0.826 |

**Six intervals, six containing zero, p from 0.448 to 0.826.** The largest chrF++ effect is
+0.24 with an interval 1.26 points wide, more than five times the effect. There is no measurable
improvement and no measurable regression. Success criterion C5 from Chapter 2 is **not met**.

## The reversal, and why it is the useful part

On the development set, `gaz_Latn` to `amh_Ethi` chrF++ improved by +0.0563. On held-out
devtest the same comparison is **-0.0652**. The sign reversed.

Two differences of this size, measured on 32 and 40 sentences with one seed, are both noise,
and they disagree because that is what noise does. The important part is procedural: had the
test set been allowed to influence selection, `checkpoint-20` and `checkpoint-40` would have
looked separable in one direction and this report would have claimed a direction that does
not exist. The frozen registration forbade exactly that, and this is the first round in which
the prohibition had something real to prevent.

## Inconclusive, not negative

Six intervals containing zero is absence of evidence of an effect, not evidence of its absence.

- The `amh_Ethi` to `gaz_Latn` chrF++ interval runs from -0.36 to +0.91: as consistent with an
  adapter that gains most of a point as with one that loses a third of one.
- The test resolves nothing below roughly half a chrF++ point, and a pilot this short, starting
  exactly at the pretrained weights, was never expected to move further than that.
- The intervals are sentence-level over correlated sentences, so a document-level interval
  would be wider, not narrower.
- One seed, so run-to-run variation is unmeasured.
- Development and devtest disagree on the sign in `gaz_Latn` to `amh_Ethi`.

Settling it needs an interval that leaves zero: the registered 339-step run, more devtest
sentences and several seeds. A claim that adaptation does *not* help would need more again, an
interval inside an equivalence margin agreed in advance, and none was registered. The full
argument is in `docs/research/adaptation-results.md`.

## Why no improvement is the expected outcome here

Stated so the negative result is not mistaken for evidence that LoRA adaptation cannot work
on this language pair.

- **0.3516 epochs.** The model saw 624 of 1,820 training examples, once.
- **1,820 directional examples** from 910 pairs, from two datasets, one of them a single
  domain.
- **0.19% of parameters trainable**, with `lora_B` starting at zero, so the model begins
  exactly at the pretrained checkpoint and has 39 optimizer steps to move away from it.
- **One seed.** Variance across seeds was never measured, so a difference of a point or two
  could not have been attributed to adaptation even if one had appeared.
- **40 sentences per direction**, where the paired bootstrap cannot resolve anything below
  roughly half a chrF++ point.

The loss behaved correctly throughout: 3.0216 at step 5, 3.208 as the final training average,
against a measured pretrained cross-entropy of 3.3434 to 4.1253 on the same corpus, and
evaluation loss falling from 3.0248 to 3.0160. **The model was learning. Thirty-nine steps of
it is not visible in chrF++.**

## Error analysis

Automated inspection of both prediction sets on the same examples.

@@tbl errors | Automated error inspection. **MEASURED**, Round 06. This is a program's output, not a human judgement.
| Direction | System | Findings | Classes |
|---|---|---:|---|
| amh to gaz | pretrained | 4 | 2 digit-sequence changed, 1 phrase cycling, 1 addition |
| amh to gaz | adapted | 4 | 2 digit-sequence changed, 1 phrase cycling, 1 addition |
| gaz to amh | pretrained | 0 | - |
| gaz to amh | adapted | 0 | - |

The counts and classes are identical before and after adaptation, which is consistent with a
model that moved very little.

**One observation the metrics cannot see.** On the first devtest sentence, whose source is an
instruction, the pretrained output renders the imperative (`of eeggadhaa`, "take care") and
the adapted output drops it, producing a flat declarative instead. If that pattern held
across the set it would be a meaning loss that chrF++ would not penalise and might even
reward. This is **one example, inspected by a machine**, and it is recorded as a hypothesis
for a bilingual reviewer, not as a finding.

**`human_confirmed` is 0 in every cell.** No bilingual reviewer has annotated anything.

## What this chapter does not claim

- That the registered three-epoch experiment would also show no improvement. It was not run.
- That mBART-50 adaptation would do better or worse. Its weights were never downloaded.
- That the adapter is fit for any use. It is a 39-step pilot artifact, unpublished, on a
  CC-BY-NC-4.0 base.
- Anything about the 972 uninspected devtest examples per direction. They remain registered
  and unevaluated.

## Results against the registered criteria

@@tbl criteria-result | The success criteria of Chapter 2 against the measurements of this chapter.
| Criterion | Bar | Result |
|---|---|---|
| C4 Baseline | measured, both directions, with signatures | **Partially met**, 40 of 1,012 rows |
| C5 Improvement | paired interval excludes zero | **Not met.** Six of six intervals include zero |
| C7 Honest reporting | provenance on every number | Met |
