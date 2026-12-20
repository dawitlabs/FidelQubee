# Experimental Results

All results are **MEASURED** and **PARTIAL**: 40 of 1,012 FLORES-200 devtest sentences per
direction (3.95%), because one full devtest pass in both directions costs an estimated
26.08 hours on the project's CPU. Decoding is identical for both systems: beam 2, at most
128 new tokens.

## Baseline (B0)

@@tbl baseline | The frozen pretrained model on FLORES-200 devtest. **MEASURED, PARTIAL** (40 of 1,012 rows), Round 05.
| Direction | chrF++ | BLEU | Random floor (chrF++) | Margin over floor |
|---|---:|---:|---:|---:|
| Amharic to Afaan Oromoo | 29.8940 | 3.1889 | 16.3885 | +13.5055 |
| Afaan Oromoo to Amharic | 22.7260 | 4.4187 | 5.6655 | +17.0605 |

The model translates (both margins are large), but at low quality. BLEU 3.19 and 4.42 agree
with the published zero-shot NLLB range of 1.31 to 4.53 on another test set (Mamo and
Nigatu, 2026), which suggests the evaluation path is correct. Translation into Afaan Oromoo
scores higher in chrF++, the same direction effect every prior study reports.

## Development set and checkpoint selection

@@tbl dev | Development scores, 32 sentences per direction, greedy decoding. **MEASURED**, Round 06. Both directions improved slightly, so `checkpoint-40` was selected.
| System | Direction | BLEU | chrF | chrF++ | spBLEU |
|---|---|---:|---:|---:|---:|
| pretrained | am to om | 6.4219 | 39.8012 | 34.4293 | 11.5829 |
| adapted | am to om | 6.4904 | 39.9078 | 34.6633 | 12.2206 |
| pretrained | om to am | 5.8583 | 25.3721 | 23.1504 | 14.2681 |
| adapted | om to am | 5.8653 | 25.4265 | 23.2067 | 14.2808 |

## LoRA result on the test set (B1 against B0)

@@tbl test-amom | Amharic to Afaan Oromoo, adapted against pretrained. **MEASURED, PARTIAL**. All intervals include zero.
| Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| chrF++ | 29.8940 | 30.1369 | +0.2429 | [-0.3566, +0.9057] | 0.458 |
| BLEU | 3.1889 | 3.2082 | +0.0193 | [-0.0237, +0.1092] | 0.584 |
| chrF | 35.4170 | 35.7118 | +0.2948 | [-0.4119, +1.0728] | 0.448 |

@@tbl test-omam | Afaan Oromoo to Amharic, adapted against pretrained. **MEASURED, PARTIAL**. All intervals include zero; all point estimates are negative.
| Metric | Pretrained | Adapted | Difference | 95% CI | p |
|---|---:|---:|---:|---|---:|
| chrF++ | 22.7260 | 22.6607 | -0.0652 | [-0.4564, +0.2635] | 0.786 |
| BLEU | 4.4187 | 4.4099 | -0.0088 | [-0.1242, +0.0208] | 0.636 |
| chrF | 25.0932 | 25.0381 | -0.0551 | [-0.4629, +0.2739] | 0.826 |

@@fig paired | The six paired differences with 95% bootstrap intervals. **MEASURED**, Round 06. Every interval contains zero. | paired-differences.svg | 72%

## Interpretation

**Comparison of directions.** Amharic to Afaan Oromoo moved +0.24 chrF++; Afaan Oromoo to
Amharic moved -0.07. Neither change is significant (p = 0.458 and 0.786).

**BLEU and chrF++.** BLEU differences are under 0.02 points in both directions, because at
BLEU 3 to 4 almost no 4-grams match either system's output. chrF++ responds more but stays
inside the noise.

**Statistical significance.** Six intervals, six containing zero, p from 0.448 to 0.826.
Success criterion C5 is **not met**. The largest chrF++ effect (+0.24) has an interval 1.26
points wide, more than five times the effect. On development data the Afaan Oromoo to
Amharic chrF++ difference was +0.0563; on the test set it is -0.0652, a sign reversal that
the registered selection rule prevented from being reported as a finding.

**Why no change was expected.** The pilot ran 40 optimizer steps (0.3516 epochs, 640
examples), trained 0.19% of the parameters starting exactly from the pretrained weights, and
used one seed. Training worked as intended: evaluation loss fell from 3.0248 to 3.0160. Forty
steps of learning is not visible in chrF++ on 40 sentences. The result is **inconclusive**,
not evidence that LoRA cannot help this pair.

**Error analysis.** An automated inspection found identical error counts before and after
adaptation (Amharic to Afaan Oromoo: 2 changed digit sequences, 1 phrase repetition, 1
addition; Afaan Oromoo to Amharic: none). No human has reviewed any output.

## Limitations of the evaluation sample

- 40 of 1,012 sentences: differences below about 0.5 chrF++ cannot be resolved.
- One seed: run-to-run variation is unmeasured.
- Sentences come from shared documents, so the sentence-level intervals are narrower than
  the truth.
- FLORES-200 is probably in NLLB's training data, inflating absolute scores of both systems.
- Training domain (religious, public health) differs from the test domain.
