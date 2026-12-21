# Semantic alignment validation

```bash
uv run python scripts/research/validate_alignment.py   # artifacts/round03/alignment-validation.json
```

**No result here is evidence of semantic equivalence.** Everything below is a
statistical ranking signal over lexical co-occurrence. The distinction is not a
hedge: §4 measures the signal performing below chance on the one phenomenon
where meaning most obviously flips.

## 1. No pretrained sentence encoder was used, and why

The obvious instrument for this is a multilingual sentence encoder. Each
candidate was checked for actual Afaan Oromoo support before selection rather
than after.

| model | Afaan Oromoo | outcome |
|---|---|---|
| LaBSE | **absent** | Its 109-language list has `am` and `or`. `or` is Odia, a different language in a different script. No `om` or `gaz`. Not used. |
| LASER3 | `gaz_Latn` present | Needs encoder weights and a fairseq runtime. Deferred to a GPU environment. |
| SONAR | `gaz_Latn` present | Same. Deferred. |

LaBSE being the default choice for this task, and silently lacking the language,
is the trap worth recording: `or` looks like Oromo and is not. Had it been used
on the strength of its language count, every score it produced would have been
an Odia encoder reading Latin text.

Semantic alignment therefore **remains an unresolved research limitation**. What
follows is what could be measured without those weights.

## 2. IBM Model 1, both directions

Expectation maximization over the training split only. The reserved benchmarks
and the held-out splits played no part in fitting, so the controls in §3 can be
run on data the model never saw.

```
10,932 training pairs, both directions, 103.9s
perplexity: 204.9 109.9 73.8 60.0 55.0 52.8 51.6 51.0 (converged)
```

Scores are length-normalized per target word. A pair is scored in both
directions and the symmetric mean reported, with the disagreement between
directions kept as a separate signal.

## 3. Negative controls, including difficult ones

Random shuffling is too easy a negative: it produces pairs with no shared
vocabulary at all, and any lexical model separates those perfectly. Eight
generators were used, five of them deliberately hard. AUC is the exact
Mann-Whitney rank sum, ties counted as half.

| control | fitted split | **held out** |
|---|---|---|
| shuffled | 1.000 | 0.919 |
| length_matched | 1.000 | 0.908 |
| lexical_neighbour | 0.999 | 0.844 |
| same_document | 1.000 | 0.832 |
| truncated_target | 0.818 | 0.614 |
| numeral_corrupted | 0.615 | **0.524** |
| negation_flipped | 0.508 | **0.487** |
| amharic_negation_removed | 0.621 | **0.490** |

The held-out column is the real one. The fitted column is reported beside it to
show the size of the gap: a model evaluated on its own training data looks
near-perfect at every one of these tasks, and reporting only that would have
been a straightforward way to overstate the result.

## 4. What the controls prove the signal cannot do

Two findings, both negative, both important.

**A swapped number is nearly invisible.** AUC 0.524 on held-out data. Changing a
quantity changes the meaning of a sentence completely and leaves its lexical
profile almost untouched, which is exactly what a co-occurrence model scores.

**A flipped negation is worse than a coin flip.** AUC 0.487 for a reversed Oromo
negation, 0.490 for a removed Amharic one. Below 0.500 means the corrupted pair
tends to score *higher* than the correct one: removing a negator removes a token
that was contributing low probability, so the length-normalized score improves.

A filter built on this signal would preferentially keep negation errors. That is
the single strongest argument in this project for human review, and it is a
measurement rather than a worry.

## 5. Two tiers, because measurement demoted two of my own signals

The first run flagged 36.7% of the corpus, which is not a quality filter but a
rejection of the corpus. Two signals were responsible and both turned out to be
measuring something other than alignment.

**Negation disagreement** fired on 25.0% of pairs: Oromo 28.0% against Amharic
3.6%, with the token `hin` accounting for 4,678 of 5,040 Oromo hits. `hin` is a
high-frequency Oromo particle that is not always a negator. The signal was
detecting Oromo morphology, not disagreement.

**Direction disagreement** fired 931 times in the test split against 8 in train,
because the cut-off was a corpus-wide percentile and the aligner was fitted on
train. The signal was detecting which split a pair was in.

Both became **observations**, recorded and never quarantining, and percentile
cut-offs were moved inside each split. Direction disagreement then came out
proportional: 219 train, 55 test, 12 validation against split sizes of 10,932,
2,735 and 569.

Final: **373 of 14,236 pairs (2.62%)** raise at least one concern.

| concern (quarantines) | count |
|---|---|
| low_lexical_alignment | 286 |
| length_anomaly | 68 |
| repeated_target | 25 |
| contradictory_alignment | 25 |

| observation (recorded only) | count |
|---|---|
| negation_disagreement | 3,566 |
| punctuation_disagreement | 491 |
| entity_dropped | 423 |
| direction_disagreement | 286 |

Nothing was deleted. The 373 are candidates for review, and the thresholds
behind them are percentile cut-offs **no bilingual reviewer has calibrated**.
The artifact records `calibrated_against_human_judgement: false`.

## 6. What the corpus itself looks like

Measured while diagnosing, and worth stating because several of these are
cleaner than expected:

- All **1,382 numeral-bearing pairs (9.7%)** match on both sides. Explained by
  Phase I: `digit_mismatch` is the single largest rejection reason at
  acquisition, so the mismatches were removed before the corpus existed.
- **Zero** Geʽez numerals anywhere in the corpus.
- **Zero** boilerplate-shaped sentences.
- **Zero** near-duplicate groups above size 1 at Jaccard 0.85 over 5-character
  shingles.
- **12** Oromo sentences serve more than one pair; **0** Amharic sentences do.
- Length reference: median 1.25 Oromo tokens per Amharic token, median absolute
  deviation 0.179, over all 14,236 pairs. Length anomaly uses a robust z-score
  from the median and MAD rather than mean and standard deviation, so the
  outliers being looked for do not move the threshold that finds them.

## 7. Status

Semantic alignment is **unverified**. The lexical signal ranks pairs usefully
against easy negatives, degrades against hard ones, and fails outright on
negation and numerals. LASER3 or SONAR on a GPU would be the next instrument;
calibration against reviewed examples is the only thing that would turn any of
these thresholds from defensible into justified.
