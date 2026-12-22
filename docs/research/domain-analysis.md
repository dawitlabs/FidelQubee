# Domain analysis

Every number here comes from a command named beside it. Nothing is estimated.

```bash
uv run python scripts/research/verify_round02.py      # artifacts/round03/round02-verification.json
uv run python pipeline/02_clean/build_variants.py      # artifacts/round03/variants/summary.json
```

## 1. The headline number was true and hid the problem

Round 02 reported the corpus as 79% religious. Reproduced exactly: 11,251 of
14,236 records, 79.03%.

That figure describes the corpus. No split is near it.

| split | records | religious | public health |
|---|---|---|---|
| train | 10,932 | 10,113 (**92.51%**) | 819 (7.49%) |
| validation | 569 | 566 (**99.47%**) | 3 (0.53%) |
| test | 2,735 | 572 (20.91%) | 2,163 (**79.09%**) |

Training is near-uniform religious text. The validation split is religious with
three exceptions. The test split is predominantly COVID-19 public-health text.

Round 02's claim file recorded only the whole-corpus share, so the
per-split audit classified `religious_percent_train` as **unverifiable** rather
than reproduced: there was no prior number to compare 92.51% against. It was not
a contradiction, it was an absence, and it is the reason this analysis exists.

## 2. What that costs

Two consequences, both structural rather than fixable by tuning.

**A test score measures domain transfer, not translation quality.** A model
trained on 92.51% religious text and scored on a 79.09% public-health test split
is being asked to generalize across domains. Whatever BLEU or chrF++ it reports
is a statement about that transfer. It is not a statement about how well the
system translates the kind of text it was trained on, and it must never be
reported as one.

**Model selection on the validation split selects for one domain.** With 3
public-health records out of 569, a checkpoint chosen on validation loss is
chosen on religious-domain performance, whichever corpus variant is in use.

## 3. Why the splits look like this

Not a defect. The splitter did two correct things whose combination produces the
skew.

TICO-19's 2,044 official test rows are reserved into our test split by
construction, so the benchmark is never trained on. That alone puts 2,044
public-health pairs in test.

The remaining 12,192 records are then divided 90/5/5 by hashing their document
group. That pool is dominated by the 11,251 AAU religious records, so train and
validation inherit their composition.

Measured per dataset:

| dataset | records | train | validation | test |
|---|---|---|---|---|
| aau_jw_bible | 7,834 | 7,050 | 392 | 392 |
| aau_jw_daily | 3,417 | 3,063 | 174 | 180 |
| tico19 | 2,985 | 819 | 3 | 2,163 |

TICO-19's 3 validation records are arithmetic, not a bug; see
[`../rounds/ROUND_03_EVIDENCE.md`](../rounds/ROUND_03_EVIDENCE.md) and the
grouping section of `artifacts/round03/benchmark-audit.json`.

## 4. The domain label is a source label

`record.domain` is inherited from the registered source, not inferred from the
sentence. Every AAU record reads `religious` because the AAU corpora are
scripture and devotional text; every TICO-19 record reads `public_health`
because TICO-19 is a COVID-19 terminology and translation benchmark.

So "79% religious" is a statement about **which sources the corpus came from**.
It is not the output of a content classifier, and this project does not have
one. Two domains across three datasets is too coarse a partition to call a
domain analysis of the text, and calling it one would overclaim. What it
supports is exactly the claim made above: the training and evaluation
distributions differ, by source.

## 5. The ceiling on non-religious data

All non-religious data in the corpus is TICO-19. Of its 2,985 records, 2,044 are
the reserved official test rows and 3 are in validation, leaving **819 trainable
non-religious pairs**.

That is the measured ceiling. Variant D is built to report it rather than to be
used: 819 pairs cannot support fine-tuning a 600M-parameter model, and
re-splitting to enlarge the pool would destroy the benchmark protection that put
those rows in test.

819 pairs is therefore the quantified case for domain expansion, and the Phase C
discovery results are what that expansion would have to build on:
[`../rounds/ROUND_03_REPORT.md`](../rounds/ROUND_03_REPORT.md) §4.

## 6. The four variants, measured

Prepared as manifests of `pair_id` plus a sampling weight over the one corpus.
Not four datasets: shared identifiers, shared provenance, shared splits, nothing
copied. Full output in `artifacts/round03/variants/summary.json`.

| variant | unique pairs | train | train exposure | religious share of exposure |
|---|---|---|---|---|
| A natural | 14,236 | 10,932 | 10,932.0 (1.00x) | 92.51% |
| B domain-balanced | 14,236 | 10,932 | 16,230.3 (1.485x) | **62.31%** |
| C high-confidence | 13,863 | 10,634 | 10,634.0 (1.00x) | 92.43% |
| D non-religious | 2,985 | 819 | 819.0 (1.00x) | 0% |

Variant B reaches 37.69% public-health exposure by drawing the same 819 pairs at
a mean weight of 7.47, not by duplicating them. Unique pairs and effective
exposure are reported separately throughout, because they answer different
questions: how much text exists, and what the model sees.

Whether revisiting 819 pairs seven times an epoch helps or overfits is an
empirical question for a later round. It is not answered here and no variant has
been chosen. The selection policy recorded before any training forbids choosing
one on test results, and permits the validation split only with the domain
caveat in §2 attached.

## 7. What a later round should measure instead

A domain balance fixed by weighting is a mitigation, not a solution: variant B
still trains on 10,113 religious pairs and 819 public-health ones, and
re-weighting cannot create the news, education, government and agricultural text
the corpus does not contain. The reported gap is the measurement; acquiring real
text in those domains is the fix.

A stratified selection set carved out of the training pool, never from the test
split or a reserved benchmark, is the prerequisite for comparing the variants on
domain performance at all. That change has to be recorded before a training run,
not after.
