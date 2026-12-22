# Statistical comparison

How Round 06 decides whether the adapted model differs from the pretrained one,
and what each number in `artifacts/round06/comparison.*.json` may and may not be
used to claim.

## The test is paired, and the marginal intervals are not the test

Round 05 reported, for the pretrained baseline on 40 devtest examples in
`amh_Ethi->gaz_Latn`, a chrF++ bootstrap interval of **27.33 to 32.88**. That
interval is 5.55 points wide. A naive reading says any adapted system scoring
inside it is indistinguishable from the baseline.

That reading is wrong, and the width is why: the interval describes uncertainty
about the **baseline's own score** from resampling 40 sentences. Two systems
evaluated on the *same* 40 sentences share all of that sentence-selection noise.
A system that beat the baseline on 38 of 40 sentences by two points each would
have an interval overlapping the baseline's almost entirely, while being better
on essentially every sentence.

So `comparison.compare()` resamples the **difference**:

- **Paired bootstrap.** Resample sentence indices once per draw and score both
  systems on the same resampled set, recording `candidate - baseline`. The
  reported interval is over that difference. `interval_excludes_zero` is the
  verdict.
- **Approximate randomization.** Under the null hypothesis that the two systems
  are interchangeable, exchange each sentence's two outputs with probability
  0.5, rescore the corpus difference, and count how often the shuffled
  difference is at least as extreme as the observed one. That proportion is the
  two-sided p-value.
- **Descriptive counts.** Sentence-level wins, losses and ties. Descriptive
  only: a win count is not a test, because sentence-level chrF++ is not the
  corpus metric and a system can win most sentences while losing the corpus
  score.

The payload states this in its own `how_to_read_this` field, so a reader who
takes only the marginal scores is reading against the file's instructions.

## Sample size is a hard limit, not a caveat

Under approximate randomization with *n* sentences, the smallest reachable
p-value is 2 to the power of negative *n*: with 3 sentences, 0.125; with 5,
0.031; with 40, far below any threshold anyone cares about. A comparison on
three sentences therefore **cannot** report significance however large the
difference is, and a test that asserted it would be asserting a property of the
sample size. That is recorded as a comment on the test that first got it wrong,
in `tests/test_training.py`.

The registered comparison uses 40 examples per direction. With 1,000
randomization trials the p-value's own resolution is 0.001.

## Why only 40 examples

Generation cost on this machine, measured in Round 05 and recorded in
`artifacts/round05/inference-cost.json`. The full devtest split is 1,012
examples per direction; the registered subset is the first 40 by sorted example
id, which is what Round 05 scored and what its baseline predictions cover.

The honest consequence: **40 examples is a small test set**, and the round says
so rather than reporting a point estimate as if it settled anything.

How small, measured rather than guessed. This page first put the resolvable
difference at roughly two chrF++ points, written before any paired interval
existed. The Round 06 paired intervals are narrower than that, because pairing
removes the shared sentence-selection noise:

| Direction | chrF++ paired 95% CI | width | half-width |
|---|---|---|---|
| `amh_Ethi->gaz_Latn` | [-0.3566, +0.9057] | 1.2623 | 0.63 |
| `gaz_Latn->amh_Ethi` | [-0.4564, +0.2635] | 0.7199 | 0.36 |

An interval excludes zero only when the difference is larger than about its
half-width, so on these 40 sentences a chrF++ difference smaller than roughly
**0.4 to 0.6 points** cannot be told from zero, with one seed. Against the
5.55-point *marginal* interval of the baseline alone, that is the gain the
paired design buys. It is still a sentence-level interval and therefore, as
the next section explains, narrower than the truth.

The uninspected 972-example complements are registered with content hashes
`ad2e7261…` and `59dea4a6…` for a future round with a GPU.

## Document-level resampling is unavailable, and the reason is in the data

Sentence-level bootstrap treats sentences as independent. FLORES-200 sentences
come from documents, so neighbouring sentences are correlated and a
sentence-level interval is narrower than a document-level one would be.

The correct fix is to resample documents. It cannot be done here: the stored
benchmark's `doc_id` field has **two distinct values across 2,009 rows**, so
document-level resampling would be a two-group bootstrap, which is not a
bootstrap. `src/fidelqubee/evaluation/comparison.py` records this as a stated
limit rather than inventing groups, and the sentence-level intervals are
labelled as sentence-level everywhere they appear.

## What is held identical between the two systems

| Held identical | How |
|---|---|
| the examples | the same example ids, intersected across both prediction files and listed in the payload |
| the references | both alignments produce the same reference list, and the script refuses to continue if they differ |
| the benchmark subset | pinned by `content_sha256`, equal to Round 05's recorded value |
| decoding | beam 2, 128 new tokens, no sampling, from the registration |
| the preparation | `conservative`, from the registration |
| the base weights | bit-identical; the adapted system is the same checkpoint plus one 4.7 MB file |
| the metric implementation | the same `sacrebleu` objects and signatures |

The only variable is the adapter. That is the point of parameter-efficient
adaptation for this comparison: nothing else can have moved.

## Coverage is reported, never assumed

The payload carries `examples_compared`, `examples_in_split`,
`examples_in_this_benchmark_view`, the explicit `example_ids`, the ids present in
only one of the two files, and `status` as `complete` or `PARTIAL`.

### When the two prediction files do not cover the same ids

`comparison.compare()` is positional: it pairs the *i*-th output of each system
with the *i*-th reference and cannot tell a mispaired sentence from a worse
one. Pairing is therefore done before it is called, by example identifier, and
`pipeline/05_eval/compare_models.py` handles a mismatch as follows:

| Case | Behaviour |
|---|---|
| an id in only one file | excluded from the test, listed in `only_in_baseline` or `only_in_candidate`, `status` is `PARTIAL` |
| a shared id outside the `--split` / `--offset` / `--limit` view | excluded and not counted in `examples_compared` or `example_ids` |
| no shared id at all, or none inside the view | exit 1, `blocked:`, nothing written |
| the two alignments yield different references | exit 1, `blocked:` |

Until the Round 06 review the first two rows did not hold: the script aligned
each whole file against the shared subset, `align()` rejected the first id
outside it, and a mismatched pair of files ended in a traceback; and ids outside
the view were counted as compared. The registered comparison was unaffected,
because both of its files held exactly the same 40 ids inside the view. Each
row of the table is now a test in `tests/test_r06_wubgzer.py`.

A partial benchmark is never labelled complete: `fq.py benchmark` exits non-zero and says
how many of how many were produced, and `fq.py score` prints a `PARTIAL` warning
to stderr and records `complete: false` in its payload.

## What no number here establishes

That a translation is correct. chrF++ is character n-gram overlap with one
reference. A system can gain chrF++ by producing text that is closer in
character statistics and no better as translation, and the floors measured in
Round 05 show how much overlap pure chance buys: 16.389 chrF++ for
`amh_Ethi->gaz_Latn` from random pairing. Adequacy and fluency need bilingual
readers, this project has none, and
`docs/methodology/human-evaluation.md` records that blocker with zero
annotations collected.
