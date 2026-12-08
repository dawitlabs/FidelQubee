# Model selection

Which checkpoint Round 06 reports, what data chose it, and why the rule is a
balance over directions rather than a mean.

## The rule

Implemented in `src/fidelqubee/training/selection.py`, fixed in
`artifacts/round06/experiment-registration.json` before training.

1. Score every saved checkpoint on the **development** split, per direction,
   with chrF++.
2. A checkpoint is **admissible** only if neither direction falls more than
   `REGRESSION_TOLERANCE = 0.5` chrF++ below that direction's own pretrained
   development score.
3. Among admissible checkpoints, rank by the **lower** of the two directions.
4. If the best admissible checkpoint does not exceed the pretrained
   checkpoint's own lower direction, the selected model is the **pretrained**
   checkpoint.
5. If nothing is admissible, the selected model is the pretrained checkpoint.

`Selection.describe()` records `selection_data: "development only; no
final-test score was consulted"`, every rejected checkpoint with its reason, and
`adapted_was_selected` as a boolean. A round in which the pretrained checkpoint
wins is a reported outcome, not a failure to report.

## Why not the mean of the two directions

chrF++ counts character n-gram overlap against the reference. Its scale depends
on the reference language's character statistics, and the two directions have
references in different scripts: Ethiopic for `gaz_Latn->amh_Ethi`, Latin for
`amh_Ethi->gaz_Latn`. The two numbers are not on one scale, so their mean is not
a quantity that means anything.

This is not a theoretical worry. Round 05 measured the random-pairing floor for
each direction separately: **16.389** chrF++ for `amh_Ethi->gaz_Latn` and
**5.665** for `gaz_Latn->amh_Ethi`. A system that paired sentences at random
scores three times higher in one direction than the other, purely from script
statistics. Averaging across that gap lets a four-point gain in the
higher-floor direction pay for a five-point collapse in the other and still
look like progress.

The measured pretrained development reference for this round makes the same
point: 34.4293 for `amh_Ethi->gaz_Latn` against 23.1504 for
`gaz_Latn->amh_Ethi`, on 32 sentences per direction
(`artifacts/round06/*-development.json`, step 0).

So the rule compares each direction against **its own** baseline, and ranks on
the weaker one. A configuration can only win by not being bad at either
direction.

The alternative rule, `selection_rule: "mean"`, exists in the configuration and
is validated, but is not what this round registered. It is there so that a later
round can measure the difference between the rules rather than argue about it.

## The 0.5 chrF++ tolerance

The tolerance exists because a development score over 32 sentences per direction
is noisy, and a rule with zero tolerance would reject a checkpoint for noise.
0.5 chrF++ is a judgement, not a measurement, and it is registered as such.
It is small relative to the gap between the two directions' baselines (11.3
points) and small relative to Round 05's measured bootstrap interval width on 40
examples (27.33 to 32.88 for `amh_Ethi->gaz_Latn`, a span of 5.55).

A test holds the boundary in both directions: a checkpoint regressing by half
the tolerance stays admissible; one regressing beyond it is rejected with the
reason recorded.

## What the selection may not read

The final test set. The two 40-example devtest subsets are pinned by content
hash in the registration, their predictions are written to paths that name the
adapter, and nothing in the selection path opens them.

This is the constraint that matters most for honesty, because violating it is
invisible in the result: a checkpoint chosen on the test set produces a test
score that is an optimistic estimate of nothing in particular, and the number
looks exactly like a real one. The structural defence is that `select()` takes
`Candidate` objects built from development evaluations only, and
`candidate_from_evaluation` raises if an evaluation is missing a per-direction
chrF++ rather than filling in a default.

## Development data

A 12% pair-level split of the authorized training pool: 124 pairs, 248
directional examples, content hash `04ae4ee0…`, carved out by `split_by_pair`
with seed 20061208. No pair's forward direction is in training while its reverse
is in development, and `reverse_leakage` is asserted empty.

The local pilot evaluates 64 of those 248 examples per evaluation, 32 per
direction, because generation on four CPU cores costs a measured 562.03 seconds
for 64 sentences at greedy decoding and 128 new tokens. The remaining 184
development examples stay held out and unused on the pilot;
`development_sentences_per_direction` raised to the split's size uses all of
them, which is what the remote configuration does.

**A development chrF++ over 32 sentences is not a result.** It ranks
checkpoints. Every reported score in this round comes from the registered
devtest subsets with beam 2, scored once, after selection.
