# Challenges and Limitations

This chapter is the project's own account of what is wrong with it. It is organized from the
most binding constraint downward, and each entry states what would resolve it.

## The binding constraint: usage rights, not data volume

13,421 of 14,455 cleaned corpus records cannot be trained on, and 11,251 of them are blocked
on a single unresolved question: two datasets whose terms say nothing about model training.
The project's trainer therefore saw 1,820 directional examples from 910 pairs.

**What would resolve it:** a written statement from the rights holder, or acquisition of an
equivalent volume with resolved rights. It is a letter, not a line of code, and no amount of
crawling substitutes for it.

## No GPU, and what that forecloses

Every training number in this report was measured on four CPU cores. The registered
three-epoch experiment was never run. mBART-50 was never downloaded. The 1.3B model was never
loaded. The full devtest evaluation was never completed, because it costs an estimated
26.08 hours.

**What would resolve it:** rented GPU time. Chapter 13 gives the step counts, which are exact,
and a labelled estimate of the hours under a stated assumption.

## No human evaluation at all

Zero bilingual reviewers are recruited, of two required. No human has judged a single
translation produced by this project. Forty blinded worksheet rows per direction are prepared
with a separate key and a randomized presentation order, and they are empty.

This limitation compounds with two others. Chapter 7 measured that the alignment scorer
cannot detect a flipped negation, so mined data requires human sampling before it can be
trusted. Chapter 5 found wrong-language content at the top of the mined score distribution,
so the same requirement applies there. **Human validation is a prerequisite for the next data
stage, not a quality improvement to be added later.**

## The result is negative

Six paired comparisons, six intervals containing zero. The project set criterion C5 before
measuring and did not meet it.

The limitation to record is not the negative result itself, which is an honest measurement,
but what it leaves unanswered: whether adaptation helps at a data scale this project could
not reach. The registered experiment that would answer it is specified, hashed and unrun.

## Measurement limits at this sample size

Every quality number is PARTIAL: 40 of 1,012 devtest rows, 3.95%. At that size the paired
bootstrap cannot resolve differences below roughly half a chrF++ point, and approximate
randomization over 1,000 trials cannot produce a p-value below about 0.001. One seed was
used, so seed variance is unmeasured and a difference of a point or two could not be
attributed to adaptation even if one appeared.

The sentence-level intervals are also narrower than the truth: FLORES-200 sentences come in
documents, the stored benchmark records no document ids, and correlated sentences resampled
as if independent understate the variance. Every limit in this section points the same way.
The pilot's null result is **inconclusive**, not a finding that adaptation does nothing, and
Chapter 16 sets out why.

## Domain mismatch between training and test

The training split is 92.51% religious text, the validation split 99.47% religious, and the
test split 79.09% public health. A model selected on that validation split is selected on a
domain that barely appears in the test split. The project reports this per split rather than
assuming it away, and Chapter 16's development-to-test sign reversal is consistent with it.

## Benchmark contamination of the pretrained model

FLORES-200 is public and predates the checkpoint, so it is almost certainly inside the
pretrained model's training data. This inflates B0 and B1 equally, so paired differences
remain interpretable while absolute values do not support claims about unseen data. It is not
mitigable by this project.

## Metric blindness

chrF++ cannot see a dropped imperative. Chapter 16 records one observed instance, where the
pretrained output renders an imperative and the adapted output flattens it to a declarative,
a meaning loss the metric would not penalise and might reward. One example, found by a
machine, recorded as a hypothesis for a reviewer the project does not have.

## Two blocking tokenizer failures

The chosen vocabulary loses three rare Ethiopic syllables with no byte-fallback recovery, and
loses the Afaan Oromoo hudhaa when written as U+2019. The second is fully mitigated by
normalization, measured at 819 of 819 round trips. The first is not mitigated, and affects
three characters.

## Dialect coverage is unsettled

`gaz_Latn` is West Central Oromo as FLORES-200 defines it. Whether that adequately covers the
written Afaan Oromoo in this corpus is a question no source consulted settles and no automatic
test can answer. It requires native-speaker judgement.

## The web application does not exist

`app/` is empty. The live demonstration runs in a terminal.

## Scaling components that will break

Near-deduplication is quadratic and must move to minhash with locality-sensitive hashing
above roughly 250,000 pairs. The load stage reads the corpus into memory and must stream at
S4 and above. Human spot-checking does not scale at all: the sample stays a few hundred pairs
while the corpus grows by three orders of magnitude.

## What this project would do differently

Three things, stated as lessons rather than as regrets.

**Resolve rights before acquiring volume.** The 208,906-record source that contributed zero
and the 11,251 blocked pairs between them account for most of the acquisition effort of two
rounds. A permission question asked first would have redirected that effort.

**Measure the baseline before building anything that depends on it.** This was done, and it
paid for itself twice: once as the external sanity check against published scores, and once
as the measurement that exposed the training-loss defect.

**Break every gate before trusting it.** Two gates in this project were catching nothing and
looked identical to healthy ones. Both were found by deliberately breaking the code they
watched, and neither would have been found by reading them.
