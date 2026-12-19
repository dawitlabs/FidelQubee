# Evaluation Methodology

A translation system is only as credible as the procedure that measures it. This chapter
gives that procedure in full: the metrics and their mathematics, the configuration trap that
makes one of them easy to report wrongly, the random-output floors that make a low score
interpretable, the diagnostic controls, and the statistical tests with their limits.

## Metrics

### BLEU

BLEU is a modified n-gram precision with a brevity penalty, defined in {{eq:bleu}}. The
modification is clipping: a hypothesis n-gram counts at most as many times as it appears in
the reference, so repeating a correct word does not raise the score.

@@eq bleu-precision
$$p_n = \frac{\sum_{C} \sum_{g \in n\text{-grams}(C)} \min\big(\mathrm{count}(g),\, \mathrm{count}_{\mathrm{ref}}(g)\big)}{\sum_{C} \sum_{g \in n\text{-grams}(C)} \mathrm{count}(g)}$$

BLEU is a word-level metric and it is the wrong primary metric for this language pair. A
model that produces the right stem with the wrong suffix scores zero on that word, and both
languages here are morphologically rich. The project reports BLEU because it is what the
literature reports, and reports chrF++ as primary.

### chrF and chrF++

chrF is an F-score over character n-grams:

@@eq chrf
$$\mathrm{chrF}\beta = (1 + \beta^{2}) \cdot \frac{\mathrm{chrP} \cdot \mathrm{chrR}}{\beta^{2} \cdot \mathrm{chrP} + \mathrm{chrR}}$$

with chrP the precision and chrR the recall of character n-grams, and $\beta = 2$ weighting
recall twice as heavily as precision. chrF++ adds word n-grams of order 2 to the character
n-grams.

A character metric degrades gracefully: a wrong suffix on a right stem loses some character
n-grams and keeps most. For Amharic and Afaan Oromoo that is the difference between a metric
that can rank two bad systems and one that cannot. Chapter 3 provides the external evidence:
a published evaluation of the same model family on this pair reports BLEU 4.53 with
chrF 40.29 in the same direction.

### The configuration trap

!! A trap this project fell into and documented :: sacreBLEU's `CHRF` class takes
`word_order` and **defaults it to 0**. A caller who instantiates `CHRF()` and calls the
result chrF++ is reporting chrF. The two differ by several points on this data. The project's
evaluation code sets `word_order=2` explicitly and asserts it, and every reported score
carries its signature so a reader can check which metric was actually computed.

### Signatures

Every score is reported with its sacreBLEU signature, which records the metric version, the
tokenizer, the smoothing method, the number of references and the effective order. Post
(2018) showed that scores without signatures are not comparable across papers, and this
project treats a signature as part of the number rather than as metadata.

Four signatures are recorded for the baseline measurement, covering chrF++, chrF, BLEU and
spBLEU with the `flores200` tokenizer.

## Floors: what a bad system scores

A metric value is uninterpretable without knowing what it would be for output that is not a
translation at all. The project measures four diagnostic controls on the same data.

@@fig controls | Diagnostic controls: what each metric reports for genuine references, for copying the source, for shuffled references, and for empty output. **MEASURED**, Round 05. The shuffled-reference bar is the random-pairing floor. | charts/round-05/diagnostic-controls.svg | 92%

@@tbl controls | Diagnostic controls, chrF++. **MEASURED**, Round 05. The two floors differ by a factor of three between directions, which is why a single "chrF++ above X is good" rule would be wrong here.
| Control | amh to gaz | gaz to amh |
|---|---:|---:|
| reference against itself | 100.0000 | 100.0000 |
| source copied to output | 0.8713 | 1.1819 |
| shuffled references (random pairing floor) | **16.3885** | **5.6655** |
| empty output | 0.0000 | 0.0000 |

The shuffled-reference floor is the important row. Pairing each source with a *random*
reference from the same set scores 16.39 chrF++ into Afaan Oromoo and 5.67 into Amharic,
because two random Afaan Oromoo sentences share more character n-grams with each other than
two random Amharic sentences do. Any score must be read against its own floor:

@@eq margin
$$\mathrm{margin} = \mathrm{score} - \mathrm{floor}_{\mathrm{direction}}$$

The source-copy control at under 1.2 in both directions establishes something else worth
checking explicitly: the model is not solving the task by copying its input, which is a real
failure mode for low-resource multilingual models and would otherwise be invisible behind a
mediocre score.

## The benchmark

FLORES-200, with splits used as published: `dev` 997 sentences, `devtest` 1,012, and the
hidden `test` of 992 which is not public. The project evaluates on **devtest** and uses `dev`
for development where a development set from the benchmark is wanted.

Two disclosures travel with every FLORES-200 score in this report.

**FLORES-200 is almost certainly inside the pretrained model's training data.** It is public
and predates the checkpoint. This inflates B0 and B1 equally, so the *paired difference*
between them remains interpretable while the absolute values do not support a claim about
unseen data.

**This project does not train on it, although its licence permits that.** FLORES-200 is
CC-BY-SA. The refusal is this project's own reservation policy, recorded as a methodological
decision rather than as a restriction imposed by its publisher.

## Alignment of examples

Scores are computed on examples aligned by identifier, so that a paired test compares two
systems on the same sentences. When a subset is used, the subset's content hash is recorded,
and Round 06 re-derived Round 05's two subset hashes (`6f57ad41d00c...` and
`7fa077bad68e...`) to establish that the baseline predictions reused in the comparison were
computed on byte-identical examples.

## PARTIAL results

A score computed on fewer rows than the full split is labelled PARTIAL, with the row count
and the percentage, everywhere it appears, including inside figures. The baseline covers 40
of 1,012 devtest rows, which is 3.95%.

This is not a formality. A PARTIAL score cannot be compared with a published full-split score
from another system, and the label is what prevents that comparison from happening by
accident three chapters later.

## Statistical comparison

### Paired bootstrap

Resample the aligned examples with replacement 1,000 times; for each resample compute both
systems' scores and their difference; report the 2.5th and 97.5th percentiles of the
difference distribution as a 95% confidence interval.

@@eq bootstrap
$$\mathrm{CI}_{95} = \left[ \Delta^{(25)}, \; \Delta^{(975)} \right], \qquad \Delta^{(b)} = \mathrm{score}_{B}\!\left(S^{(b)}\right) - \mathrm{score}_{A}\!\left(S^{(b)}\right)$$

### Pairing is by example identifier

Both procedures are positional: they pair the $i$-th output of each system with the $i$-th
reference, and a sentence paired with the wrong reference is indistinguishable, to the
arithmetic, from a worse translation. The pairing is therefore done before either runs, by
example identifier. The comparison uses only identifiers present in both systems' prediction
files and inside the registered benchmark view; identifiers in one file only are listed and
mark the run `PARTIAL`; and the run stops if the two alignments produce different references.
The Round 06 review found that the first of these rules had not held: a pair of files with
different identifiers ended the run in an error instead of a `PARTIAL` result. It did not
affect the registered comparison, whose two files held the same 40 identifiers.

### Approximate randomization

Under the null hypothesis that the two systems are equivalent, swapping one system's output
for the other's on any example changes nothing. Randomly swap each example's assignment, with
probability one half, recompute the difference, and count how often the shuffled difference
is at least as extreme as the observed one.

@@eq randomization
$$p \approx \frac{1 + \#\{ |\Delta^{(r)}| \geq |\Delta_{\mathrm{obs}}| \}}{1 + R}$$

### The decision rule, registered before measurement

**An improvement is claimed only if the 95% interval excludes zero.** No exceptions, no
"trending", no reporting of a point estimate as though the interval were not there.

### The limits of this test at this sample size

Both limits are properties of the sample, not of the systems, and both are stated next to
every result.

- Approximate randomization cannot produce a p-value below $1/(1+R)$. With $R = 1{,}000$
  trials that floor is about 0.001, and it is the one that binds: the $2^{-40}$ limit set by
  40 examples' distinct assignments applies only to an exact test that enumerates them all,
  which this one does not. On three examples the sample is the limit instead, $2^{-3}$.
- The paired bootstrap cannot resolve differences below roughly **half a chrF++ point** at
  this sample size. A measured difference of 0.24 is inside the noise by construction.

A project that reports a 0.24-point improvement from 40 examples as a result has not made a
measurement. Chapter 16 reports exactly that difference and claims nothing from it.

## Model selection

Selection uses the development set only, with a balanced rule across both directions and a
0.5-point tolerance, and the test set is never consulted. Chapter 16 contains the case that
justifies the rule: development and test disagreed in sign for one direction, and a selection
rule allowed to see the test set would have reported a direction that does not exist.

## Error analysis

Automated inspection classifies prediction errors into named classes: digit sequence changed,
phrase cycling, addition, omission and others. The classes are mechanical and the inspection
is a program.

**No output of this process is human evaluation.** Where this report describes an error
pattern, it says whether a machine or a person found it. Zero bilingual reviewers have
annotated anything in this project, 0 of 2 are recruited, and 40 blinded worksheet rows per
direction sit prepared with a separate key and a randomized presentation order.
