# Dataset Construction and Scaling

Chapter 5 was about getting records. This chapter is about turning records into a dataset
that can be trained on and measured against, and about what has to change as that dataset
grows from sixteen thousand pairs to two million.

## The unit of data

The unit is a **record**: one Amharic sentence, one Afaan Oromoo sentence, a source
identifier, a document identifier, and a growing set of flags. The document identifier is
load-bearing, because the split in stage 11 is a function of its hash; a record without one
cannot be split safely and the schema validation at stage 2 rejects it.

Normalization does not replace the raw text. Both forms are carried, because every later
stage needs to compare normalized text while every audit needs the original. This is the
concrete form of the project rule that raw text is preserved and normalization is an
auditable transformation over it.

## The fourteen quality flags

Flags are set, never acted on immediately. Stage 10 is the only place a record's disposition
is decided. This separation is what makes the filter yields a reportable result rather than
an invisible side effect.

@@tbl flags | The fourteen quality flags, their measured occurrence over 223,434 records, and their disposition. **MEASURED**: `docs/methodology/data-quality.md`. A record can carry several flags; the counts do not partition the corpus.
| Flag | Records flagged | Disposition |
|---|---:|---|
| `machine_translated_source` | 208,906 | exclude |
| `exact_duplicate` | 64,725 | exclude |
| `near_duplicate` | 5,602 | quarantine |
| `lid_mismatch_am` | 5,191 | quarantine |
| `lid_mismatch_om` | 2,921 | quarantine |
| `lid_low_confidence` | 1,043 | quarantine |
| `length_ratio` | 452 | quarantine |
| `digit_mismatch` | 178 | quarantine |
| `wrong_script_am` | 55 | quarantine |
| `encoding_corruption` | 11 | quarantine |
| `url_or_boilerplate` | 7 | quarantine |
| `markup` | 5 | quarantine |
| `benchmark_overlap` | 2 | exclude |
| `too_long` | 1 | quarantine |

Two flags deserve separate comment because they found things nobody was looking for.

**`digit_mismatch` found a defect in a source corpus.** The rule compares the digit sequences
on the two sides of a pair. It fired on 68 of 3,521 records in `aau_jw_daily` and on 0 in
`aau_jw_bible`, which is a systematic numeral-stripping defect on the Oromo side of one
dataset and not the other, consistent with that repository's own action log. A rule designed
to catch sloppy alignment found a reproducible preprocessing bug in published data.

**`encoding_corruption` found text that was passing as clean.** Thirteen occurrences across
223,434 records, all in TICO-19: four mojibake sequences and eight or nine Python `bytes`
representation leaks, where a literal `b'Coronaviruses` had been written into a published
corpus. Before the rule existed these records were clean.

The threshold on `wrong_script_am` is the project's one measured threshold change: at 0.80 it
was largely false-positive, at 0.50 it is acceptable. The change is recorded with the
evidence rather than described as tuning.

## Deduplication at three levels

**Exact duplication** is checked on both the raw key and the normalized key. Checking only
the normalized key would merge records that differ in ways the project deliberately
preserves; checking only the raw key would miss duplicates that differ by an invisible
character. 64,725 records were excluded as exact duplicates.

**Near duplication** uses shingle Jaccard similarity within blocks, so that pairs differing
by a word or two do not inflate the corpus. 5,602 records were quarantined.

**Reverse-direction leakage** is checked with direction-agnostic keys, because a
bidirectional corpus contains each pair in both orders at training time, and an ordered-pair
check would miss a test pair that appears in training with its sides swapped.

## Benchmark decontamination and the hard gate

Benchmarks are reserved at stage 0, before acquisition. Decontamination then runs at three
places: stage 8 compares single sentences in both languages against the reserved sets,
stage 9 catches reversed pairs, and stage 12 resolves collisions that only become visible
once splits exist, by demoting the training copy rather than deleting the held-out one.

Stage 13 is a gate, not a report. If any reserved sentence survives into a training split,
the build fails. Only 2 records were ever flagged `benchmark_overlap`, which is a small
number that means something only because the check is enforced: an unenforced check that
reports 2 and an enforced check that reports 2 are different claims.

## The split protocol

The split is deterministic: a record's split is a function of the SHA-256 of its document
identifier. This has three properties the project depends on. It reproduces without storing
an index. It is stable under growth, so adding a source does not reshuffle the existing
corpus. And it keeps all sentences of one document on one side of the boundary, which a
sentence-level shuffle would not.

The **planned** rule for every stage of the ladder is 90/5/5.

@@tbl split-plan | The planned split arithmetic at each data stage. **PLANNING CALCULATION**, by the 90/5/5 rule, with directional examples at two per pair and optimizer steps at an effective batch of 16. Only S1 is acquired.
| Stage | Pairs | Train | Dev | Test | Directional train examples | Optimizer steps per epoch |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 16,000 | 14,400 | 800 | 800 | 28,800 | 1,800 |
| S2 | 50,000 | 45,000 | 2,500 | 2,500 | 90,000 | 5,625 |
| S3 | 100,000 | 90,000 | 5,000 | 5,000 | 180,000 | 11,250 |
| S4 | 250,000 | 225,000 | 12,500 | 12,500 | 450,000 | 28,125 |
| S5 | 500,000 | 450,000 | 25,000 | 25,000 | 900,000 | 56,250 |
| S6 | 1,000,000 | 900,000 | 50,000 | 50,000 | 1,800,000 | 112,500 |
| S7 | 2,000,000 | 1,800,000 | 100,000 | 100,000 | 3,600,000 | 225,000 |

The **measured** split of the acquired corpus is not 90/5/5, and the reason is a deliberate
methodological choice rather than a failure to apply the rule.

@@tbl split-measured | The measured split of the 14,236-record Round 03 corpus. **MEASURED**. The proportions differ from the 90/5/5 plan because official splits are honoured: TICO-19's official test split is 2,166 records and is reserved as test regardless of what the ratio rule would prefer.
| Split | Records | Share |
|---|---:|---:|
| train | 10,932 | 76.79% |
| validation | 569 | 4.00% |
| test | 2,735 | 19.21% |
| **total** | **14,236** | |

Honouring a source's official split beats applying a ratio, because a published test split is
the only thing that makes a score comparable with anyone else's. The consequence is a test
set larger than the rule would choose and a corpus whose splits differ in domain, which the
next section measures rather than hides.

At the larger stages the two rules stop competing, because the official splits of the sources
become a small fraction of the corpus. The 90/5/5 plan also acquires a cap: beyond S5 a test
set of 25,000 sentences is far more than is needed to separate systems, and the marginal
sentence is better spent on training. The registered rule from S5 upward is therefore 5% or
25,000, whichever is smaller, with the remainder going to train.

## Domain composition, per split

A single corpus-level domain figure would have hidden the problem entirely.

@@fig domain-composition | Domain composition of each split of the Round 03 corpus. **MEASURED**, Round 03 chart, regenerated from `artifacts/round03`. The training split is 92.51% religious and the test split is 79.09% public health: the model is trained on one domain and tested largely on another. | charts/round-03/domain-composition-by-split.svg | 92%

@@tbl domain-split | Domain composition by split. **MEASURED**: `docs/charts/round-03/statistics.json`. The train and test rows are the project's largest single threat to the interpretability of its own scores.
| Split | Records | Religious | Religious % | Public health | Public health % |
|---|---:|---:|---:|---:|---:|
| train | 10,932 | 10,113 | 92.51% | 819 | 7.49% |
| validation | 569 | 566 | 99.47% | 3 | 0.53% |
| test | 2,735 | 572 | 20.91% | 2,163 | 79.09% |
| corpus | 14,236 | 11,251 | 79.03% | 2,985 | 20.97% |

The validation split is 99.47% religious and the test split is 79.09% public health. A model
selected on that validation split is selected on a domain that barely appears in the test
split. This is not a tuning problem; it is a property of a corpus assembled from two sources
with different official splits, and the only honest response is to report it and to treat a
validation-to-test disagreement as expected rather than as surprising. Chapter 16 records
exactly such a disagreement.

## Corpus variants

Four variants were constructed and measured, so that the choice of training corpus is an
experiment rather than a default.

@@fig corpus-variants | The four corpus variants, by unique training pairs and by effective training exposure. **MEASURED**, Round 03. Variant B increases exposure to the minority domain by oversampling without adding unique data; the distinction between unique pairs and effective exposure is the point of the figure. | charts/round-03/corpus-variants.svg | 92%

@@tbl variants | The four corpus variants. **MEASURED**. "Effective exposure" counts how many training examples the model sees per epoch after any oversampling, which is not the same as unique data.
| Variant | Unique train pairs | Effective exposure | Religious share of text | Religious share of exposure | Viable |
|---|---:|---:|---:|---:|---|
| A natural | 10,932 | 10,932 | 92.51% | 92.51% | yes |
| B domain-balanced | 10,932 | 16,230 | 92.51% | 62.31% | yes |
| C high-confidence | 10,634 | 10,634 | 92.43% | 92.43% | yes |
| D non-religious | 819 | 819 | 0.00% | 0.00% | **no** |

Variant D is the clearest statement of the project's position. Removing religious text
entirely leaves 819 pairs, which is not a trainable corpus, and the variant is recorded as
not viable rather than quietly dropped. Variant B is the compromise the project would adopt
at S1 scale: it does not add unique data, it changes how often the model sees what exists,
and the table says so in two columns so that nobody can read 16,230 as an acquisition.

## Content-addressed releases

A corpus release is a set of files plus a content hash over their ordered contents. The
Round 03 release is `fidelqubee-corpus-v1-rc1` with hash `dde7e1df3c47...`. The hash is what
makes a later claim checkable: when a subsequent round re-derives it and gets the same value,
the corpus has not drifted, and when it does not, something changed that must be explained
before any comparison across rounds is valid.

## What breaks as the pipeline scales

Four components have a known breaking point, and naming them is part of what makes the
million-scale claim a plan rather than an aspiration.

**Near-deduplication is the first thing to break.** Pairwise shingle comparison is quadratic.
It is blocked today, which keeps it tractable at 14,000 records, but blocking by a coarse key
degrades as the corpus grows and the blocks fill. Above roughly 250,000 pairs the
implementation must move to minhash with locality-sensitive hashing. This is a known
substitution with a known cost, and it changes a constant, not the method.

**Memory in the load stage.** The current implementation reads the corpus into memory. At S4
and above it must stream, which the record schema already permits because no stage except
deduplication needs more than one record at a time.

**Language identification throughput.** The character n-gram Naive Bayes classifier is cheap
per record, so this scales linearly and is not expected to break; it is listed because the
mined data arriving at S2 and S3 is exactly the data that most needs it, and a slow
classifier would create pressure to skip it. The project's position is that the stage is
mandatory at every scale.

**Human spot-checking does not scale at all.** A native speaker can check a sample, never a
corpus. At S1 the right sample is a few hundred pairs; at S6 it is still a few hundred pairs,
which means the proportion checked falls by three orders of magnitude while the risk of
unseen contamination rises. The honest consequence is that quality claims about a large mined
corpus will always rest on a sample, and the project records sample sizes rather than
implying coverage.

## The scaling table, with its arithmetic exposed

{{fig:stage-ladder}} in Chapter 1 shows the ladder graphically. The arithmetic behind it is
given in {{tbl:split-plan}} above, and the training cost that arithmetic implies is derived
in Chapter 13 from a measured step time rather than from a guess. Three invariants hold at
every rung and are the reason this is one programme rather than seven:

1. FLORES-200 devtest is reserved at every stage and trained on at no stage.
2. The split function is the same hash of the same document identifier at every stage, so a
   record that was in test at S1 is in test at S7.
3. The governance gate runs at every stage, and a record with unresolved permission is
   refused at S7 exactly as it is refused at S1.
