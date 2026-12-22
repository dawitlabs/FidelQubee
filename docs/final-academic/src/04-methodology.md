# Complete Methodology

This chapter states the method end to end, so that the chapters which follow can go deep on
one component each without re-establishing the context. Section 4.1 gives the shape, Sections
4.2 to 4.9 give the parts, and Section 4.11 states precisely what changes and what does not
change as the programme scales from sixteen thousand pairs to two million.

@@fig methodology-overview | The method as a whole, with the chapter that details each component. Two elements sit outside the flow deliberately: the benchmark reservation, which happens before acquisition and feeds only measurement, and the governance gate, which stands between data and training and refuses rather than filters. **CONCEPTUAL.** | methodology-overview.dot | 100%

## Six principles, and what each one costs

The method is built on six commitments. Each is stated with what it buys and what it costs,
because a methodology section that lists only benefits is marketing.

**1. Every number carries its command.** No quantity enters a document unless the command,
script or artifact that produced it is named next to it. *Buys:* a reader can re-derive any
claim, and the project can detect its own drift. *Costs:* roughly a third more time per
round, and several results that could have been stated confidently are instead stated as
partial.

**2. Measured and estimated are never mixed.** Labels are mandatory and are carried inside
figures, not only in captions, so a figure separated from its text still declares its status.
*Buys:* no planning number can be mistaken for a result. *Costs:* figures are busier.

**3. Experiments are registered before they run.** The configuration, the metric, the
selection rule and the success criterion are content-hashed and written down first.
*Buys:* the selection rule cannot be adjusted after seeing the test score. Chapter 16
contains the first case where this prohibition had something real to prevent: the development
set and the test set disagreed in sign for one direction, and a post-hoc selection would have
reported an improvement that does not exist. *Costs:* experiments cannot be opportunistically
redesigned mid-round.

**4. Benchmarks are protected by deduplication, not by assumption.** FLORES-200 and the
official TICO-19 test split are reserved at stage 0, before any acquisition, and a hard gate
at stage 13 fails the build if a reserved sentence appears in a training split.
*Buys:* a contamination claim that is checkable. *Costs:* the pipeline fails loudly and often
during development.

**5. Permission is resolved per source and per purpose, and refusals are recorded
separately.** A source may be usable for study and not for training. *Buys:* the project can
state exactly what it is entitled to use. *Costs:* 13,421 of 14,455 acquired records are
unavailable to the trainer, which is the single largest constraint on the project's results.

**6. Nothing is deleted.** Filters set flags; stage 10 decides dispositions; quarantined and
excluded records are written to disk with their reasons. *Buys:* every filtering decision is
auditable and reversible. *Costs:* disk, and a corpus directory that is larger than the
corpus.

## The corpus pipeline

@@fig corpus-pipeline | The fifteen stages of `pipeline/02_clean/build_corpus.py`, in the order the code executes them. Two orderings differ from the Round 01 plan and both matter: normalization runs before language identification, so every later stage compares normalized text; and a leakage-resolution stage runs after splitting, because one class of leak is only visible once splits exist. **MEASURED structure**, read from the implementation. | corpus-pipeline.dot | 60%

@@tbl pipeline-stages | The fifteen stages and what each one guarantees. The guarantee column is what the stage asserts, not what it hopes.
| # | Stage | Guarantee |
|---|---|---|
| 0 | Reserve benchmarks | No benchmark record is visible to any later stage as training data |
| 1 | Acquire | Raw bytes are immutable and checksummed; a partial acquisition exits non-zero |
| 2 | Load and validate schema | Every record has both sides, a source id and a document id |
| 3 | Normalize | Transformations are recorded as edit counts per rule, per language |
| 4 | Language identification | Both sides are identified independently, with a calibrated confidence |
| 5 | Quality filters | 14 flags, each with a count; structure, content, PII, digits, LID |
| 6 | Exact deduplication | Duplicates are removed on raw AND normalized keys |
| 7 | Near deduplication | Shingle Jaccard within blocks, so near-copies do not inflate counts |
| 8 | Benchmark decontamination | Single sentences matching a reserved benchmark sentence are flagged |
| 9 | Reverse-direction leakage | A pair is caught even if its sides are swapped, by direction-agnostic keys |
| 10 | Partition on flags | Each record gets exactly one disposition: clean, quarantined or excluded |
| 11 | Deterministic split | The split is a function of the SHA-256 of the document id, not of a random seed |
| 12 | Held-out sentence collisions | When a sentence appears in both train and a held-out split, the training copy is demoted |
| 13 | Leakage gate | A hard failure, not a report line |
| 14 | Validate, write, report | The written corpus matches the schema and the counts reconcile |

Three of these deserve emphasis because they are where naive pipelines leak.

**Stage 11 splits on a hash of the document identifier, not on a shuffled index.** Splitting
at sentence level lets two sentences from the same document land on opposite sides of the
train/test boundary, and documents repeat phrasing. Hashing the document identifier makes the
split deterministic, reproducible without storing an index, and stable when the corpus grows:
adding a new source does not reshuffle the existing one.

**Stage 9 catches reversed pairs.** A bidirectional corpus contains each pair twice by
construction at training time. A decontamination check that compares ordered pairs would miss
a test pair that appears in training with its sides swapped. The keys are direction-agnostic.

**Stage 13 fails the build.** The difference between a gate and a report is whether anyone
can ignore it.

## Web acquisition is a separate, disconnected path

Scraped material never reaches `data/processed/` directly. The web path fetches `robots.txt`
and **fails closed** if it is unreachable, applies the declared crawl delay with a floor,
bounds its sitemap discovery by request count, extracts titles and paragraphs, and runs a
parallelism assessment whose result has so far always been `parallel = False`. Its output
lands in `data/interim/scraped/` as candidates. Chapter 5 reports the measured outcome of the
one discovery campaign that has run, which is zero usable parallel pairs from 107 requests.

## Experimental registration and content addressing

Every experiment is registered before it runs. A registration contains the base model and its
revision, the data manifest and its content hash, the hyperparameters, the metric
configuration, the selection rule and the success criterion. The registration is itself
content-hashed, and the hash appears in the round report.

@@tbl registration | Registered experiment hashes, as recorded across rounds. A hash that re-derives from source in a later round is evidence that the data and configuration did not drift. Source: `docs/methodology/experiment-registration.md`.
| Artifact | Content hash prefix | What it fixes |
|---|---|---|
| Training manifest | `4519e101...` | Which sentences the trainer is permitted to read |
| Authorized corpus | `efe24094...` | The authorized training corpus of Round 04 |
| Devtest comparison subset, amh to gaz | `6f57ad41d00c...` | The exact 40 examples compared |
| Devtest comparison subset, gaz to amh | `7fa077bad68e...` | The exact 40 examples compared |
| Corpus release | `dde7e1df3c47...` | The `fidelqubee-corpus-v1-rc1` release |

The purpose of content addressing is narrow and worth stating exactly: it does not make
results correct, it makes two results comparable. When Round 06 re-derived the Round 05
subset hashes and got the same values, that established that the baseline predictions reused
in the comparison were computed on byte-identical examples, which is a precondition for a
paired test and is usually assumed rather than checked.

## The governance gate

Training data passes through `assert_authorized(sentences, manifest, purpose=...)` before any
artifact is written. The function raises `UnauthorizedTrainingDataError`, naming the count,
the manifest's content hash and the purpose. Three refusal reasons are recorded separately
and never collapsed, because collapsing them would make lifting one look like clearance:

- `PERMISSION_UNRESOLVED` — no statement in the source's terms addresses model training. The
  honest state for nine of the twelve registered datasets.
- `RESERVED_BENCHMARK` — FLORES-200, whose licence *permits* training. The refusal is this
  project's own policy, because a benchmark trained on is not a benchmark. Recording this as
  a licence restriction would misattribute a methodological decision to its publisher.
- `HELD_OUT_SPLIT` — validation and test records from an otherwise authorized dataset.

A record may carry more than one reason, and the implementation collects all of them rather
than returning the first. This is the reason {{fig:refusal-reasons}} is labelled as
dispositions rather than as a partition.

The gate is verified by mutation rather than by inspection: a single unauthorized sentence
added to eight authorized ones is caught, and a single FLORES-200 sentence added to eight
authorized ones is caught. The project records what that verification does *not* establish:
both mutations are caught by the same mechanism, because the sentence is not in the manifest,
so they are not two independent protections. That is adequate while the manifest is the only
route to training text, and it would stop being adequate the moment a second route existed.

## Model adaptation

The method is parameter-efficient adaptation of a pretrained multilingual checkpoint, by
LoRA, on the attention projections, with the base model frozen. Chapter 11 justifies the
choice of checkpoint, Chapter 12 the architecture, Chapter 13 the training procedure. The
method in one line: freeze 615,073,792 parameters, train 1,179,648, and evaluate whether the
difference is larger than the noise.

The alternative methods were considered and rejected with reasons that are recorded rather
than implied: training from scratch is not viable below a million parallel words; full
fine-tuning needs roughly fourteen bytes per parameter of optimizer state, about 8.6 GB,
against 15.5 GiB of system RAM shared with a desktop; and prompt-based adaptation does not
apply to an encoder-decoder translation model of this size.

## Evaluation

The primary metric is chrF++ with `word_order=2`, the secondary metrics are chrF, BLEU and
spBLEU with the FLORES-200 tokenizer, and every score is reported with its sacreBLEU
signature. Evaluation is on FLORES-200 devtest, which is reserved and never trained on.
Scores are computed on identifier-aligned examples so that a paired test is valid, and a
score computed on a subset of the benchmark is labelled PARTIAL with the subset size and its
content hash.

Chapter 15 gives the full protocol including the random-output floors, which are the scores a
system achieves by emitting unrelated text. A metric without a floor is uninterpretable at
low quality: chrF++ 22.73 means something different when the floor is 5.67 than when it is
16.39, and both floors are measured in this project.

## Statistical comparison

Two systems are compared by paired bootstrap resampling with 1,000 resamples for the
confidence interval, and by approximate randomization for the p-value. The unit of
resampling is the example, and the examples are aligned by identifier, so each resample
compares the two systems on the same sentences.

The decision rule is registered and absolute: **an improvement is claimed only if the 95%
interval excludes zero.** Chapter 16 applies this rule to six comparisons and claims nothing.

The method also records its own limits. With 40 examples per direction, approximate
randomization cannot produce a p-value below $2^{-40}$, and the paired bootstrap cannot
resolve differences smaller than roughly half a chrF++ point. Both limits are properties of
the sample size, not of the systems, and the report states them next to the results.

## The round-based execution model

Work proceeds in rounds. A round has a stated objective, a branch, a report and a
classification. The classification is assigned against the objective, not against the effort.

@@tbl rounds | The six closed rounds, their objective and their classification. **MEASURED** from the round reports in `docs/rounds/`.
| Round | Objective | Classification |
|---|---|---|
| 01 | Literature, linguistics and project foundations | Closed, with a later correction: a wrongly claimed absence of prior work |
| 02 | Dataset registry, licensing, acquisition | Closed |
| 03 | Corpus construction, quality, web discovery | Conditional pass |
| 04 | Tokenizer study and vocabulary engineering | Closed; the vocabulary objective was blocked and recorded as blocked |
| 05 | Baseline measurement and inference path | Closed; baseline is partial by compute |
| 06 | Model fine-tuning and controlled adaptation | **Partial**; the result is negative and a library defect was found |

Two classifications in this table are failures, and they are written as failures. The
practice that makes this possible is that a round's classification is decided against the
objective it registered at its start.

## What changes as the programme scales, and what does not

This is the section that makes the million-scale claim concrete.

@@tbl scale-invariance | What the methodology changes and what it holds fixed across the data stages. The right column is the reason the ladder is a ladder rather than seven separate projects.
| Component | Changes with scale | Held fixed |
|---|---|---|
| Acquisition | New sources, new routes, mining and synthesis enter at S3 and above | Every source is registered with its licence before a byte is read |
| Pipeline | Near-deduplication blocking must become sub-quadratic above ~250K | The fifteen stages, their order, and the hard gate at stage 13 |
| Splits | Absolute dev and test sizes grow until they are capped | The 90/5/5 rule and the document-hash split function |
| Benchmarks | None | FLORES-200 devtest reserved; never trained on at any stage |
| Tokenizer | A custom vocabulary becomes trainable above ~10,000 sentence sides per language | The pretrained vocabulary remains the default until measurement says otherwise |
| Model | Full fine-tuning becomes defensible above S4 given a GPU | The frozen-base, measured-difference discipline |
| Training | Steps, epochs and batch size scale with the data | The registration-before-run rule and the loss-accounting gate |
| Evaluation | The full 1,012-row devtest replaces the 40-row subset | The metrics, their signatures, and the interval-excludes-zero rule |
| Governance | More sources means more permission resolution | A record with unresolved permission is never trained on |

The one-sentence version: **the data changes, the discipline does not.**

## Threats to validity, and the handling of each

@@tbl threats | Registered threats to validity. The handling column states what is actually done, including where the handling is "recorded and not mitigated".
| Threat | Why it is credible here | Handling |
|---|---|---|
| Benchmark contamination of the pretrained model | FLORES-200 is public and predates the checkpoint | Recorded, not mitigable. Affects B0 and B1 equally, so the *paired difference* remains interpretable |
| Benchmark contamination of this project's corpus | Mined sources overlap public benchmarks | Mitigated: stages 8, 9, 12 and the hard gate at 13 |
| Domain mismatch between train and test | Training data is health and encyclopaedic; devtest is general | Measured and reported per split in Chapter 6, not assumed away |
| Single seed | Variance across seeds was never measured | Recorded as a limitation; it is why a one-point difference could not be attributed to adaptation even had one appeared |
| Subset evaluation | 40 of 1,012 devtest rows | Labelled PARTIAL everywhere, with the subset hash |
| Metric blindness | chrF++ cannot see a dropped imperative mood | Recorded with a concrete observed example in Chapter 16, as a hypothesis for a human reviewer |
| No human evaluation | Zero reviewers recruited | Stated in every chapter that reports quality. Worksheets exist; annotations do not |
| Dialect coverage | `gaz_Latn` is West Central Oromo | Recorded as unsettled; requires native-speaker judgement |
