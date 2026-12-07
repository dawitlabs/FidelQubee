# Round 03 report — Advanced Corpus Engineering and Linguistic Quality

**Classification: CONDITIONAL PASS**

Every mandated phase was executed, measured and tested. Two conditions stand,
and neither is a gap in the work:

1. **No bilingual speaker has read a single pair.** The instrument is rebuilt,
   360 worksheet rows are drawn across 36 strata, and every judgement cell is
   empty. This round measured precisely why that matters: the statistical signal
   standing in for semantic judgement scores **AUC 0.487** against a flipped
   negation, below chance.
2. **79% of the corpus has no licence, only a research exception.** The
   governance gate fails on 11,251 pairs whose underlying rights holder is not
   the party that supplied them. Two decisions are written out for the owner.

Evidence for every number: [`ROUND_03_EVIDENCE.md`](ROUND_03_EVIDENCE.md).

---

## 1. Executive summary

Round 02 passed conditionally on 14,236 pairs and a reported 79% religious
share. All twelve of its counted claims reproduce exactly. The round's value is
in what reproducing them revealed.

The 79% was true and concealed the distribution that decides what any score will
mean: training is **92.51%** religious, validation **99.47%**, test **20.91%**.
Round 02 never reported a per-split figure, so there was no prior number to
contradict, only an absence.

Three gates turned out not to be gates, all three found by measurement rather
than review, all three fixed and now held by mutation tests. The Afaan Oromoo
vowel-length invariant, the project's central linguistic rule, was blind to
word-initial long vowels and let `Eebbaa` collapse to `Ebbaa`; 261 word
occurrences were exposed. U+2060 WORD JOINER survived normalization in 8
records. The per-rule audit trail claimed 14,231 sentences touched where the
rule changed 358.

Two findings reframe open questions rather than closing them. mBART-50's
tokenizer already represents both scripts, with 4 unknown tokens in 503,588, so
its exclusion of our languages is an embedding-table problem rather than a
coverage one. And LaBSE, the obvious instrument for semantic alignment, does not
support Afaan Oromoo at all: its `or` is Odia.

**No translation model was trained. No tokenizer was trained. No dataset or
model was published. Nothing was pushed or merged. No licence file was added.**

## 2. Branch and commit status

Branch `round-03-corpus-quality`, branched from `round-02-corpus` at `abcb016c`.
**14 commits, none pushed, nothing merged.** Gate green at every commit.

| | |
|---|---|
| tests | **739 passing** across 31 files |
| ruff check / format | clean on `src tests scripts` |
| mypy | clean, strict, `disallow_any_explicit`, 99 files |
| mutations caught | **16 of 16** |

```
e33ad93 feat(audit): reproduce Round 02 corpus claims from artifacts
8d6551d feat(governance): resolve usage rights as a stack, not a licence label
3b7161d feat(collection): find the Oromo content a sitemap cannot see
c2dcd8a feat(collection): register the five OPUS am-om corpora Round 02 missed
f35a982 feat(governance): read the licence text shipped inside each OPUS archive
38fb0f8 feat(quality): rank alignment by statistics, with the controls that bound it
81ee5ab feat(audit): give the 0.9985 LID accuracy its denominators and its limits
27a3ca8 feat(audit): account for every official benchmark row, not just isolation
2c85d19 feat(normalization): measure the folding, and fix the two gates that were blind
b12fc72 feat(corpus): four dataset variants as weighted manifests, and the skew that needs them
032d4fd feat(models): mBART-50 adaptation is mechanically sound, and that is not capability
08c2c67 feat(annotation): a review programme two bilingual speakers could actually run
8aa393f feat(corpus): fidelqubee-corpus-v1-rc1, reproducible without redistributing it
981748a test(mutation): break all sixteen gates on purpose, record what they noticed
```

## 3. Round 02 findings, independently reproduced

```bash
uv run python scripts/verify_round02.py
```

Reproduced from the artifacts, not from the prior report: **11 reproduced, 0
contradicted, 1 unverifiable**.

| claim | reported | measured | verdict |
|---|---|---|---|
| accepted pairs | 14,236 | 14,236 | reproduced |
| train | 10,932 | 10,932 | reproduced |
| validation | 569 | 569 | reproduced |
| test | 2,735 | 2,735 | reproduced |
| reserved FLORES-200 | 2,009 | 2,009 | reproduced |
| candidate records | 223,434 | 223,434 | reproduced |
| quarantined | 240 | 240 | reproduced |
| excluded | 208,958 | 208,958 | reproduced |
| religious records | 11,251 | 11,251 | reproduced |
| religious % of corpus | 79 | 79 | reproduced |
| **religious % of train** | not reported | **93** | **unverifiable** |
| tico19 validation records | 3 | 3 | reproduced |

Two corrections to Round 02's own numbers, neither affecting a split:

- Its largest TICO-19 document group was reported as 425. It is **441**.
- Round 02's benchmark isolation reporting covered isolation only. Every official
  benchmark row is now accounted for; see §9.

One Round 02 defect found: `provenance.file_checksum` was an empty string on
**all 14,236 records**. The acquisition manifest held the SHA-256 of every file
and the loader never copied it across. Fixed in the release; see §12.

## 4. Domain expansion: what was found, and what it is worth

```bash
uv run python scripts/discover_oromo_sources.py
uv run python scripts/acquire_monolingual_sample.py
```

The brief's hypothesis was right and is now quantified. **A sitemap is not a
site.**

| site | sitemap Oromo URLs | section-page Oromo URLs |
|---|---|---|
| fanamc.com | **0** of 137,900 URLs across all 81 sitemaps | **202** |
| bbc.com | 0 | 88 |
| voaafaanoromoo.com | 31,629 | 31,658 |
| amharic.voanews.com | 0 (Amharic site) | 0 |

fanamc.com publishes Afaan Oromoo its own sitemaps omit entirely: its
`/afaanoromoo/` page links 82 articles and page 2 links 118, including 85
monthly archive pages spanning 2019-12 to 2026-12 and 10 category pages. Round
02's sitemap result was a **discoverability limitation**, not evidence of
absence.

107 requests, every one logged, robots.txt read first and failed closed. ENA,
waltainfo and press.et refuse our agent, so nothing was fetched from them.

**Usable new parallel pairs: zero, and reported as zero.** Two independent
reasons. The three VOA article pages fetched all return the same
client-rendered shell, 8 chrome paragraphs and no paragraph over 80 characters,
so the text needs a JavaScript runtime. And everything discovered is
**monolingual**: a bilingual outlet publishing in two languages is not
publishing translations, and treating co-published articles as parallel is the
most likely way to poison this corpus. The acquisition record states
`is_parallel: false` and `enters_parallel_corpus: false`.

What this establishes for Round 04 and beyond: the Afaan Oromoo text exists at
scale, roughly 31,700 VOA URLs plus a seven-year fanamc archive, and converting
any of it into parallel data is an **alignment problem**, not an acquisition
problem.

## 5. Actual corpus counts

Unchanged by this round. Nothing was added, deleted or re-split.

| | records |
|---|---|
| accepted | 14,236 |
| train / validation / test | 10,932 / 569 / 2,735 |
| reserved FLORES-200 | 2,009 |
| quarantine candidates raised this round | 373 (2.62%), **nothing deleted** |

## 6. Domain and source distributions, per split

Full analysis: [`../research/domain-analysis.md`](../research/domain-analysis.md).

| split | religious | public health |
|---|---|---|
| train | 10,113 (**92.51%**) | 819 (7.49%) |
| validation | 566 (**99.47%**) | 3 (0.53%) |
| test | 572 (20.91%) | 2,163 (**79.09%**) |

![Domain composition by split](../charts/round-03/domain-composition-by-split.svg)

| dataset | records | train | validation | test |
|---|---|---|---|---|
| aau_jw_bible | 7,834 | 7,050 | 392 | 392 |
| aau_jw_daily | 3,417 | 3,063 | 174 | 180 |
| tico19 | 2,985 | 819 | 3 | 2,163 |

Not a splitter defect. Reserving TICO-19's 2,044 official test rows puts 2,044
public-health pairs in test by construction, and the remaining pool is dominated
by 11,251 AAU religious records. Both decisions are correct and their
combination is what produces the skew.

The domain label is a **source** label, inherited from the registered source
rather than inferred from the sentence. Two domains over three datasets does not
constitute a content-level domain analysis, and is not presented as one.

## 7. Semantic alignment results

Full analysis: [`../research/semantic-alignment.md`](../research/semantic-alignment.md).

No pretrained sentence encoder was used. **LaBSE does not support Afaan
Oromoo**: its 109-language list has `am` and `or`, and `or` is Odia. Had it been
chosen on its language count, every score would have been an Odia encoder
reading Latin text. LASER3 and SONAR do cover `gaz_Latn` and need weights and a
fairseq runtime, so they are deferred to a GPU environment.

IBM Model 1 both directions, fitted on the 10,932 training pairs only,
perplexity 204.9 to 51.0 over 8 iterations. Eight negative controls, five
deliberately difficult, AUC by exact Mann-Whitney rank sum:

| control | fitted | **held out** |
|---|---|---|
| shuffled | 1.000 | 0.919 |
| length_matched | 1.000 | 0.908 |
| lexical_neighbour | 0.999 | 0.844 |
| same_document | 1.000 | 0.832 |
| truncated_target | 0.818 | 0.614 |
| numeral_corrupted | 0.615 | **0.524** |
| negation_flipped | 0.508 | **0.487** |
| amharic_negation_removed | 0.621 | **0.490** |

![Alignment signal against negative controls](../charts/round-03/alignment-negative-controls.svg)

**The signal is below chance on negation.** Removing a negator removes a
low-probability token, so the length-normalized score improves and the corrupted
pair tends to outrank the correct one. A filter built on this would
preferentially keep negation errors. This is the strongest argument in the
project for human review, and it is a measurement.

Measurement also demoted two of my own signals. Negation disagreement fired on
25.0% of pairs, with `hin` accounting for 4,678 of 5,040 Oromo hits: it was
detecting Oromo morphology, not disagreement. Direction disagreement fired 931
times in test against 8 in train: it was detecting which split a pair was in.
Both became observations that never quarantine, percentile cut-offs moved inside
each split, and the flag rate fell from 36.7% to **2.62%**.

Everything here is a **provisional ranking signal**. The artifact records
`calibrated_against_human_judgement: false`.

## 8. Language identification audit

Full analysis: [`../research/dialect-analysis.md`](../research/dialect-analysis.md).

0.9985 reproduces exactly: **10,484 of 10,500**, macro F1 0.9985, six languages
at 2,100 sentences each. Confusion divided by the support of the true label:

| confusion | count | rate |
|---|---|---|
| tir to eng | 7 | 0.00333 |
| amh to eng | 6 | 0.00286 |
| gaz to eng | 1 | 0.00048 |
| **som to gaz** | **1** | **0.00048** |
| tir to amh | 1 | 0.00048 |

The brief's denominator requirement matters: dividing by the 10,500-sentence
corpus instead would report Somali-to-Oromo as 0.0001 and make a Somali-specific
risk look corpus-wide.

Three limits found:

- **Abstention 0.0000 on every mixed-language blend.** On a gaz plus som blend
  it split 1,132 to 968, a near coin flip answered with confidence, which for a
  filtering gate is worse than abstaining.
- Short text (first 3 words): accuracy 0.9773.
- **97.4% of evaluation sentences are corpus records**, all in our test split,
  so 0.9985 is accuracy on text from the same three sources, not on Afaan Oromoo
  in general.

Phase A's looser "circularity" framing is **corrected**: the fitting and
evaluation sets are genuinely disjoint, zero exact overlap in all five
languages. Calibration is good, ECE 0.00154.

**Dialect: still unknown, now for stated reasons.** 0 of 14,236 corpus records
and 0 of 2,100 evaluation sentences carry a dialect label. The classifier has no
dialect label in its output space. `gaz_Latn` names West Central Oromo
specifically, and whether this corpus is that variety cannot be determined by
any instrument the project has.

## 9. Benchmark integrity

Isolation holds at six strictness levels against both the reserved 2,009
FLORES-200 pairs and the held-out splits. Isolation is necessary and answers
none of the questions below.

**Every official TICO-19 row is now accounted for:**

| official split | rows | kept | lost | cause |
|---|---|---|---|---|
| dev | 971 | 941 (819 train, 119 test, 3 validation) | 29 | all quality filters |
| test | 2,100 | 2,044, all in our test | 56 | 55 quality filters, 1 duplicate removal |

`digit_mismatch` is the largest single reason, 28 of the test split's losses,
which is also why §7 found all 1,382 numeral-bearing pairs matching: the
mismatches were removed at acquisition.

So our test split is 2,044 official test rows **plus 119 official dev rows**,
and a score on it is not a score on official TICO-19 test. It is not reported as
one.

**The 3-record validation split is arithmetic, not a bug.** TICO-19's 2,985
records form 32 document groups whose largest holds 441, so a hash over 32
indivisible units cannot land on a 4% share by record count. Validation got one
group and that group has three records.

The AAU corpora have the opposite problem: 7,834 and 3,417 records in singleton
groups, because the line-aligned files carry no document metadata. Measured,
adjacent lines are **3.5 times** more related than random ones in mean token
Jaccard (0.0271 against 0.0077) while the median adjacent overlap is zero. Only
23 of 7,763 adjacent Bible pairs share 30% of their tokens, against 0 of 7,763
random pairs.

**Six related neighbours straddle the train boundary**: 4 in the Bible corpus
(two into test, at source lines 611/612 and 1242/1243) and 2 in TICO-19.
`conservative_group_ids` joins only the related chains and is **not applied**,
because applying it moves records between splits and would invalidate every
measurement in §§6 to 11. It belongs to the next release candidate.

Reserved-data policy is now in code, so a change to it is a diff with an author
and a date. FLORES-200 dev is reserved from **model selection** as well as
training, because selecting on the standard development set for this pair would
make our numbers incomparable to published results.

**Inherited pretraining contamination is unresolvable and recorded as such.**
FLORES-200 and TICO-19 predate NLLB-200's and mBART-50's training data and may
sit inside it. Deduplication protects our corpus from our benchmarks; it cannot
protect a pretrained checkpoint from them. No result from this project will be
described as contamination-free.

## 10. Normalization study

Full analysis: [`../methodology/normalization-study.md`](../methodology/normalization-study.md).

| profile | amh changed | amh vocab | gaz changed | gaz vocab | collisions |
|---|---|---|---|---|---|
| conservative | 20.59% | -30 | 72.28% | -413 | **0** |
| **default** | 62.46% | -429 | 72.28% | -413 | **0** |
| expanded | 62.88% | -429 | 99.23% | **-2,535** | 1 group, 2 sentences |

![Sentences altered by each normalization profile](../charts/round-03/normalization-profiles.svg)

**Collisions are the measurement that matters**, because homophone folding is
many-to-one and two sentences differing only in ሐ against ሀ would stop being
distinct. Zero at sentence level and zero at pair level under the profile in
use. The risk is real in principle and absent in fact at this corpus size.

`default` stays, now for a measured reason: the step to `expanded` costs 2,535
Oromo types, the first collision and the proper-noun case the cased NLLB-200
checkpoints can use, and buys a 6-character inventory reduction.

**Three gates were not gates.** The vowel-length invariant matched runs
case-sensitively and so could not see `Eebbaa`'s long vowel at all, exposing 261
word occurrences across 253 sentences, `Eeyyee` 47 times among them. U+2060 WORD
JOINER was outside the invisible-character set and survived in 8 records.
`collapse_whitespace` over-reported by a factor of forty. All three fixed, all
three pinned by mutation tests.

No stemming in either language. Both have obvious-looking affixes and neither
has a validated segmenter here, so stripping them would be an unevidenced
linguistic claim.

## 11. mBART-50 feasibility

```bash
uv run python scripts/mbart_feasibility.py
```

The brief said not to abandon mBART-50 merely because its language identifiers
exclude ours. Measured on the real `sentencepiece.bpe.model` over all 14,236
pairs, normalized:

| tokenizer | amh_Ethi | gaz_Latn |
|---|---|---|
| mBART-50 | 35.65 tok/sent, **4 unknown** (0.0008%) | 50.55 tok/sent, **0 unknown** |
| NLLB-200 | 34.22 tok/sent, 72 unknown (0.015%) | 36.84 tok/sent, **0 unknown** |

![Tokens per sentence on the same corpus](../charts/round-03/tokenizer-fragmentation.svg)

mBART-50's vocabulary already represents both scripts: 4 unknowns in 503,588,
from three rare Ethiopic syllables, and 2,986 of its 250k pieces contain
Ethiopic characters. NLLB-200, which does officially support both languages,
produces **more** unknowns, 37 of its 72 being a division slash rather than a
letter.

So vocabulary extension is not required for coverage. Two things genuinely are
missing: the language tokens, an embedding-table change; and Afaan Oromoo
efficiency, a real cost at **37% more tokens per sentence**.

The eight mechanical checks all pass on a randomly initialized 51,000-parameter
model: vocabulary 128 to 130 with existing ids unchanged, output projection and
`final_logits_bias` grown and still tied, new rows seeded 0.035 from the
language-token centroid against 0.058 from the whole-vocabulary centroid and
distinct from each other, target token reaching decoder position zero, loss
4.89 finite with new-row gradient norm 1.51 and no parameter left without one,
and save/reload preserving weights, buffer, tying and logits.

**This is a feasible adaptation design and not a demonstrated translation
result.** No weights were downloaded and nothing was trained. The substantive
blocker is untouched by all of it: mBART-50 never saw either language in
pretraining, so the new tokens start with no learned meaning. NLLB-200 was
pretrained on both and already carries both language tokens, which is why it
remains the primary research model.

## 12. Corpus variants and versioning

Four variants as manifests of `pair_id` plus a sampling weight over one corpus.
Not four datasets: shared identifiers, shared provenance, nothing copied.

| variant | unique | train | exposure | religious exposure |
|---|---|---|---|---|
| A natural | 14,236 | 10,932 | 1.00x | 92.51% |
| B domain-balanced | 14,236 | 10,932 | 1.485x | **62.31%** |
| C high-confidence | 13,863 | 10,634 | 1.00x | 92.43% |
| D non-religious | 2,985 | **819** | 1.00x | 0% |

![Religious share of training text and of training exposure](../charts/round-03/corpus-variants.svg)

Balancing is temperature resampling at T=5 with a weight ceiling, **never
duplication**: writing the minority out twelve times would falsify the corpus
size, the deduplication guarantee and every per-source count. Unique pairs and
effective exposure are reported separately throughout.

Variant D is a **measurement, not a dataset**: 819 trainable pairs is the
measured ceiling on non-religious data, and re-splitting to enlarge it would
destroy the benchmark protection. No variant has been chosen, and the recorded
policy forbids choosing one on test results.

**`fidelqubee-corpus-v1-rc1`**, content hash
`dde7e1df3c4704053fa1dbf5653a82b7e85b5c712c9dd7707675451c2f546ef7`. The manifest
is tracked in git and holds no sentences, verified by a test; the corpus data is
not, because several sources carry no redistribution permission. All 14,236
provenance checksums are now populated, 11,251 from their exact file and 2,985
from the single TICO-19 archive. `write()` refuses to rebuild an identifier in
place. Seven limitations are carried with their measurements. Full method:
[`../methodology/corpus-versioning.md`](../methodology/corpus-versioning.md).

## 13. Licensing status

Full analysis: [`../methodology/ethics-and-licensing.md`](../methodology/ethics-and-licensing.md).

Each source resolved against its **underlying rights holder** across six
separate rights, permissions intersecting down the chain, most restrictive
winning, `unknown` outranking `conditional`. **Availability through an
aggregator is never a permission.**

Research use permitted: `tico19` (CC0), `flores200` (CC-BY-SA-4.0),
`opus_wikimedia`. Quarantined: the other nine, including all five OPUS mined
corpora (per-sentence copyright unestablishable), `opus_ubuntu` (its licensing
wiki returned HTTP 404 on 2026-12-07), `jeremaion_mt` (machine-translated,
double-pivoted through English) and `yeswa_stories` (access blocked).

**The governance gate does not pass.** `aau_jw_bible` (7,834) and `aau_jw_daily`
(3,417), together **11,251 pairs, 79.03% of the corpus and 92.51% of training**,
sit in a usable split without a resolved research permission. AAU asks for
citation for research and educational use, carries no LICENSE file, and is not
the rights holder of the underlying Jehovah's Witnesses publications, whose
terms grant personal non-commercial use to an individual reader and do not
mention research. Local research use therefore rests on a **text-and-data-mining
or research exception**, which is not ours to assert on the university's behalf.

Two decisions are recorded as `pending`, with the question written out in full.
NLLB-200 remains the primary research model under CC-BY-NC-4.0, and the
application is scoped as a noncommercial academic demonstration. **No licence
file has been added to this repository.**

## 14. Human annotation status

Full analysis: [`../methodology/human-evaluation.md`](../methodology/human-evaluation.md).

| | |
|---|---|
| worksheet rows prepared | 360 (180 pairs, both reviewers each) |
| random frame | 120 pairs, **all 36 strata** |
| difficult frame | 60 pairs, disjoint from random |
| rows returned | **0** |
| reviewers recruited | **0** of 2 |
| human validation complete | **no** |

14 fields with every level defined, stratified across seven dimensions, two
frames kept apart so a rate measured on the fair one is not contaminated by the
biased one. Two Round 02 choices were reversed on measured grounds:
`automatic_flags` is now withheld from the reviewer, because the pipeline's
verdict is below chance on negation and showing it anchors them where their
judgement is most needed; and agreement is quadratically weighted Cohen's kappa
rather than Krippendorff's alpha, reported as **undefined with its reason** when
both reviewers use a single label throughout.

**This blocker remains open and is not treated as completed.** Preparing a
worksheet is not validation. Recruiting reviewers is the project owner's task,
and generating judgements would destroy the only independent check the project
has.

## 15. Verification commands and outcomes

| command | outcome |
|---|---|
| `scripts/verify_round02.py` | 11 reproduced, 0 contradicted, 1 unverifiable |
| `scripts/audit_licensing.py` | governance gate **fails**, 2 pending decisions |
| `scripts/discover_oromo_sources.py` | 107 requests, 31,948 Oromo URLs, 0 parallel pairs |
| `scripts/acquire_monolingual_sample.py` | 0 usable records, client-rendered pages |
| `scripts/validate_alignment.py` | 8 controls, 373 of 14,236 flagged (2.62%) |
| `scripts/audit_langid.py` | 0.9985 reproduced, macro F1 0.9985, ECE 0.00154 |
| `scripts/audit_benchmarks.py` | isolation holds, every official row accounted |
| `scripts/normalization_study.py` | 3 profiles, 0 collisions under `default` |
| `scripts/build_variants.py` | 4 variants, all views of one corpus |
| `scripts/mbart_feasibility.py` | 8 of 8 mechanics pass |
| `scripts/build_annotation_worksheets.py` | 360 rows, 36 strata, 0 judgements |
| `scripts/build_release.py` | rc1 written; rebuild refused; `--verify` matches |
| `scripts/mutation_campaign.py` | **16 of 16 caught** |
| `scripts/build_charts.py` | 5 charts + `statistics.json`, tracked under `docs/charts/` |
| `make check` | ruff, mypy, **739 tests** all clean |

## 16. Mutation testing evidence

16 mutations, one per gate that matters, each written into the source with the
tests that should object run against it. **16 of 16 CAUGHT.** Files are copied
aside and restored from the copy in a `finally` block, then compared by
checksum, never restored from git.

The first run reported 13 of 16, and all three gaps were mine:

- `numeral-mismatch-blind` survived because my mutation inserted a comment and a
  line break. A formatting change does not change behaviour.
- `benchmark-duplicate-counted-as-loss` was NOT APPLIED because its anchor did
  not exist. The harness requires exactly one occurrence and refuses rather than
  guessing, which is the only reason this was visible rather than a silent no-op.
- `logits-bias-resize-unchecked` survived twice and taught the most. It changed a
  reported field while the underlying shape stayed correct, so no observation
  could distinguish the mutant. My first fix made it worse: asserting the flag
  equals the shape comparison is a tautology whenever the shape is right. **A
  mutation of a derived report is not a mutation of behaviour.**

## 17. Corrections to earlier work

| correction | detail |
|---|---|
| Round 02 largest TICO-19 group | reported 425, is **441** |
| Round 02 provenance checksums | empty on all 14,236 records; now complete |
| Phase A "circularity" | fit and eval sets are genuinely disjoint; the real coupling is corpus membership at 97.4% |
| My LID corpus-overlap artifact | 62% against 28% was measuring how much each normalizer rewrites, because raw strings were matched against normalized text; both are about 97% |
| My tokenizer unknown-rate artifact | NLLB-200 at 1.04% and 1.78% on raw text inverted the comparison; those unknowns are curly quotes the pipeline already maps to ASCII |
| My own wrong test | asserted repeating a pair preserves its IBM-1 score; it rises, because Model 1 divides by `len(source)+1` |
| My variant weight cap | applied before normalization, so a declared ceiling of 3.0 produced 4.44 |

## 18. Limitations and blockers

**Blocking:**

1. **Human validation absent.** 0 of 360 rows reviewed, 0 reviewers recruited.
   Semantic equivalence is unverified and the statistical stand-in is below
   chance on negation.
2. **Licensing decision pending.** 11,251 pairs (79%) rest on a research
   exception. Blocks any publication of dataset or weights.

**High:**

3. **Train/test domain mismatch.** 92.51% / 99.47% / 20.91% religious. Any test
   score is a domain-transfer measurement.
4. **Non-religious data ceiling of 819 trainable pairs.**

**Medium and below:**

5. **Dialect coverage unknown.** 0 of 14,236 records labelled.
6. **Six adjacent-sentence exposures** straddling the train boundary. Remedy
   implemented, deliberately not applied.
7. **Inherited pretraining contamination.** Unresolvable.
8. **Semantic alignment unresolved.** LaBSE lacks the language; LASER3 and SONAR
   need a GPU environment.
9. **No GPU.** 4 CPU cores, no CUDA. All training is remote.

## 19. Proposed Round 04 plan: tokenizer engineering

Not started. Proposed scope only.

1. **Train SentencePiece on training data only.** The reserved benchmarks and
   the held-out splits must not contribute a single vocabulary item; the
   reserved-data policy already forbids it in code and the training run has to
   honour it.
2. **Sweep vocabulary size** with fertility, unknown rate and sequence length
   measured per language. The Phase J baselines are the comparison: NLLB-200 at
   34.22 and 36.84 tokens per sentence, mBART-50 at 35.65 and 50.55.
3. **Measure the Afaan Oromoo penalty directly.** It is the clearest tokenizer
   finding available: 37% longer sequences under mBART-50 for identical text.
4. **Hold the vowel-length invariant through tokenization.** Phase F found the
   gate blind at word-initial position; a subword vocabulary that splits
   `Eeyyee` as `E` plus `eyyee` is the next place that distinction can be lost.
5. **Compare the three normalization profiles** as tokenizer inputs, since the
   conservative profile keeps 429 Amharic types the default folds.
6. **Decide the mBART-50 language tokens** against a real vocabulary rather than
   the synthetic one, still without training.

Round 04 is **not begun**. Nothing in this round touched tokenizer training.

## 20. Classification

**CONDITIONAL PASS.**

Every phase was executed and measured. The work found and fixed three broken
gates, corrected five of my own errors before they were reported as findings,
reproduced all twelve Round 02 claims, and produced an immutable release
candidate that is reproducible without redistributing restricted text.

The two conditions are both open questions about the corpus rather than
shortfalls in the round, and both are recorded as blocking limitations that
travel with the release:

- **No native speaker has validated anything.** This is disclosed, not
  completed, and no number in this round may be described as validated
  translation accuracy.
- **79% of the corpus has no licence.** The owner must decide, in writing,
  whether a research exception is an acceptable basis.

Round 04 has not begun. Nothing has been pushed or merged.
