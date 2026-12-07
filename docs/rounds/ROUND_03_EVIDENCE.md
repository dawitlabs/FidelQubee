# Round 03 evidence

Every number in [`ROUND_03_REPORT.md`](ROUND_03_REPORT.md), with the command
that produced it and the artifact it was read from. Nothing here is estimated.

Environment: Python 3.13.18, torch 2.15.0+cpu, transformers 5.26.0,
sentencepiece 0.2.3, 4 logical cores, no CUDA. `uv run python` throughout;
`.venv/bin/python` is equivalent.

---

## 1. Round 02 reproduction

```bash
uv run python scripts/verify_round02.py
# artifacts/round03/round02-verification.json
```

| field | value |
|---|---|
| `reported_claim_verification.totals` | `{reproduced: 11, contradicted: 0, unverifiable: 1}` |
| `split_counts` | `{train: 10932, validation: 569, test: 2735}` |
| `provenance_completeness.empty.file_checksum` | **14236** |
| `document_grouping.aau_jw_bible` | 7,834 records, 7,834 groups, singleton fraction 1.0 |
| `document_grouping.aau_jw_daily` | 3,417 records, 3,417 groups, singleton fraction 1.0 |
| `dataset_split_matrix.tico19` | `{train: 819, validation: 3, test: 2163}` |

The one unverifiable claim, verbatim from the artifact:

> `religious_percent_train`, expected `None`, measured `93`. Round 02 reported
> the whole-corpus religious share. The training split is a different number and
> is the one a model is exposed to.

## 2. Domain distribution per split

```bash
uv run python scripts/verify_round02.py   # domain_distribution_by_split
uv run python scripts/build_variants.py   # artifacts/round03/variants/summary.json
```

| split | records | religious | % | public health | % |
|---|---|---|---|---|---|
| train | 10,932 | 10,113 | 92.51 | 819 | 7.49 |
| validation | 569 | 566 | 99.47 | 3 | 0.53 |
| test | 2,735 | 572 | 20.91 | 2,163 | 79.09 |
| **corpus** | 14,236 | 11,251 | **79.03** | 2,985 | 20.97 |

## 3. Discovery

```bash
uv run python scripts/discover_oromo_sources.py \
  --targets configs/discovery-targets.json --max-requests-per-site 120
# artifacts/round03/discovery-report-full.json
```

```
fanamc            sitemap entry=/sitemap.xml listed=81 read=81 urls=137900
                  by_language={'amh_Ethi': 64171, 'unknown': 73729}
                  section /afaanoromoo/        links=91  {'gaz_Latn': 82}
                  section /afaanoromoo/page/2/ links=127 {'gaz_Latn': 118}
                  OROMO URLS FOUND: 202 (sitemap misses section content: True)
voa_afaanoromoo   sitemap listed=7 read=7 urls=31629 by_language={'gaz_Latn': 31629}
                  OROMO URLS FOUND: 31658
voa_amharic       sitemap listed=8 read=8 urls=56495 by_language={'amh_Ethi': 56495}
                  OROMO URLS FOUND: 0
bbc_ethiopia      sitemap listed=0 read=0 urls=5
                  section /afaanoromoo links=94 {'gaz_Latn': 88}
                  OROMO URLS FOUND: 88 (sitemap misses section content: True)

107 request(s) made; 31948 Afaan Oromoo URL(s) found
```

Refused by robots.txt and therefore never fetched: ENA, waltainfo, press.et.

```bash
uv run python scripts/acquire_monolingual_sample.py
# artifacts/round03/monolingual-acquisition.json
```

Three VOA article pages, all returning the same client-rendered shell: title
"liveVOA Afaan-Oromoo Audio Tube", 8 chrome paragraphs, no paragraph over 80
characters, identical `og:description`, 17 to 18 scripts. Record fields:
`data_kind: "monolingual"`, `is_parallel: false`,
`enters_parallel_corpus: false`. **Usable pairs acquired: 0.**

## 4. Semantic alignment

```bash
uv run python scripts/validate_alignment.py
# artifacts/round03/alignment-validation.json
# artifacts/round03/alignment-quarantine-candidates.json
```

```
corpus 14236 pairs: train 10932, held out 3304
fitted IBM Model 1 both directions on 10932 training pairs in 103.9s
  amharic->oromo perplexity: 204.9 109.9 73.8 60.0 55.0 52.8 51.6 51.0 (converged)

training split (the aligner was fitted on these): 800 positives
  shuffled                     auc=1.0     n=800   gap=14.8395
  length_matched               auc=1.0     n=796   gap=15.0991
  lexical_neighbour            auc=0.9994  n=559   gap=9.555
  same_document                auc=1.0     n=83    gap=10.5554
  truncated_target             auc=0.8178  n=795   gap=0.7194
  numeral_corrupted            auc=0.6148  n=44    gap=0.2011
  negation_flipped             auc=0.5078  n=799   gap=0.0137
  amharic_negation_removed     auc=0.6207  n=101   gap=0.1624

held-out splits (the aligner never saw these): 800 positives
  shuffled                     auc=0.9185  n=800   gap=6.0842
  length_matched               auc=0.9079  n=797   gap=5.8161
  lexical_neighbour            auc=0.8443  n=551   gap=4.3108
  same_document                auc=0.8323  n=531   gap=3.8046
  truncated_target             auc=0.6137  n=783   gap=1.1466
  numeral_corrupted            auc=0.5243  n=228   gap=0.299
  negation_flipped             auc=0.487   n=800   gap=-0.119
  amharic_negation_removed     auc=0.4902  n=96    gap=-0.1804

  length_reference: median_oromo_tokens_per_amharic_token=1.25, MAD=0.1786, n=14236
  distinct_oromo_sentences: 14223
  oromo_sentences_serving_more_than_one_pair: 12
  distinct_amharic_sentences: 14236
  amharic_sentences_serving_more_than_one_pair: 0
  near_duplicate_groups: 14236, largest: 1, threshold 0.85
  records_in_a_near_duplicate_group_larger_than_one: 0

  373 of 14236 pairs raise at least one concern (0.0262)
  concerns (these recommend quarantine):
    low_lexical_alignment        286
    length_anomaly               68
    repeated_target              25
    contradictory_alignment      25
  observations (recorded, uncalibrated, never quarantine):
    negation_disagreement        3566
    punctuation_disagreement     491
    entity_dropped               423
    direction_disagreement       286
```

The negative gaps on the last two held-out controls are the finding: the
corrupted pair outscores the correct one on average.

The two demoted signals, from the first run before the two-tier split:

| signal | first run | cause |
|---|---|---|
| negation disagreement | 25.0% of corpus, Oromo 28.0% against Amharic 3.6%, `hin` 4,678 of 5,040 Oromo hits | detecting Oromo morphology |
| direction disagreement | 931 test against 8 train | detecting which split a pair was in |

After moving percentile cut-offs inside each split, direction disagreement is
proportional: 219 train, 55 test, 12 validation against 10,932 / 2,735 / 569.

Thresholds artifact records `calibrated_against_human_judgement: false`.

## 5. Language identification

```bash
uv run python scripts/audit_langid.py
# artifacts/round03/langid-audit.json
```

| measure | value |
|---|---|
| accuracy | 10,484 / 10,500 = **0.9985** |
| macro F1 | 0.9985 |
| languages | amh, gaz, som, tir, eng, plus one confusable, 2,100 each |
| `human_verified_labels` | **false** |
| expected calibration error | 0.00154 |
| short text, first 3 words | accuracy 0.9773, abstention 0.0002 |

Confusion, denominator = support of the true label (2,100):

| true | predicted | count | rate |
|---|---|---|---|
| tir | eng | 7 | 0.00333 |
| amh | eng | 6 | 0.00286 |
| gaz | eng | 1 | 0.00048 |
| som | gaz | 1 | 0.00048 |
| tir | amh | 1 | 0.00048 |

Mixed-language blends, abstention **0.0000** on all four. The gaz plus som
blend split 1,132 to 968.

Disjointness of fitting and evaluation sets: **zero exact overlap** in all five
languages; near-duplicate overlap 5 (eng) and 1 (tir).

Corpus membership: 942 / 971 fitting pairs (97.0%) are corpus records (820
train, 119 test, 3 validation); 2,045 / 2,100 evaluation sentences (97.4%) are
corpus records, **all in our test split**.

Dialect: `0` evaluation sentences carry a dialect label; `dialect_coverage`
records `gaz_Latn` as West Central Oromo, one member of ISO 639-3 `orm`.

The measurement artifact caught before reporting: matching raw TICO-19 strings
against `ParallelRecord.text()`, which returns **normalized** text, gave corpus
overlap of 62% Amharic against 28% Oromo. Against the raw side both are about
97%, 2,045 and 2,044 of 2,100. `corpus_reuse` now matches raw and reports
`matching_normalized_side` separately, pinned by a test.

## 6. Benchmark accounting

```bash
uv run python scripts/audit_benchmarks.py
# artifacts/round03/benchmark-audit.json
```

Isolation: clean at six strictness levels against `flores200_reserved` (14,236
candidates) and `our_held_out_splits` (10,932 candidates).

Official TICO-19 dev, 971 rows: 941 kept (819 train, 119 test, 3 validation),
29 lost, all `quality_filter`:

```
digit_mismatch 12, wrong_script_am 8, encoding_corruption 5,
url_or_boilerplate 4, length_ratio 1, lid_mismatch_am 1, lid_mismatch_om 1
```

Official TICO-19 test, 2,100 rows: 2,044 kept, all in our test split, 56 lost
(55 `quality_filter`, 1 `duplicate_removal`):

```
digit_mismatch 28, wrong_script_am 14, encoding_corruption 6,
lid_mismatch_am 6, markup 5, url_or_boilerplate 3, near_duplicate 1,
too_long 1, lid_mismatch_om 1
```

`fully_accounted: true` for both splits.

Grouping:

| dataset | records | groups | largest | share | by split | straddling |
|---|---|---|---|---|---|---|
| tico19 | 2,985 | 32 | **441** | 14.77% | test 20, train 11, validation 1 | 0 |
| aau_jw_bible | 7,834 | 7,834 | 1 | | | 0 |
| aau_jw_daily | 3,417 | 3,417 | 1 | | | 0 |

Adjacency, token Jaccard over consecutive source lines:

| dataset | adjacent pairs | mean | random mean | ratio | above 0.30 | straddling | train to held out |
|---|---|---|---|---|---|---|---|
| aau_jw_bible | 7,763 | 0.0271 | 0.0077 | 3.5x | 23 (vs 0 of 7,763 random) | **4** | **4** |
| aau_jw_daily | 3,304 | 0.0215 | 0.0064 | 3.4x | 0 | 0 | 0 |
| tico19 | 2,901 | | | | 10 | **2** | **2** |

The six exposures:

```
aau_jw_bible  lines 231/232   overlap 0.3636  validation -> train
aau_jw_bible  lines 611/612   overlap 0.4762  train -> test
aau_jw_bible  lines 1242/1243 overlap 0.4615  train -> test
aau_jw_bible  lines 1296/1297 overlap 0.4762  validation -> train
tico19        lines 93/94     overlap 0.375   test -> train
tico19        lines 137/138   overlap 0.3333  test -> train
```

`conservative_group_ids` records `applied: false`. A blanket block grouping was
rejected by arithmetic: it would collapse 7,834 groups to roughly 780 and
recreate TICO-19's indivisible-group problem, to fix a 0.3% exposure.

Reserved-data policy: `flores200_dev`, `flores200_devtest`, `our_test_split`,
`tico19_official_test`, all with permitted uses `['none']`.

## 7. Normalization

```bash
uv run python scripts/normalization_study.py
# artifacts/round03/normalization-study.json
```

```
conservative  amh_Ethi: changed 2931 (20.59%), chars 375->366, vocab 50578->50548 (-30)
                        collisions 0, unexpected 5149 -> 72
              gaz_Latn: changed 10290 (72.28%), chars 109->100, vocab 37414->37001 (-413)
                        collisions 0, unexpected 21898 -> 33
              pair-level collisions: 0

default       amh_Ethi: changed 8892 (62.46%), chars 375->336, vocab 50578->50149 (-429)
                        collisions 0
              gaz_Latn: changed 10290 (72.28%), chars 109->100, vocab 37414->37001 (-413)
                        collisions 0
              pair-level collisions: 0

expanded      amh_Ethi: changed 8952 (62.88%), chars 375->330, vocab 50578->50149 (-429)
                        collisions 0
              gaz_Latn: changed 14126 (99.23%), chars 109->74, vocab 37414->34879 (-2535)
                        collisions 1 group / 2 distinct raw sentences
              pair-level collisions: 0
```

Per-rule edits, Amharic, `default`, after the counter fix:

| rule | edits | sentences | % |
|---|---|---|---|
| fold_homophones | 13,359 | 7,595 | 53.35 |
| normalize_punctuation | 5,090 | 2,718 | 19.09 |
| collapse_whitespace | 450 | 411 | 2.89 |
| wordspace_to_space | 63 | 61 | 0.43 |
| strip_zero_width | 21 | 15 | 0.11 |
| collapse_repeated_full_stop | 1 | 1 | 0.01 |

Oromo: `normalize_hudhaa` 17,608 edits over 9,344 sentences (65.64%).

### The vowel-length gate, before and after

```
before:  letter_doubling_profile("Eebbaa") == [('b', 2), ('a', 2)]       # no long vowel seen
         assert_preserves_letter_doubling("Eebbaa", "Ebbaa")  -> PASSES  # the loss it exists to stop

after:   letter_doubling_profile("Eebbaa") == [('e', 2), ('b', 2), ('a', 2)]
         assert_preserves_letter_doubling("Eebbaa", "Ebbaa")  -> ValueError
         assert_preserves_letter_doubling("Eeyyee", "Eyyee")  -> ValueError
         assert_preserves_letter_doubling("Eebbaa", "eebbaa") -> passes   # case is not phonemic
```

Exposure measured on the corpus: **261 word occurrences across 253 Oromo
sentences (1.78%)**.

```
Eeyyee 47, Eeshiyaa 20, Uummataa 17, Uumaa 13, Eebla 11, Eenyu 10,
Aanaa 10, Uumamni 8, Aasaa 5, Uumamawwan 5
```

### The invisible-character gap

`U+2060 WORD JOINER` present in the raw Amharic of **8** records and surviving
normalization in all 8. Now removed; verified none survive.

### The inflated counter

`collapse_whitespace` reported 14,231 of 14,236 Amharic sentences touched
(99.96%). Measured by comparing the rule's output to its input: it changes
**358** (2.51%). `re.subn` counts every run it rewrites, including a single
space rewritten as a single space.

### Residual unexpected characters after `default`

Amharic 72 occurrences, Oromo 33:

```
U+2215 DIVISION SLASH 37, U+00B0 DEGREE SIGN 5, U+03B2 GREEK SMALL BETA 3,
U+03B1 GREEK SMALL ALPHA 3, U+6B66 CJK 2, U+80BA CJK 2, U+00D7 MULTIPLICATION 2,
U+03B3 GREEK SMALL GAMMA 2, U+2265 GREATER-THAN OR EQUAL TO 6
```

All from the COVID-19 public-health material: Wuhan and Hubei in Chinese
characters, Greek letters in scientific notation.

## 8. Corpus variants

```bash
uv run python scripts/build_variants.py
# artifacts/round03/variants/{A_natural,B_domain_balanced,C_high_confidence,D_non_religious}.jsonl
# artifacts/round03/variants/summary.json
```

```
A_natural          unique 14236, train 10932, exposure 10932.0 (1.0x)
                   religious     10113 (92.51% of text)  exposure 10113.0 (92.51%) weight 1.00
                   public_health   819 ( 7.49% of text)  exposure   819.0 ( 7.49%) weight 1.00

B_domain_balanced  unique 14236, train 10932, exposure 16230.3 (1.485x)
                   religious     10113 (92.51% of text)  exposure 10113.0 (62.31%) weight 1.00
                   public_health   819 ( 7.49% of text)  exposure  6117.3 (37.69%) weight 7.47

C_high_confidence  unique 13863, train 10634, exposure 10634.0 (1.0x), 373 excluded
                   religious      9829 (92.43%)  public_health 805 (7.57%)

D_non_religious    unique 2985, train 819, exposure 819.0 (1.0x), 11251 excluded
                   NOT VIABLE

shared-identifier check: all variants are views of one corpus: True, base pairs 14236
```

T=5.0, weight ceiling 12.0 (never binding at these proportions; the computed
public-health weight is 7.47). `duplication_used: false` on every variant.
Selection policy: `chosen_variant: null`, `may_select_on_test_split: false`,
`may_select_on_flores200_dev: false`.

## 9. mBART-50

```bash
uv run python scripts/mbart_feasibility.py
# artifacts/round03/mbart50-feasibility.json
```

Real SentencePiece models, all 14,236 pairs, **normalized** text:

```
mbart50 (vocab 250000, 2986 pieces containing Ethiopic)
  amh_Ethi: 35.65 tok/sent, 0.4493 tok/char, 4 unknown (0.00079%) in 4 sentences
            unknown pieces: {'ⶉ': 2, 'ጱ': 1, 'ⶐ': 1}
  gaz_Latn: 50.55 tok/sent, 0.3546 tok/char, 0 unknown

nllb200 (vocab 256000, 3652 pieces containing Ethiopic)
  amh_Ethi: 34.22 tok/sent, 0.4314 tok/char, 72 unknown (0.01478%) in 66 sentences
            unknown pieces: {'∕': 37, 'ኟ': 11, 'ሿ': 8, 'ዡ': 3, 'ጰ': 3, 'ጯ': 2, 'ዠ': 2, 'ⶉ': 2}
  gaz_Latn: 36.84 tok/sent, 0.2585 tok/char, 0 unknown
```

The superseded raw-text run, recorded because it inverted the comparison and
would have been reported: mBART-50 Amharic 4 unknowns, NLLB-200 Amharic 5,090
(1.04%, 19.65% of sentences) and Oromo 9,388 (1.78%, 32.89%). Those unknowns are
`“` (U+201C), `”` (U+201D) and `ʼ` (U+02BC), which `normalize_punctuation` and
`normalize_hudhaa` already map to ASCII. Neither model emits unk for any single
character in the corpus, and neither has byte-fallback pieces.

Mechanics, randomly initialized tiny config, 51,072 parameters against the real
checkpoint's ~610M:

```
vocabulary 128 -> 130, existing ids unchanged True, still tied True,
                 final_logits_bias [1, 130]
embedding_initialization  strategy: centroid of existing language tokens plus per-row noise
                          distance_to_vocabulary_centroid 0.0583
                          distance_to_language_token_centroid 0.035
                          rows_are_distinct True, row_norms [0.0823, 0.0603]
decoder_conditioning      target_token_id 128, first_generated_token 128,
                          forced_correctly True
                          outputs [[128, 57, 57, 57, 57, 57, 2], [129, 57, ...]]
gradient_flow             loss 4.8918 finite, new_row_gradient_norm 1.513596,
                          parameters_without_gradient [], trainable True
checkpoint_round_trip     vocab 130, weights_identical True,
                          final_logits_bias_preserved True,
                          embeddings_still_tied True, logits_identical True
all mechanics pass: True
weights_downloaded: False
```

`distinct_outputs_per_language` is **false** here: centroid initialization starts
both tokens close together on purpose and an untrained decoder has no difference
to express. The verified mechanism is the token reaching position zero; the test
suite confirms the continuations diverge once the rows are moved apart.

## 10. Annotation programme

```bash
uv run python scripts/build_annotation_worksheets.py --random 120 --difficult 60
# artifacts/round03/annotation/{worksheet-random.tsv,worksheet-difficult.tsv,
#                              reviewer-instructions.md,programme.json}
```

```
14236 pairs, 373 with an alignment concern
36 distinct strata across seven dimensions

random frame     120 pairs, 36 of 36 strata, rate estimation supported
difficult frame   60 pairs, 11 of 15 strata, rate estimation NOT supported

worksheet-random.tsv     240 rows
worksheet-difficult.tsv  120 rows

human validation complete: False
```

`programme.json`: `judgements_present: false`, `frames_pooled: false`,
`rows_returned_by_reviewers: 0`, `reviewers_recruited: 0`,
`reviewers_required: 2`, `blocker_open: true`.

## 11. Licensing

```bash
uv run python scripts/audit_licensing.py
# artifacts/round03/licensing-inventory.json
```

`governance_gate.passed: false`:

> 2 dataset(s) are in a usable split without an academic research permission and
> without an approved decision: `aau_jw_bible` (resolved research permission
> `unknown`, bound by Watch Tower Bible and Tract Society of Pennsylvania),
> `aau_jw_daily` (same).

Rights stack for `aau_jw_bible`, both parties with quoted evidence:

| party | role | licence label |
|---|---|---|
| Addis Ababa University (AAUThematic4LT) | redistributor | no licence stated; README requests citation for research and educational use |
| Watch Tower Bible and Tract Society of Pennsylvania | rights_holder | jw.org Terms of Use, proprietary |

Evidence quoted in the artifact:

> "Whoever is using them for research and educational purposes, should cite the
> papers." — `raw.githubusercontent.com/.../README.md`, retrieved 2026-12-07
>
> `"license": null` — `api.github.com/repos/AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages`, retrieved 2026-12-07

Resolved: `commercial_use`, `dataset_redistribution` and
`derived_dataset_redistribution` all **prohibited**; `academic_research` and
`model_weight_publication` **unknown**; `attribution_required` conditional.

`usable_for_research: false`, `quarantined: true` for 9 of 12 sources. Pending
decisions, verbatim question:

> The AAU repository permits research and educational use but is not the rights
> holder of the underlying Jehovah's Witnesses publications, whose terms grant
> only personal, non-commercial use to an individual reader and do not mention
> research. Local research use of this corpus therefore rests on a
> text-and-data-mining or research exception rather than on a licence. Does the
> university accept that basis, in writing, for 7,834 pairs (55% of the corpus,
> 64% of the training split)?

`aggregator_note`:

> Availability through an aggregator is never a permission. OPUS repackaging
> grants no rights, so each OPUS corpus resolves against its underlying rights
> holder.

## 12. Release candidate

```bash
uv run python scripts/build_release.py
uv run python scripts/build_release.py --verify
# docs/releases/fidelqubee-corpus-v1-rc1.json   (tracked)
# data/releases/fidelqubee-corpus-v1-rc1/       (git-ignored)
```

```
provenance checksums: 14236 empty, 11251 filled from the exact file,
                      2985 from the source archive, 0 still empty
source files recorded: 12
content hash: dde7e1df3c4704053fa1dbf5653a82b7e85b5c712c9dd7707675451c2f546ef7
splits: {'test': 2735, 'train': 10932, 'validation': 569}
licences: {'CC0-1.0': 2985, 'none': 11251}
known limitations: 7
```

Verification, rebuilt from `data/processed/corpus.jsonl`:

```
{'release_id': 'fidelqubee-corpus-v1-rc1',
 'expected_content_hash': 'dde7e1df3c4704053fa1dbf5653a82b7e85b5c712c9dd7707675451c2f546ef7',
 'rebuilt_content_hash':  'dde7e1df3c4704053fa1dbf5653a82b7e85b5c712c9dd7707675451c2f546ef7',
 'content_matches': True, 'record_count_matches': True}
```

Immutability, rebuilding over an existing release:

```
data/releases/fidelqubee-corpus-v1-rc1 already exists; a release identifier is
never rebuilt in place. Use the next candidate identifier instead.
exit 1
```

The limitation register was appended to after the first write (six limitations
to seven, adding `licensing-decision-pending`). The content hash was
`dde7e1df...` before and after, which is how a reader distinguishes a correction
to the record from a new release.

## 13. Mutation campaign

```bash
uv run python scripts/mutation_campaign.py
# artifacts/round03/mutation-campaign.json
```

```
16 mutation(s); each file is copied aside and restored

[ 1/16] numeral-mismatch-blind ........................ CAUGHT  (1 failed, 1 passed)
[ 2/16] vowel-length-gate-case-blind .................. CAUGHT  (1 failed)
[ 3/16] invisible-characters-narrowed ................. CAUGHT  (1 failed, 11 passed)
[ 4/16] whitespace-edit-count-inflated ................ CAUGHT  (1 failed, 18 passed)
[ 5/16] benchmark-duplicate-counted-as-loss ........... CAUGHT  (1 failed,  2 passed)
[ 6/16] split-leakage-gate-disabled ................... CAUGHT  (1 failed,  8 passed)
[ 7/16] variant-weight-cap-ignored .................... CAUGHT  (1 failed,  7 passed)
[ 8/16] variant-identity-check-permissive ............. CAUGHT  (1 failed, 20 passed)
[ 9/16] release-rebuilt-in-place ...................... CAUGHT  (1 failed, 20 passed)
[10/16] content-hash-order-dependent .................. CAUGHT  (1 failed,  1 passed)
[11/16] missing-provenance-checksum-accepted .......... CAUGHT  (1 failed,  8 passed)
[12/16] kappa-undefined-reported-as-agreement ......... CAUGHT  (1 failed, 23 passed)
[13/16] ordinal-agreement-treated-as-categorical ...... CAUGHT  (1 failed, 24 passed)
[14/16] review-frames-pooled .......................... CAUGHT  (1 failed, 16 passed)
[15/16] language-token-embeddings-tied-together ....... CAUGHT  (1 failed,  7 passed)
[16/16] logits-bias-resize-unchecked .................. CAUGHT  (1 failed,  3 passed)

caught 16 of 16
exit 0
```

The first run, recorded because all three gaps were mine rather than the
suite's:

```
[ 1/16] numeral-mismatch-blind ........... SURVIVED     (28 passed)
[ 5/16] benchmark-duplicate... ........... NOT APPLIED  (anchor occurs 0 times)
[16/16] logits-bias-resize-unchecked ..... SURVIVED     (18 passed)
caught 13 of 16
```

| mutation | what was wrong | fix |
|---|---|---|
| numeral-mismatch-blind | the mutation inserted a comment and a line break, which does not change behaviour | mutate `matched=am_counts == om_counts` to `matched=True` |
| benchmark-duplicate | the anchor did not exist in the file; the harness requires exactly one occurrence and refuses rather than guessing | use the real anchor |
| logits-bias | mutated a reported field while the real shape stayed correct, so no observation could distinguish the mutant; an assertion that the flag equals the shape comparison is a tautology | truncate the buffer to the old width, which is what a transformers version that does not grow it would do |

Restoration verified: `git status src/` clean after every run, and each file's
SHA-256 compared before and after inside the harness.

## 14. Charts and machine-readable statistics

```bash
uv run python scripts/build_charts.py
# docs/charts/round-03/*.svg
# docs/charts/round-03/statistics.json
```

| chart | what it shows |
|---|---|
| `domain-composition-by-split.svg` | 92.51% / 99.47% / 20.91% religious |
| `alignment-negative-controls.svg` | held-out AUC against the 0.500 chance line |
| `normalization-profiles.svg` | sentences altered by each of the three profiles |
| `tokenizer-fragmentation.svg` | mBART-50's 37% Afaan Oromoo sequence-length cost |
| `corpus-variants.svg` | text share against exposure share, per variant |

These are tracked, unlike the artifacts they are derived from, on the same
split the release manifest uses: they carry aggregate numbers and **zero
corpus text**, verified at 0 Ethiopic characters in all six files. The report
links to them, so an untracked chart would be a dead link.

The SVG is written directly rather than through a plotting library: no new
dependency, and the output is text, so a chart's diff is readable in review.
`statistics.json` holds every plotted value, and the script computes no
statistic of its own, reading each one from another script's artifact, so a
chart cannot disagree with the measurement it depicts.

Rendered and inspected at 1.4x with `rsvg-convert` before committing. Three
defects were found and fixed that way: descriptions clipped at the viewport
edge on the two narrow charts (SVG has no auto-wrap), and the chance-line
caption overlapping the last bar's value label.

## 15. Gate

```bash
.venv/bin/ruff check src tests scripts        # All checks passed!
.venv/bin/ruff format --check src tests scripts  # 99 files already formatted
.venv/bin/mypy                                 # Success: no issues found in 99 source files
.venv/bin/python -m pytest -q                  # 739 passed
```

Test files added this round:

| file | tests |
|---|---|
| `test_quality_ibm1.py` | 12 |
| `test_quality_signals.py` | 28 |
| `test_quality_controls.py` | 22 |
| `test_quality_diagnostics.py` | 19 |
| `test_discovery.py` | 21 |
| `test_langid_audit.py` | 17 |
| `test_benchmark_audit.py` | 22 |
| `test_normalization_study.py` | 40 |
| `test_corpus_variants.py` | 26 |
| `test_mbart_adaptation.py` | 18 |
| `test_annotation.py` | 39 |
| `test_corpus_release.py` | 23 |

`ruff format` is run on `src tests scripts` only, never at repository root: at
root it reformats Python code blocks inside Markdown and rewrites the
documentation.

## 16. Errors found in my own work, before reporting

| error | how it was caught |
|---|---|
| LID corpus overlap 62% vs 28% | the asymmetry was implausible; it was measuring normalizer rewrite rate, not overlap |
| NLLB-200 unknown rate 1.04% / 1.78% | inverted the expected comparison; the unknowns were curly quotes the pipeline already normalizes |
| an IBM-1 test asserting repeated pairs preserve their score | the score rises, because Model 1 divides by `len(source)+1` for NULL |
| variant weight cap producing 4.44 under a 3.0 ceiling | a test written for the ceiling |
| two weak mutations and one tautological assertion | the mutation campaign reporting SURVIVED |
| a slice edit that deleted `_diagnose_one` | ruff F821 `Undefined name` |
| an accounting bug reporting `unaccounted: -1` | a negative count that cannot exist |

The last is the clearest case for reporting arithmetic that can go negative:
nothing else would have revealed that a dropped duplicate of a kept sentence was
being counted as a missing sentence.
