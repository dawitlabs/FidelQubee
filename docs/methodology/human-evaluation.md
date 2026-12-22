# Human evaluation: guidelines, instrument, and current status

**Status: AWAITING PARTICIPANTS.** No human judgement exists anywhere in this
repository. No annotation column has been filled. Nothing on this page has been
validated by a speaker of either language.

That sentence is the most important one here. Everything below is a *prepared
instrument*, not a result.

**Round 03 rebuilt the instrument.** The design in §§3 to 6 was Round 02's and
is superseded by §§8 to 12: a 14-field rubric with every level defined, two
sampling frames kept apart, every pair read by both reviewers, and agreement
arithmetic that reports undefined rather than guessing. Two of Round 02's
choices were reversed on measured grounds and the reversals are recorded in
§12. The sections below are kept because they state the reasoning that still
holds.

## 1. What human review is for, and what it cannot be replaced by

The pipeline produces automatic verdicts: a language label, a length ratio, a
duplicate flag. None of them can answer the questions that decide whether this
corpus can train a translation model:

| Question | Can automation answer it? |
|---|---|
| Is the Afaan Oromoo side actually Afaan Oromoo, not Somali? | Partly. 0.9995 precision measured on clean prose; unmeasured on mined text. |
| Is the Oromo side a *translation* of the Amharic side? | **No.** Nothing in this pipeline reads meaning. |
| Is the Oromo fluent, or translationese produced via English? | **No.** |
| Is a morphological form correct for the intended sense? | **No.** |
| Which Oromo variety is this, and is it the one `gaz_Latn` targets? | **No.** This is the project's largest open question. |

The first row is why review is *useful*. The rest are why it is *necessary*.

## 2. Reviewer requirements

A reviewer must be able to read both languages well enough to judge meaning, not
only to recognise a script.

- **Essential:** fluent in Afaan Oromoo **and** able to read Amharic, or working
  in a pair with someone who is.
- **Stated, not assumed:** each reviewer records their own Oromo variety and
  region. Variety differences are *data*, not errors, and must not be corrected
  away by a reviewer from a different region.
- **Independence:** at least two reviewers per item wherever possible, judging
  without seeing each other's answers, so that agreement can be measured rather
  than asserted.
- **Recruitment is the project owner's responsibility.** No participant has been
  recruited. Nothing may be reported as validated until they have.

## 3. The judgement dimensions

Each row of the worksheet asks for the following. The scales are deliberately
short: a 5-point adequacy scale that reviewers actually use consistently beats a
100-point scale they do not.

### 3.1 Language correctness (per side, independent)

| Answer | Meaning |
|---|---|
| `yes` | The text is the stated language. |
| `no` | It is a different language. **Name it** if you can (`somali`, `tigrinya`, `english`, `other`). |
| `mixed` | Contains substantial material in another language. |
| `unsure` | Cannot tell, typically because the text is too short. |

`unsure` is a valid and useful answer. Guessing destroys the measurement.

### 3.2 Alignment quality

| Answer | Meaning |
|---|---|
| `aligned` | The two sides correspond as a translation pair. |
| `partial` | One side contains material the other omits, or vice versa. |
| `misaligned` | They are about different things. Typically an off-by-one error. |
| `unsure` | |

### 3.3 Adequacy, 1 to 5 — *does the Oromo carry the Amharic meaning?*

| Score | Meaning |
|---|---|
| 5 | All meaning preserved. |
| 4 | Meaning preserved; a minor nuance lost. |
| 3 | Main point preserved; a significant detail wrong or missing. |
| 2 | Partly related; substantial meaning lost or altered. |
| 1 | Unrelated, or meaning reversed. |

### 3.4 Fluency, 1 to 5 — *judged on the Oromo alone, ignoring the Amharic*

| Score | Meaning |
|---|---|
| 5 | Natural; a competent writer could have written it. |
| 4 | Slightly awkward but clearly native-acceptable. |
| 3 | Understandable but visibly unnatural. |
| 2 | Hard to read; grammatical errors impede meaning. |
| 1 | Not interpretable as Afaan Oromoo prose. |

Adequacy and fluency are asked separately and in that order because an
English-pivoted translation can be perfectly adequate and badly unnatural, and
collapsing the two hides exactly that failure. Both high-quality sources in this
project are English-pivoted (ADR-003), so this distinction is load-bearing.

### 3.5 Morphological errors

Free text. The specific cases worth naming, because they are the ones this
language pair makes easy to get wrong:

- **Vowel length** — `laafaa` vs `lafaa`. Phonemic: a length error is a different
  word, not a typo.
- **Gemination** — `badaa` vs `baddaa`. Likewise phonemic.
- **Hudhaa (glottal stop)** — present, absent, or written with the wrong
  apostrophe character.
- Case, number, or verb agreement that does not match the Amharic source.

The normalization code is forbidden from touching vowel length or gemination for
exactly this reason; see
[`../research/linguistic-analysis.md`](../research/linguistic-analysis.md).

### 3.6 Semantic errors

Free text. Negation dropped or added, a number or date changed, a named entity
substituted, a clause inverted. Number errors matter here: the pipeline already
found a systematic numeral-stripping defect in one source
([`data-quality.md`](data-quality.md)), and a human check is what distinguishes
"the number is missing" from "the number is wrong".

### 3.7 Dialect note

Free text. If the Oromo reads as a variety other than the reviewer's own, say
so. **Do not mark a variety difference as an error.** This column is the only
route to answering whether the corpus matches `gaz_Latn` (West Central Oromo) or
some other variety — the project's largest open question.

## 4. The instrument

```bash
uv run python scripts/research/review_sample.py --size 120 --include-quarantine
```

Writes `artifacts/review/review-worksheet.tsv` and
`artifacts/review/review-manifest.json`.

**Columns** (`fidelqubee.collection.sampling.REVIEW_COLUMNS`):

| Column | Filled by |
|---|---|
| `pair_id`, `dataset`, `stratum` | the tool |
| `amharic`, `afaan_oromoo` | the tool |
| `automatic_flags` | the tool |
| `amharic_is_amharic`, `oromoo_is_afaan_oromoo` | **the reviewer** |
| `alignment_quality`, `adequacy_1_to_5`, `fluency_1_to_5` | **the reviewer** |
| `morphological_errors`, `semantic_errors`, `dialect_note` | **the reviewer** |
| `reviewer_id`, `reviewer_comment` | **the reviewer** |

Three properties are enforced in code and tested:

1. **No judgement column is pre-filled.** Pre-filling, even from an automatic
   flag, would bias the reviewer toward agreeing with the pipeline, which is the
   thing review exists to check. Tested per column in
   `tests/unit/test_sampling.py`.
2. **`automatic_flags` is shown but kept separate.** A reviewer is entitled to
   know what the pipeline thought; it sits beside the empty columns, never
   inside them. `--include-flags=False` produces a blind worksheet when a
   bias-free second pass is wanted.
3. **Reproducible.** Selection is `SHA-256(seed, pair_id)`, not a random draw,
   so a second reviewer sees exactly the rows the first saw, and the sample can
   be regenerated months later. Independent of input order.

## 5. Sampling design

Stratified by `dataset | quality | length band`, filled round-robin, so a small
stratum contributes all it has instead of being swamped by the largest source.
Length bands: short ≤ 8 Amharic tokens, medium ≤ 25, long above.

A uniform random sample would be dominated by `aau_jw_bible` and would say almost
nothing about the smaller sources or about the flagged records. The measured
strata of the current 120-row sample are in `artifacts/review/review-manifest.json`.

Quarantined records are included deliberately (`--include-quarantine`): the
review has to measure **filter precision**, which means looking at records the
filters rejected, not only at records they accepted. Without those rows a
reviewer can detect false negatives and never false positives.

## 6. What will be computed once reviewers have worked

Planned, not done:

- Per-dataset rates of wrong language, misalignment, and low adequacy, with
  **confidence intervals**, because 120 rows over 17 strata gives wide ones.
- **Filter precision and recall** against human labels, per flag, which is what
  turns the current threshold choices from defensible into justified.
- **Inter-annotator agreement** (Cohen's κ for the categorical columns, Krippendorff's
  α for the ordinal ones) on the doubly-reviewed subset. Agreement must be
  reported before any rate derived from these labels is believed.
- A dialect summary, which is the input to the `gaz_Latn` question.

**None of these may be reported until actual participants have produced actual
labels.** An estimate presented as a measurement here would invalidate the whole
quality argument of the project.

## 7. Ethics

- Reviewers are told what the data is, where it came from, and what their
  labels will be used for, before they start.
- Reviewers are credited by consent, or stay anonymous by choice.
- Review is paid or explicitly volunteered; it is not extracted.
- Religious text makes up most of the corpus. Reviewers are told this in advance
  and may decline.
- No reviewer's personal details enter the repository. `reviewer_id` is an
  opaque identifier.

See [`ethics-and-licensing.md`](ethics-and-licensing.md).

---

# Round 03 instrument

```bash
uv run python pipeline/02_clean/build_annotation_worksheets.py --random 120 --difficult 60
# artifacts/round03/annotation/{worksheet-random.tsv,worksheet-difficult.tsv,
#                              reviewer-instructions.md,programme.json}
```

## 8. Why the instrument was rebuilt

Round 03 measured how far the automatic signals fall short, which changed what
the review has to carry. Against a deliberately flipped negation the lexical
aligner scored **AUC 0.487** on held-out data, and against a swapped numeral
**0.524** ([`../research/semantic-alignment.md`](../research/semantic-alignment.md)
§4). Below 0.500 means the corrupted pair tends to score higher than the
correct one.

So the review is not a spot-check on a pipeline that mostly works. On negation
and quantity, which is where meaning most obviously flips, it is the only
instrument this project has.

## 9. Two frames, kept apart

| frame | pairs | purpose | supports a rate? |
|---|---|---|---|
| random | 120 | estimate how often the corpus is wrong | **yes** |
| difficult | 60 | find failure modes | **no** |

The random frame is stratified and seed-determined, reaching **all 36 strata**,
so a defect rate measured on it estimates the corpus's rate. The difficult frame
deliberately over-samples suspect pairs, hardest first by how many independent
concerns they carry, so a rate measured on it estimates nothing.

They are drawn disjoint, written to separate files, and `programme.json` records
`frames_pooled: false`. Pooling them would give a biased sample the authority of
a fair one, and no later reader could detect it from the numbers.

## 10. Seven stratification dimensions

`dataset | domain | length | alignment | lid_confidence | normalization | dialect_uncertainty`

36 distinct strata over 14,236 pairs. Two are worth explaining.

`lid_confidence` takes the **weaker** of the two sides, so a pair the classifier
was sure about in Amharic and unsure about in Oromo is sampled as uncertain.

`dialect_uncertainty` reads `unlabelled` for every row. That is an honest
constant, not an oversight: no source carries a dialect label and Phase E found
none in the evaluation set either. It is kept as a dimension so the gap is
recorded and the sampling spreads across it the moment a label exists.

## 11. Fourteen fields, every level defined

Ordinal: `semantic_equivalence`, `fluency`, `grammar` (1 to 5),
`reviewer_confidence` (1 to 3).

Categorical: `amharic_is_amharic`, `oromo_is_oromo`, `morphology_correct`,
`vowel_length_and_gemination_correct`, `negation_preserved`,
`entities_preserved`, `dialect_observation`, `accept`.

Free text: `suggested_correction`, `reviewer_comment`.

The full rubric with every level's definition is generated to
`artifacts/round03/annotation/reviewer-instructions.md`, so the reviewer reads
the same definitions the code enforces. A level without a definition is not a
rubric level: two reviewers read an undefined "3" differently, and their
disagreement is then measured as a property of the corpus instead of the
instructions.

`unsure` is an allowed answer on every judgement field. Forcing a yes or no
manufactures data where the reviewer had none, and a guess is worse than a gap
because it cannot be told apart from a judgement.

Two fields are new and specific to this pair:
`vowel_length_and_gemination_correct`, because a length error in Afaan Oromoo is
a different word rather than a typo; and `dialect_observation` as a closed
category list rather than free text, so the answers aggregate.

## 12. Two reversals from the Round 02 design

**`automatic_flags` is now withheld.** §4 above shows it to the reviewer, on the
reasoning that they are entitled to know what the pipeline thought. Round 03
reverses that. The pipeline's verdict is measured below chance on negation,
which is exactly where the reviewer's judgement is most needed, so showing it
anchors them to a signal that is wrong there. The stratum still carries the
information for the analysis to join on afterwards, and the reviewer never sees
it. `annotation.Row` has no judgement attributes at all, so there is nowhere for
a pipeline verdict or a generated answer to be written.

**Agreement is quadratically weighted Cohen's kappa, not Krippendorff's alpha.**
§6 above planned alpha for the ordinal columns. Weighted kappa was chosen
instead: with exactly two reviewers and every pair read by both, alpha's
advantages over kappa do not apply, and kappa's arithmetic is auditable by hand,
which matters for a number nobody can sanity-check by eye.

Quadratic weighting means a 4 against a 5 counts as a near miss and a 1 against
a 5 as a full disagreement. Treating a five-point scale as unordered categories
reports two reviewers who nearly agree as two who do not.

## 13. Agreement, adjudication and the undefined case

Every pair goes to **both** reviewers rather than being divided between them.
Splitting would cover more pairs and remove the only check on the reviewers
themselves; agreement cannot be computed on rows one person saw. 180 pairs
become 360 worksheet rows.

Kappa is reported as **undefined, with its reason**, when both reviewers use a
single label throughout. Expected agreement is then 1.0 and the formula divides
by zero: reporting 0.0 would read as total disagreement between two people who
agreed on everything, and reporting 1.0 would claim a chance-corrected result
from no variance at all.

Adjudication allows a one-step ordinal difference and no categorical slack. A 4
against a 5 on a subjective scale is not a dispute about the sentence, and
sending every one to a third reader would bury the real disagreements. Between
`lost` and `scope_changed` there is no distance, so any difference goes.

## 14. Status, and what closes it

| | |
|---|---|
| worksheet rows prepared | 360 |
| rows returned by reviewers | **0** |
| reviewers recruited | **0** of 2 required |
| adjudicator | 1 required |
| human validation complete | **no** |

Recruiting the reviewers is the project owner's task. The code can prepare the
worksheet and compute agreement; it cannot supply the judgements, and generating
them would destroy the only independent check the project has. One reviewer does
not close the blocker either, because a single reading has nothing to be checked
against.

**Preparing a worksheet is not validation.** The blocker is recorded as
`human-validation-absent` at blocking severity in
[`../releases/fidelqubee-corpus-v1-rc1.json`](../releases/fidelqubee-corpus-v1-rc1.json),
so it travels with the corpus rather than living only in prose.

## Round 06 addendum: the pretrained-versus-adapted worksheet

Round 06 adds a second worksheet kind, for comparing two systems rather than
judging one. `pipeline/05_eval/compare_models.py` writes it beside the comparison
payload.

Each row carries the source sentence and **two** candidates, labelled only `A`
and `B`. Which letter is the pretrained model and which is the adapted one is
shuffled per row with the registered seed, and the mapping is written to a
separate `*.worksheet-key.json` that the worksheet itself does not reference. A
reviewer cannot tell which system they are reading, and cannot infer it from
position across rows.

The columns a reviewer fills are `which_is_better_A_B_equal`, per-candidate
adequacy and fluency on 1 to 5, an error category and free notes. `equal` is an
available answer, deliberately: a forced choice between two bad translations
manufactures a preference signal that does not exist.

| | |
|---|---|
| comparison worksheet rows prepared | 40 per direction |
| rows returned by reviewers | **0** |
| reviewers recruited | **0** of 2 required |
| presentation order | shuffled per row, seed 20051208 |
| system identities in the worksheet | none |

The blocker is unchanged and is not reduced by Round 06: **zero annotations
exist**, for the single-system worksheets and for the comparison worksheets
alike. `artifacts/round06/comparison.*.json` reports
`blinded_worksheet.annotations_collected: 0` and
`error_inventory.<system>.human_confirmed: 0` with a note saying the class is
empty by fact rather than by the detectors finding nothing.

**No AI-generated annotation may be entered in these worksheets or reported as
human evaluation.** That includes annotations generated by this project's own
tooling and by any language model. The worksheet payload states it, and the
reason is the one in the section above: the judgement is the only independent
check the project has, and synthesizing it removes the check while leaving
something that looks like it.

What Round 06's mechanical inventory adds is a **side-by-side** count for the
two systems over the same examples: wrong target language, source copying,
adjacent repetition, phrase cycling, changed digit sequences, truncated input,
and the two length-ratio flags. A difference in those counts is a difference in
string properties. It is not a difference in quality, and the comparison payload
does not describe it as one.
