# Human evaluation: guidelines, instrument, and current status

**Status: AWAITING PARTICIPANTS.** No human judgement exists anywhere in this
repository. No annotation column has been filled. Nothing on this page has been
validated by a speaker of either language.

That sentence is the most important one here. Everything below is a *prepared
instrument*, not a result.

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
uv run python scripts/review_sample.py --size 120 --include-quarantine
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
