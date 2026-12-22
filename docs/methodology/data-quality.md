# Data quality: rules, thresholds, and what they actually caught

Every number here was produced by `uv run python pipeline/02_clean/build_corpus.py` and is
stored in `artifacts/corpus/corpus-report.json`. Where a threshold was chosen,
the measurement that chose it is given. Where a rule's precision is unknown, it
says so.

## 1. Principles

1. **Nothing is deleted.** Filters attach flags. A record's disposition is
   decided once, in one place, and every record is written to disk in one of
   three files. 223,434 in, 223,434 out.
2. **Quarantine for judgement calls, exclusion for facts.** An empty side is a
   fact. A language-identification disagreement is a judgement at a threshold, so
   the record is set aside for review rather than dropped.
3. **Flags are additive.** A record rejected for three reasons reports all
   three. The flag counts therefore do not sum to the record count.
4. **A threshold without a measurement is a guess.** §4 gives the one case where
   a default was changed, and why.
5. **Raw text is never modified.** Normalization writes to separate fields.

## 2. Dispositions

| Disposition | Records | Meaning |
|---|---|---|
| **Clean** | **14,236** | Usable, split into train/validation/test |
| Quarantined | 240 | Set aside for human review; recoverable |
| Excluded | 208,958 | Disqualified on an unambiguous ground |
| **Total** | **223,434** | |

`excluded` is dominated by one source excluded in full; see §3.

Per source:

| Dataset | Records | Clean | Quarantined | Excluded | Domain | Licence | Oromo tokens / Amharic token |
|---|---|---|---|---|---|---|---|
| `aau_jw_bible` | 7,917 | **7,834** | 51 | 32 | religious | none declared | 1.345 |
| `aau_jw_daily` | 3,540 | **3,417** | 104 | 19 | religious | none declared | 1.216 |
| `tico19` | 3,071 | **2,985** | 85 | 1 | public health | CC0-1.0 | 1.040 |
| `jeremaion_mt` | 208,906 | **0** | 0 | 208,906 | mixed | none declared | 1.262 |

The Oromo-to-Amharic token ratio is an independently checkable property of the
language pair. Teferra Abate et al. (2018) report **1.31** on their own corpus;
`aau_jw_bible` measures **1.345** here. Two independent measurements agreeing to
within 3% is mutual corroboration that both corpora are what they claim to be.
TICO-19's lower 1.040 is consistent with its different domain and its
English-pivoted production.

## 3. Flags raised

| Flag | Count | Disposition |
|---|---|---|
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

### Why `jeremaion_mt` is excluded in full

Not a threshold decision. Its own README describes the data as
machine-translated, which disqualifies it as training data for a translation
model regardless of its quality: training on another system's output makes this
project a distillation of that system, not a model adaptation. Its measured
properties confirm the provenance claim rather than contradict it:

| Property | `jeremaion_mt` | `aau_jw_bible` | `aau_jw_daily` | `tico19` |
|---|---|---|---|---|
| Records | 208,906 | 7,917 | 3,540 | 3,071 |
| Exact duplicate rate | **30.96%** | 0.38% | 0.54% | 0.03% |
| Amharic side labelled Tigrinya | **2.38%** | 0.06% | 0.03% | 0% |
| Oromo side labelled Somali | **1.22%** | 0.13% | 0.03% | 0% |

A 31% internal duplicate rate, **40× the Tigrinya contamination** of the nearest
human-translated source and **9× the Somali contamination**, is what a
machine-generated bulk corpus looks like. It is retained on disk, flagged and
excluded, so the decision is auditable and reversible.

## 4. The one threshold that was measured rather than assumed

`wrong_script_am` fires when the Ethiopic-letter fraction of the Amharic side
falls below `min_expected_script_fraction`.

The initial default of **0.80** produced **167 false positives** on TICO-19:
correct Amharic public-health prose containing Latin-script technical terms —
`ACE2`, `International Baccalaureate Organization`, drug names. Measuring the
distribution of that fraction over the real corpus:

| Dataset | p01 | min | Records below 0.80 | Records below 0.50 |
|---|---|---|---|---|
| `aau_jw_bible` | 1.000 | 0.875 | 0 | 0 |
| `tico19` | — | 0.164 | 167 | 22 |

Genuine Amharic prose never drops below 0.875 in the religious corpus, while
TICO-19's tail is produced by legitimate technical vocabulary, not by wrong-language
text. The default was changed to **0.50**, which keeps the rule's ability to
catch an actually-Latin sentence while not penalising technical prose. Effect:
flag count **325 → 55**, clean records **14,110 → 14,248**.

The measurement is recorded in the `FilterConfig` docstring so the number cannot
drift away from its justification.

## 5. Filtering precision, assessed on real samples

Reading actual flagged records, rather than trusting the counts:

| Flag | Verdict | Evidence |
|---|---|---|
| `digit_mismatch` | **True positive, and a finding** | Revealed a *systematic numeral-stripping defect in the AAU Oromo side*: 68 of 3,521 records in `aau_jw_daily`, **0** in `aau_jw_bible`. Consistent with the AAU repository's own `action_log`. |
| `encoding_corruption` | **True positive** | 13 occurrences across 223,434 records, all TICO-19: 4 mojibake (`ያልሆነâ€`) and 8–9 Python `bytes` repr leaks (`b'Coronaviruses`, `b'COVID-19`, `b'Bat SARS`). All were passing as clean before the rule was added. |
| `markup`, `url_or_boilerplate` | **True positive** | HTML entities and bare URLs in TICO-19. |
| `wrong_script_am` | **Largely false positive at 0.80, acceptable at 0.50** | See §4. |
| `lid_mismatch_am` / `lid_mismatch_om` | **Mixed** | Many are scientific prose and very short genealogical fragments where the detector abstains. This is why they quarantine rather than exclude. Their distribution is nonetheless informative: the flag concentrates in `jeremaion_mt` exactly as its machine-translated provenance predicts (§3), which is evidence the detector measures something real on this corpus rather than producing noise. |
| `near_duplicate` | **Not assessed** | 5,602 records. Shingle blocking gives it unknown recall; see §7. |

**The `encoding_corruption` rules were derived from the data, not imported.** The
`bytes`-literal pattern requires `b'` preceded by a boundary, space or opening
quote and followed by an uppercase Latin letter or space, because Afaan Oromoo
writes the hudhaa with an apostrophe and a bare `b'` cannot be treated as
corruption. Measured over the corpus's Oromo side, the common letter-apostrophe
bigrams are `a'` (36,584), `y'` (5,870) and `i'` (3,449); `b'` appears only in
the leaked reprs and in one quoted word (`nama 'snob' dha`), which the pattern
correctly does not match.

## 6. Normalization, as an audit trail

Edit counts per rule across the whole corpus. These say which rules actually
fired on real data, which is how the normalization configuration is justified by
evidence rather than by assumption:

| Rule | Edits |
|---|---|
| `om:collapse_whitespace` | 1,113,364 |
| `am:collapse_whitespace` | 840,357 |
| `am:fold_homophones` | 31,559 |
| `om:normalize_hudhaa` | 24,191 |
| `am:normalize_punctuation` | 5,195 |
| `om:normalize_punctuation` | 4,354 |
| `am:wordspace_to_space` | 273 |
| `am:strip_zero_width` | 17 |
| `om:strip_zero_width` | 4 |
| `am:collapse_repeated_full_stop` | 1 |

Two things worth reading off this table. **`om:normalize_hudhaa` firing 24,191
times** confirms that apostrophe-variant inconsistency is a real and large
property of the Oromo data, not a hypothetical one — including U+02BC, which
appears 12,325 times as `aʼ`. And **no rule touches Oromo vowel length or
gemination**, because both are phonemic; `OromoNormalizer` enforces that at
runtime and the property is tested.

Normalization is **auditable and idempotent, not reversible**. Homophone folding
is many-to-one, so `ሐ` and `ሀ` both become `ሀ` and the output cannot identify its
input. Raw text is retained as the only route back. See
[`../research/linguistic-analysis.md`](../research/linguistic-analysis.md).

## 7. Known limitations

1. **Near-duplicate recall is unknown.** Candidates are blocked by shared
   leading shingles, so a pair whose beginnings differ entirely can be missed.
   The method is not exhaustive and is not described as such.
2. **No human validation of any flag.** Every precision judgement in §5 is my
   own reading of samples, not a native speaker's. The instrument that would
   change this is in
   [`human-evaluation.md`](human-evaluation.md) and is awaiting participants.
3. **LID accuracy on this corpus is unmeasured.** The 0.9985 figure was measured
   on TICO-19's clean prose. Accuracy on AAU's religious text is unknown and
   probably lower.
4. **The domain is overwhelmingly religious.** 11,251 of 14,236 clean records
   (79%) are Bible or religious-magazine text. This is a first-order risk to any
   claim about general-domain translation and is not a filtering problem that
   more filtering can fix.
5. **Both high-trust sources are English-pivoted.** TICO-19's two sides are both
   translations of an English source. This is recorded in each record's
   `align_method` rather than hidden, and it means the training data inherits
   English phrasing even though no English is used at translation time.
6. **Pretrained-model contamination cannot be ruled out.** NLLB-200 was trained
   on web-crawled data. Whether its training set already contains FLORES-200 or
   our other sources is outside our ability to verify, so no claim is made that
   evaluation is contamination-free in that sense — only that *our own* pipeline
   does not leak.

## Reproducing

```bash
uv run python pipeline/01_collect/acquire_corpora.py
uv run python scripts/research/evaluate_langid.py
uv run python pipeline/02_clean/build_corpus.py
uv run python scripts/research/corpus_charts.py
```
