# Preprocessing and Normalization: Fidel and Qubee

Text normalization is usually a tidying step. For this language pair it is a correctness
problem, and getting it wrong destroys meaning in ways that no later stage can recover and no
automatic metric will report. This chapter states what the two writing systems require, what
the project's normalizers do, what they are forbidden from doing, and what the measured
effect of each profile is.

## Why this is a correctness problem

Two facts set the terms.

**Amharic is written in an abugida.** Each Ethiopic character encodes a consonant and a vowel
together. Several distinct characters are pronounced identically in modern Amharic, so the
same word is written several ways by different writers, and a model that treats them as
distinct learns each spelling separately from a corpus that is already small.

**Afaan Oromoo is written in a Latin orthography where doubling is phonemic.** A doubled
vowel is a long vowel and a doubled consonant is a geminate, and both change the word.
The standard NLP cleanup that collapses repeated characters, which is harmless for English
"soooo", destroys Afaan Oromoo:

```
laafaa   "soft"            ->  collapse repeats  ->  lafa   "earth"
ja'a     "six"             ->  drop the hudhaa   ->  jaa    "love"
```

These are not edge cases invented for a report; they are the reason `OromoNormalizer`
enforces a no-collapse rule at runtime and the test suite asserts letter doubling survives
every transformation.

@@fig normalization-stages | The normalization stages for each language. Amber steps are configurable and off or on by profile; the red step is an invariant the implementation asserts rather than a transformation. The Amharic wordspace is converted, never deleted, and Ge'ez numerals are preserved rather than converted to digits. **MEASURED structure**, read from `src/fidelqubee/normalization/`. | normalization-stages.dot | 92%

## The Ethiopic writing system

The Ethiopic block occupies U+1200 to U+137F, and the project measured 358 of its 384 code
points as attested in its corpus, which is a useful fact in itself: a vocabulary or a
normalizer tested only on common characters is tested on less than the corpus contains.

The block has internal structure that normalization can exploit. Characters are arranged in
series of seven, one per vowel order, so that a consonant's seven forms are consecutive and
the vowel order is the low three bits of the code point. The `ሀ` series runs U+1200 to
U+1207:

@@tbl fidel-series | The `ሀ` series, showing the abugida structure: one consonant, seven vowel orders, consecutive code points. **MEASURED** from the Unicode block; the same structure holds across the block and is what makes a programmatic transliteration or order-change possible.
| Code point | Character | Vowel order |
|---|---|---|
| U+1200 | ሀ | 1st (ä) |
| U+1201 | ሁ | 2nd (u) |
| U+1202 | ሂ | 3rd (i) |
| U+1203 | ሃ | 4th (a) |
| U+1204 | ሄ | 5th (e) |
| U+1205 | ህ | 6th (ə) |
| U+1206 | ሆ | 7th (o) |

### Homophone families

Four groups of Ethiopic consonant series are pronounced identically in modern Amharic: the
*h* group, the *s* group, the glottal group and the *ts* group. A writer may use any member,
and corpora contain all of them.

**Unicode normalization does not fold these.** NFC and NFKC both leave them distinct, because
they are different characters and not compatibility variants. Any folding is an explicit
linguistic decision by this project, which is why it is a configurable step and why RQ2 asks
whether it helps rather than assuming Belay et al.'s (2022) Amharic-English result transfers.

The velar *h* (`ኸ`) is a separate case and is **off by default**: the characters in that
series are not universally homophone with the plain *h* series for all speakers and in all
words, so folding it is a stronger claim than folding the other four, and the project
declines to make that claim without a native speaker.

### Punctuation and numerals

Ethiopic punctuation occupies U+1360 to U+1368. Two rules apply.

**The wordspace U+1361 is converted to a space, never deleted.** It separates words; deleting
it merges them. Converting it is lossy in the sense that the original character is not
recoverable from the normalized text, which is why the raw text is preserved alongside, and
why `wordspace_to_space` is listed as a lossy step in the profile table below.

**Ge'ez numerals are preserved, never converted to Arabic digits.** Converting them would be
a translation decision disguised as normalization, and it would break the digit-sequence
agreement check in Chapter 6 that found a real defect in a source corpus.

## The Qubee orthography

Three requirements, each with its implementation and its evidence.

**Vowel length and gemination are preserved absolutely.** No step collapses repeats. This is
asserted by a property test over the corpus rather than by review: the test applies the full
normalization and checks that the letter-doubling profile of every word is unchanged.

**The hudhaa is a consonant, not punctuation.** It is a glottal stop and it distinguishes
words: `ja'a` (six) from `jaa` (love). The corpus writes it with at least seven different
characters, because writers and sources use whatever apostrophe their keyboard produced,
including U+2019 RIGHT SINGLE QUOTATION MARK. All variants are folded to U+0027 APOSTROPHE.

This fold is a correctness requirement rather than tidying, and Chapter 10 has the
measurement that proves it: NLLB-200's vocabulary has no piece for U+2019, so the raw corpus
form `qal’aan` tokenizes to an unknown token where `qal'aan` tokenizes correctly. On the 819
authorized pairs that is **1,308 unknown tokens** and **268 of 819** Afaan Oromoo sentences
surviving a round trip, against **819 of 819** once the fold runs. The normalizer is what
keeps a phoneme in the sequence the encoder receives.

**Digraphs are units.** `ch`, `dh`, `ny`, `ph` and `sh` each represent one sound. Nothing in
normalization splits them, and Chapter 10 records a tokenizer requirement that penalizes a
vocabulary which does.

## The three profiles

The normalizer is configurable, and three named profiles are used throughout the project so
that every experiment can state which it used.

@@fig normalization-profiles | The measured effect of each normalization profile on each language: the fraction of records changed, the vocabulary reduction, and the number of collision groups created. **MEASURED**, Round 03, over the 14,236-record corpus. | charts/round-03/normalization-profiles.svg | 92%

@@tbl norm-profiles | The three profiles and their measured effects. **MEASURED**: `docs/charts/round-03/statistics.json`. A *collision group* is a set of distinct raw words that normalization maps to the same string; a *pair collision* is two different records becoming identical.
| Profile | Language | Records changed | Vocabulary reduction | Collision groups | Lossy steps |
|---|---|---:|---:|---:|---|
| conservative | amh_Ethi | 20.59% | 30 | 0 | none |
| conservative | gaz_Latn | 72.28% | 413 | 0 | none |
| default | amh_Ethi | 62.46% | 429 | 0 | `fold_homophones`, `wordspace_to_space` |
| default | gaz_Latn | 72.28% | 413 | 0 | as above |
| expanded | amh_Ethi | 62.88% | 429 | 0 | plus `fold_velar_h`, `lowercase` |
| expanded | gaz_Latn | 99.23% | 2,535 | **1** | as above |

Four things in this table drove decisions.

**The conservative profile already changes 72.28% of Afaan Oromoo records**, almost entirely
through the apostrophe fold, which shows how pervasive the hudhaa spelling variation is. It
is not a rare character in a few records; it is in most of them.

**Homophone folding is the step that moves Amharic**, from 20.59% changed to 62.46%. That is
a large intervention in a small corpus, and it is exactly the intervention RQ2 exists to
evaluate. The project does not assume it helps.

**The expanded profile is the only one that creates a collision.** One collision group in
Afaan Oromoo, caused by lowercasing, where two distinct words become identical. The project
records it rather than tolerating it silently, and the expanded profile is not the default.

**No profile produces a pair collision.** Zero across all three, meaning no two records
become the same record under normalization, which would have inflated deduplication counts
and corrupted the split.

## What the normalizer is forbidden to do

@@tbl forbidden | Operations that are standard in NLP pipelines and are prohibited here, with the specific damage each would cause. **VERIFIED** linguistic reasoning; the examples are from the project's linguistic analysis.
| Operation | Why it is prohibited | Concrete damage |
|---|---|---|
| Collapse repeated characters | Vowel length and gemination are phonemic in Qubee | `laafaa` (soft) becomes `lafa` (earth) |
| Strip apostrophes as punctuation | The hudhaa is a consonant | `ja'a` (six) becomes `jaa` (love) |
| Delete the Ethiopic wordspace | It separates words | adjacent words merge into one token |
| Convert Ge'ez numerals to digits | It is a translation decision, not normalization | breaks digit-agreement checks and changes the text |
| Lowercase Afaan Oromoo by default | Creates at least one measured collision | two distinct words become one |
| Fold the velar *h* by default | Not universally homophone | an unverified linguistic claim applied to the whole corpus |
| Apply NFKC | Folds compatibility forms unpredictably across scripts | changes characters the project has not inventoried |
| Strip diacritics generically | The script does not work that way | arbitrary character loss |

## How the guarantees are enforced

Normalization is tested as a set of properties, not as a list of examples.

- **Letter doubling is invariant.** For every word in the corpus, the doubling profile after
  normalization equals the profile before. This is a property test over real data, not a
  handful of cases.
- **Invisible characters are removed, and only those.** The set is enumerated explicitly as
  code points rather than matched by category, so a future Unicode version cannot silently
  widen it.
- **Raw text is preserved.** Every record carries both forms, so any normalization decision
  can be revisited without re-acquiring data.
- **Edit counts are recorded per rule.** The normalization step reports how many times each
  rule fired, which is what makes {{tbl:norm-profiles}} a measurement rather than an
  assertion.

## The twenty requirements

The linguistic specification is twenty numbered requirements, written before the normalizer
and used again in Chapter 10 to evaluate tokenizers. They divide into three groups: `AM-*`
for Amharic, `OM-*` for Afaan Oromoo and `XX-*` for both. Two of them are the blocking
failures Chapter 10 reports against the pretrained vocabulary, and five are recorded as
*undecidable* without a native speaker, which is an honest category that most specifications
lack.

The requirement that matters most in this chapter is the one the normalizer exists to
satisfy: **OM-03**, that the hudhaa must survive into the token sequence. The normalizer
satisfies it by folding U+2019 to U+0027 before the tokenizer ever sees the text. Chapter 10
shows what happens when it does not.
