# Normalization study

```bash
uv run python scripts/research/normalization_study.py   # artifacts/round03/normalization-study.json
```

A normalization pipeline is a set of claims about which distinctions do not
matter. Each is cheap to assert and expensive to be wrong about, so this study
measures the consequences on the real corpus instead of arguing about them.

**No folding here is reversible.** The raw text is preserved on every record, so
the corpus loses nothing. A normalized string on its own cannot be unfolded,
because the mapping is many-to-one, and nothing in this project describes it
otherwise. The *setting* can be switched off before a run; the *transformation
applied to text* cannot be undone.

## 1. Three profiles

| profile | claim | lossy steps |
|---|---|---|
| conservative | only encoding differences are meaningless: composition form, zero-width and bidi controls, quote and dash variants, Oromo apostrophe variants that all write the hudhaa | none |
| **default** | additionally, the four Fidel homophone families are the same letter here, and ፡ (U+1361) is a space | fold_homophones, wordspace_to_space |
| expanded | additionally, ኸ folds onto ሀ and Oromo case carries nothing | plus fold_velar_h, lowercase |

`default` is what Round 02 built the corpus with. It is listed between the other
two so the comparison reads as a cost curve rather than a defence of the
existing choice.

## 2. Measured on all 14,236 pairs, raw text in

| profile | side | changed | distinct chars | vocabulary | collisions |
|---|---|---|---|---|---|
| conservative | amh_Ethi | 2,931 (20.59%) | 375 to 366 | 50,578 to 50,548 (-30) | **0** |
| conservative | gaz_Latn | 10,290 (72.28%) | 109 to 100 | 37,414 to 37,001 (-413) | **0** |
| default | amh_Ethi | 8,892 (62.46%) | 375 to 336 | 50,578 to 50,149 (-429) | **0** |
| default | gaz_Latn | 10,290 (72.28%) | 109 to 100 | 37,414 to 37,001 (-413) | **0** |
| expanded | amh_Ethi | 8,952 (62.88%) | 375 to 330 | 50,578 to 50,149 (-429) | **0** |
| expanded | gaz_Latn | 14,126 (99.23%) | 109 to 74 | 37,414 to 34,879 (-2,535) | **1 group, 2 sentences** |

Pair-level collisions, where both sides collapse so two distinct records become
one training example: **0** under conservative and default, **0** under expanded.

## 3. Collisions are the measurement that matters

Folding ሐ, ኀ and ሀ together is defensible: they are pronounced identically in
modern Amharic and written interchangeably across sources. It is also
many-to-one, so if two different corpus sentences differ only in which of those
characters they use, normalization makes them the same string and one is
silently a duplicate of the other.

That risk is real in principle and, at this corpus size, **absent in fact**:
zero collisions at sentence level and zero at pair level under the profile in
use. The number is reported rather than the reasoning, because the reasoning
would have been equally comfortable with any answer.

The first collision appears under `expanded`, from lowercasing: two Oromo
sentences differing only in case become identical.

## 4. Why `default` stays

The step from conservative to default costs 429 Amharic types and raises the
changed-sentence rate from 20.59% to 62.46%, and buys a 30-character inventory
reduction with no collisions.

The step from default to expanded costs **2,535 Oromo types**, the first
collision, and the proper-noun case information the cased NLLB-200 checkpoints
can use, and buys a further 6-character reduction. It is not worth it, and the
velar-h fold is a dialectal merger rather than a universal one.

So `default` is kept, now for a measured reason rather than an inherited one.

## 5. Per-rule edits, corrected

| rule | edits | sentences touched |
|---|---|---|
| fold_homophones | 13,359 | 7,595 (53.35%) |
| normalize_punctuation | 5,090 | 2,718 (19.09%) |
| collapse_whitespace | 450 | 411 (2.89%) |
| wordspace_to_space | 63 | 61 (0.43%) |
| strip_zero_width | 21 | 15 (0.11%) |
| collapse_repeated_full_stop | 1 | 1 (0.01%) |

Amharic, `default` profile. The Oromo side is dominated by `normalize_hudhaa`:
17,608 edits over 9,344 sentences (65.64%), which is why its changed-sentence
rate is high under every profile. The hudhaa is a glottal stop written with at
least four different apostrophe characters across sources, and unifying them is
an encoding fix rather than a linguistic claim.

## 6. Two gates that were not gates

Both found by this study, both fixed, both now held in place by mutation tests
(`scripts/research/mutation_campaign.py`).

### 6.1 The vowel-length invariant had a hole at word-initial position

`letter_doubling_profile` matched runs case-sensitively and lowercased the
result afterwards. That looks equivalent to case-folding first and is not: a run
whose two characters differ in case was invisible to it. It read `Eebbaa` as
having **no long vowel at all**, so `Eebbaa` to `Ebbaa` passed the project's
central linguistic gate, which exists precisely to prevent that loss.

Measured exposure: **261 word occurrences across 253 sentences (1.78%)**, among
them `Eeyyee` 47 times, `Eeshiyaa` 20, `Uummataa` 17, `Uumaa` 13, `Eebla` 11,
`Eenyu` 10, `Aanaa` 10. Word-initial long vowels are common in Afaan Oromoo and
word-initial is exactly where capitalisation happens.

Now case-folded before matching, which is both the correct reading of a phonemic
invariant (vowel length is phonemic, case is not) and strictly stronger. Five
real corpus words are pinned as mutation tests, and none of them fired before
the fix.

### 6.2 The invisible-character set was too narrow

It covered U+200B to U+200F and U+FEFF, and missed **U+2060 WORD JOINER**, which
survived normalization in 8 Amharic records. An invisible character inside a word
produces a token that is byte-distinct from, and visually identical to, another,
which is the whole reason the rule exists.

The set is now the default-ignorable characters that occur in text, each written
as a code point with its Unicode name because they are unreviewable otherwise,
and every entry is tested to actually be removed.

### 6.3 And an audit trail that inflated

`collapse_whitespace` used `re.subn`, which counts every run it rewrites,
including a single space rewritten as a single space. It reported **14,231 of
14,236** Amharic sentences touched where it changed **358**, a factor of forty.
An audit trail that inflates is worse than none, because it is the number that
gets quoted. It now counts runs that actually differ.

All three corrections change normalized output, so the Round 02 corpus files
were left untouched and the rebuild belongs to a versioned release:
[`corpus-versioning.md`](corpus-versioning.md).

## 7. Residual unexpected characters

After `default` normalization: **72** occurrences on the Amharic side, **33** on
the Oromo side. Not corruption:

| character | count | what it is |
|---|---|---|
| U+2215 DIVISION SLASH | 37 | a slash variant |
| U+2060 WORD JOINER | 0 | was 8, now removed |
| Greek α β γ | 8 | scientific notation |
| CJK 武 肺 汉 漢 炎 | 6 | Wuhan and Hubei in the COVID-19 material |
| U+00B0 DEGREE SIGN | 5 | temperatures |

"Unexpected" here means outside the expected script plus digits and ordinary
punctuation. A Latin acronym inside Amharic prose is expected content and is not
counted; what this finds is residue worth looking at.

## 8. No stemming, in either language

Amharic is root-and-pattern and Afaan Oromoo is agglutinative. Both have
obvious-looking affixes to strip and neither has a validated segmenter available
here, so stripping them would be a linguistic claim with no evidence behind it.
Morphology is left to subword tokenization, which is Round 04's work.
