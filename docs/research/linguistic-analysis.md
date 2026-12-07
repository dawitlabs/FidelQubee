# Linguistic analysis: Amharic and Afaan Oromoo

The two languages in this project are unrelated, use different scripts and
inflect differently. Amharic (አማርኛ) is Ethio-Semitic and written in Ethiopic
(Fidel), an abugida. Afaan Oromoo is Cushitic and written in Latin script
(Qubee). Both belong to the Afroasiatic family, but they are not mutually
intelligible and share no orthography.

## How claims here are labelled

| Label | Meaning |
|---|---|
| **[VERIFIED]** | Mechanically checked in Round 01 against the Unicode database or model source, with the command recorded in [`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md) |
| **[SOURCED]** | Stated by a cited publication |
| **[NEEDS VALIDATION]** | Requires a competent native speaker before we rely on it |

Nothing in this document should be read as settled native-speaker judgement
unless it is marked **[VERIFIED]** or **[SOURCED]**. **No member of the project
has yet been confirmed as a competent speaker of Afaan Oromoo**, which is the
single largest methodological risk in the project and is tracked as a blocker in
[`../rounds/ROUND_01_REPORT.md`](../rounds/ROUND_01_REPORT.md).

---

# Part 1 — Amharic (`amh_Ethi`)

## 1.1 The Ethiopic writing system

Ethiopic is an **abugida**: each character encodes a consonant–vowel syllable
rather than a single phoneme. A consonant appears in a series of forms, one per
vowel, produced by modifying the base shape. The orders are conventionally
numbered 1–7, with additional labialized forms.

**[VERIFIED]** The `ሀ` series, read directly from the Unicode database:

| Order | Char | Code point | Unicode name |
|---|---|---|---|
| 1 (ግዕዝ) | ሀ | U+1200 | ETHIOPIC SYLLABLE HA |
| 2 (ካዕብ) | ሁ | U+1201 | ETHIOPIC SYLLABLE HU |
| 3 (ሣልስ) | ሂ | U+1202 | ETHIOPIC SYLLABLE HI |
| 4 (ራብዕ) | ሃ | U+1203 | ETHIOPIC SYLLABLE HAA |
| 5 (ኃምስ) | ሄ | U+1204 | ETHIOPIC SYLLABLE HEE |
| 6 (ሳድስ) | ህ | U+1205 | ETHIOPIC SYLLABLE HE |
| 7 (ሳብዕ) | ሆ | U+1206 | ETHIOPIC SYLLABLE HO |
| 8 | ሇ | U+1207 | ETHIOPIC SYLLABLE HOA |

Rows are laid out in blocks of 8 code points, so **the syllable order is the low
three bits of the code point**. This is load-bearing for us: it is how the
normalizer's homophone table stays row-aligned, and `test_homophone_mapping_preserves_syllable_order`
asserts exactly this property, so a mistyped code point fails the suite.

### Unicode block coverage

**[VERIFIED]** Assigned code points per block, under Unicode 16.0.0:

| Block | Range | Assigned |
|---|---|---|
| Ethiopic | U+1200–U+137F | 358 / 384 |
| Ethiopic Supplement | U+1380–U+139F | 26 / 32 |
| Ethiopic Extended | U+2D80–U+2DDF | 79 / 96 |
| Ethiopic Extended-A | U+AB00–U+AB2F | 32 / 48 |
| Ethiopic Extended-B | U+1E7E0–U+1E7FF | 28 / 32 |

Amharic itself uses a subset of the main Ethiopic block. The Extended blocks
cover other languages written in Ethiopic, so a scraped corpus containing them
is a signal of mixed-language content rather than of Amharic.

**[VERIFIED]** The Unicode database version is part of the environment and
affects character-level processing: the project's pinned Python 3.13.18 ships
Unicode **15.1.0**, while the system Python 3.14.8 ships **16.0.0**. Every
character in our homophone table exists and is correctly named in both, which
the test suite confirms by asserting against the *running* database rather than
a hardcoded expectation.

## 1.2 Homophone normalization — the central Amharic decision

Several distinct Fidel characters are pronounced identically in Modern Standard
Amharic. Their distribution is largely etymological, inherited from Ge'ez, and
in practice writers vary. The same word can therefore be spelled several ways,
splitting what should be one token into several and wasting the model's limited
capacity for the language.

**[VERIFIED]** The four families we fold, confirmed against the Unicode database:

| Family | Members | Folded to | Phonetic value |
|---|---|---|---|
| h | ሀ U+1200, ሐ U+1210, ኀ U+1280 | ሀ U+1200 | /h/ |
| s | ሠ U+1220, ሰ U+1230 | ሰ U+1230 | /s/ |
| glottal / pharyngeal | አ U+12A0, ዐ U+12D0 | አ U+12A0 | /ʔ/ or zero |
| ts | ጸ U+1338, ፀ U+1340 | ጸ U+1338 | /tsʼ/ |

Folding applies across the whole row, not just order 1: `ሐ→ሀ` implies `ሑ→ሁ`,
`ሒ→ሂ`, `ሓ→ሃ` and so on.

### Unicode does not do this for us

**[VERIFIED]** This is the fact that determines the implementation. Ethiopic
homophones carry **no canonical or compatibility decomposition**, so neither NFC
nor NFKC merges them:

```
ሐ vs ሀ: NFC-equal=False  NFKC-equal=False  decomposition('ሐ')=''
ሠ vs ሰ: NFC-equal=False  NFKC-equal=False
ዐ vs አ: NFC-equal=False  NFKC-equal=False
ፀ vs ጸ: NFC-equal=False  NFKC-equal=False
```

Furthermore, **zero** code points in U+1200–U+139F change under NFKC at all.
Two consequences:

1. Homophone folding must be an explicit, documented, project-owned mapping.
   There is no standard to defer to, which makes it a research decision we must
   justify and be able to switch off.
2. NFKC is *safe* to apply to Ethiopic — it will not silently mangle it — but it
   is not *sufficient*.

`test_unicode_normalization_alone_does_not_fold_homophones` encodes this so the
rationale cannot quietly rot.

### Justification and the opposing cost

**[SOURCED]** Belay et al. (2022, [arXiv:2210.15224](https://arxiv.org/abs/2210.15224))
report that Amharic homophone normalization **improved** BLEU in both directions
of Amharic–English NMT. That is the strongest published support for folding, and
it is why folding is on by default.

The cost is real and must be stated: folding is **lossy and irreversible**. It
erases a genuine orthographic distinction, and for a small number of word pairs
distinguished only by homophone choice it creates true ambiguity. It also means
a normalized system can never reproduce source orthography exactly on the
Amharic output side. This is why:

- raw text is always preserved and never overwritten;
- folding is a constructor flag, not a hardcoded step;
- normalization is a **controlled experiment** in
  [`../methodology/experimental-design.md`](../methodology/experimental-design.md),
  not an assumption. Belay et al.'s result is for Amharic–English, and we must
  not assume it transfers to Amharic–Afaan Oromoo.

### Reversible, auditable, idempotent: three different properties

Round 01 called folding "reversible by flag". **That was wrong**, and the error
was a conflation of three properties that must be kept apart. Definitions, as
this project uses them:

| Property | Definition | Holds for folding? |
|---|---|---|
| **Reversible** | A function `g` exists such that `g(normalize(x)) == x` for all `x`, using **only the normalized output** | **No** |
| **Auditable** | The raw input is retained, and which rules ran with how many edits each is recorded | **Yes** |
| **Idempotent** | `normalize(normalize(x)) == normalize(x)` | **Yes** |

**Why folding cannot be reversible.** The mapping is **many-to-one**. `ሀ`
(U+1200), `ሐ` (U+1210) and `ኀ` (U+1280) all normalize to `ሀ`. Given the output
`ሀ`, no function can know which of the three produced it, because the
information was discarded. This is a property of the mapping, not a limitation
of our implementation, and no amount of engineering removes it.

**What the flag actually controls.** `fold_homophones=False` means the
transformation is **not applied**. It does not undo an application. The *decision*
is revisable before a run; the *transformation* is not invertible after one.
Re-deriving a differently normalized corpus means re-running normalization over
the **preserved raw text**, which is why raw text is retained rather than
discarded.

**Where this is enforced.** `NormalizationResult` carries `raw` verbatim
alongside `text` and a per-rule edit count, and
`tests/unit/test_normalization_properties.py` pins each of the three properties
separately, including a test asserting that distinct inputs collide on a single
output. Qubee normalization performs **no many-to-one letter mapping at all** and
so loses no phonemic information; its only many-to-one step unifies seven
apostrophe variants to one hudhaa, which discards an encoding choice rather than
a phoneme.

### The contested case: ኸ (KXA)

**[NEEDS VALIDATION]** The `ኸ` series (U+12B8–U+12BE) is treated by many
analyses as a **distinct phoneme** (a velar fricative), not a homophone of `ሀ`.
Folding it is therefore more aggressive than the four families above. We
implement it as `fold_velar_h`, **off by default**, and
`test_velar_h_series_is_not_folded_by_default` pins that. Whether to enable it
is an open question for native-speaker review and a candidate ablation.

## 1.3 Punctuation and word segmentation

**[VERIFIED]** Ethiopic punctuation in U+1360–U+1368:

| Code point | Char | Name |
|---|---|---|
| U+1360 | ፠ | ETHIOPIC SECTION MARK |
| U+1361 | ፡ | ETHIOPIC WORDSPACE |
| U+1362 | ። | ETHIOPIC FULL STOP |
| U+1363 | ፣ | ETHIOPIC COMMA |
| U+1364 | ፤ | ETHIOPIC SEMICOLON |
| U+1365 | ፥ | ETHIOPIC COLON |
| U+1366 | ፦ | ETHIOPIC PREFACE COLON |
| U+1367 | ፧ | ETHIOPIC QUESTION MARK |
| U+1368 | ፨ | ETHIOPIC PARAGRAPH SEPARATOR |

**U+1361 ፡ is a *word* separator, not sentence punctuation.** Modern Amharic
usually uses a space instead, but older and liturgical text uses ፡. Treating it
as punctuation and **deleting** it would merge two words into one. The normalizer
therefore **converts it to a space**, and
`test_wordspace_becomes_a_space_rather_than_being_stripped` pins that behaviour.
This is the clearest example in the project of a normalization operation that
destroys meaning if done carelessly.

`።` (U+1362) is the sentence terminator and is preserved; it is the primary
signal for sentence segmentation of Amharic text.

### Ge'ez numerals

**[VERIFIED]** U+1369–U+137C encode Ge'ez numerals with Unicode numeric values:
፩=1 … ፱=9, ፲=10, ፳=20 … ፺=90, ፻=100, ፼=10000. Note there is **no zero** and the
system is not positional. These carry meaning and must not be stripped;
`test_geez_numerals_are_preserved` pins this. Whether to transliterate them to
Arabic numerals is an open preprocessing question, deferred.

## 1.4 Morphology

**[SOURCED]** Amharic is a morphologically rich Ethio-Semitic language with
**root-and-pattern (templatic)** verb morphology: a consonantal root, typically
triconsonantal, is interleaved with vowel patterns to mark tense, aspect and
derivation. Inflection is **non-concatenative**, so a stem change is not a
substring operation.

Amharic additionally uses heavy affixation, and a single orthographic word may
carry subject agreement, object agreement, negation, definiteness, case and
prepositions. One Amharic word can correspond to a multi-word phrase in Afaan
Oromoo or English.

**[NEEDS VALIDATION]** Specific root–pattern analyses and segmentations of
individual words are not asserted in this document. Producing them reliably
requires either a native speaker or a morphological analyser, and Round 01
produced neither. The morphological error taxonomy in
[`../methodology/evaluation-protocol.md`](../methodology/evaluation-protocol.md)
is therefore defined over *observable error categories* rather than over a
theory of Amharic morphology we have not validated.

Two engineering consequences, both independent of the open linguistic questions:

1. **BLEU is structurally unfair here.** A token differing by one affix scores
   zero credit, so word-level n-gram precision understates partially correct
   output. This is the core reason chrF++ is reported alongside BLEU.
2. **Subword segmentation will cut across morphemes.** BPE merges are
   frequency-driven, not morphological, so there is no reason to expect NLLB's
   segmentation to respect Amharic morpheme boundaries. Measuring this, rather
   than assuming it, is the point of the tokenization analysis.

## 1.5 Orthographic variation beyond homophones

**[NEEDS VALIDATION]** Other variation reported in the Amharic NLP literature
and expected in scraped text, listed here as hypotheses to measure rather than
facts to act on:

- labialized forms written as a sequence versus a single character;
- gemination not marked in the orthography at all, so it must be inferred;
- inconsistent use of ፡ versus space in older text;
- mixed Arabic and Ge'ez numerals;
- legacy pre-Unicode encodings in older web archives, which can produce
  mojibake rather than valid Ethiopic.

**Planned measurement, not assumption:** Round 02 will report the observed
frequency of each pattern in our actual collected corpus. Normalization rules
will be added only where the data shows the pattern occurring.

---

# Part 2 — Afaan Oromoo (`gaz_Latn`)

## 2.1 Qubee: the Latin orthography

Afaan Oromoo has been officially written in **Qubee**, a Latin-script
orthography, since 1991. It is a Cushitic language and, **[SOURCED]** per Chala
et al. (2021, [arXiv:2102.07539](https://arxiv.org/abs/2102.07539)), "the most
widely spoken language in the Cushitic family by more than fifty million people
in the Horn and East Africa", while remaining "surprisingly resource-scarce from
a technological point of view."

Qubee is close to phonemic, which has a direct engineering consequence: **almost
nothing in Qubee spelling is decorative.** Doubled letters, apostrophes and
digraphs all carry phonemic content. This is the opposite of the situation in
Amharic, where the homophone families are genuinely redundant.

## 2.2 Vowel length and gemination — the rule that must not be broken

Qubee writes two phonemic contrasts with **doubled letters**:

- **Vowel length.** Five vowel qualities, each short or long. Length is written
  by doubling: `a` vs `aa`, `i` vs `ii`, `u` vs `uu`, `e` vs `ee`, `o` vs `oo`.
- **Consonant gemination.** Written by doubling the consonant: `d` vs `dd`,
  `n` vs `nn`, `r` vs `rr`.

Both are **contrastive**: they distinguish words.

**This makes naive "repeated character" cleanup an act of data destruction, not
cleaning.** Such cleanup is a common preprocessing default — it is appropriate
for social-media elongation in English (`soooo` → `so`) — and applying it to
Qubee is the single most damaging mistake available in this project.

**[VERIFIED]** Demonstrated mechanically, by running a naive
`re.sub(r'(.)\1+', r'\1', ...)` over Qubee words:

| Input | After naive collapse | Effect |
|---|---|---|
| `laafaa` | `lafa` | merged with a different word |
| `baddee` | `bade` | merged with a different word |
| `haaraa` | `hara` | merged with a different word |
| `jaala` | `jala` | merged with a different word |
| `baree` | `bare` | merged with `barre` |
| `barre` | `bare` | merged with `baree` |

The collapse behaviour is verified; **[NEEDS VALIDATION]** the glosses of these
specific words (for example `lafa` as "ground/earth" against `laafaa` as "soft")
are our understanding and await native-speaker confirmation. The *orthographic
contrast* does not depend on the glosses being right, and that is what the code
and tests rely on.

### How this is enforced rather than documented

A comment cannot prevent this bug, so the invariant is executable:

- `OromoNormalizer` contains **no** de-duplication rule.
- `assert_preserves_letter_doubling` compares the letter-doubling profile before
  and after normalization and raises `ValueError` if any run length changed. It
  runs on every call by default.
- `test_the_doubling_guard_rejects_a_collapsing_transformation` is a **negative
  control**: it proves the guard actually fires rather than assuming it does.
- **[VERIFIED]** The guard was mutation-tested in Round 01: adding a collapsing
  rule to the normalizer turned **24 tests red**, including the runtime guard.
  Evidence in [`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md).

## 2.3 Digraphs

**[SOURCED]** Qubee uses digraphs where two Latin letters denote one phoneme:
`ch`, `dh`, `ny`, `ph`, `sh`. `dh` and `ph` represent implosive/ejective
consonants that have no single-letter Latin equivalent.

Engineering consequences:

- A digraph must never be split by a character-level operation that assumes one
  letter equals one phoneme.
- `ph` is **not** English /f/, and `dh` is **not** English /ð/. A transliteration
  or romanization step borrowed from another language will corrupt them.
- Subword tokenization may split a digraph across tokens. That is not
  automatically wrong — the model can learn it — but it is worth measuring,
  because it inflates token counts for Afaan Oromoo and competes for sequence
  length.
- Gemination of a digraph interacts with doubling rules; **[NEEDS VALIDATION]**
  we do not assert how geminated digraphs are written and will not implement any
  rule touching them without validation.

`test_digraphs_are_left_intact` pins that normalization does not disturb them.

## 2.4 The hudhaa (glottal stop)

**[SOURCED]** The glottal stop, *hudhaa*, is a phoneme of Afaan Oromoo and is
written with an apostrophe.

The practical problem is encoding, not linguistics: real text uses whichever
apostrophe-like character the writer's keyboard produced. **[VERIFIED]** The
normalizer maps these to a single ASCII apostrophe U+0027:

| Code point | Name |
|---|---|
| U+2018 | LEFT SINGLE QUOTATION MARK |
| U+2019 | RIGHT SINGLE QUOTATION MARK |
| U+02BC | MODIFIER LETTER APOSTROPHE |
| U+02BB | MODIFIER LETTER TURNED COMMA |
| U+00B4 | ACUTE ACCENT |
| U+0060 | GRAVE ACCENT |
| U+2032 | PRIME |

This is a genuinely safe normalization: it unifies encodings of one phoneme
without changing the phoneme inventory. The hudhaa is **never deleted** —
`test_hudhaa_is_not_deleted` pins that, since deleting it would remove a
phoneme.

**[NEEDS VALIDATION]** U+2019 is ambiguous in mixed text: it is also an English
right single quote. In a sentence containing an English quotation, mapping it to
a hudhaa is wrong. We accept this for now because Afaan Oromoo text dominates
the field, and flag it as a known limitation to measure on real data.

## 2.5 Morphology

**[SOURCED]** Afaan Oromoo is **agglutinating** and morphologically rich. It
marks case, number and definiteness, and verbs agree with their subject.
Morphemes concatenate, in contrast to Amharic's root-and-pattern system.

The typological contrast is the interesting part for this project, and it is
what the morphological error analysis exists to probe:

| | Amharic | Afaan Oromoo |
|---|---|---|
| Family | Ethio-Semitic | Cushitic |
| Script | Ethiopic (abugida) | Latin (Qubee) |
| Verb morphology | Root-and-pattern, non-concatenative | Agglutinating, concatenative |
| Length/gemination in spelling | Not written | Written by doubling |
| Homophonous letters | Yes, four families | Essentially no |

**[NEEDS VALIDATION]** Word-order typology, specific affix inventories and the
case system are deliberately **not asserted here**. They are commonly described
in reference grammars we did not consult in Round 01, and stating them from
memory is exactly the fabrication this project forbids. Round 02 will either
cite a grammar or mark them unresolved.

Because the two languages encode comparable information so differently, a
one-to-one token correspondence should not be expected in either direction. This
is a further argument for chrF++ over BLEU and for a morphological error
taxonomy over a single score.

## 2.6 Dialect and regional variation — the `gaz_Latn` question

**[VERIFIED]** NLLB-200 and FLORES-200 use `gaz_Latn`, which is **West Central
Oromo** specifically: ISO 639-3 `gaz`, not the macrolanguage `orm`. The FLORES-101
to FLORES-200 code map records this refinement explicitly, mapping
`gaz_Latn → orm`, meaning FLORES-101's generic "Oromo" was narrowed to West
Central Oromo in FLORES-200.

**[NEEDS VALIDATION] — this is a genuine unresolved feasibility issue, not a
formality.** Afaan Oromoo has several major varieties. West Central Oromo is the
largest and is generally taken as the basis of the written standard, so
`gaz_Latn` is very likely the right code for standard written Afaan Oromoo. But
we have **not** verified:

1. whether the Afaan Oromoo in our candidate corpora is West Central Oromo, or
   mixes varieties;
2. whether variety differences in *written standard* text are large enough to
   affect translation quality, as opposed to differences in speech;
3. whether NLLB-200's `gaz_Latn` training data was itself variety-consistent.

Until a competent speaker reviews a sample, `gaz_Latn` is the **only defensible
choice** — it is the sole Oromo code in the model, so there is no alternative to
weigh — but the adequacy question stays open and is reported as a limitation.
**[VERIFIED]** There is exactly one Oromo code among NLLB's 202; `orm` is not a
usable alternative because the model does not have it.

## 2.7 Case

Case is **preserved by default**. The NLLB-200 checkpoints are cased, so
lowercasing would discard proper-noun information the model can use. Lowercasing
is available as `lowercase=True` for tokenization analysis, and
`test_lowercasing_still_preserves_doubling` confirms it still respects the
doubling invariant.

---

# Part 3 — Normalization operations that could destroy meaning

Required by the brief, and the most important table in this document. Each row
is a transformation that looks like cleaning and is not.

| Operation | Language | What it destroys | Our decision |
|---|---|---|---|
| Collapse repeated vowels (`aa`→`a`) | Afaan Oromoo | Phonemic vowel length; merges distinct words | **Never.** Blocked by `assert_preserves_letter_doubling`, mutation-tested |
| Collapse repeated consonants (`dd`→`d`) | Afaan Oromoo | Phonemic gemination; merges distinct words | **Never.** Same guard |
| Delete apostrophes | Afaan Oromoo | The hudhaa, a phoneme | **Never.** Variants unified, never removed |
| Split a digraph (`dh`, `ph`, `ny`, `ch`, `sh`) | Afaan Oromoo | One phoneme becomes two wrong ones | Not performed; pinned by test |
| Lowercase | Afaan Oromoo | Proper-noun information a cased model uses | Off by default; opt-in |
| Strip ፡ U+1361 as punctuation | Amharic | A **word boundary**; merges two words | Converted to a space, never deleted |
| Strip Ge'ez numerals | Amharic | Numeric content | Preserved |
| Fold homophones | Amharic | A genuine orthographic distinction; **irreversible** | **On by default and switchable by flag.** The *flag* is reversible; the *transformation* is not. Justified by Belay et al. (2022) and treated as a controlled experiment |
| Fold ኸ (KXA) onto ሀ | Amharic | Arguably a distinct phoneme | **Off by default**; open question |
| Apply NFKD / aggressive compatibility decomposition | Both | Could decompose Latin diacritics unpredictably | Only NFC is applied. **[VERIFIED]** NFKC changes no character in U+1200–U+139F, so this is a conservative choice rather than a necessary one |
| Strip all non-ASCII | Afaan Oromoo | Nothing in pure Qubee, but silently deletes any Amharic in a mixed field | Not performed; mixed-script detection belongs to data filtering, not normalization |
| Unicode-normalize across scripts with one rule | Both | Applies Amharic logic to Qubee or the reverse | Separate normalizers per language. Each is tested to leave the other's script untouched |

---

## Open questions for native-speaker validation

Carried into [`../rounds/ROUND_01_REPORT.md`](../rounds/ROUND_01_REPORT.md) as
blockers.

1. Does `gaz_Latn` (West Central Oromo) adequately represent our intended Afaan Oromoo corpus? (§2.6)
2. Should `ኸ` (KXA) be folded onto `ሀ`? (§1.2)
3. Are the glosses of the Qubee minimal pairs in §2.2 correct?
4. How is gemination of a digraph written in standard Qubee? (§2.3)
5. In mixed Afaan Oromoo and English text, how should U+2019 be disambiguated between hudhaa and quotation? (§2.4)
6. Which of the orthographic variation patterns in §1.5 actually occur in modern Amharic web text, and how often?
