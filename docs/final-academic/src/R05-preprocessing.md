# Data Preprocessing

Each operation below has the same structure: what it does, why it is necessary, and its
measured effect. Raw text is never overwritten; every record carries the raw and normalized
forms, so any decision can be revisited without re-acquiring data.

## Data collection and validation

Every downloaded file is stored unchanged in `data/raw/` with its SHA-256 digest, source URL,
date and byte size in an acquisition manifest; a partial download exits with an error. Stage
2 validates the schema: every record must have both sides, a source identifier and a
document identifier. **Why:** checksums prove the data used is the data acquired, and the
document identifier is required by the split (Section 5.8). The web collection path reads
`robots.txt` first and fails closed if it is unreachable.

## Language identification

Both sides of every pair are classified independently by a character n-gram Naive Bayes
classifier with calibrated confidence. **Why:** mined corpora mislabel languages, and the
project measured wrong-language text among the highest-scoring mined rows. Results:
5,191 Amharic-side mismatches, 2,921 Oromo-side mismatches and 1,043 low-confidence records
were quarantined (**MEASURED**, over 223,434 records). A Latin-script Somali sentence passes
every script check; only language identification catches it.

## Amharic Unicode normalization

@@fig norm | Normalization stages per language. Amber steps depend on the profile; the red step is an invariant asserted in code. **MEASURED structure**, `src/fidelqubee/normalization/`. | normalization-stages.dot | 42%

Ethiopic characters are arranged in series of seven vowel orders with consecutive code
points (for example U+1200 to U+1207, ሀ ሁ ሂ ሃ ሄ ህ ሆ). The `AmharicNormalizer` applies:

- **Homophone folding.** Four series groups are pronounced identically in modern Amharic
  (the *h* group, e.g. ሀ/ሐ/ኀ; the *s* group ሰ/ሠ; the glottal group አ/ዐ; the *ts* group
  ጸ/ፀ). Each is folded to one canonical series. Unicode NFC and NFKC do not do this, because
  these are distinct characters, so it is an explicit linguistic decision. The velar ኸ is
  **not** folded by default, because it is not homophone for all speakers.
- **Wordspace conversion.** The Ethiopic wordspace U+1361 becomes a space; deleting it
  would merge words.
- **Numerals preserved.** Ge'ez numerals are never converted to digits; that would be a
  translation decision.
- **Invisible characters removed** from an explicitly enumerated set of code points.

**Why:** a small corpus cannot afford to learn each spelling of a word separately. Folding
changed 62.46% of Amharic records under the default profile, against 20.59% under the
conservative profile, and created **0** collisions between distinct words (**MEASURED**,
Round 03). Whether it improves translation is research question RQ2 and is not assumed.

## Afaan Oromoo Qubee normalization

The `OromoNormalizer` enforces three rules.

- **No collapsing of repeated letters, ever.** Vowel length and gemination are phonemic. A
  property test checks that the letter-doubling profile of every word is unchanged after
  normalization.
- **Hudhaa folding.** The corpus writes the glottal apostrophe with at least seven
  characters, including U+2019. All are folded to U+0027. This is a correctness fix, not
  tidying: NLLB has no token for U+2019, so `qal’aan` tokenizes to an unknown token. On 819
  sentences, the raw form produces 1,308 unknown tokens and only 268 exact round trips;
  after folding, 819 of 819 round-trip with 0 unknowns.
- **Digraphs kept intact** (`ch`, `dh`, `ny`, `ph`, `sh`), each one sound.

Lowercasing is off by default because it created one measured collision between distinct
words in the expanded profile.

@@tbl profiles | Normalization profiles and their measured effect over 14,236 records. **MEASURED**, Round 03.
| Profile | Language | Records changed | Vocabulary reduction | Collision groups |
|---|---|---:|---:|---:|
| conservative | Amharic | 20.59% | 30 | 0 |
| conservative | Afaan Oromoo | 72.28% | 413 | 0 |
| default | Amharic | 62.46% | 429 | 0 |
| default | Afaan Oromoo | 72.28% | 413 | 0 |
| expanded | Afaan Oromoo | 99.23% | 2,535 | **1** |

## Noise removal and quality filtering

Fourteen quality flags are set on records; only stage 10 decides each record's fate (clean,
quarantined or excluded), so every filter's effect is countable.

@@tbl flags | Main quality flags and their counts over 223,434 records. **MEASURED**, `docs/methodology/data-quality.md`. Records can carry several flags.
| Flag | Records | Disposition | What it catches |
|---|---:|---|---|
| `machine_translated_source` | 208,906 | exclude | MT output posing as human translation |
| `exact_duplicate` | 64,725 | exclude | repeated pairs |
| `near_duplicate` | 5,602 | quarantine | pairs differing by a word or two |
| `length_ratio` | 452 | quarantine | misaligned pairs |
| `digit_mismatch` | 178 | quarantine | numbers differ between sides |
| `encoding_corruption` | 11 | quarantine | mojibake, leaked `b'...'` strings |
| `benchmark_overlap` | 2 | exclude | FLORES-200 sentences |

**Why:** noisy pairs teach wrong mappings. Two flags found real defects in published data:
`digit_mismatch` fired on 68 of 3,521 `aau_jw_daily` records and 0 of `aau_jw_bible`, a
systematic numeral-stripping defect; `encoding_corruption` found literal Python byte strings
inside TICO-19.

## Exact and near-duplicate removal

Exact duplicates are detected on both the raw and the normalized key: raw-only would miss
pairs differing by an invisible character, normalized-only would merge pairs the project
deliberately keeps distinct. Near duplicates use shingle Jaccard similarity within blocks:

@@eq jaccard
$$J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$

where $A$ and $B$ are the sets of character shingles of two sentences. **Why:** duplicates
inflate the corpus, over-weight repeated text, and can carry a test sentence into training.
At 250,000 pairs and above, pairwise comparison becomes too slow and must move to MinHash
with locality-sensitive hashing (**PLANNED**).

## Sentence alignment

The acquired corpora are already sentence-aligned by their publishers, so the project
verifies rather than re-aligns them, through the length-ratio, digit and language checks
above. For new material (mined or pivoted data) an alignment scorer combines IBM Model 1
lexical probabilities (Section 7.1), the length ratio and digit agreement. The measured
Oromo-to-Amharic token ratio is 1.31 on the AAU corpus and 1.41 on OPUS data. Against eight
negative controls, the scorer separates genuine pairs from shuffled ones with held-out AUC
0.9185, but scores **0.4870** on negation-flipped pairs, which is chance level. A lexical
scorer cannot see a missing "not", so mined data must be checked by a native speaker.

## Dataset splitting

The split is a function of the SHA-256 hash of each record's **document** identifier, not of
a random seed. **Why:** (1) it reproduces without storing an index; (2) adding a new source
does not reshuffle existing records; (3) all sentences of one document stay on the same side,
so similar phrasing from one document cannot sit in both train and test. Official splits of
a source are honoured over the ratio rule, because a published test split is what makes
scores comparable.

@@tbl split | Measured split of the 14,236-record Round 03 corpus. **MEASURED**. The planned 90/5/5 rule applies to future stages; TICO-19's official test split is honoured here.
| Split | Records | Share | Religious | Public health |
|---|---:|---:|---:|---:|
| train | 10,932 | 76.79% | 92.51% | 7.49% |
| validation | 569 | 4.00% | 99.47% | 0.53% |
| test | 2,735 | 19.21% | 20.91% | 79.09% |

## Benchmark decontamination and leakage prevention

FLORES-200 is reserved at stage 0. Stage 8 compares every sentence in both languages
against the reserved set; stage 9 checks pairs with their sides swapped, using
direction-agnostic keys, because a bidirectional model sees each pair in both orders;
stage 12 demotes the training copy when a sentence appears in train and a held-out split;
stage 13 **fails the build** if any reserved sentence survives into training. Before
training, 4,018 reserved sentences were checked against the training set: PASS.
**Why:** a model tested on sentences it trained on reports memorization as translation
quality. A check that fails the build cannot be ignored; a check that only prints a warning
can.
