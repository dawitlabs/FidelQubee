# Data pipeline

## 1. Stages

```mermaid
flowchart TD
    S1["1. Acquire<br/>data/raw — immutable"]
    S2["2. Language ID<br/>both sides"]
    S3["3. Structural filters<br/>length, ratio, empties"]
    S4["4. Cross-source dedup"]
    S5["5. Benchmark decontamination<br/>vs FLORES-200 devtest + held-out test"]
    S6["6. Normalize<br/>per-language, audited"]
    S7["7. Document-level split"]
    S8["8. Tokenize + analyse"]
    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
    S5 -.->|"rejected pairs<br/>counted, not discarded silently"| R["reports/"]
    S2 -.-> R
    S3 -.-> R
    S4 -.-> R
```

Every stage reports how many pairs it rejected. **The yield of filtering is a
result, not an implementation detail** — the fraction of the 109,805 mined pairs
that survives is one of Round 02's deliverables, and we will not predict it.

## 2. Stage detail

### 1. Acquire

Writes to `data/raw/<source>/`, once, never edited. Each source gets a manifest
recording source URL, retrieval date, licence (or "not declared"), row count and
a checksum. The corpus itself is never committed; see
[`../research/dataset-registry.md`](../research/dataset-registry.md).

### 2. Language identification — mandatory, not optional

**This stage exists because of a verified defect in the data**, not as
boilerplate. Inspecting the *highest-scoring* rows of the OPUS-NLLB am–om
corpus found two of three had a non-Afaan-Oromoo target (apparently Somali).
See [`../research/dataset-registry.md`](../research/dataset-registry.md) §3.

Rules:

- Both sides are checked. A pair is rejected if either side fails.
- **Margin-score thresholding is not a substitute.** The contamination was found
  in the top-scoring rows, so filtering by score alone would retain it.
- Amharic has a cheap structural check available: Ethiopic script presence. A
  pair whose "Amharic" side contains no Ethiopic is wrong.
- Afaan Oromoo is harder, because Somali is also Cushitic and Latin-script.
  Script checks cannot separate them; a statistical LID model is required.
- A **native-speaker spot-check** of a random sample is required before any
  mined data is trusted, regardless of what the LID model reports.

### 3. Structural filters

Empty or whitespace-only sides, pairs exceeding the model's 1024-position limit,
and implausible length ratios. Thresholds will be **chosen from measured
distributions** in Round 02, not guessed now.

Note one asymmetry already visible in the OPUS counts: the mined corpus has
651,635 Amharic tokens against 916,783 Oromo tokens — roughly 1.41 Oromo tokens
per Amharic token. That is consistent with Amharic packing more morphemes per
orthographic word, so a naive 1:1 length-ratio filter would be wrong.

### 4. Cross-source deduplication

Our sources overlap: the Hub repackaging is OPUS-NLLB, and TICO-19 is
distributed both directly and through OPUS. Deduplication runs across all
sources together, on normalized text, so that formatting differences do not hide
duplicates.

### 5. Benchmark decontamination

FLORES-200 is NLLB-200's own benchmark, and the mined data is web-crawled, so
overlap is plausible rather than hypothetical.

- Training data is deduplicated against **FLORES-200 dev and devtest** and the
  held-out test set.
- Overlap counts are **recorded**, not silently dropped — the number is
  evidence about the corpus.
- Matching is on normalized text to catch near-duplicates that differ only in
  punctuation or homophone spelling.
- `wikimedia` is Wikipedia-derived and therefore the highest-risk source after
  the mined corpus.

### 6. Normalization

Implemented in Round 01. Per-language, each with an audit trail; raw text is
preserved. The Amharic and Afaan Oromoo normalizers are separate and each is
tested to leave the other's script untouched, so a mixed-script field cannot be
mangled by the wrong rule set.

Normalization runs **after** decontamination so that matching happens on a
consistent representation, and **before** splitting so that train and test are
normalized identically.

### 7. Document-level splitting

Where source metadata permits, splits are at **document** level, not sentence
level. TICO-19 has 30 documents, so sentence-level splitting would put sentences
from the same document in both train and test and inflate scores.

Where document provenance is unavailable — the mined corpus has none — this is
recorded as a limitation for that subset rather than papered over.

Splits are seeded and written to disk, so every experiment uses identical data.

### 8. Tokenization analysis

Fertility (subwords per word) and character coverage per language. This is how
the mBART-50 Ethiopic-coverage question gets answered **without any training**,
and how we measure whether NLLB's BPE merges fragment Amharic morphology.

## 3. Directory contract

| Path | Contents | Committed |
|---|---|---|
| `data/raw/` | Acquired sources, immutable | No |
| `data/interim/` | Per-stage filtering output | No |
| `data/processed/` | Final normalized splits | No |
| `data/benchmarks/` | FLORES-200, held-out test | No |
| `artifacts/` | Checkpoints, tokenizers, adapters | No |

`.gitignore` excludes the contents of all five; only `.gitkeep` files are
tracked. CI enforces this with a gate that fails if any corpus or checkpoint
extension appears in `git ls-files`.

## 4. Data flow invariants

1. **`data/raw/` is written once.** Every later stage derives from it, so any
   decision can be revisited by re-deriving rather than re-downloading.
2. **Nothing from `data/benchmarks/` reaches training.** Enforced by stage 5.
3. **Every rejection is counted.** A pipeline that silently drops data cannot be
   reported honestly.
4. **Normalization is re-derivable, not reversible.** Raw text is preserved, so
   any normalization configuration can be re-applied to it from scratch; a
   *normalized* string cannot be returned to its original form, because
   character folding is many-to-one. Normalized text is never edited in place.
5. **Splits are seeded and persisted**, so two experiments differ only in the
   variable under test.
