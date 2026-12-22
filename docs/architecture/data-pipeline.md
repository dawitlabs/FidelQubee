# Data pipeline

## 1. Stages, as built

The order below is the order `pipeline/02_clean/build_corpus.py` actually executes, which
differs from the Round 01 plan in two ways that matter: **normalization runs
before language identification and filtering** (so every later stage compares
normalized text), and **a leakage-resolution stage runs after splitting**,
because one class of leak is only visible once splits exist (stage 9).

```mermaid
flowchart TD
    S0["0. Reserve benchmarks<br/>FLORES-200 + TICO-19 official test<br/>set aside before anything else"]
    S1["1. Acquire<br/>data/raw/ — immutable, checksummed"]
    S2["2. Load + schema<br/>line-aligned, TSV, multi-parallel join"]
    S3["3. Normalize<br/>per language, edit counts recorded"]
    S4["4. Language ID<br/>both sides, calibrated confidence"]
    S5["5. Quality filters<br/>structure, content, PII, digits, LID"]
    S6["6. Exact dedup<br/>raw AND normalized keys"]
    S7["7. Near dedup<br/>shingle Jaccard, blocked"]
    S8["8. Benchmark decontamination<br/>single sentences, both languages"]
    S9["9. Reverse-direction leakage<br/>direction-agnostic keys"]
    S10["10. Partition on flags<br/>clean / quarantine / excluded"]
    S11["11. Deterministic split<br/>SHA-256 of doc_id"]
    S12["12. Held-out sentence collisions<br/>demote the training copy"]
    S13["13. Leakage gate<br/>HARD FAILURE, not a report line"]
    S14["14. Validate schema, write, report"]

    S0 --> S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9
    S9 --> S10 --> S11 --> S12 --> S13 --> S14
    S3 -.-> R["artifacts/corpus/<br/>per-stage counts"]
    S4 -.-> R
    S5 -.-> R
    S6 -.-> R
    S7 -.-> R
    S8 -.-> R
    S9 -.-> R
    S12 -.-> R
```

A separate, deliberately disconnected path handles web acquisition:

```mermaid
flowchart LR
    W1["robots.txt fetched<br/>fails CLOSED if unreachable"]
    W2["rate limiter<br/>declared crawl delay, with a floor"]
    W3["sitemap discovery<br/>bounded request count"]
    W4["extract title + paragraphs"]
    W5["assess_parallelism()"]
    W6["data/interim/scraped/<br/>CANDIDATES"]
    W1 --> W2 --> W3 --> W4 --> W5 --> W6
    W5 -.->|"parallel = False, always"| X["never reaches data/processed/"]
```

Every stage reports how many records it flagged. **The yield of filtering is a
result, not an implementation detail**, and it is recorded in
[`../methodology/data-quality.md`](../methodology/data-quality.md) rather than
predicted.

**Nothing is deleted at any stage.** Flags accumulate; stage 10 is the only
place a record's disposition is decided, and even then quarantined and excluded
records are written to disk.


## 2. Stage detail

The authoritative execution order is §1. These sections explain *why* each stage
exists, in topic order.

### Acquisition

Writes to `data/raw/<source>/`, once, never edited. Each source gets a manifest
recording source URL, retrieval date, licence (or "not declared"), row count and
a checksum. Only the TICO-19 and OPUS Wikimedia archives are committed, because
their licences permit redistribution; every other corpus stays local. See
[`../research/dataset-registry.md`](../research/dataset-registry.md).

### Language identification — mandatory, not optional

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

### Quality filters

Empty or whitespace-only sides, pairs exceeding the model's 1024-position limit,
and implausible length ratios. Thresholds will be **chosen from measured
distributions** in Round 02, not guessed now.

Note one asymmetry already visible in the OPUS counts: the mined corpus has
651,635 Amharic tokens against 916,783 Oromo tokens — roughly 1.41 Oromo tokens
per Amharic token. That is consistent with Amharic packing more morphemes per
orthographic word, so a naive 1:1 length-ratio filter would be wrong.

### Deduplication, within and across sources

Our sources overlap: the Hub repackaging is OPUS-NLLB, and TICO-19 is
distributed both directly and through OPUS. Deduplication runs across all
sources together, on normalized text, so that formatting differences do not hide
duplicates.

### Benchmark decontamination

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

### Normalization

Implemented in Round 01. Per-language, each with an audit trail; raw text is
preserved. The Amharic and Afaan Oromoo normalizers are separate and each is
tested to leave the other's script untouched, so a mixed-script field cannot be
mangled by the wrong rule set.

Normalization runs **after** decontamination so that matching happens on a
consistent representation, and **before** splitting so that train and test are
normalized identically.

### Document-level splitting

Where source metadata permits, splits are at **document** level, not sentence
level. TICO-19 has 30 documents, so sentence-level splitting would put sentences
from the same document in both train and test and inflate scores.

Where document provenance is unavailable — the mined corpus has none — this is
recorded as a limitation for that subset rather than papered over.

Splits are seeded and written to disk, so every experiment uses identical data.

### Held-out sentence collisions

Added in Round 02 **because the leakage gate failed on real data**, not as a
precaution. Deduplication keys on the *pair*, so two records with different
Amharic sentences but the **same** Afaan Oromoo translation are not duplicates
and both survive. `aau_jw_bible` has no document structure at all — every record
is its own group — so splitting assigns the two copies independently, and the
Oromo target lands in training and in test.

Measured: **two `aau_jw_bible` records**, both cases of two distinct Amharic
verses sharing one Oromo rendering.

The resolution favours the benchmark: the **training** copy is flagged
`benchmark_overlap` and moved to `excluded`, the held-out copy is kept untouched.
Evaluation integrity is worth more than two training pairs, and the excluded
record keeps its text, flags and provenance, so the decision stays auditable.

### Web acquisition, and why it stays separate

`src/fidelqubee/collection/scraping.py` demonstrates a complete polite
acquisition path. It is **not** a corpus source.

`robots.txt` is fetched through the standard library's parser and **fails
closed**: if it cannot be retrieved, permission is treated as absent and nothing
is fetched. The request interval is the site's declared crawl delay or our own
floor, whichever is larger. Discovery is bounded.

The output goes to `data/interim/scraped/` as *candidates*. `assess_parallelism`
returns `parallel = False` in every case it can decide, because document-level
correspondence between two independently published language editions cannot be
established from a crawl. Promotion would require either an upstream alignment
claim or human verification.

### Tokenization analysis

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

`.gitignore` excludes the contents of all five; only `.gitkeep` files, folder
guides and the openly licensed archives in `data/raw/README.md` are tracked. CI enforces this with a gate that fails if any corpus or checkpoint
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
   variable under test. The seed is a fixed string hashed with SHA-256, never
   Python's `hash()`, which is salted per process and would make splits
   irreproducible across runs.
6. **The leakage gate raises, it does not warn.** `assert_no_leakage` is called
   before any output is written, so a contaminated corpus cannot reach disk. It
   checks three things, in increasing breadth: the whole pair in either
   direction, either side's sentence alone, and document membership. The
   single-sided check exists because it caught a real leak the pair-level check
   could not see (stage 12).
7. **Scraped text is never parallel data.** `assess_parallelism` returns
   `parallel = False` unconditionally. Mined candidates live in
   `data/interim/scraped/` and are excluded from every corpus total.
