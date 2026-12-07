# Round 02 verification evidence

Raw command output. Every claim in
[`ROUND_02_REPORT.md`](ROUND_02_REPORT.md) traces to a block here.

Machine: 4 logical cores (i5-6300U), ~15.5 GiB RAM, no CUDA GPU. All work
CPU-only. No model was trained.

## 1. Gates

### `ruff check`

```
$ uv run ruff check src scripts tests --output-format=concise
All checks passed!
```

### `ruff format --check`

```
$ uv run ruff format --check src scripts tests
52 files already formatted
```

### `mypy` (strict, `disallow_any_explicit`)

```
$ uv run mypy
Success: no issues found in 52 source files
```

### `pytest`

```
$ uv run pytest tests/ -q
389 passed
```

The five test modules that existed before this round account for 100 of those:

```
$ uv run pytest $(git ls-files 'tests/**/test_*.py' | tr '\n' ' ') -q
100 passed
```

**Round 02 adds 289 tests** across eight new modules, including one integration
module that drives the whole pipeline over a corpus with a defect planted at
every stage.

### Lockfile

```
$ uv lock --check
Resolved 160 packages in 6ms
```

### Secrets

```
$ git ls-files -z | xargs -0 grep -lIE '(sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})'
(no output)
```

`.env.example` is tracked and no new environment variable was introduced this
round.

## 2. Hygiene gates

### No agent instruction files tracked

```
$ git ls-files | grep -iE 'CLAUDE|AGENTS|GEMINI|CODEX|cursor|windsurf|aider|copilot-instructions|\.claude/|\.codex/'
(no output)
```

### No corpora, checkpoints or tokenizer binaries tracked

```
$ git ls-files | grep -iE '\.(jsonl|tsv|zip|gz|model|bin|safetensors|pt|ckpt|parquet)$'
(no output)
```

### No repository licence added

```
$ git ls-files | grep -iE '^LICENSE|^COPYING'
(no output)
```

A licence requires the owner's explicit approval and has not been added.

## 3. Acquisition

```
$ uv run python scripts/acquire_corpora.py
...
ACQUIRE EXIT CODE: 1
```

Exit code 1 is **correct**: two of seven registered sources are unavailable and
a partial acquisition must not report success.

| Source | Status | Notes |
|---|---|---|
| `aau_jw_bible` | complete | GitHub, 2 files |
| `aau_jw_daily` | complete | GitHub, 2 files |
| `tico19` | complete | `tico19-testset.zip` |
| `flores200` | complete | `flores200_dataset.tar.gz` |
| `jeremaion_mt` | complete | 1 file |
| `yeswa_stories` | **blocked** | NOODL licence, access blocked |
| `ethiomt` | **not released** | English-paired only; no am–om subset |

Total acquired: ~63 MB. Every file's SHA-256 is recorded in
`data/raw/acquisition-manifest.json`.

Re-running reports `reused` for every file with no re-download, which is the
offline-reuse path working.

## 4. Language identification

```
$ uv run python scripts/evaluate_langid.py
```

Fitted on TICO-19 official `dev` (971 per language), measured on official `test`
(2,100 per language, 10,500 total).

```
full sentence:  10,484 / 10,500 correct   accuracy 0.9985
  amh  precision 0.9995  recall 0.9971
  eng  precision 0.9934  recall 1.0000
  gaz  precision 0.9995  recall 0.9995
  som  precision 1.0000  recall 0.9995
  tir  precision 1.0000  recall 0.9962

negative control (script detection only, 2-way):
  9,627 / 10,500 correct   accuracy 0.9169

by sentence length:
   1 word   accuracy 0.7130
   2 words  accuracy 0.9413
   3 words  accuracy 0.9773
   5 words  accuracy 0.9891
  10 words  accuracy 0.9959
  20 words  accuracy 0.9980
  full      accuracy 0.9985
```

The Somali-labelled-as-Oromo confusion, the one that matters most here, occurs
**once in 10,500**.

## 5. Corpus build

```
$ uv run python scripts/build_corpus.py

reserving benchmarks before anything else
  flores200 dev: 997 pairs reserved
  flores200 devtest: 1012 pairs reserved

loading training-candidate sources
  aau_jw_bible:  {'records': 7917,   'lines_read': 7917,   'skipped_blank': 0}
  aau_jw_daily:  {'records': 3540,   'lines_read': 3540,   'skipped_blank': 0}
  tico19 dev:    {'records': 971,    'lines_read': 971,    'skipped_blank': 0}
  tico19 test:   {'records': 2100,   'lines_read': 2100,   'skipped_blank': 0}
  jeremaion_mt:  {'records': 208906, 'lines_read': 208906, 'skipped_blank': 0} (all flagged machine-translated)

223,434 candidate records loaded

normalizing
  om:collapse_whitespace             1,113,364 edits
  am:collapse_whitespace               840,357 edits
  am:fold_homophones                    31,559 edits
  om:normalize_hudhaa                   24,191 edits
  am:normalize_punctuation               5,195 edits
  om:normalize_punctuation               4,354 edits
  am:wordspace_to_space                    273 edits
  am:strip_zero_width                       17 edits
  om:strip_zero_width                        4 edits
  am:collapse_repeated_full_stop             1 edits

applying quality filters
  lid_mismatch_am                  5,191
  lid_mismatch_om                  2,921
  lid_low_confidence               1,043
  length_ratio                       452
  digit_mismatch                     178
  wrong_script_am                     55
  encoding_corruption                 11
  url_or_boilerplate                   7
  markup                               5
  too_long                             1

marking exact duplicates
  64,725 exact duplicates
marking near duplicates
  5,602 near duplicates
decontaminating against benchmarks
  0 overlaps {}
checking reverse leakage against 4,109 reserved pairs
  0 reverse-direction leaks

partitioning on flags
  {'clean': 14238, 'quarantined': 240, 'excluded': 208956, 'total': 223434}
assigning splits deterministically
  {'test': 2735, 'train': 10934, 'validation': 569}
resolving held-out sentence collisions: 2 training record(s) excluded in favour of the held-out copy
  8f79eef7c97c033c aau_jw_bible
  ae474966ea6c9343 aau_jw_bible

leakage gate: 10,932 train against 3,304 held out
  PASS: no content, sentence or document overlap
  final splits: {'test': 2735, 'train': 10932, 'validation': 569}
  schema validation: 223,434 records, no problems

written:
    14,236 records  corpus.jsonl
       240 records  quarantine.jsonl
   208,958 records  excluded.jsonl
     2,009 records  flores200.jsonl
```

**14,236 clean direct Amharic–Afaan Oromoo pairs.** Round 01 believed only
~3,000 usable pairs existed.

### The leakage gate proved itself on real data

This is the most important result in the round. The gate was strengthened to
check single-sided sentence overlap, and it then **failed** the production build:

```
fidelqubee.collection.dedup.LeakageError: 2 training record(s) reuse a held-out
sentence on one side; first: ['8f79eef7c97c033c', 'ae474966ea6c9343']
```

Both are `aau_jw_bible` records where **two different Amharic verses share one
Afaan Oromoo translation**:

```
LEAK pair_id=8f79eef7c97c033c  side=om
  text: "Mootuun kibbaa ogummaa Solomoon dhaga'uuf andaara lafaatii kaatee waan dhufteef, guyyaa murtii sanat..."
  also held out in: [('aau_jw_bible', 'test', 'om')]

LEAK pair_id=ae474966ea6c9343  side=om
  text: "Gaarummaa guddaan Gooftaa keenya Yesuus Kiristoos hafuura isin argisiistanii wajjin haa ta'u."
  also held out in: [('aau_jw_bible', 'test', 'om')]
```

Pair-level deduplication cannot see this, and `aau_jw_bible` has no document
structure (every record is its own group), so splitting assigned the two copies
independently. A new stage demotes the training copy; the gate then passes.

**A gate that has never gone red is not a gate.** This one went red on real
data, for a real reason, and the fix is tested.

## 6. Tokenizer feasibility

```
$ uv run python scripts/tokenizer_feasibility.py
```

Measured on **training-split records only**.

| | NLLB-200 distilled 600M | mBART-large-50 |
|---|---|---|
| SentencePiece vocabulary | 256,000 | 250,000 |
| Declared language codes | **202, including `amh_Ethi` and `gaz_Latn`** | **52, including neither** |
| Supports both natively | **True** | **False** |
| Amharic tokens/word | 2.191 | 2.297 |
| Oromo tokens/word | **1.862** | **2.601** |
| Amharic single-piece words | 37.1% | 37.0% |
| Oromo single-piece words | **48.2%** | **18.6%** |
| Oromo/Amharic fertility ratio | **0.85** | 1.13 |
| Character coverage | 100% | 100% |
| Unknown-token rate | 0.000077 (am), 0 (om) | 0.000003 (am), 0 (om) |
| Sequence length p95 / max (om) | 63 / 232 | 86 / 286 |
| Round-trip preservation | 0.9975 (am), 1.0000 (om) | 0.9999 (am), 1.0000 (om) |
| Sequences over the 1024 position limit | 0 | 0 |
| Licence | **CC-BY-NC-4.0 (non-commercial)** | MIT |

This settles Round 01's open question: **NLLB-200 supports both languages
natively; mBART-50 declares neither.** mBART-50 fragments Oromo **40% worse**
(2.601 vs 1.862 pieces per word) and encodes only 18.6% of Oromo words as a
single piece against NLLB's 48.2%.

Two results worth reading carefully:

- **NLLB fragments Oromo *less* than Amharic** (ratio 0.85). Latin-script Oromo
  with a declared language code is better served by this vocabulary than
  Ethiopic Amharic is. The asymmetry runs opposite to the data asymmetry.
- **Amharic round-trip is 0.9975, not 1.0.** A quarter of a percent of Amharic
  training sentences do not survive encode-then-decode byte-identically under
  NLLB's tokenizer. Small, but it is not zero and it is recorded rather than
  rounded away.

Coverage does not prove translation feasibility, and the report says so in its
own `caveats` field.

## 7. Web acquisition demonstration

```
$ uv run python scripts/scrape_demo.py --max-pages 6 --min-interval 3.0
target: https://www.fanamc.com
  robots.txt: {'fetched': True, 'declared_crawl_delay_seconds': None, ...}
  effective request interval: 3.0s
  may we fetch https://www.fanamc.com/sitemap_index.xml? True
  sitemap index listed 65 post sitemap(s)
  post-sitemap.xml:  2006 URL(s); running totals amharic=2006  oromo=0
  post-sitemap2.xml: 2024 URL(s); running totals amharic=4030  oromo=0
  post-sitemap3.xml: 2011 URL(s); running totals amharic=6041  oromo=0
  post-sitemap4.xml: 2001 URL(s); running totals amharic=8042  oromo=0
  post-sitemap5.xml: 2019 URL(s); running totals amharic=10061 oromo=0
  post-sitemap6.xml: 2018 URL(s); running totals amharic=12079 oromo=0

-- amh_Ethi: 3 article URL(s) from the sitemap
   OK     2397 chars  በህዳሴ ግድብ ዙሪያ ኢትዮጵያ ከሶስትዮሽ ውይይት ውጪ ሌሎች ምክረ ሀሳቦችን አትቀበልም
   OK      334 chars  ፕሬዚዳንት ሳህለወርቅ ከዓለም አቀፍ ሜትሪዎሎጂ ድርጅት ዋና ፀሃፊ ፔቴሪ ታላስ ጋር ተወያዩ

-- gaz_Latn: 0 article URL(s) from the sitemap

=== parallelism assessment ===
  PARALLEL: False
```

Additional sampling to confirm the Oromo finding:

```
post-sitemap20.xml  1000 URLs, 0 oromo
post-sitemap40.xml  1000 URLs, 0 oromo
post-sitemap60.xml  1000 URLs, 0 oromo
category-sitemap.xml  23 categories, 0 under /afaanoromoo/
```

**Across ~15,000 sampled URLs, zero Afaan Oromoo articles are
sitemap-discoverable**, while Amharic articles number in the tens of thousands.
The `/afaanoromoo/` section exists in the site's navigation but its content is
not in any sitemap, so acquiring it would need JavaScript rendering or another
route, which was not attempted. This is a measured instance of exactly the data
asymmetry this project exists to address.

`robots.txt` for both `fanabc.com` and `fanamc.com` is `User-agent: * /
Disallow:` — an empty `Disallow`, which permits crawling.

## 8. Human-review sample

```
$ uv run python scripts/review_sample.py --size 120 --include-quarantine
14,478 records available for sampling
selected 120 rows across 17 strata
  aau_jw_bible|clean|long        8 of    376
  aau_jw_bible|clean|medium      7 of   6496
  aau_jw_bible|clean|short       7 of    964
  aau_jw_bible|flagged|medium    7 of     38
  aau_jw_bible|flagged|short     7 of     13
  aau_jw_daily|clean|long        7 of     99
  aau_jw_daily|clean|medium      7 of   2591
  aau_jw_daily|clean|short       7 of    727
  aau_jw_daily|flagged|long      7 of      9
  aau_jw_daily|flagged|medium    7 of     73
  aau_jw_daily|flagged|short     7 of     22
  tico19|clean|long              7 of    682
  tico19|clean|medium            7 of   1944
  tico19|clean|short             7 of    369
  tico19|flagged|long            7 of     31
  tico19|flagged|medium          7 of     36
  tico19|flagged|short           7 of      8

judgement columns are EMPTY and must be filled by a bilingual reviewer
```

Every stratum contributes, spread within one row of each other. **No judgement
column is populated**, and that is tested per column.

## 9. Charts

```
$ uv run python scripts/corpus_charts.py
wrote /home/dave/school/FidelQubee/artifacts/corpus/corpus-report.html
  corpus: loaded
  langid: loaded
  tokenizer: loaded
```

Nine inline-SVG charts, no empty sections, no framework, no network. Opens from
disk.

## 10. Gates proven by mutation

A check that has never failed is not a check. Each of these was driven red
deliberately:

| Gate | How it was made to fail | Result |
|---|---|---|
| Benchmark decontamination | Benchmark sentence planted in training data | flagged `benchmark_overlap` |
| Benchmark decontamination, one side | Benchmark sentence on the Oromo side only | flagged |
| Reverse-direction leakage | Benchmark pair written reversed | flagged `reverse_leakage` |
| Single-sided leakage gate | Removed the decontamination stage from the pipeline | `LeakageError` raised |
| Single-sided leakage gate | **Real production data** | `LeakageError` raised, 2 records |
| Document integrity | Two sentences of one document split apart | `LeakageError` raised |
| Schema validation | Unflagged duplicate content | validation failed |
| Schema validation | Future `schema_version` | validation failed |
| Safe extraction | 4 path-traversal shapes, symlink, hard link | `UnsafeArchiveError` |
| Safe extraction | Member-count and uncompressed-size bounds | `UnsafeArchiveError` |
| Download integrity | Checksum mismatch | reported FAILED, no file left |
| Loader alignment | Line-count mismatch between the two files | `LoaderError`, nothing paired |
| TSV column safety | Required column removed | `LoaderError` |
| Normalization irreversibility | Removed one homophone family | 5 tests turned red |

## 11. Not done, and why

- **No model was trained.** Out of scope for this round, by instruction.
- **No web application was built.** Same.
- **No GPU resources were purchased.** Same.
- **Nothing was pushed or merged.** Awaiting the owner's approval.
- **No human validation exists.** Awaiting participants; the instrument is
  ready.
- **Round 03 was not begun.**
