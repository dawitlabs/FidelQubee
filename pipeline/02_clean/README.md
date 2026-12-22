# 02 · Clean

Turn the downloaded corpora into a clean, measured parallel corpus, then into the
variants, release and review worksheets built on it.

| Script | What it does |
|---|---|
| [normalize.py](normalize.py) | Show how one Amharic and one Afaan Oromoo sentence are cleaned, rule by rule |
| [build_corpus.py](build_corpus.py) | Build the parallel corpus from the acquired sources: normalize, filter, deduplicate, split, and measure every stage |
| [build_variants.py](build_variants.py) | Build the four candidate corpus variants and write their manifests |
| [build_release.py](build_release.py) | Build the immutable corpus release candidate |
| [build_annotation_worksheets.py](build_annotation_worksheets.py) | Build the bilingual review worksheets and the reviewer instructions |

Start here; it needs no data and no model:

```bash
python pipeline/02_clean/normalize.py --am "ሠላም  ዓለም" --om "Qu’aana"
```

**Reads** `data/raw/`. **Writes** `data/processed/` and `artifacts/corpus/`.

How cleaning works, in the shared code:

1. [amharic.py](../../src/fidelqubee/normalization/amharic.py) defines Fidel folding.
   [oromo.py](../../src/fidelqubee/normalization/oromo.py) standardizes apostrophes
   and preserves doubled vowels and consonants.
2. [filtering.py](../../src/fidelqubee/collection/filtering.py) applies both normalizers
   in `normalize_records`. See `apply_filters` for the quality checks.
3. [build_corpus.py](build_corpus.py) adds duplicate checks and dataset splitting.
   Use `--help` to see the required inputs.

**Previous:** [01 · Collect](../01_collect). **Next:** [03 · Tokenizer](../03_tokenizer).
