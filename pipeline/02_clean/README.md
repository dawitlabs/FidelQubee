# Preprocessing

Run `uv run python pipeline/02_clean/normalize.py` from the project root to see a
before-and-after example and the number of edits made by each rule.

1. [normalize.py](normalize.py) shows the two language calls on one pair.
2. [amharic.py](../../src/fidelqubee/normalization/amharic.py) defines Fidel folding.
   [oromo.py](../../src/fidelqubee/normalization/oromo.py) standardizes apostrophes
   and preserves doubled vowels and consonants.
3. [filtering.py](../../src/fidelqubee/collection/filtering.py) applies both normalizers
   in `normalize_records`. See `apply_filters` for quality checks.
4. [prepare_data.py](prepare_data.py) runs the
   [corpus builder](../../scripts/build_corpus.py), including duplicate checks
   and dataset splitting. Use `--help` to see the required inputs.
