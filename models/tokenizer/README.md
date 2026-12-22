# Custom tokenizers

The translation model uses NLLB-200's own pretrained tokenizer; nothing here replaces it.
The [custom SentencePiece experiments](../../pipeline/03_tokenizer/train_tokenizers.py)
write their vocabularies to `artifacts/round04/tokenizers/`, and
`python scripts/organize_outputs.py` copies them into `local/` here. They stay out of Git.

See the [comparison of all 12 candidates](../../results/tokenizer_comparison.csv) and
[where the tokenization code is](../../pipeline/03_tokenizer/README.md#where-the-tokenization-code-is).
