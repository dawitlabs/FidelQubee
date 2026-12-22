# 03 · Tokenizer

The translation model uses NLLB-200's own pretrained SentencePiece tokenizer
([ADR-005](../../docs/decisions/ADR-005-pretrained-tokenizer-retention.md)). This stage
trains custom vocabularies on authorized data, to compare against it.

| Script | What it does |
|---|---|
| [train_tokenizers.py](train_tokenizers.py) | Train the custom SentencePiece vocabularies on authorized data only |

```bash
python pipeline/03_tokenizer/train_tokenizers.py --help
```

**Reads** the authorized training manifest. **Writes** `artifacts/round04/tokenizers/`.
The comparison of all 12 candidates is in
[`results/tokenizer_comparison.csv`](../../results/tokenizer_comparison.csv).

## Where the tokenization code is

All of it is in [`src/fidelqubee/tokenization`](../../src/fidelqubee/tokenization):

| File | Role |
|---|---|
| [pretrained.py](../../src/fidelqubee/tokenization/pretrained.py) | Load and audit the NLLB tokenizer the model actually uses (`load_nllb`) |
| [spm.py](../../src/fidelqubee/tokenization/spm.py) | Train custom SentencePiece vocabularies (`train`) |
| [algorithms.py](../../src/fidelqubee/tokenization/algorithms.py) | Teaching versions of BPE and Unigram; the model does not use them |
| [evaluation.py](../../src/fidelqubee/tokenization/evaluation.py) | Compare tokenizers on identical text |

**Previous:** [02 · Clean](../02_clean). **Next:** [04 · Train](../04_train).
