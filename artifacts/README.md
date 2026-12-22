# Artifacts

Where the pipeline writes what it generates: training checkpoints, LoRA adapters,
predictions, tokenizer experiments and run records. Everything here except this README
stays out of Git, because it is large, binary or rebuilt by a script.

The folders are grouped by the round that introduced them:

| Folder | Written by |
|---|---|
| `round03/` | Collection and licensing audits ([01_collect](../pipeline/01_collect)) |
| `round04/tokenizers/` | Custom SentencePiece experiments ([03_tokenizer](../pipeline/03_tokenizer)) |
| `round05/` | Baseline translations and scores ([05_eval](../pipeline/05_eval)) |
| `round06/training/` | LoRA fine-tuning runs ([04_train](../pipeline/04_train)) |
| `round06/comparison/` | Paired model comparisons ([05_eval](../pipeline/05_eval)) |
| `round06/remote/` | Packages and results from a remote GPU ([06_export](../pipeline/06_export)) |

To keep a result, copy it out with `python scripts/organize_outputs.py`, which puts
corpus statistics in `data/stats/`, tokenizers in `models/tokenizer/` and scores and
predictions in `results/`.
The figures the reports quote are already committed under [`results/`](../results)
and [`docs/charts/`](../docs/charts).
