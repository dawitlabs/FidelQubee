# Translation results

| Snapshot | Scope | Source |
|---|---|---|
| [Baseline](baseline_scores.csv) | Partial devtest, 40 sentences per direction | [Round 05](../docs/charts/round-05/statistics.json) |
| [Pretrained and adapted models](development_scores.csv) | Development set, 32 sentences per direction | [Round 06](../docs/charts/round-06/statistics.json) |
| [Tokenizers](tokenizer_comparison.csv) | 12 candidates on 166 development pairs | [Tokenizer study](../docs/research/tokenizer-comparison.md) |

Compare models within the same split. Round 05 and Round 06 used different samples.
These CSVs preserve the published measurements. The organizer puts local predictions
and score reports under `local/` and leaves these snapshots unchanged.

## Generated outputs

Running the pipeline writes its raw outputs to `artifacts/` at the repository root:
checkpoints, LoRA adapters, predictions, tokenizer experiments and run records. That
folder is created on first run and never committed, because its contents are large,
binary or rebuilt by a script.

| Folder in `artifacts/` | Written by |
|---|---|
| `round03/` | Collection and licensing audits ([01_collect](../src/01_collect)) |
| `round04/tokenizers/` | Custom SentencePiece experiments ([03_tokenizer](../src/03_tokenizer)) |
| `round05/` | Baseline translations and scores ([05_eval](../src/05_eval)) |
| `round06/training/` | LoRA fine-tuning runs ([04_train](../src/04_train)) |
| `round06/comparison/` | Paired model comparisons ([05_eval](../src/05_eval)) |
| `round06/remote/` | Packages and results from a remote GPU ([06_export](../src/06_export)) |

To keep a result, `python src/tools/organize_outputs.py` copies corpus statistics into
`data/stats/`, tokenizers into `models/tokenizer/`, and scores and predictions into
`local/` here.
