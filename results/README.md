# Translation results

| Snapshot | Scope | Source |
|---|---|---|
| [Baseline](baseline_scores.csv) | Partial devtest, 40 sentences per direction | [Round 05](../docs/charts/round-05/statistics.json) |
| [Pretrained and adapted models](development_scores.csv) | Development set, 32 sentences per direction | [Round 06](../docs/charts/round-06/statistics.json) |
| [Tokenizers](tokenizer_comparison.csv) | 12 candidates on 166 development pairs | [Tokenizer study](../docs/research/tokenizer-comparison.md) |

Compare models within the same split. Round 05 and Round 06 used different samples.
These CSVs preserve the published measurements. The organizer puts local predictions
and score reports under `local/` and leaves these snapshots unchanged.
