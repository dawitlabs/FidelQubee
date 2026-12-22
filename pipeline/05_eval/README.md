# 05 · Evaluate

Score translations, compare the adapted model with the pretrained one, and inspect
the errors.

| Script | What it does |
|---|---|
| [run_baseline.py](run_baseline.py) | Score existing predictions into the round's baseline record |
| [compare_models.py](compare_models.py) | Compare pretrained and adapted models on the same sentences, with a paired bootstrap interval and a randomization p-value |
| [error_inventory.py](error_inventory.py) | Classify prediction errors by evidence class and write blinded review worksheets |
| [smoke_translate.py](smoke_translate.py) | Real translations across the linguistic features that matter for this pair |

```bash
python pipeline/05_eval/compare_models.py --help
# or, through the one command-line tool:
python pipeline/07_app/fq.py compare -- --help
```

**Reads** prediction files and `data/benchmarks/`. **Writes** `artifacts/round05/` and
`artifacts/round06/`. The saved scores are in [`results/`](../../results), and the
Round 06 result is in
[`docs/research/adaptation-results.md`](../../docs/research/adaptation-results.md).
The shared code is in [`src/fidelqubee/evaluation`](../../src/fidelqubee/evaluation);
the paired test is [`comparison.py`](../../src/fidelqubee/evaluation/comparison.py).

**Previous:** [04 · Train](../04_train). **Next:** [06 · Export](../06_export).
