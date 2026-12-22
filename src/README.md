# Source

The project's seven steps, in order, and the package they share. Each numbered folder holds the scripts for its step and a
README that says what they read, what they write and where the shared code is.

```
01_collect ─► 02_clean ─► 03_tokenizer ─► 04_train ─► 05_eval ─► 06_export ─► 07_app
 download     normalize    custom          LoRA        score,      package     translate:
 corpora      filter       vocabularies    fine-tune   compare     for a       terminal
              deduplicate  (optional)      NLLB-200    models      remote GPU  and browser
```

| Step | Folder | Main script | Purpose |
|---|---|---|---|
| 1 | [01_collect](01_collect) | `acquire_corpora.py` | Download the registered parallel corpora |
| 2 | [02_clean](02_clean) | `build_corpus.py` | Normalize, filter, deduplicate and split sentence pairs |
| 3 | [03_tokenizer](03_tokenizer) | `train_tokenizers.py` | Train custom SentencePiece vocabularies to compare with NLLB's |
| 4 | [04_train](04_train) | `train_adapter.py` | Fine-tune NLLB-200 with LoRA on authorized data |
| 5 | [05_eval](05_eval) | `compare_models.py` | Score translations and compare models, paired |
| 6 | [06_export](06_export) | `export_remote_package.py` | Package a run for a remote GPU, after a rights check |
| 7 | [07_app](07_app) | `fq.py` | Translate Amharic ↔ Afaan Oromoo |

Run every script from the repository root; each prints its options with `--help`.
Step 3 is optional for the translation model, which keeps NLLB's own tokenizer, and step 6
is needed only to train on a GPU elsewhere.

The scripts here are thin: the logic they run lives in the
[`fidelqubee/`](fidelqubee) package, where it is tested.

Two more folders hold code outside the seven steps: [`research/`](research), the
one-time studies behind the round reports, and [`tools/`](tools), two utilities —
`environment_report.py` (`make env-report`) and `organize_outputs.py`, which copies
local outputs into `data/`, `models/` and `results/`.
