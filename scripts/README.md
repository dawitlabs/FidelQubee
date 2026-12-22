# Scripts

Utilities, and the one-time research behind the reports. The scripts that make up the
project's pipeline are in [`../pipeline/`](../pipeline), one folder per step.

| Script | What it does |
|---|---|
| [environment_report.py](environment_report.py) | Print a measured report of this machine's capabilities (`make env-report`) |
| [organize_outputs.py](organize_outputs.py) | Copy local pipeline outputs into `data/`, `models/` and `results/` without moving the originals |

[`research/`](research) holds the audits, studies, charts and round verifications behind the
reports in [`docs/rounds/`](../docs/rounds). The pipeline does not need them.

## Paths quoted in older reports

The round reports quote commands as they were run, and most of those scripts have
since moved into `pipeline/`. If a quoted script is not here or in `research/`, it is here:

| Quoted as | Now at |
|---|---|
| `scripts/acquire_corpora.py` | [`pipeline/01_collect/acquire_corpora.py`](../pipeline/01_collect/acquire_corpora.py) |
| `scripts/build_annotation_worksheets.py` | [`pipeline/02_clean/build_annotation_worksheets.py`](../pipeline/02_clean/build_annotation_worksheets.py) |
| `scripts/build_corpus.py` | [`pipeline/02_clean/build_corpus.py`](../pipeline/02_clean/build_corpus.py) |
| `scripts/build_release.py` | [`pipeline/02_clean/build_release.py`](../pipeline/02_clean/build_release.py) |
| `scripts/build_training_dataset.py` | [`pipeline/04_train/build_training_dataset.py`](../pipeline/04_train/build_training_dataset.py) |
| `scripts/build_training_manifest.py` | [`pipeline/04_train/build_training_manifest.py`](../pipeline/04_train/build_training_manifest.py) |
| `scripts/build_variants.py` | [`pipeline/02_clean/build_variants.py`](../pipeline/02_clean/build_variants.py) |
| `scripts/check_training_environment.py` | [`pipeline/04_train/check_training_environment.py`](../pipeline/04_train/check_training_environment.py) |
| `scripts/compare_models.py` | [`pipeline/05_eval/compare_models.py`](../pipeline/05_eval/compare_models.py) |
| `scripts/discover_oromo_sources.py` | [`pipeline/01_collect/discover_oromo_sources.py`](../pipeline/01_collect/discover_oromo_sources.py) |
| `scripts/error_inventory.py` | [`pipeline/05_eval/error_inventory.py`](../pipeline/05_eval/error_inventory.py) |
| `scripts/expand_wikimedia.py` | [`pipeline/01_collect/expand_wikimedia.py`](../pipeline/01_collect/expand_wikimedia.py) |
| `scripts/export_remote_package.py` | [`pipeline/06_export/export_remote_package.py`](../pipeline/06_export/export_remote_package.py) |
| `scripts/fq.py` | [`pipeline/07_app/fq.py`](../pipeline/07_app/fq.py) |
| `scripts/register_experiment.py` | [`pipeline/04_train/register_experiment.py`](../pipeline/04_train/register_experiment.py) |
| `scripts/remote_benchmark.py` | [`pipeline/06_export/remote_benchmark.py`](../pipeline/06_export/remote_benchmark.py) |
| `scripts/remote_train.py` | [`pipeline/06_export/remote_train.py`](../pipeline/06_export/remote_train.py) |
| `scripts/run_baseline.py` | [`pipeline/05_eval/run_baseline.py`](../pipeline/05_eval/run_baseline.py) |
| `scripts/smoke_translate.py` | [`pipeline/05_eval/smoke_translate.py`](../pipeline/05_eval/smoke_translate.py) |
| `scripts/train_adapter.py` | [`pipeline/04_train/train_adapter.py`](../pipeline/04_train/train_adapter.py) |
| `scripts/train_smoke.py` | [`pipeline/04_train/train_smoke.py`](../pipeline/04_train/train_smoke.py) |
| `scripts/train_tokenizers.py` | [`pipeline/03_tokenizer/train_tokenizers.py`](../pipeline/03_tokenizer/train_tokenizers.py) |
