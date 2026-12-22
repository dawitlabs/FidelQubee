# Where the scripts moved

The round reports, the journal and the release manifest record commands as they were run,
so they quote script paths from before the repository was reorganized. All code is now
under [`src/`](../src). Find a quoted path here:

| Quoted as | Now at |
|---|---|
| `scripts/research/<name>.py` | [`src/research/<name>.py`](../src/research) |
| `scripts/environment_report.py` | [`src/tools/environment_report.py`](../src/tools/environment_report.py) |
| `scripts/organize_outputs.py` | [`src/tools/organize_outputs.py`](../src/tools/organize_outputs.py) |
| `scripts/acquire_corpora.py` | [`src/01_collect/acquire_corpora.py`](../src/01_collect/acquire_corpora.py) |
| `scripts/build_annotation_worksheets.py` | [`src/02_clean/build_annotation_worksheets.py`](../src/02_clean/build_annotation_worksheets.py) |
| `scripts/build_corpus.py` | [`src/02_clean/build_corpus.py`](../src/02_clean/build_corpus.py) |
| `scripts/build_release.py` | [`src/02_clean/build_release.py`](../src/02_clean/build_release.py) |
| `scripts/build_training_dataset.py` | [`src/04_train/build_training_dataset.py`](../src/04_train/build_training_dataset.py) |
| `scripts/build_training_manifest.py` | [`src/04_train/build_training_manifest.py`](../src/04_train/build_training_manifest.py) |
| `scripts/build_variants.py` | [`src/02_clean/build_variants.py`](../src/02_clean/build_variants.py) |
| `scripts/check_training_environment.py` | [`src/04_train/check_training_environment.py`](../src/04_train/check_training_environment.py) |
| `scripts/compare_models.py` | [`src/05_eval/compare_models.py`](../src/05_eval/compare_models.py) |
| `scripts/discover_oromo_sources.py` | [`src/01_collect/discover_oromo_sources.py`](../src/01_collect/discover_oromo_sources.py) |
| `scripts/error_inventory.py` | [`src/05_eval/error_inventory.py`](../src/05_eval/error_inventory.py) |
| `scripts/expand_wikimedia.py` | [`src/01_collect/expand_wikimedia.py`](../src/01_collect/expand_wikimedia.py) |
| `scripts/export_remote_package.py` | [`src/06_export/export_remote_package.py`](../src/06_export/export_remote_package.py) |
| `scripts/fq.py` | [`src/07_app/fq.py`](../src/07_app/fq.py) |
| `scripts/register_experiment.py` | [`src/04_train/register_experiment.py`](../src/04_train/register_experiment.py) |
| `scripts/remote_benchmark.py` | [`src/06_export/remote_benchmark.py`](../src/06_export/remote_benchmark.py) |
| `scripts/remote_train.py` | [`src/06_export/remote_train.py`](../src/06_export/remote_train.py) |
| `scripts/run_baseline.py` | [`src/05_eval/run_baseline.py`](../src/05_eval/run_baseline.py) |
| `scripts/smoke_translate.py` | [`src/05_eval/smoke_translate.py`](../src/05_eval/smoke_translate.py) |
| `scripts/train_adapter.py` | [`src/04_train/train_adapter.py`](../src/04_train/train_adapter.py) |
| `scripts/train_smoke.py` | [`src/04_train/train_smoke.py`](../src/04_train/train_smoke.py) |
| `scripts/train_tokenizers.py` | [`src/03_tokenizer/train_tokenizers.py`](../src/03_tokenizer/train_tokenizers.py) |
