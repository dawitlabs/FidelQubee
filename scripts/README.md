# Scripts

Run these from the repository root. Each one prints its options with `--help`.

| Step | Scripts |
|---|---|
| Collect | `acquire_corpora.py`, `discover_oromo_sources.py`, `expand_wikimedia.py` |
| Clean and release | `build_corpus.py`, `build_variants.py`, `build_release.py`, `build_annotation_worksheets.py` |
| Tokenizer | `train_tokenizers.py` |
| Train | `build_training_manifest.py`, `build_training_dataset.py`, `check_training_environment.py`, `register_experiment.py`, `train_smoke.py`, `train_adapter.py` |
| Evaluate | `run_baseline.py`, `compare_models.py`, `error_inventory.py`, `smoke_translate.py` |
| Remote GPU | `export_remote_package.py`, `remote_train.py`, `remote_benchmark.py` |
| Application | `fq.py` |
| Utilities | `environment_report.py`, `organize_outputs.py` |

[`research/`](research) holds the one-time audits, studies, charts and round
verifications behind the reports. The pipeline does not need them.

The reports in [`docs/rounds/`](../docs/rounds) quote commands as they were run,
before that folder existed. If a quoted script is not here, look in `research/`.
