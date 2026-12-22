# 04 · Train

Fine-tune NLLB-200 with LoRA on authorized data only, in the order the scripts run.

| Order | Script | What it does |
|---|---|---|
| 1 | [build_training_manifest.py](build_training_manifest.py) | Resolve the explicitly authorized, training-only part of the corpus and write its manifest |
| 2 | [build_training_dataset.py](build_training_dataset.py) | Build the immutable training dataset and prove every example is authorized |
| 3 | [check_training_environment.py](check_training_environment.py) | Measure whether this machine can train, and record what it is |
| 4 | [register_experiment.py](register_experiment.py) | Freeze the experiment's protocol before any adapted model is scored |
| 5 | [train_smoke.py](train_smoke.py) | Three bounded mechanical tests, each gating the next |
| 6 | [train_adapter.py](train_adapter.py) | Run one registered LoRA experiment and record everything it did |

```bash
python pipeline/04_train/train_adapter.py --help
# or, through the one command-line tool:
python pipeline/07_app/fq.py train -- --help
```

**Reads** `configs/round06/` and the authorized dataset. **Writes** `experiments/<run>/`
(checkpoints, logs, the adapter) and `artifacts/round06/`.
The shared code is in [`src/fidelqubee/training`](../../src/fidelqubee/training), and the
gate that refuses unauthorized data is
[`authorization.py`](../../src/fidelqubee/training/authorization.py).

Training on a remote GPU uses the package from [06 · Export](../06_export).

**Previous:** [03 · Tokenizer](../03_tokenizer). **Next:** [05 · Evaluate](../05_eval).
