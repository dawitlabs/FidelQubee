# 06 · Export

This machine has no GPU. This stage packages a training or benchmark run for a free
remote GPU (Kaggle or Colab), after checking that the data is allowed to go there.

| Script | What it does |
|---|---|
| [export_remote_package.py](export_remote_package.py) | Check redistribution rights, then write the package a remote GPU host needs |
| [remote_train.py](remote_train.py) | The LoRA training run itself, self-contained, copied into the package |
| [remote_benchmark.py](remote_benchmark.py) | A self-contained full-benchmark run for the same host |

```bash
python src/06_export/export_remote_package.py --help
```

**Reads** the authorized training dataset and `data/configs/round06/`. **Writes**
`artifacts/round06/remote-package/`. The rights check is
[`src/fidelqubee/governance/transfer.py`](../../src/fidelqubee/governance/transfer.py):
it refuses to export data whose licence does not allow it.

`remote_train.py` and `remote_benchmark.py` must not import this project, because they
run on a machine where it is not installed.

**Previous:** [05 · Evaluate](../05_eval). **Next:** [07 · App](../07_app).
