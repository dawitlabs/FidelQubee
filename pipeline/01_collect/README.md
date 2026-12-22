# 01 · Collect

Download the registered parallel corpora and find new Afaan Oromoo sources.

| Script | What it does |
|---|---|
| [acquire_corpora.py](acquire_corpora.py) | Acquire the registered corpora into `data/raw/` and write a manifest |
| [discover_oromo_sources.py](discover_oromo_sources.py) | Measure whether Afaan Oromoo text can be found on candidate websites |
| [expand_wikimedia.py](expand_wikimedia.py) | Put the 748 OPUS Wikimedia candidate pairs through the governance and quality gates |

```bash
python pipeline/01_collect/acquire_corpora.py --help
```

**Reads** the dataset registry. **Writes** to `data/raw/`.
The shared code is in [`src/fidelqubee/collection`](../../src/fidelqubee/collection) and
[`src/fidelqubee/governance`](../../src/fidelqubee/governance), which decides what each
source permits. **Next:** [02 · Clean](../02_clean).
