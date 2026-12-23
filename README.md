# FidelQubee

Direct bidirectional neural machine translation between **Amharic** (`amh_Ethi`) and
**Afaan Oromoo** (`gaz_Latn`).

English is never used as an intermediate pivot at translation time. The system
adapts multilingual pretrained translation models to the Amharic–Afaan Oromoo
pair directly, in both directions.

> **Status: Round 06 (model fine-tuning), classified PARTIAL.** A model has been
> trained and translation quality has been measured. The adapted model is **not
> measurably different** from the frozen pretrained baseline: six paired
> differences on held-out FLORES-200 devtest, three metrics in each direction,
> and **all six confidence intervals include zero**, with p from 0.448 to 0.826.
> The round's objective was measurable improvement; that was not achieved, and
> the negative result is reported as one. The registered three-epoch experiment
> has never been run, because no GPU was available.
>
> Every number in this repository is either measured and labelled as such, or
> marked as an estimate. See
> [`docs/rounds/ROUND_06_REPORT.md`](docs/rounds/ROUND_06_REPORT.md), and
> [`docs/rounds/`](docs/rounds/) for every round from 01.

## Project layout

```
FidelQubee/
├── src/               the code: the seven steps, in order, and the package they share
│   ├── 01_collect/    download the parallel corpora
│   ├── 02_clean/      normalize, filter, deduplicate and split
│   ├── 03_tokenizer/  custom SentencePiece experiments (optional)
│   ├── 04_train/      LoRA fine-tuning of NLLB-200
│   ├── 05_eval/       scoring, model comparison, error analysis
│   ├── 06_export/     package a run for a remote GPU
│   ├── 07_app/        fq.py (terminal) and translate_web.py (browser)
│   ├── fidelqubee/    the shared Python package the scripts call
│   ├── research/      the one-time studies behind the round reports
│   └── tools/         utilities: environment report, output organizer
├── tests/             automated checks
├── data/              raw, clean and benchmark data, corpus counts, and configs/
├── models/            NLLB-200 checkpoint notes, LoRA adapters, custom tokenizers
├── results/           BLEU, chrF++ and tokenizer comparisons, and what runs generate
└── docs/              the final reports, round reports, methodology and research
```

The files beside these folders are the ones tools only look for at the top level:

| File | Used by |
|---|---|
| `pyproject.toml` | Python: the project, its dependencies (Python 3.13) and the lint, type and test settings |
| `uv.lock` | uv: the exact version of every dependency |
| `Makefile` | The short commands: `make web`, `make chat`, `make check` |
| `.gitignore` | Git: what stays out of the repository |

The finished reports are PDFs in [docs/reports](docs/reports). Raw datasets, model
weights and generated artifacts stay out of Git. Without uv, install with pip into a Python 3.13 environment:
`python -m pip install -e ".[eval,tokenizer]"`. See Quickstart for development and
the training dependencies below for model runs.

After a run, `python src/tools/organize_outputs.py` copies local outputs into `data/`,
`models/` and `results/`. This takes extra disk space. Existing copies are skipped,
so remove a stale copy before refreshing it. Training still reads its original paths.

### The seven steps

| Step | Purpose | Main script |
|---|---|---|
| [01_collect](src/01_collect) | Download parallel corpora | [acquire_corpora.py](src/01_collect/acquire_corpora.py) |
| [02_clean](src/02_clean) | Normalize, filter, deduplicate and split sentence pairs | [build_corpus.py](src/02_clean/build_corpus.py) |
| [03_tokenizer](src/03_tokenizer) | Train custom SentencePiece tokenizers | [train_tokenizers.py](src/03_tokenizer/train_tokenizers.py) |
| [04_train](src/04_train) | Fine-tune NLLB with LoRA | [train_adapter.py](src/04_train/train_adapter.py) |
| [05_eval](src/05_eval) | Score translations and compare models | [run_baseline.py](src/05_eval/run_baseline.py), [compare_models.py](src/05_eval/compare_models.py) |
| [06_export](src/06_export) | Prepare a remote training package after checking redistribution rights | [export_remote_package.py](src/06_export/export_remote_package.py) |
| [07_app](src/07_app) | Translate in the terminal, a chat or the browser | [fq.py](src/07_app/fq.py), [translate_web.py](src/07_app/translate_web.py) |

Run every script from the repository root; each prints its options with `--help`.
[`src/README.md`](src/README.md) shows how the steps connect. Step 3 is
optional for NLLB, which keeps its own tokenizer, and step 6 is needed only to train
on a remote GPU. To try a step without downloading model weights, start with
[preprocessing](src/02_clean/README.md):

```bash
uv run python src/02_clean/normalize.py --am "ሠላም  ዓለም" --om "Qu’aana"
```

## What works today

Every package below is implemented and tested. The table says what each one does,
not how well the model it serves performs -- that is the status note above.

| Component | What it does |
|---|---|
| `fidelqubee.normalization` | Amharic Fidel homophone folding, Afaan Oromoo Qubee normalization, per-rule audit trail |
| `fidelqubee.governance` | What each source actually permits, and what it does not |
| `fidelqubee.collection` | Corpus acquisition, the parallel-sentence schema, and quality control |
| `fidelqubee.quality` | Alignment-quality diagnostics for an assembled parallel corpus |
| `fidelqubee.corpus` | Dataset construction over the accepted corpus: variants and versioned releases |
| `fidelqubee.tokenization` | Loading and auditing the pinned tokenizer artifacts, comparing candidates, extending a vocabulary |
| `fidelqubee.models` | Whether a pretrained checkpoint can be adapted to this pair, and how |
| `fidelqubee.training` | LoRA adaptation of the pinned NLLB checkpoint, and the gates around it |
| `fidelqubee.inference` | Direct Amharic ↔ Afaan Oromoo translation against a loaded checkpoint |
| `fidelqubee.evaluation` | Benchmark execution and corpus-level scoring |
| `fidelqubee.audit` | Independent audits of artifacts a previous round produced |

No package pivots through English at translation time.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and **Python 3.13** (set by `requires-python` in
`pyproject.toml`; `uv sync` downloads it if it is missing).

```bash
uv sync --extra eval --group dev   # core + metrics + dev tooling, no PyTorch
make check                         # lint, format check, type check, tests
```

Normalization, with the audit trail that makes it reviewable:

```python
from fidelqubee.normalization import AmharicNormalizer, OromoNormalizer

amharic = AmharicNormalizer()
result = amharic.normalize("ሠላም ዓለም")
print(result.raw)              # ሠላም ዓለም
print(result.text)             # ሰላም ኣለም
print(result.edits_by_rule())  # {'nfc': 0, ..., 'fold_homophones': 2, ...}

oromo = OromoNormalizer()
print(oromo("Qu’aana"))   # Qu'aana   (hudhaa variants unified)
print(oromo("laafaa"))         # laafaa    (vowel length never collapsed)
```

The Afaan Oromoo normalizer refuses to change letter doubling, because vowel
length and gemination are phonemic in Qubee: `lafa` and `laafaa` are different
words. See [`docs/research/linguistic-analysis.md`](docs/research/linguistic-analysis.md).

## Run it

After `make install-train` and `make download-model` (about 2.5 GB, once):

```bash
make am T="ሰላም ለሁላችሁ"        # Amharic -> Afaan Oromoo
make om T="Akkam jirtu?"        # Afaan Oromoo -> Amharic
make om-lora T="Akkam jirtu?"   # the same, through the trained LoRA adapter
make web                        # translate in the browser, http://127.0.0.1:7860
make chat                       # load once, then type sentences (/am, /om, /quit)
make demo                       # sample sentences in both directions
make eval                       # scores of the saved 40-sentence devtest run
make help                       # every command
```

Each command loads the model first: about 9 s and 5 GB of RAM on a 4-core CPU, plus a
one-time 16 s integrity check of the weights. `make chat` loads it once for many sentences.
The translating commands then store the weights in 8 bits (about 13 s) and translate a
sentence in about 2 s, one sentence at a time and without repeating themselves; `benchmark`
never does. What each of these changes measured is in [`src/07_app`](src/07_app/README.md#faster-and-closer-to-the-meaning).

## Heavier dependency groups

```bash
uv sync --extra train    # PyTorch, Transformers, PEFT, SentencePiece, TensorBoard
uv sync --extra data     # pandas, datasets, scraping stack
uv sync --extra app      # Gradio
```

`--extra train` pulls PyTorch and is deliberately excluded from CI, which stays
CPU-only and downloads no models.

## Documentation

| Area | Path |
|---|---|
| Literature review | [`docs/research/literature-review.md`](docs/research/literature-review.md) |
| Amharic & Afaan Oromoo linguistics | [`docs/research/linguistic-analysis.md`](docs/research/linguistic-analysis.md) |
| Candidate models | [`docs/research/model-landscape.md`](docs/research/model-landscape.md) |
| Dataset registry | [`docs/research/dataset-registry.md`](docs/research/dataset-registry.md) |
| System architecture | [`docs/architecture/system-architecture.md`](docs/architecture/system-architecture.md) |
| Technical specification | [`docs/architecture/technical-specification.md`](docs/architecture/technical-specification.md) |
| Data pipeline | [`docs/architecture/data-pipeline.md`](docs/architecture/data-pipeline.md) |
| Experimental design | [`docs/methodology/experimental-design.md`](docs/methodology/experimental-design.md) |
| Evaluation protocol | [`docs/methodology/evaluation-protocol.md`](docs/methodology/evaluation-protocol.md) |
| Reproducibility | [`docs/methodology/reproducibility.md`](docs/methodology/reproducibility.md) |
| Ethics & licensing | [`docs/methodology/ethics-and-licensing.md`](docs/methodology/ethics-and-licensing.md) |
| Decision records | [`docs/decisions/`](docs/decisions/) |

## Data and licensing

Two openly licensed source corpora are committed as their original archives:
TICO-19 (CC0) and OPUS Wikimedia (CC-BY-SA-4.0). See
[`data/raw/README.md`](data/raw/README.md) for licences, attribution and checksums.
Every other corpus, the processed corpus, model checkpoints and tokenizer
binaries stay local. `data/` also holds folder guides and aggregate statistics.

Two licensing facts shape the project and are recorded in
[`docs/methodology/ethics-and-licensing.md`](docs/methodology/ethics-and-licensing.md):

- The NLLB-200 checkpoints are **CC-BY-NC-4.0** (non-commercial). Acceptable for
  academic research; it constrains any later release.
- This repository's own licence is **not yet chosen**, pending the owner's
  decision. Treat the code as all-rights-reserved until then.
