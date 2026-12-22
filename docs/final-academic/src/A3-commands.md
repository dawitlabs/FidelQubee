# Commands and Reproduction

Every command in this appendix is runnable in the repository. Commands that require data or
model artifacts that are not committed say so.

## Environment

```
make env-report       # the measured environment: cores, memory, disk, CUDA, versions
make check            # ruff check + ruff format --check + mypy + pytest
make test             # unit tests only
```

`make check` is the gate. A commit is made only when it exits zero.

## Inspecting tokenization

```
python pipeline/07_app/fq.py inspect --text "ሰላም ለሁላችሁ"
python pipeline/07_app/fq.py inspect --text "Akkam jirtu"
```

Prints the pieces, the ids, the fertility and any unknown tokens. This is the command that
demonstrates subword tokenization for the course requirement, and it needs the tokenizer in
the local Hugging Face cache.

## Translating

```
python pipeline/07_app/fq.py amharic --text "ሰላም ለሁላችሁ"
python pipeline/07_app/fq.py oromo   --text "Akkam jirtu"
python pipeline/07_app/fq.py amharic --text "..." --adapter experiments/round06-nllb-lora-r8-pilot-b/checkpoint-40
```

Expect 11 to 23 seconds per sentence on four CPU cores. The direction is named by the verb
and never detected.

## Model metadata

```
python pipeline/07_app/fq.py metadata
```

Prints base model, revision, parameter counts, whether an adapter is loaded, and library
versions. Use this during a demonstration to prove which model is answering.

## Evaluation

```
python pipeline/07_app/fq.py benchmark --direction amh_Ethi-gaz_Latn --limit 40
python pipeline/07_app/fq.py score --predictions <path>
```

A full 1,012-row devtest pass in both directions is an estimated 26.08 hours on this machine.
`--limit` is why every reported score is labelled PARTIAL with its row count.

## Corpus pipeline

```
python -m fidelqubee.pipeline.run --stage all
```

Runs the fifteen pipeline stages described in Chapter 6, writes a content-addressed release and
the quality report. Requires the raw corpora, of which only TICO-19 and OPUS Wikimedia are committed.

## Training

```
python -m fidelqubee.training.run --config configs/round06-pilot.json
```

Asserts authorization against the training manifest before writing anything, verifies the
language ids, applies the gradient-accumulation scaling of Section 13.7, and writes
checkpoints with TensorBoard logs. Requires authorized data, which is not committed.

```
tensorboard --logdir experiments/round06-nllb-lora-r8-pilot-b/logs
```

Serves the two event files of the executed pilot. **Ask before binding a port.**

## Reproducing a figure in this report

```
python docs/final-academic/make_figures.py
python docs/final-academic/build_pdf.py report
python docs/final-academic/build_pdf.py study defense
```

The first regenerates the SVG figures this report draws itself. The second and third build
the PDFs from `docs/final-academic/src/`. Chromium and `qpdf` must be on the path.

## What cannot be reproduced from this repository alone

@@tbl repro-limits | Reproduction limits, with the reason for each.
| Artifact | Why not |
|---|---|
| The corpora other than TICO-19 and OPUS Wikimedia | not committed; licensing and size |
| The tokenizer binaries | not committed |
| The model checkpoints | not committed |
| The LoRA adapter | not committed, and not fit for use |
| The Hugging Face token | never committed |

Each of these is obtainable by running the documented acquisition and training steps with
appropriate credentials. The project commits the method, the measurements and the hashes,
and not the data.
