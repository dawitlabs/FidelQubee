# Abstract

FidelQubee is a direct bidirectional neural machine translation system for Amharic
(`amh_Ethi`) and Afaan Oromoo (`gaz_Latn`), two of the most widely spoken languages of
Ethiopia. The system translates in both directions without pivoting through English at
translation time. The project is executed as a million-scale programme: the corpus, the
alignment and mining stack, the training configuration and the evaluation harness are all
designed for a bilingual corpus in the range of one to two million sentence pairs, and the
work proceeds through explicit data stages beginning at sixteen thousand pairs.

This report documents the programme as it actually stands. Six execution rounds have
produced a measured corpus pipeline of fifteen stages, a 20-requirement linguistic
specification for Amharic Fidel and Afaan Oromoo Qubee normalization, a 12-candidate
tokenizer study, a model-selection analysis across four pretrained multilingual
architectures, a reproducible evaluation harness built on sacreBLEU with published metric
signatures, and a first parameter-efficient adaptation run of NLLB-200-distilled-600M on a
small authorized subset. That first run is reported as a negative result: across six paired
metric comparisons, every bootstrap confidence interval includes zero and no p-value falls
below 0.448, so the adaptation did not measurably change translation quality at the data
scale available to it. The baseline it was measured against is itself partial, covering 40
of 1,012 FLORES-200 devtest rows, because the only compute available locally is a four-core
CPU on which one full devtest pass costs an estimated 26.08 hours.

The report distinguishes, in every chapter and in every table, between what has been
measured, what is in execution, what is planned with labelled arithmetic, and what has not
been started. It separates discovered records from acquired records, monolingual records
from bilingual pairs, aligned pairs from cleaned pairs, and cleaned pairs from the pairs
actually authorized for training. Of 114,916 Amharic-Oromo pairs discovered across the OPUS
collection, 14,236 survived cleaning in the measured pipeline, and 1,034 of those carry
resolved usage rights and are therefore the only pairs the trainer was permitted to read.
The gap between those three numbers is the central finding of the programme so far, and it
is the reason the million-scale methodology is built around licence resolution and
deduplication rather than around volume alone.

## Keywords

Neural machine translation; low-resource machine translation; Amharic; Afaan Oromoo;
Ethiopic script; Qubee orthography; direct translation without pivot; NLLB-200;
parameter-efficient fine-tuning; LoRA; SentencePiece; subword tokenization; chrF++;
sacreBLEU; parallel corpus mining; IBM Model 1; back-translation; FLORES-200;
reproducibility; corpus governance.

# How to read this document

This document is written to be read in three ways.

- **Linearly**, as a project report. Chapters 1 to 4 state the problem, the objectives, the
  prior work and the methodology. Chapters 5 to 10 cover the data programme from acquisition
  to tokenization. Chapters 11 to 14 cover the model, its architecture, its training and its
  inference path. Chapters 15 and 16 cover evaluation and results. Chapters 17 to 19 cover
  the application, and 20 and 21 the limitations and the conclusion.
- **By status**, using the status table below and the status labels that appear next to every
  claim. Nothing in this report asks the reader to take a number on trust: each one names the
  command, the artifact or the document that produced it, or says explicitly that it is an
  estimate or a target.
- **As teaching material.** Appendix D is a plain-English walkthrough of the whole project
  for a reader who has not studied machine learning. The companion document
  *FidelQubee Group Study Guide* extends it with more than 150 instructor-style questions and
  their answers, and *FidelQubee Presentation and Defense Guide* contains the live
  demonstration script.

Three conventions are used throughout and are never mixed:

| Label | Meaning |
|---|---|
| **MEASURED** | A number produced by a command in this repository, with the command or artifact named. |
| **ESTIMATE** / **PLANNING CALCULATION** | Arithmetic over measured unit costs, projecting a cost that has not been paid yet. The inputs are named. |
| **TARGET** / **PLANNED** | A stage of the programme that has been specified and not yet executed. |
| **CONCEPTUAL** | A diagram that illustrates a mechanism. It is not a screenshot of a run. |
| **NEEDS VALIDATION** | A linguistic or quality claim that requires a native speaker to confirm. It is not asserted as fact. |

## Execution status at the time of writing

The programme is organised in rounds. Six have closed. This table is the honest summary that
the rest of the report expands; it is deliberately placed before the table of contents.

| Activity | Status | Evidence |
|---|---|---|
| Linguistic specification for Fidel and Qubee | **Complete** | 20 requirements, `docs/research/linguistic-analysis.md` |
| Normalization implementation and its property tests | **Complete** | `src/fidelqubee/normalization/`, 739+ tests |
| Corpus pipeline, 15 stages, measured | **Complete** | `docs/architecture/data-pipeline.md` |
| Corpus acquisition at 16K scale | **Complete** | 223,434 records in, 14,236 clean |
| Usage-rights resolution for the acquired corpus | **Partial, blocking** | 1,034 of 14,236 pairs authorized |
| Corpus acquisition at 50K and beyond | **In execution** | stage ladder in Chapter 6 |
| Tokenizer study, 12 candidates | **Complete** | `docs/research/tokenizer-comparison.md` |
| Custom vocabulary training at 8K and above | **Blocked, documented** | SentencePiece refuses on 14K sentences |
| Model selection across four architectures | **Complete** | `docs/research/model-landscape.md`, ADR-002 |
| Evaluation harness and metric signatures | **Complete** | `docs/methodology/evaluation-protocol.md` |
| Baseline measurement B0 | **Partial** | 40 of 1,012 devtest rows, 3.95% |
| Parameter-efficient adaptation, pilot run | **Complete, negative** | 40 optimizer steps, no significant change |
| Full-scale training at 100K pairs and above | **Not started** | requires GPU, Chapter 13 |
| Back-translation and synthetic data | **Specified, not executed** | Chapter 8 |
| Web application | **Specified, not built** | Chapter 18; `app/` is empty |
| Command-line application and inference library | **Complete** | `pipeline/07_app/fq.py`, `src/fidelqubee/inference/` |
| Native-speaker validation | **Not started** | 0 of 2 reviewers recruited |

!! A note on the negative result :: The pilot adaptation did not improve translation quality,
and this report does not present it as though it had. A negative result measured correctly is
a result; an improvement claimed without a confidence interval is not. Chapter 16 reports the
six paired comparisons in full, including the two directions in which the point estimate
moved the wrong way.
