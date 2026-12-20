# Abstract

FidelQubee is a direct bidirectional neural machine translation (NMT) system for Amharic
(`amh_Ethi`, Ethiopic script) and Afaan Oromoo (`gaz_Latn`, Latin Qubee script). One model
translates in both directions, and no English text is produced or consumed at translation
time. The system adapts the pretrained NLLB-200-distilled-600M Transformer with Low-Rank
Adaptation (LoRA), and every stage, from corpus acquisition to evaluation, is reproducible
from a named command in the project repository.

This document regenerates the project documentation from the full project report. It
explains what was done, how it was done and why each method was chosen over its
alternatives. Of 114,916 Amharic-Afaan Oromoo pairs discovered in the OPUS collection and
223,434 records read into the corpus pipeline, 14,455 survived cleaning and 1,034 carry
resolved permission for model training. A pilot LoRA run of 40 optimizer steps on those
pairs trained 1,179,648 of 616,253,440 parameters (0.19%). On 40 FLORES-200 devtest
sentences per direction, the adapted model did not differ measurably from the pretrained
baseline: all six paired 95% confidence intervals include zero (p from 0.448 to 0.826). The
result is reported as inconclusive, with its causes: little authorized data, CPU-only
compute and a small evaluation sample.

**Keywords:** neural machine translation; low-resource languages; Amharic; Afaan Oromoo;
NLLB-200; LoRA; SentencePiece; chrF++; FLORES-200; corpus governance.

## Reading conventions

Every number in this document comes from the project's measured artifacts, as recorded in
the full report `FidelQubee_Final_Project_Report.pdf` and the round reports in `docs/rounds/`.
Five labels keep different kinds of statement apart.

| Label | Meaning |
|---|---|
| **MEASURED** | Produced by a command in the repository; the artifact is named |
| **PARTIAL** | Measured on a subset; the subset size is stated beside the number |
| **ESTIMATE** | Arithmetic over measured unit costs; the inputs are named |
| **PLANNED** | Specified, not executed |
| **NEEDS VALIDATION** | A linguistic claim that requires a native speaker to confirm |

## Execution status

| Activity | Status |
|---|---|
| Linguistic specification (20 requirements) and normalizers | **Completed** |
| 15-stage corpus pipeline, 16K data stage | **Completed**: 14,455 clean, 1,034 authorized |
| Tokenizer study, 12 candidates | **Completed**; NLLB tokenizer retained |
| Model selection across four architectures | **Completed**; NLLB-200-distilled-600M |
| Baseline (B0) on FLORES-200 devtest | **Completed, PARTIAL**: 40 of 1,012 rows |
| LoRA pilot (40 steps) and paired comparison | **Completed**; no significant change |
| Pivot mining, back-translation, 50K+ stages | **Investigated / planned**, not executed |
| Full three-epoch training on GPU | **Planned**, not run |
| Command-line translator and inference library | **Completed** |
| Web interface (Gradio) | **Planned**; `app/` is empty |
| Native-speaker validation | **Not started**: 0 of 2 reviewers |
