# Project Objectives

## General objective

To build, measure and document a direct bidirectional neural machine translation system
between Amharic and Afaan Oromoo, in which every stage of the data, the model and the
evaluation is reproducible from a named command, and in which no quality claim is made that a
confidence interval does not support.

## Specific objectives

@@tbl objectives | The eight specific objectives, how each contributes to the problem, and its status. **MEASURED** from the round reports.
| # | Objective | Contribution to the problem | Status |
|---|---|---|---|
| SO1 | Specify the orthographic and morphological requirements of both languages before writing normalization code | Prevents preprocessing from destroying meaning (vowel length, hudhaa) | Completed: 20 requirements |
| SO2 | Build lossless, auditable normalization | Reduces spelling variation in a small corpus without merging distinct words | Completed; property-tested |
| SO3 | Acquire, clean, deduplicate and rights-resolve a parallel corpus in stages | Produces training data that is clean, leak-free and legal to use | 16K stage completed; larger stages planned |
| SO4 | Choose a tokenizer on measured evidence | Ensures both scripts are represented fairly and without loss | Completed: 12 candidates |
| SO5 | Choose a model architecture on measured evidence | Starts from a model that already knows both languages | Completed: 4 architectures |
| SO6 | Establish a baseline before training | Makes any later improvement measurable | Completed, PARTIAL: 40 of 1,012 rows |
| SO7 | Adapt the model and test the difference for significance | Answers whether adaptation helps at the available scale | Completed; no significant change |
| SO8 | Ship an application a non-programmer can run | Makes the system usable and demonstrable | CLI completed; web UI planned |

## Research questions

@@tbl rq | The registered research questions. Each controlled experiment changes one variable.
| ID | Question | Status |
|---|---|---|
| RQ1 | Can a pretrained multilingual model be adapted for direct Amharic-Afaan Oromoo translation in both directions? | Answered at 1,034 pairs: no measurable change |
| RQ2 | Does Fidel homophone normalization help, as Belay et al. (2022) found for Amharic-English? | Not run |
| RQ3 | How well does the NLLB vocabulary represent each language? | Answered, Chapter 6 |
| RQ4 | Does LoRA match full fine-tuning here? | Not run: full fine-tuning needs about 8.6 GB optimizer state |
| RQ5 | Can mBART-50 be adapted to languages it does not support? | Blocked: weights not downloaded |
| RQ6 | Does model size help when data is the bottleneck? | Not run |

## Scope and success criteria

**In scope:** both directions, sentence-level, standard written orthographies, automatic
evaluation with chrF++, chrF, BLEU and spBLEU. **Out of scope:** speech, other Ethiopian
languages (the system refuses rather than guesses), document-level context, dialect
adaptation and any claim of production readiness.

@@tbl criteria | Success criteria, registered before measurement.
| Criterion | Bar | State |
|---|---|---|
| C1 Reproducibility | Every number regenerates from a named command | Met |
| C2 Benchmark integrity | No benchmark sentence in training, verified by hash | Met |
| C3 Rights integrity | No unauthorized sentence reaches training; enforced by an assertion | Met |
| C4 Baseline | Measured in both directions with sacreBLEU signatures | Partially met (40 rows) |
| C5 Improvement | Adapted beats baseline with a paired interval excluding zero | **Not met** |
| C6 Linguistic safety | No normalization step destroys a meaning distinction | Met |
| C7 Honest reporting | Every number carries its provenance | Met |

## Course requirements mapping

@@tbl course | The NLP course's required pipeline stages and where this project meets each.
| Course stage | This project | Readiness |
|---|---|---|
| Data collection | OPUS inventory, AAU repository, TICO-19; web discovery script (107 requests) | Completed |
| Normalization and cleaning | Fidel homophone folding, Qubee normalization, 14 quality flags | Completed |
| Tokenization | Custom BPE and Unigram trained; NLLB SentencePiece retained; vocabulary extension implemented | Completed |
| Fine-tuning | LoRA (parameter-efficient) with Hugging Face Trainer | Completed (pilot) |
| Evaluation | BLEU, chrF, chrF++, spBLEU, bootstrap CIs, error analysis | Completed, PARTIAL |
| Training logs | TensorBoard event files from the pilot run | Completed (40 steps) |
| Deployment | Gradio web UI specified; terminal application runs | Web UI planned |
