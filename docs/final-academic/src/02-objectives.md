# Objectives and Scope

## General objective

To build, measure and document a direct bidirectional neural machine translation system
between Amharic (`amh_Ethi`) and Afaan Oromoo (`gaz_Latn`), using a million-scale data
methodology in which every stage of the corpus, the model and the evaluation is reproducible
from a named command, and in which no quality claim is made that a confidence interval does
not support.

The objective contains two commitments that are easy to state and expensive to keep. The
first is *direct*: no English in the translation path. The second is *measured*: the project
would rather report a negative result with an interval than a positive result without one.
Chapter 16 is where that second commitment was tested, and it held.

## Specific objectives

@@tbl objectives | The eight specific objectives, their verification route and their status at the time of writing. Status is **MEASURED** from the round reports in `docs/rounds/`.
| # | Specific objective | Verified by | Status |
|---|---|---|---|
| SO1 | Specify the orthographic and morphological requirements of both languages before writing any normalization code | 20 numbered requirements, each with a measured corpus effect | Complete |
| SO2 | Build normalization that is lossless where the languages are lossless, and auditable everywhere | property tests asserting Qubee letter doubling survives every transformation | Complete |
| SO3 | Acquire, clean, deduplicate and license-resolve a parallel corpus, at increasing data stages | 15-stage pipeline, 14 quality flags, content-addressed releases | S1 complete; S2+ in execution |
| SO4 | Choose a tokenizer and vocabulary on measured evidence rather than on convention | 12 candidates, fertility and round-trip measurements | Complete |
| SO5 | Choose a model architecture on measured evidence, and record why the alternatives were rejected | 4 architectures compared; ADR-002 | Complete |
| SO6 | Establish a baseline before training anything | B0 on FLORES-200 devtest with published signatures | Partial: 40 of 1,012 rows |
| SO7 | Adapt the chosen model and measure the difference against the baseline with a significance test | paired bootstrap and approximate randomization | Complete, negative |
| SO8 | Ship an application that a non-programmer can run, and document its limits | `pipeline/07_app/fq.py`, `fidelqubee.inference` | CLI complete; web interface not built |

## Research questions

The project's experimental design registers six research questions. RQ1 is the project
itself; RQ2 to RQ6 are controlled experiments that change exactly one variable each.

@@tbl research-questions | The registered research questions and the experiment that answers each. Source: `docs/methodology/experimental-design.md`, registered before any run.
| ID | Question | Answered by | Status |
|---|---|---|---|
| RQ1 | Can a pretrained multilingual model be adapted to translate directly between Amharic and Afaan Oromoo, in both directions, without an English pivot? | B1 against B0, both directions | Partially answered, negatively, at 1,034 pairs |
| RQ2 | Does Amharic Fidel homophone normalization help, as Belay et al. (2022) found for Amharic-English? | E1, four arms | Not run |
| RQ3 | How well does NLLB's SentencePiece vocabulary represent each language, and does its segmentation respect morphology? | E2, no training required | Answered, Chapter 10 |
| RQ4 | Does parameter-efficient fine-tuning match full fine-tuning in our data regime? | E3, three arms | Not run: full fine-tuning needs ~8.6 GB of optimizer state |
| RQ5 | Can mBART-50 be adapted to two languages it does not support, and how does it compare? | E4 | Blocked: weights never downloaded, Chapter 11 |
| RQ6 | Does model size help when the bottleneck is data, not capacity? | E5 | Not run |

RQ3 is worth singling out because it is the one question that could be answered completely
without a single training step, and the project answered it first. The discipline of asking
"which of these questions needs no GPU" is one of the few levers a project with no GPU has.

## Scope

### In scope

- Amharic and Afaan Oromoo only, in both directions, with `gaz_Latn` understood as West
  Central Oromo as FLORES-200 defines it.
- Sentence-level translation. The system translates a sentence, not a document, and holds no
  cross-sentence context.
- Written text in the two standard orthographies: Ethiopic Fidel for Amharic, Qubee Latin for
  Afaan Oromoo.
- Automatic evaluation with chrF++, chrF, BLEU and spBLEU, with sacreBLEU signatures.
- A reproducible pipeline: every artifact content-addressed, every experiment registered
  before it runs.

### Out of scope

- Speech, images and handwriting. The system has no audio or OCR path.
- Other Ethiopian languages. Tigrinya, Somali, Afar, Sidaamu Afoo and the rest are out of
  scope and the system must refuse rather than guess when given them; Chapter 17 documents
  the refusal path.
- Document-level translation, terminology control and interactive post-editing.
- Dialect adaptation inside Afaan Oromoo. The project uses one variety and says so.
- Any claim of production readiness. The system is a university research artifact.

### Explicitly deferred, with the reason

- **Human evaluation.** Worksheets are prepared, 40 blinded rows per direction with a
  separate key and randomized order. No reviewer has been recruited. Until one is, the report
  labels every quality statement as automatic.
- **Full fine-tuning.** It needs roughly fourteen bytes per trainable parameter for weights,
  gradients and Adam state, which is about 8.6 GB for this model, against 15.5 GiB of system
  RAM shared with everything else.
- **The 1.3B model.** Same reason, with a larger number.

## The six demonstration requirements

The course requires a live demonstration of six capabilities. They are listed here because
they shaped what this project built, and the report says exactly where each is demonstrated
and, where a demonstration is incomplete, what is missing.

@@tbl demo-requirements | The six mandatory demonstration requirements, where each is implemented, and its honest readiness. Appendix E is the demonstration script.
| # | Requirement | Where it lives | Readiness |
|---|---|---|---|
| D1 | Data collection and preparation pipeline | `src/fidelqubee/collection/`, `corpus/`, Chapters 5 and 6 | Runnable end to end on the acquired corpus |
| D2 | Subword tokenization | `src/fidelqubee/tokenization/`, `fq.py inspect`, Chapter 10 | Runnable live on any sentence |
| D3 | Training logs and visualization | TensorBoard event files from the pilot run, Chapter 13 | Runnable; the run shown is 40 steps, not a full training |
| D4 | Model architecture | Chapter 12, `fq.py metadata` | Runnable; prints real parameter counts from the checkpoint |
| D5 | Evaluation | `fq.py score`, `fq.py benchmark`, Chapters 15 and 16 | Runnable on cached predictions; a live full-devtest run is 26 hours |
| D6 | Live translation application | `fq.py amharic`, `fq.py oromo`, Chapter 17 | Runnable in the terminal; the browser interface does not exist |

Two of these six cannot be demonstrated the way an instructor might expect, and the project
does not intend to disguise that. D3 shows a real training curve from a real run, but the run
is a 39-step pilot and the curve is short. D6 runs in a terminal, not in a browser, because
the web application in Chapter 18 is specified and unbuilt. Chapter 20 lists both as
limitations and Appendix E scripts around them honestly.

## Success criteria

The project set its bar before measuring, which is the only order in which a bar means
anything.

@@tbl success-criteria | Success criteria as registered, and whether each is met. "Not met" and "not yet testable" are different states and are recorded as different states.
| Criterion | Bar | State |
|---|---|---|
| C1 Reproducibility | Any reported number regenerates from a named command on a clean checkout | Met |
| C2 Benchmark integrity | No benchmark sentence appears in any training artifact, verified by hash, not by assumption | Met |
| C3 Rights integrity | No unauthorized sentence reaches a training artifact, enforced by an assertion that fires | Met, verified by mutation |
| C4 Baseline | A measured baseline exists for both directions with published signatures | Partially met: 40 of 1,012 rows |
| C5 Improvement | Adapted system beats baseline with a paired interval that excludes zero | **Not met.** All six intervals include zero |
| C6 Linguistic safety | No normalization step destroys a meaning distinction, verified by property test | Met |
| C7 Honest reporting | Every number carries its provenance; estimates are labelled | Met |

C5 is the project's substantive goal and it is not met. The report's position on this is
stated once, here, and not softened later: at 1,034 authorized pairs and 40 optimizer steps,
C5 was not reachable, and the value of the round that attempted it lies in the defect it
found and the gates it left behind rather than in the model it produced.

## Constraints and assumptions

@@tbl constraints | The binding constraints on this project. All four are **MEASURED** properties of the environment, not estimates.
| Constraint | Value | Consequence |
|---|---|---|
| Compute | 4 logical cores, no CUDA GPU, 15.5 GiB RAM | All training is CPU; full fine-tuning is impossible; one full devtest evaluation costs 26.08 h |
| Network | 705 KiB/s measured line rate | mBART-50's PyTorch weights alone cost 56.6 minutes; the full repository 113 minutes |
| Rights | 1,034 of 14,455 corpus records authorized | The trainer is data-starved by governance, not by acquisition |
| Reviewers | 0 of 2 bilingual reviewers recruited | No human quality judgement exists anywhere in this project |

Two assumptions are recorded because the work would have to be revisited if either turned out
false. The first is that FLORES-200's `gaz_Latn` split is a reasonable test of the written
standard a user would type; it is professionally translated, but into one variety. The second
is that the pretrained checkpoint's existing `amh_Ethi` and `gaz_Latn` support is genuine
rather than nominal, which Chapter 16's baseline measurement partially confirms: the frozen
model scores 29.89 chrF++ in one direction and 22.73 in the other, well above the random
floors of 16.39 and 5.67 computed in Chapter 15.
