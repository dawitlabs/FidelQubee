# End-to-End Application Architecture

This chapter describes the system a user actually runs. It is deliberately explicit about
what exists: a command-line application and an inference library are built and working; the
browser interface of Chapter 18 is specified and not built.

## The layers

@@tbl layers | The system's layers, what each is responsible for, and its state. **MEASURED**: read from the repository.
| Layer | Responsibility | State |
|---|---|---|
| `pipeline/07_app/fq.py` | Command-line entry point: `inspect`, `amharic`, `oromo`, `benchmark`, `score`, `metadata` | Built |
| `fidelqubee.inference` | Direction resolution, snapshot resolution, library version capture, refusals | Built |
| `fidelqubee.normalization` | `AmharicNormalizer`, `OromoNormalizer`, profiles | Built |
| `fidelqubee.tokenization` | Language id verification, conditioning, arrangement checks | Built |
| `fidelqubee.evaluation` | Metrics, signatures, bootstrap, randomization, PARTIAL handling | Built |
| `fidelqubee.governance` | Rights resolution, the authorization gate | Built |
| `app/` | Browser interface | **Empty directory** |

## The inference path, stage by stage

Each stage either passes a value on or refuses with a named reason. Refusing is a feature:
the alternative is translating something the system was not built for and returning fluent
output that is wrong.

@@tbl refusals | The stages of the inference path and the refusal each can raise. **MEASURED**: read from `fidelqubee.inference`.
| Stage | What it does | Refusal |
|---|---|---|
| direction resolution | maps a CLI verb to a source and target language code | `DirectionError` when the direction is not one of the two supported |
| snapshot resolution | locates the base checkpoint and, if given, the adapter | missing snapshot raises rather than downloading silently |
| language state check | asserts the tokenizer's language ids match the published values | `LanguageStateError` |
| normalization | applies the configured profile | none; it is total |
| tokenization | encodes with language conditioning | refusal above `MAX_INPUT_TOKENS` (512), never a silent truncation |
| generation | beam search with `forced_bos_token_id` | none |
| detokenization | decodes and strips the language token | none |

**The length refusal is the one most likely to be questioned**, so its reasoning is recorded.
The model's position limit is 1,024. Truncating at that limit produces a confident
translation of a fragment, and nothing downstream can tell that it happened. Refusing at 512
leaves headroom and makes the failure visible to the person who can act on it.

## Direction is explicit, always

The CLI has two translation verbs, `amharic` and `oromo`, naming the **source** language, and
the direction is never inferred from the input. A language detector on a pair this close in
domain and this scarce in data would be a source of silent errors, and a user who types the
wrong verb gets an obviously wrong answer rather than a subtly wrong one.

ADR-006 records the companion rule: **never default to English.** If a direction cannot be
resolved, the system raises. There is no fallback path in which an unconditioned or
English-conditioned generation happens.

## Commands

@@tbl commands | The command-line surface. **MEASURED**: `pipeline/07_app/fq.py`. Exit codes are part of the contract: 0 success, 1 a refusal with a reason, 2 a usage error.
| Command | What it does |
|---|---|
| `fq inspect` | Shows tokenization of a sentence: pieces, ids, fertility, unknown tokens |
| `fq amharic` | Translates Amharic to Afaan Oromoo |
| `fq oromo` | Translates Afaan Oromoo to Amharic |
| `fq benchmark` | Runs the benchmark over `data/benchmarks/flores200.jsonl` |
| `fq score` | Scores cached predictions with signatures |
| `fq metadata` | Prints model, revision, parameter counts, adapter state and library versions |
| `--adapter` | Loads a LoRA adapter on top of the base model |

`fq metadata` exists because of Chapter 16: a comparison between two systems is meaningless
unless both can state exactly what they are, and a human running a demonstration should be
able to show that the adapter is loaded rather than assert it.

## Reproducibility inside the application

Every inference run can report the library versions it used, the snapshot it resolved and the
adapter it loaded. This is not logging; it is the same mechanism the evaluation harness uses
to attach provenance to a score, exposed to the user.

## What the application does not do

- No document translation, no file upload, no batch interface beyond evaluation.
- No language detection.
- No terminology control or glossary.
- No user accounts, no storage of user text, no analytics. The system holds nothing.
- No browser interface. Chapter 18.
