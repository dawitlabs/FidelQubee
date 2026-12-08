# Inference architecture

How `fidelqubee.inference` turns a sentence into a translation, and which of its
parts exist because something silently went wrong.

Code: `src/fidelqubee/inference/artifacts.py`, `src/fidelqubee/inference/session.py`.
Tests: `tests/test_inference_session.py` (20 tests, tiny model),
`tests/test_published_language_ids.py` (9 tests, real tokenizer).

## Responsibilities, in order

| Stage | Where | Refuses when |
|---|---|---|
| Artifact resolution | `artifacts.resolve` | snapshot absent, file missing, digest mismatch |
| Digest verification | `artifacts._inspect` | measured digest differs from the published one |
| Tokenizer load | `tokenization.pretrained.load_nllb` | `tokenizer.json` absent, `len()` wrong, language id wrong |
| Language-id validation | `session._check_against_model_vocabulary` | ids equal, outside the embedding, or `<unk>` |
| Model load | `session.TranslationSession.load` | weights absent |
| Direction validation | `session.direction` | anything but the two supported pairs |
| Input preparation | `session.Preparation.prepare` | never; raw input is always retained |
| Encoding | `session.TranslationSession.translate` | batch empty, a sentence blank, id count mismatch |
| Source-language verification | `session._check_source_language` | column zero is not the source language on every row |
| Generation | one `model.generate` per call | — |
| Decoding | `tokenizer.batch_decode` | — |
| Result metadata | `session.Translation` | — |

Model and tokenizer are built once in `load` and reused. `model.eval()` and
`@torch.inference_mode()` are both applied: `eval()` disables dropout, which this
checkpoint has at 0.1 on three paths, and `inference_mode` disables autograd
bookkeeping. Neither implies the other.

## Two digest kinds

The Hugging Face Hub publishes a different digest depending on how a file is
stored. LFS files (`pytorch_model.bin`, `tokenizer.json`,
`sentencepiece.bpe.model`) carry an `x-linked-etag` that is a SHA-256 of the
content. Small files carry an `ETag` that is a **git blob SHA-1**:
`sha1("blob <size>\0" + content)`, which is not a hash of the content alone.

Comparing a locally computed SHA-256 against a git blob SHA-1 fails for every
small file in the repository, which is how a verification step becomes a step
that always fails and is therefore switched off. `ArtifactFile` records both
digests and `verified_against` names which one was actually compared, so an
unverifiable file cannot be reported as a verified one. All seven acquired files
verify; `unverified_files` is empty.

## Why the language-state check reads the tensor

NLLB's tokenizer holds `src_lang` and `tgt_lang` as mutable attributes. A session
that alternates directions is one missed assignment away from encoding a batch
with the previous direction's source language, and the symptom is a plausible
score rather than an error.

`translate` sets both attributes on every call and then checks the *encoded
tensor*: column zero must be the source language's id on every row, or nothing
is generated. The check costs one comparison per batch. It also catches a mixed
batch, which is worse than a uniformly wrong one, and a fully masked batch.

This is not hypothetical caution. Round 04 verified that its tokenizer's declared
ids appeared in the right positions, and the declared ids were wrong; see
[ADR-006](../decisions/ADR-006-model-language-conditioning.md) and the correction
in [ROUND_04_REPORT.md](../rounds/ROUND_04_REPORT.md). Verifying the declaration
against the checkpoint is a different check from verifying that the declaration
was applied, and only the second one existed.

## Direction is a type, not a pair of strings

```python
AMH_TO_GAZ = Direction(AMHARIC, GAZ)
GAZ_TO_AMH = Direction(GAZ, AMHARIC)
DIRECTIONS = (AMH_TO_GAZ, GAZ_TO_AMH)
```

`direction("amh_Ethi->eng_Latn")` raises. The checkpoint supports 202 languages
and would translate into any of them; this project has no English pivot, so a
request for one is a bug. A reversed pair of strings is a valid pair of strings,
which is why the two legal pairs are module constants rather than caller-assembled
tuples.

## Input preparation

Three named preparations, each recorded with every translation:

| Name | Normalization | Use |
|---|---|---|
| `raw` | none | baseline candidate; closest to the checkpoint's training distribution |
| `conservative` | NFC, zero-width stripping, punctuation, hudhaa folding, ፡ to space | baseline candidate and the default |
| `folded` | conservative plus Amharic Fidel homophone folding | diagnostic only, never a baseline |

`Translation.source` keeps the raw input verbatim and
`normalization_changed_input` says whether preparation touched it, so
normalization is an auditable transformation rather than a replacement.
Afaan Oromoo preparation never lowercases and never collapses repeated letters:
vowel length and gemination are phonemic, and `OromoNormalizer` asserts that at
runtime.

Reference translations are never normalized. `Preparation.describe()` records
`modifies_references: false` explicitly, because that is the property a reader
needs and the one a code change could quietly break.

## Determinism

`GenerationSettings` has no `do_sample` field. Sampling is not a setting this
class can express: `to_kwargs()` emits `do_sample=False` unconditionally, and a
sampling experiment would be a separate, separately labelled thing. The primary
baseline has to be reproducible, and a sampled baseline is not.

`early_stopping` is emitted only when `num_beams > 1`, since it is meaningless
for greedy decoding and Transformers warns about it.

## Length limits

`MAX_INPUT_TOKENS = 512`, half the checkpoint's `max_position_embeddings` of
1024. No sentence in any corpus or benchmark here approaches it, and a
1024-token input on four CPU cores costs minutes. `Translation.truncated` is
reported per sentence: a truncated input yields a translation of part of a
sentence, which is a different failure from a bad translation and is never
merged with one.

## What this module does not do

No English pivot. No external translation API. No microservice, no web
framework, no model server. One `generate` call per `translate` call, counted in
`SessionTimings.generation_calls` and asserted by a test.
