# Tokenizer architecture

How the tokenization subsystem is put together, and which module owns which
decision.

## Modules

| module | owns |
|---|---|
| `tokenization.algorithms` | reference BPE and Unigram, for teaching and for tests. Never used in production. |
| `tokenization.requirements` | twenty linguistic requirements as probe text plus a predicate over token ids |
| `tokenization.pretrained` | loading NLLB-200 and mBART-50 correctly, and refusing to encode without a language |
| `tokenization.spm` | training custom SentencePiece vocabularies on authorized data |
| `tokenization.evaluation` | the one accounting policy, the `Candidate` protocol, fertility and throughput |
| `tokenization.conditioning` | the model input contract, both directions, leakage, save/reload |
| `tokenization.extension` | adding tokens without moving existing ids |
| `tokenization.merge` | adding pieces to a SentencePiece proto, and the id permutation that forces |
| `tokenization.visualize` | showing a tokenization to a human, in a terminal or as HTML |
| `tokenization.performance` | what it costs on this machine |
| `tokenization.workbench` | assembling the authorized partition and the candidate set, once |

## The `Candidate` protocol

Every measurement in the round goes through one interface:

```python
class Candidate(Protocol):
    name: str
    @property
    def vocabulary_size(self) -> int: ...
    @property
    def unknown_id(self) -> int: ...
    def ids(self, text: str) -> Sequence[int]: ...
    def pieces(self, text: str) -> Sequence[str]: ...
    def decode(self, ids: Sequence[int]) -> str: ...
```

Two implementations: `HuggingFaceCandidate` wraps a Transformers tokenizer with
a language code and routes every encode through `conditioned`, and
`SpmCandidate` wraps a raw SentencePiece processor. A custom vocabulary and a
pretrained one are therefore compared by the same code on the same text, which is
the only way the comparison means anything.

**`ids` is the primary method and `pieces` is secondary.** The model receives
ids. A check that reads piece strings can report a character preserved that the
encoder never saw: `MBart50Tokenizer.tokenize("ⶉ")` returns `['▁', 'ⶉ']` while
the ids are `[6, 3]` and 3 is `<unk>`. Requirement `XX-06` exists to catch that
disagreement, and it exists because `AM-01` passed mBART-50 wrongly first.

## Loading is not `from_pretrained`

`pretrained.load_nllb` exists because `NllbTokenizer.from_pretrained` on the
pinned artifact set returns a tokenizer with no language tokens — silently. It
reads the 202 codes from `special_tokens_map.json`, passes them explicitly, and
then asserts that the vocabulary length is 256,204 and that both project codes
resolve to real ids. A load that would have produced a broken tokenizer raises.

`pretrained.conditioned` wraps every encode and raises
`UnspecifiedLanguageError` on an absent or empty language code, because both
tokenizers otherwise default to English and succeed.

Both functions return a `LoadDiagnostic` alongside the tokenizer, recording
length, SentencePiece vocabulary size, declared code count, how many codes had to
be reinstated, both project token ids, and what the default source language would
have been. Every artifact records it.

## The authorized partition, assembled once

`workbench.load` is the single entry point for every script:

```
corpus.jsonl ──► training_manifest.build ──► 819 authorized pairs
                                              │
                                   SHA-256 of pair_id
                                              │
                        ┌─────────────────────┴──────────────────┐
                    653 fitting                           166 development
                 (custom vocabularies)                  (comparisons only)
```

It raises unless the two sides are disjoint and covering. Having one assembly
point means no script can accidentally fit on the development half or measure on
the fitting half, and that the content hashes in every artifact refer to the same
partition.

## Where artifacts go

```
artifacts/round04/
  tokenizers/<config>/<config>.model     fitted vocabularies, untracked
  merged/nllb-plus-authorized.model      merged proto, untracked
  *.json                                 measurements, untracked
  tokenization-report.html               the visualization, untracked
```

`.gitignore` excludes `artifacts/` and every `*.model` and `*.vocab`. No
vocabulary fitted on corpus text is ever committed, and no corpus sentence
reaches a tracked file.

## What the subsystem deliberately does not do

- **No tokenizer wrapper class.** Scripts use the Transformers tokenizer and the
  SentencePiece processor directly through `Candidate`. A wrapper would add a
  layer whose only job is to hide which library is doing the work, and when the
  library's behaviour changes between versions — twice in this round — hiding it
  is the opposite of what is wanted.
- **No caching layer.** Encoding is 0.286 ms per sentence and the corpus is 819
  pairs. The one cost worth avoiding is tokenizer construction at 13.7 seconds,
  which is avoided by constructing once per process, not by adding a cache.
- **No automatic normalization inside the tokenizer path.** Normalization is a
  separate, auditable transformation over preserved raw text, and
  SentencePiece's own `normalization_rule_name` is set to `identity` so the two
  never compose by accident.
