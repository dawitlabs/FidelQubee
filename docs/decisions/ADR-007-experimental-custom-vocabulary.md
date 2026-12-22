# ADR-007: Keep the custom vocabularies as a research deliverable

- **Status:** accepted
- **Date:** 2026-12-08
- **Round:** 04
- **Depends on:** ADR-005, which rejects them for production.

## Context

ADR-005 keeps NLLB-200's tokenizer in production. That leaves nine trained custom
vocabularies with no production role, and an obvious tidy-up: delete the training
code and the comparison.

## Decision

**Keep them, as a research deliverable with no production claim.**
`pipeline/03_tokenizer/train_tokenizers.py` stays, the thirteen-configuration matrix stays,
and `docs/research/tokenizer-comparison.md` stays. The artifacts remain
untracked and are rebuilt from authorized data on demand.

## Why

**The infeasibility evidence is the most useful thing Round 04 produced, and it
only exists because the training was attempted.** SentencePiece's Unigram trainer
refuses 8,000 and 16,000 pieces on 1,306 authorized sentence sides and names
6,853 as the achievable maximum; with the hard limit lifted it converges on 5,779
from both requests. Neither language alone supports 4,000. That is a quantitative
answer to "how much data does a custom vocabulary need", obtained by asking the
tool rather than by reasoning about it, and it is the argument against a custom
vocabulary at this corpus size — far stronger than the argument from caution that
would have been written instead.

**BPE's compliance is a finding about BPE.** It trains at every requested size
because it merges until its budget is spent, so it produced a 16,000-piece
vocabulary with reach 0.608 holding more pieces than the training text has
distinct words. A reader who sees only the fertility column would choose it.
Having both the fertility and the reach is what makes the comparison honest, and
that requires having trained it.

**The project is a university project.** Demonstrating BPE and Unigram
construction, measuring the vocabulary-size trade-off, and showing where the data
runs out are the academic content. A deliverable can be valuable without shipping.

## Constraints that stay attached

- Authorized data only, enforced by `assert_authorized` before anything is
  written. The 819 authorized pairs, never the 11,251 permission-unresolved ones.
- Fitted on the 653-pair fitting portion only, never on the 166-pair development
  holdout or on any reserved benchmark.
- Artifacts untracked: `.gitignore` excludes `artifacts/` and every `*.model` and
  `*.vocab`.
- Reproducibility keyed on the piece list, not the `.model` file checksum, which
  is path-dependent. See `docs/methodology/tokenizer-reproducibility.md`.
- No configuration in the matrix is described as a success merely for having
  trained.

## Consequences

- Round 05 may cite these measurements. It may not use these vocabularies.
- A later round with a larger authorized corpus can rerun the matrix unchanged
  and compare directly, since the configuration hashes and the data hash are
  recorded.
