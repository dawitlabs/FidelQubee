# ADR-005: Retain NLLB-200's tokenizer as the production tokenizer

- **Status:** accepted
- **Date:** 2026-12-08
- **Round:** 04
- **Supersedes:** nothing. Extends ADR-002 (primary model).

## Context

Round 04 fitted nine custom SentencePiece vocabularies on the 653 authorized
fitting pairs and compared them against NLLB-200's and mBART-50's published
vocabularies on a disjoint 166-pair authorized development holdout. Full results:
`docs/research/tokenizer-comparison.md`,
`artifacts/round04/tokenizer-comparison.json`.

The custom vocabularies win on every tokenization metric measured. The best
custom BPE vocabulary reaches 1.7028 tokens per Amharic word against NLLB-200's
2.2666, costs 16.38M embedding parameters against 262.35M, uses 12% of its
vocabulary against NLLB's 0.6%, and passes all sixteen decidable linguistic
requirements where NLLB-200 fails two.

## Decision

**NLLB-200's tokenizer remains the production tokenizer.** The custom
vocabularies are retained as research artifacts and as the subject of
`docs/research/tokenizer-comparison.md`. They are not candidates for the
translation model.

## Why the metrics do not decide this

A tokenizer's measured quality and its usefulness here are different questions,
and the gap between them is the entire decision.

**A custom vocabulary discards the pretrained embeddings, which is the only
reason this project is attemptable.** NLLB-200's 262.35M embedding parameters are
fitted on 200 languages including both of these. This project holds 819
authorized pairs. Replacing those embeddings with 16.38M randomly initialized
parameters fitted on 653 sentence pairs trades a measurable 25% fertility
improvement for an unmeasured and probably large loss of transferred
representation. The published BLEU for this pair is 1.31 to 4.53 (Mamo & Nigatu
2026); there is no headroom to spend on a worse starting point.

**The custom vocabularies' advantage is partly an artefact of the sample they
were fitted on.** `bpe-joint-16000` holds more pieces (16,000) than its fitting
text has distinct words (10,458), reaches 1,930 of them on the development set,
and its vocabulary reach fell from 0.852 at 8,000 pieces to 0.608 at 16,000. Low
fertility on text drawn from the same 819 pairs is partly memorization. The
development holdout is disjoint from the fitting portion, which controls for the
worst of it, but both come from one source — TICO-19 public-health prose
translated from one English original — and nothing here measures how either
vocabulary behaves on the religious and general text that makes up most of the
full corpus.

**Fewer tokens is not better translation.** The custom vocabularies are better
tokenizers by every number in the comparison. Nothing in that comparison is
evidence about BLEU or chrF++, and this ADR declines to treat it as such.

## What is accepted alongside this

**NLLB-200's two measured defects are accepted as known costs, with
mitigations.**

*AM-01: three rare Ethiopic syllables.* U+2D89, U+1331 and U+2D90 map to `<unk>`
with no byte fallback. None occurs in the current corpus. The mitigation is
detection, not repair: the corpus pipeline flags any record containing a
character NLLB cannot represent, so admitting such text is a decision rather than
an accident.

*OM-03: the hudhaa written as U+2019.* NLLB-200 has no piece for U+2019 and the
raw corpus writes the Afaan Oromoo glottal stop that way 1,187 times.
**This makes `OromoNormalizer`'s apostrophe fold a correctness requirement, not
tidying.** Folding U+2019, U+02BC, U+2018, U+0060 and U+00B4 onto U+0027 is what
keeps a consonant in the sequence the encoder receives, and it takes Afaan Oromoo
round trips from 268 of 819 to 819 of 819. The mitigation is already in the
pipeline; this ADR records that it cannot be removed.

## Alternatives rejected

**A custom bilingual vocabulary as the production tokenizer.** Rejected for the
reasons above. Reconsiderable only with a much larger authorized corpus and a
trained baseline to compare against.

**Extending NLLB-200's vocabulary with authorized words.** Rejected for now; see
`docs/research/mbart-adaptation.md`. `add_tokens` preserves every id and makes
fertility 6.8% *worse*, because the added-token matcher splits the input ahead of
the SentencePiece model. Merging pieces into the model proto makes fertility 6.8%
better but shifts `<mask>` and all 202 language codes by 1,406 ids, so it needs a
verified permutation of 203 trained embedding rows rather than a resize. Both
paths are implemented and measured; neither is justified before a baseline exists
to measure the benefit against.

**mBART-50.** Rejected as the model, which ADR-002 already settled. Round 04 adds
two measurements: it declares no identifier for either language, and it spends
2.8979 tokens per Afaan Oromoo word against NLLB's 2.2723. It is better than
NLLB-200 in exactly one measured respect, U+2019 coverage, which the
normalization fold makes moot.

## Consequences

- Round 05 trains with NLLB-200's published tokenizer, unmodified, loaded through
  `fidelqubee.tokenization.pretrained.load_nllb` so the 202 language codes are
  reinstated and an unspecified language raises instead of defaulting to English.
- The custom vocabularies stay reproducible from authorized data via
  `pipeline/03_tokenizer/train_tokenizers.py`; the artifacts are untracked.
- `OromoNormalizer`'s apostrophe fold is load-bearing and tested.
- Revisit if the authorized corpus exceeds roughly 10,000 sentence sides, or if a
  trained baseline shows the pretrained embeddings transferring poorly enough
  that their cost is not buying anything.
