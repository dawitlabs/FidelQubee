# ADR-006: Condition every sequence explicitly, and never default to English

- **Status:** accepted
- **Date:** 2026-12-08
- **Round:** 04

## Context

NLLB-200 and mBART-50 both condition translation on language tokens. Round 04
probed how Transformers 5.26.0 actually handles them and found two silent
failures in the obvious code path. Evidence:
`artifacts/round04/model-compatibility.json`,
`artifacts/round04/pretrained-audit.json`.

**`NllbTokenizer.from_pretrained` on the pinned artifact set returns a tokenizer
with no language tokens.** `tokenizer_config.json` pins
`additional_special_tokens` to `null`, which overrides the 202 codes in
`special_tokens_map.json`, and Transformers 5 no longer hard-codes the fairseq
code list in the class the way 4.x did. The result: `len(tokenizer)` is 256,002
instead of 256,204, `amh_Ethi` resolves to id 3 (`<unk>`), and an encoded
sequence begins with `<unk>` where the source language token belongs. Nothing
raises. mBART-50 is unaffected because it still carries its 52 codes in the
class.

**Both tokenizers default `src_lang` to English.** Encoding Amharic without
setting a language succeeds and tags the sequence `eng_Latn` or `en_XX`. A
training run built this way would be coherent, converge, and be training the
wrong conditioning.

## Decision

**Every encode goes through `fidelqubee.tokenization.pretrained.conditioned`,
which raises `UnspecifiedLanguageError` on an absent or empty code.** There is no
default language anywhere in this project.

**Every load goes through `load_nllb` or `load_mbart`**, which reinstate the
codes from `special_tokens_map.json` and assert both the resulting vocabulary
length and that both project codes resolve to real ids. A load that silently
produces a tokenizer without language tokens fails instead.

**The input contract is fixed and checked**, not documented and hoped for. For
`amh_Ethi → gaz_Latn`:

```
input_ids    : amh_Ethi  <source pieces>  </s>  <pad>...
attention    : 1         1...             1     0...
labels       : gaz_Latn  <target pieces>  </s>  -100...
```

Twelve properties are asserted by `conditioning.check_batch`: every sequence
starts with the source language token, every label starts with the target
language token, every sequence ends with EOS before padding, the attention mask
matches the padding exactly, label padding is `-100` and not the pad token, and
the decoder start token is what the config says. Verified in both directions, 0
truncated sequences, contract holds.

## Mutable language state

`NllbTokenizer` holds `src_lang` and `tgt_lang` as mutable attributes, so a
tokenizer instance shared between directions can leak state across batches. This
is the kind of defect that produces a model that translates one direction well
and the other badly, for a reason no loss curve shows.

Measured on a single shared instance: 24 alternating direction switches, 384
sequences, **0 mismatches**, leak-free. The test is retained in
`tests/test_language_conditioning.py` rather than treated as settled, because it
is a property of this version of Transformers and not of the design.

**Mixed-direction batching is permitted only through separate encoding.** A batch
holding both directions is encoded per direction and concatenated, because
setting `src_lang` once per batch cannot be correct for a batch with two source
languages. `conditioning.mixed_direction_strategy` records this.

## Consequences

- Round 05's data pipeline cannot accidentally train English conditioning; it
  raises.
- A Transformers upgrade that changes the code-reinstatement behaviour fails at
  load, with an assertion naming the expected length, rather than degrading.
- Save and reload preserve every language id and produce identical encodings,
  verified.
- The same discipline applies to mBART-50 if it is ever used: its two added
  identifiers would be registered as special tokens and conditioned explicitly.
