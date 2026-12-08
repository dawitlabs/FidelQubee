# ADR-008: Verify language ids against the publisher's table, not against validity

- **Status:** accepted
- **Date:** 2026-12-08
- **Round:** 05
- **Amends:** [ADR-006](ADR-006-model-language-conditioning.md)

## Context

ADR-006 required that `load_nllb` "assert both the resulting vocabulary length
and that both project codes resolve to real ids." Round 05 established that this
check is insufficient, and that the configuration it passed was wrong.

Round 04's tokenizer directory had no `tokenizer.json`, so the loader
reconstructed the vocabulary from `sentencepiece.bpe.model` and re-added the 202
language codes itself. The reconstruction placed `<mask>` at 256001 and shifted
every language code up by exactly one:

| token | published | reconstructed | what the reconstructed id is |
|---|---|---|---|
| `amh_Ethi` | **256009** | 256010 | `apc_Arab`, North Levantine Arabic |
| `gaz_Latn` | **256135** | 256136 | `ory_Orya`, Odia |
| `eng_Latn` | 256047 | 256048 | — |
| `<mask>` | 256203 | 256001 | — |

**Both assertions ADR-006 required passed.** The vocabulary length was 256,204.
Both project codes resolved to real ids. They were real ids *of other
languages*, which is precisely why nothing raised: a 202-language model has a
valid token at almost every id in that range, so "resolves to a real id" is
nearly vacuous as a check.

Confirmed against the real checkpoint by translating `ሰላም ነህ?` three ways:

| forced target id | output |
|---|---|
| 256135, published `gaz_Latn` | `Nagaa kan qabdu siʼa taʼu, …` — Afaan Oromoo |
| 256136, Round 04's id | `ଶାନ୍ତି କ'ଣ?` — **Odia script** |
| 256047, `eng_Latn` control | `Are You Peaceful?` |

The checkpoint answers the question actually asked. A training run on Round 04's
configuration would have conditioned the encoder on North Levantine Arabic and
asked the decoder for Odia; it would have converged, produced a loss curve with
nothing unusual in it, and scored near zero for no visible reason.

## Decision

**The published ids are pinned as data and verified on every load.**
`PUBLISHED_LANGUAGE_IDS` in `fidelqubee.tokenization.pretrained` holds
`amh_Ethi: 256009`, `gaz_Latn: 256135`, `eng_Latn: 256047` and
`<mask>: 256203`, and `verify_language_ids` raises `LanguageIdMismatchError`
unless every one matches exactly. Existence is no longer accepted as evidence of
correctness.

**`tokenizer.json` is required, not optional.** `REQUIRED_NLLB_FILES` lists the
four artifacts a correct load needs, and a missing one raises
`IncompleteArtifactSetError`. Reconstruction is no longer a silent fallback: the
repair path survives only as
`reconstruct_without_tokenizer_json`, which exists so the defect it introduces
stays measurable, refuses to run against a complete directory, and is reachable
only from tests.

**A mismatch error does not ask the broken tokenizer what it holds.** A shifted
vocabulary answers that question with its own shifted opinion. The error reports
the expected and actual ids and whether the shift is uniform; the identification
of 256010 as `apc_Arab` lives in the module docstring, where it was measured
against the published tokenizer.

## Consequences

**ADR-006 stands except for its load-time assertion**, which this ADR replaces.
Everything else in it — no default language, `UnspecifiedLanguageError` on an
absent code, the fixed input contract, the twelve `check_batch` properties, the
mutable-state tests — remains in force and is unaffected.

**Every Round 04 tokenizer measurement survives.** The shift affects only the
language codes appended after the sentencepiece vocabulary, so content piece ids
are byte-identical either way and fertility re-measures at exactly 2.2666 and
2.2723. The defect was in the conditioning, not in the vocabulary.

**The general rule, stated for reuse.** A check that an identifier is *valid* is
not a check that it is *right*, and in a dense identifier space the two are
almost unrelated. Where a publisher states a value, verify against the published
value; where the only available check is internal consistency, say so and treat
the gap as a known risk rather than as a passing test.

The gate is `tests/test_published_language_ids.py`, 9 tests, which pins the ids
against the checkpoint, asserts `codes_reinstated == 0`, refuses an incomplete
artifact set, reproduces Round 04's shift through the retained repair path, and
proves the shift is exactly +1 per code.
