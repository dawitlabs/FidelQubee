# Round 04 evidence

Commands, exit codes, artifact checksums and test counts. Everything in
`ROUND_04_REPORT.md` traces to something here.

Measured on 4 logical cores (i5-6300U), 15.5 GiB RAM, no CUDA GPU, Arch Linux,
Python 3.13, transformers 5.26.0, sentencepiece 0.2.3, peft 0.22.0. Timings are
specific to this machine under its load at the time and are not portable.

## One command builds everything

```bash
uv run python scripts/build_tokenizer_artifacts.py --html
```

Exit 0. Ten steps, in dependency order, each as a subprocess so one failure does
not abort the rest:

| step | script | exit | seconds |
|---|---|---|---|
| training-manifest | `scripts/build_training_manifest.py` | **1** (expected) | 1.1 |
| round03-verification | `scripts/verify_round03.py` | 0 | 0.9 |
| pretrained-audit | `scripts/audit_pretrained_tokenizers.py` | 0 | 24.9 |
| algorithms | `scripts/demonstrate_algorithms.py` | 0 | 49.2 |
| train-tokenizers | `scripts/train_tokenizers.py` | 0 | 14.6 |
| comparison | `scripts/evaluate_tokenizers.py` | 0 | 28.8 |
| normalization | `scripts/normalization_tokenization_study.py` | 0 | 16.7 |
| model-compatibility | `scripts/verify_model_compatibility.py` | 0 | 48.1 |
| performance | `scripts/measure_tokenizer_performance.py` | 0 | 116.3 |
| visualization | `scripts/visualize_tokenization.py --html` | 0 | 31.1 |

**`training-manifest` exits 1 by design.** The authorized corpus is 1,638
sentence sides against a 10,000-side threshold, so the sufficiency check fails.
The build script records this in `EXPECTED_NONZERO` and reports it as expected
rather than treating a known insufficiency as a build failure. If it ever exits
0, the authorized corpus grew and the round's conclusions need revisiting.

The mutation campaign is run separately, because it is a check on the gates
rather than an artifact build:

```bash
uv run python scripts/mutation_campaign_round04.py
```

Exit 0. **7 mutations, 7 caught.**

## Checks

```bash
make check
```

| check | result |
|---|---|
| `ruff check src tests scripts` | All checks passed |
| `ruff format --check` | clean, after `75b78b6` |
| `mypy` (strict, `disallow_any_explicit`, `warn_unreachable`) | Success: no issues found in 128 source files |
| `pytest -m "not integration"` | **774 passed in 37.56s** |

Test count: 739 at the end of Round 03, 774 now, **35 new**. No test asserts the
same property twice at a different granularity; the count grew because the round
added nine modules of behaviour to assert.

**The formatter gate failed before `75b78b6` and had never gated a commit
this round.** Eight files carried hand-wrapped lines that fit inside the
100-character limit, so `ruff check` passed on all of them while
`ruff format --check` did not. Two were source files committed earlier in the
round and four were committed scripts, so `make check` was failing on the
branch before that commit. The cause was mine: I gated the earlier commits on
`ruff check` and `mypy` and never ran the formatter, having assumed the lint
pass covered it. They are separate commands with separate exit codes, and only
the one I skipped reads wrapping.

One warning is asserted rather than silenced. `pytest` runs with
`filterwarnings = ["error"]`, and peft emits a `UserWarning` that a tied layer is
part of the adapter when `modules_to_save` is applied to the embeddings. That
warning is the library agreeing with the round's finding, so
`test_modules_to_save_unties_the_embeddings` asserts it with `pytest.warns`. A
future peft that stops warning will fail that test, which is the intent.

## Artifact inventory

Under `artifacts/round04`, which `.gitignore` excludes along with every `*.model`
and `*.vocab`. 30 files, 7,162,661 bytes. SHA-256 prefixes:

| artifact | bytes | sha256 |
|---|---|---|
| `training-manifest.json` | 22,652 | `61c01ed19f281ed3` |
| `round03-verification.json` | 9,934 | `3deb37ba2ed0f4c9` |
| `pretrained-audit.json` | 65,848 | `1b968e1f30d0999f` |
| `algorithms-demonstration.json` | 8,038 | `5aacc08fe0b45b6b` |
| `tokenizer-training.json` | 28,604 | `aafafcda1055a055` |
| `tokenizer-comparison.json` | 204,132 | `3d24e0ce63790e71` |
| `normalization-tokenization.json` | 8,654 | `ffabcfc732dbb738` |
| `model-compatibility.json` | 55,814 | `482f86004dafb623` |
| `tokenizer-performance.json` | 1,894 | `79895c962716dd0b` |
| `mutation-campaign.json` | 4,991 | `4da214dc4e797369` |
| `tokenization-report.html` | 58,906 | `af646deddedeef0c` |
| `merged/nllb-plus-authorized.model` | 4,887,335 | `c2481ef036193fb4` |

Fitted vocabularies:

| artifact | bytes | `.model` sha256 | `.vocab` sha256 |
|---|---|---|---|
| `bpe-joint-2000` | 31,215 | `34c6ba37583e2620` | `cde525a2b719f7cd` |
| `bpe-joint-4000` | 67,070 | `af0a401cd4bea611` | `876bd9ecd5cd3903` |
| `bpe-joint-4000-balanced` | 67,378 | `0160eb1603c57af0` | `45bfb1e3742ef004` |
| `bpe-joint-8000` | 146,394 | `6866ea989ad71ad1` | `9dcffe53ab64eece` |
| `bpe-joint-16000` | 317,839 | `11d0673f6c37f6f4` | `24f2eeff886b43a8` |
| `unigram-joint-2000` | 34,456 | `7a93a3964fce8a1f` | `f56023ff9308a7be` |
| `unigram-joint-4000` | 71,669 | `209a6afa3a5f9aa0` | `d4b1e0290658e914` |
| `unigram-joint-8000-soft-limit` | 101,072 | `7cb803f074f55a6e` | **`f6eda40f5a21a314`** |
| `unigram-joint-16000-soft-limit` | 101,074 | `9bdbbd78c8b6f186` | **`f6eda40f5a21a314`** |

**The last two rows demonstrate the reproducibility finding in the inventory
itself.** The 8,000 and 16,000 soft-limit requests produce **identical `.vocab`
files** — same hash, `f6eda40f5a21a314` — because both converge on 5,779 pieces.
Their `.model` hashes differ, because SentencePiece serializes `model_prefix`
into the proto and the two were written to different paths. A reviewer comparing
`.model` checksums would conclude these are different vocabularies. They are the
same vocabulary. See `docs/methodology/tokenizer-reproducibility.md`.

## Key measurements, with their source

| claim | value | artifact |
|---|---|---|
| Round 03 values reproduced | 28 of 28, 0 contradicted | `round03-verification.json` |
| authorized training pairs | 819 | `training-manifest.json` |
| authorized sentence sides | 1,638 | `training-manifest.json` |
| manifest content hash | `efe240943a174411…` | `training-manifest.json` |
| fitting / development split | 653 / 166 | `tokenizer-training.json` |
| Round 02 NLLB fertility reproduced | 2.1907 / 1.862, exact | `pretrained-audit.json` |
| configurations trained / infeasible | 9 / 4 | `tokenizer-training.json` |
| Unigram achievable vocabulary | 5,779 pieces | `tokenizer-training.json` |
| vocabulary reproducible across thread counts | yes, on the piece list | `tokenizer-training.json` |
| NLLB Amharic / Oromo fertility (dev) | 2.2666 / 2.2723 | `tokenizer-comparison.json` |
| mBART Amharic / Oromo fertility (dev) | 2.2888 / 2.8979 | `tokenizer-comparison.json` |
| best custom fertility | 1.7028 at 16,000 pieces, reach 0.608 | both |
| raw Oromo round trips through NLLB | 268 / 819 | `normalization-tokenization.json` |
| normalized Oromo round trips | 819 / 819 | `normalization-tokenization.json` |
| non-ASCII hudhaa characters in raw Oromo | 1,214 (U+2019 1,187 + U+2018 27) | `normalization-tokenization.json` |
| U+2019 in raw Oromo, corrected in Round 05 | 1,187 occurrences in 1,183 word tokens | `round05/round04-verification.json` |
| velar-h characters in authorized Amharic | 0 | `normalization-tokenization.json` |
| batch contract holds, both directions | yes, 0 truncated | `model-compatibility.json` |
| direction switches without leakage | 24 switches, 384 sequences, 0 mismatches | `model-compatibility.json` |
| `add_tokens` fertility effect | 2.2666 → 2.4208 (worse) | `tokenizer-comparison.json` |
| proto merge fertility effect | 2.2666 → 2.1125 (better) | probe, `mbart-adaptation.md` |
| ids the merge relocates | 203, shifted by 1,406 | `model-compatibility.json` |
| usable gradient strategy | `lora_plus_masked_tied_embedding` | `model-compatibility.json` |
| new-row gradient norm | 1.9170 | `model-compatibility.json` |
| old-row gradient norm | 0.0000 | `model-compatibility.json` |
| `Seq2SeqTrainer` integration | 4 steps, all checks pass | `model-compatibility.json` |
| batching speedup, run-dependent | 2.35× then 2.76×, identical output | `tokenizer-performance.json` |
| tokenizer construction, run-dependent | 13.7 s = 47,925 encodes, then 11.5 s = 72,485 | `tokenizer-performance.json` |
| encoding determinism | across runs and fresh instances | `tokenizer-performance.json` |
| peak resident memory, run-dependent | 1,304 then 1,299 MiB (lower bound) | `tokenizer-performance.json` |
| mutations caught | 7 of 7 | `mutation-campaign.json` |

## Mutation evidence

All in memory. No source file was edited, so nothing needed restoring.

**1. Train on an unauthorized sentence.** One sentence not in the manifest added
to eight authorized ones.
```
UnauthorizedTrainingDataError: mutation campaign: 1 sentence(s) are not in
the authorized training manifest (content hash f70bdf0aa582948d)
```

**2. Train on a reserved benchmark sentence.** One FLORES-200 sentence added to
eight authorized ones. Same exception, same gate.
**These two are not independent protections**: both are caught because the
sentence is not in the manifest. Benchmark exclusion is a property of how the
manifest is built, not a separate check at write time.

**3. Reverse the language tokens.** Amharic declared `gaz_Latn`, Oromo labels
declared `amh_Ethi`. Declared source id 256,135 where the honest direction
declares 256,009; declared target 256,009 against 256,135. **The batch contract
still holds**, because it checks that declared tokens are placed correctly and
they are. A batch contract cannot tell which language a sentence is in. This is
the limit of what that gate protects, and it is stated rather than papered over.

**4. Collapse Oromo repeated letters.** 3 of 4 probes changed their doubling
profile: `laafaa → lafa`, `baddaa → bada`, `mana manni → mana mani`. The fourth,
`ja'a`, has no doubled letter to collapse.

**5. Change an existing pretrained token id.** The honest extension's
`IdentityAudit.holds` is `True`; the mutated audit is `False` with
`first_changed_probe` set. **Weaker than the others**: the audit result was
mutated, not an actual tokenizer id, so this proves the predicate responds and
not that the detection logic catches a real move. The detection logic checks 64
probe ids, the whole special-token range and six round-trip sentences.

**6. Prevent gradients reaching the new embeddings.** LoRA on the attention
projections only: `usable=False`, new-row gradient `None`, 768 trainable
parameters. Masked strategy for contrast: `usable=True`, new-row gradient 1.9170,
4,864 trainable. **`None`, not zero**: the distinction between "trained to zero"
and "never trained" is the finding.

**7. Load a mismatched tokenizer and model.** NLLB's real pairing (256,204
against 256,206 padded rows) is `safe=True`, which is the published state. The
mutated pairing (256,204 against 256,000) is `safe=False` with
`tokenizer_can_emit_out_of_range_ids=True`. The check is directional on purpose:
the normal case looks like a mismatch, and rejecting it would make the gate
useless.

## Individual commands

```bash
uv run python scripts/build_training_manifest.py          # exit 1, by design
uv run python scripts/verify_round03.py                   # exit 0
uv run python scripts/audit_pretrained_tokenizers.py      # exit 0
uv run python scripts/demonstrate_algorithms.py           # exit 0
uv run python scripts/train_tokenizers.py --fresh         # exit 0
uv run python scripts/evaluate_tokenizers.py              # exit 0
uv run python scripts/normalization_tokenization_study.py # exit 0
uv run python scripts/verify_model_compatibility.py       # exit 0
uv run python scripts/measure_tokenizer_performance.py    # exit 0
uv run python scripts/visualize_tokenization.py --html    # exit 0
uv run python scripts/mutation_campaign_round04.py        # exit 0
make check                                                # exit 0
```

The visualization also accepts arbitrary input:

```bash
uv run python scripts/visualize_tokenization.py --text "ja'a mana" --language gaz_Latn
```

`--language` is required with `--text`, because neither pretrained tokenizer will
guess and the guess would be English.

## Offline

Every artifact is built from files already in the repository or under
`models/tokenizers/`, pinned and checksummed in Round 02. **Nothing downloads.**
No model weights were fetched; every model in the compatibility checks is a tiny
`MBartConfig` instantiated from scratch.

## Dependency note

`protobuf` 7.36.2 was installed and is new. Transformers 5 needs it to extract
the SentencePiece model from a local `.bpe.model`, and without it
`NllbTokenizer.from_pretrained` fails with a misleading error about `tiktoken`
being required. It belongs in the `tokenizer` extra in `pyproject.toml`.

`peft` 0.22.0 and `accelerate` 1.16.0 were installed; both were already declared
in the `train` extra and present in `uv.lock`.
