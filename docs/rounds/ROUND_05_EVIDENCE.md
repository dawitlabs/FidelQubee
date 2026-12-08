# Round 05 evidence

Commands, exit codes, digests, counts and timings. Everything in
`ROUND_05_REPORT.md` traces to something here.

Measured on 4 logical cores (i5-6300U), 15.49 GiB RAM, **no CUDA GPU**, Arch
Linux, Python 3.13.18, torch 2.15.0+cpu, transformers 5.26.0, sacrebleu 2.6.0,
sentencepiece 0.2.3, peft 0.22.0. Read from the installed packages, not from
`pyproject.toml`.

**Read the timings with their caveat.** The machine was running the owner's own
workload throughout, at load averages between 4 and 9 on 4 cores, and the
measurement process was never given a full core. Every duration here is an upper
bound measured under contention, and §6 shows how wide the resulting spread is.

## 1. Round 04 verification, independently re-measured

```bash
uv run python scripts/verify_round04.py
```

Exit 0.

| | |
|---|---|
| Checks | **75** |
| REPRODUCED | 71 |
| DRIFT | 2 |
| DRIFT_BEYOND_TOLERANCE | 2 |
| **CONTRADICTED** | **0** |
| Recomputed from source data | 56 |
| Read from a committed artifact | 19 |

Five corrections are recorded in the script's own `CORRECTIONS` table. The fifth
is this round's finding and is the reason the round exists in its current shape;
see §3.

The two `DRIFT_BEYOND_TOLERANCE` checks are tokenizer training timings, which
are machine-load dependent and were re-measured on a busier machine.

## 2. Wikimedia corpus expansion

```bash
uv run python scripts/expand_wikimedia.py
```

Exit 0. Artifact: `artifacts/round05/wikimedia-expansion.json`.

| | |
|---|---|
| Moses lines acquired | 748 |
| Of those, **one source sentence against one target sentence** | **324** |
| Accepted into the corpus | **219** |
| Quarantined | 527 |
| Excluded | 2 |
| Document-proxy groups | 23 |
| Split assignment | 215 train / 3 test / 1 validation |

A line count was never a sentence-pair count. The cesAlign file records link
arity, and `xtargets="1;16 17 18"` is one source sentence against three target
sentences: usable text, not a usable sentence pair.

### Contamination against the reserved benchmark, measured

| Check | Result |
|---|---|
| Exact overlap with FLORES-200 dev or devtest | **0** |
| Near-duplicate Jaccard, threshold 0.60 | **0**; highest observed **0.1013** |
| Single-sided overlap | 0 |
| Cross-source pair duplicates | 0 |
| Reverse-direction leakage | 0 |

Measured in both directions. Shared Wikimedia provenance was treated as evidence
of neither contamination nor independence.

### Manifest after the expansion

```bash
uv run python scripts/build_training_manifest.py
```

Exit **1**, as expected and unchanged.

| | before | after |
|---|---|---|
| Authorized training pairs | 819 | **1,034** |
| Authorized sentence sides | 1,638 | **2,068** |
| `training_permission_unresolved` | 11,251 | 11,251 |
| `sufficient_for_custom_vocabulary` (10,000 sides) | false | false |
| Human-validation blocker | 0/360 | 0/360 |

Both governance gates still BLOCKED. The new records passed the gate; the gate
was not weakened.

## 3. The language-id defect, and the gate that now catches it

This is the round's most consequential finding, and it invalidates a
configuration Round 04 would have handed to training.

### What was wrong

Round 04's tokenizer directory lacked `tokenizer.json`, so the loader
reconstructed the vocabulary from `sentencepiece.bpe.model` and re-added the
language codes itself. The reconstruction placed `<mask>` at 256001 and shifted
every language code up by exactly one.

| token | published id | Round 04's id | what that id actually is |
|---|---|---|---|
| `amh_Ethi` | **256009** | 256010 | `apc_Arab`, North Levantine Arabic |
| `gaz_Latn` | **256135** | 256136 | `ory_Orya`, Odia |
| `eng_Latn` | **256047** | 256048 | — |
| `<mask>` | **256203** | 256001 | — |

### Confirmed empirically against the real checkpoint

Translating `ሰላም ነህ?` with `forced_bos_token_id` set three ways:

| forced id | output |
|---|---|
| 256135 (`gaz_Latn`, published) | `Nagaa kan qabdu siʼa taʼu, …` (Afaan Oromoo, and cycling) |
| 256136 (Round 04's id) | `ଶାନ୍ତି କ'ଣ?` — **Odia script** |
| 256047 (`eng_Latn`, control) | `Are You Peaceful?` |

Round 04's ids would have conditioned the encoder on North Levantine Arabic and
asked the decoder for Odia. The checkpoint answers the question that was actually
asked, so the defect would not have raised an error -- it would have produced
fluent output in the wrong language and a near-zero score with no visible cause.

### The fix, and its gate

`tokenizer.json` is now pinned (sha256
`e316b82de11d0f951f370943b3c438311629547285129b0b81dadabd01bca665`) and
`src/fidelqubee/tokenization/pretrained.py` carries `PUBLISHED_LANGUAGE_IDS`,
which `load_nllb` verifies on every load. An incomplete artifact set now raises
`IncompleteArtifactSetError` instead of silently reconstructing.

```bash
uv run pytest tests/test_published_language_ids.py -q
```

9 tests. They assert the published ids against the checkpoint, that
`codes_reinstated == 0`, that an incomplete set is refused, that Round 04's
repair path still reproduces the shift, and that the shift is exactly +1 per
code. The error message deliberately does not ask the shifted tokenizer what the
offending id means, because a shifted vocabulary answers with its own shifted
opinion.

### What survived the fix

Every Round 04 tokenizer measurement. Content piece ids are byte-identical
either way -- the shift affects only the language codes appended after the
sentencepiece vocabulary -- and fertility re-measures at exactly 2.2666 and
2.2723.

## 4. Checkpoint acquisition

| | |
|---|---|
| Repository | `facebook/nllb-200-distilled-600M` |
| Revision | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| License | CC-BY-NC-4.0 |
| Files verified against the publisher's digests | **7 of 7** |
| Weight file | `pytorch_model.bin`, 2,460,457,927 bytes |
| Weight sha256 | `c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42` |
| safetensors at this revision | **does not exist** |

```bash
uv run python scripts/fq.py inspect
uv run python scripts/fq.py metadata
```

Both exit 0 with the weights present; `inspect` exits 1 when they are absent,
verified.

**Two digest kinds, used correctly.** The Hub serves LFS files with
`x-linked-etag` carrying a sha256, and small files with an `ETag` carrying a git
blob SHA-1 -- `sha1("blob <size>\0" + content)`, not a content hash. Comparing a
small file's content sha256 against its ETag fails for reasons that look like
corruption. Recorded per file in `src/fidelqubee/inference/artifacts.py`:

| file | digest kind | value |
|---|---|---|
| `pytorch_model.bin` | sha256 | `c266c2cf…eefcc42` |
| `tokenizer.json` | sha256 | `e316b82d…1bca665` |
| `sentencepiece.bpe.model` | sha256 | `14bb8dfb…aab555a` |
| `config.json` | git blob SHA-1 | `91ba5432…9b84b8` |
| `generation_config.json` | git blob SHA-1 | `4c6d1682…3ed7a1` |
| `tokenizer_config.json` | git blob SHA-1 | `742aa330…481294` |
| `special_tokens_map.json` | git blob SHA-1 | `02fba84e…1c3a03` |

No checkpoint, tokenizer binary or corpus is committed. The weights live in the
Hugging Face cache outside the repository.

## 5. Diagnostic controls, on 200 real dev examples

```bash
uv run python scripts/run_baseline.py
```

FLORES-200 dev, `amh_Ethi->gaz_Latn`, 200 examples.

| control | BLEU | chrF++ | what it proves |
|---|---|---|---|
| `reference` | **100.000** | **100.000** | the scoring path is lossless |
| `source_copy` | 0.347 | 0.871 | cross-script copying earns almost nothing |
| `shuffled_reference` | **0.103** | **16.389** | **the floor that matters** |
| `empty` | 0.000 | 0.000 | no phantom credit |

**chrF++ 16.389 is the number to read every result against.** Those are real
Afaan Oromoo sentences paired with the wrong sources, by rotation rather than
random shuffle so the control is deterministic and no sentence can accidentally
keep its own reference. A system scoring near 16 has not been shown to translate
anything; it has been shown to emit target-language text.

`reference` at exactly 100.000 is a real check and not a tautology: it fails if
the identifier-keyed alignment misorders hypotheses against references.

## 6. Inference cost, measured

```bash
nice -n 19 uv run python scripts/measure_inference.py
```

Exit 0. Artifact: `artifacts/round05/inference-cost.json`.

| | |
|---|---|
| Cold tokenizer load | 4.748 s |
| Cold model load | 2.486 s |
| Peak resident set size (VmHWM) | **5,043.2 MiB** |
| Machine total | 15.49 GiB |
| Sentences translated for this measurement | 78 |
| Total generation time | 871.5 s |
| Session mean | 11.17 s/sentence |

### By direction, beam 4

| direction | s/sentence | tok/s |
|---|---|---|
| `amh_Ethi->gaz_Latn` | 23.36 | 2.2 |
| `gaz_Latn->amh_Ethi` | 15.52 | 3.5 |

### By decoding strategy, `amh_Ethi->gaz_Latn`

| strategy | s/sentence |
|---|---|
| greedy (beam 1) | 11.47 |
| beam 4 | 15.42 |

**The precision of every figure above is in those two tables.** Beam 4 on
`amh_Ethi->gaz_Latn` appears twice -- 23.36 s and 15.42 s -- for the same
configuration on the same sentences. That is a 52% spread between two timings of
one thing. The artifact's `relative_spread: 0.0` fields are an artifact of
`repeats=1`: with one timing after the warm-up discard there is no variance to
compute, and reporting 0.00 as a spread would be false precision. Treat these as
order-of-magnitude.

### By source length, greedy, 4 sentences per bucket

| source tokens | s/sentence |
|---|---|
| 1-15 | 2.24 |
| 16-30 | 3.95 |
| 31-50 | 4.82 |
| 51-400 | 6.79 |

A clean monotonic trend, and the one relationship here strong enough to survive
the noise. Decoding is sequential and generated length tracks source length, so
this is the dominant cost term.

### By batch size, greedy

| batch | s/sentence |
|---|---|
| 1 | 6.34 |
| 2 | 14.90 |
| 4 | 7.60 |

**No trend is readable at this noise level.** Batching pads to the longest
sentence in the batch, so a short sentence batched with a long one pays the long
one's cost; whatever real effect exists is smaller than the contention. Reported
as inconclusive rather than fitted.

### By thread count

| threads | s/sentence |
|---|---|
| 2 | **6.74** |
| 4 | 7.19 |

2 threads beat 4. The i5-6300U has 2 physical cores and 4 hyperthreads, and
GEMM-bound decoding does not benefit from sharing an execution unit. Subsequent
runs used `--threads 2`.

### The feasibility blocker

| | |
|---|---|
| FLORES-200 dev, one direction | 23,294.8 s (6.5 h) |
| FLORES-200 devtest, one direction | 23,645.3 s (6.6 h) |
| **Both splits, both directions, beam 4** | **93,880.2 s = 26.08 h** |

Derived from the 23.36 s/sentence figure. Using the 11.17 s/sentence session
mean instead gives roughly 12.5 h. **Either number rules out a complete CPU
benchmark in this round**, which is the blocker reported in §9 of the report.
Greedy decoding is only about 2x faster and does not change the conclusion.

## 7. Bidirectional smoke test

```bash
nice -n 19 uv run python scripts/smoke_translate.py \
  --threads 2 --beams 4 --max-new-tokens 96 --batch-size 2
```

36 probes, 16 `amh_Ethi->gaz_Latn` and 20 `gaz_Latn->amh_Ethi`, across greeting,
everyday, question, negation, numerals, proper_name, inflection, mixed_script,
long_sentence, long_vowel, gemination and hudhaa.

Results in §8 of the report. The payload records source text, direction, input
token count and ids, generated token count, decoded output, per-probe inference
time, the full generation configuration, the model revision and any warnings.

**No output is described as a correct translation.** The script reports
mechanical string properties only, and says so in its own payload. The English
glosses on the probes are labelled author-supplied and not native-speaker
validated: they record what a probe was *meant* to express.

## 8. Tests

```bash
uv run pytest -q
```

| | count |
|---|---|
| Round 04 baseline | 788 |
| After the language-id gate | 797 |
| After the inference and evaluation suites | 844 |
| **Round 05 total** | **(see the report's §11)** |

New suites:

| file | tests | what it pins |
|---|---|---|
| `tests/test_published_language_ids.py` | 9 | the ids, against the checkpoint |
| `tests/test_inference_session.py` | 20 | direction, validation, mutable state |
| `tests/test_evaluation.py` | 27 | metrics, alignment, resumption, controls |
| `tests/test_cli.py` | 10 | exit codes and blocked paths |
| `tests/test_error_detectors.py` | 26 | the detectors, on known verdicts |

## 9. Gate

```bash
make check    # ruff + ruff format --check + mypy + pytest
```

`ruff format --check` is part of this target and is run, not inferred from
`ruff check`. Exit codes are read directly rather than through a pipe.
