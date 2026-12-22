# The baseline checkpoint

What was acquired, how it was verified, and the three things about it that were
not what the plan assumed.

## Identity

| | |
|---|---|
| Model identifier | `facebook/nllb-200-distilled-600M` |
| Model revision | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| Tokenizer revision | the same; the tokenizer ships in the model repository |
| Architecture | `M2M100ForConditionalGeneration` |
| License | CC-BY-NC-4.0, research use |
| Acquired | 2026-12-08 |
| Location | the Hugging Face cache, outside this repository |

Command: `pipeline/07_app/fq.py inspect` → exit 0.
Artifact: `artifacts/round05/model-acquisition.json`.

## Artifact inventory, all seven verified

| File | Bytes | Published digest kind | Verified |
|---|---|---|---|
| `pytorch_model.bin` | 2,460,457,927 | sha256 | yes |
| `tokenizer.json` | 17,331,176 | sha256 | yes |
| `sentencepiece.bpe.model` | 4,852,054 | sha256 | yes |
| `special_tokens_map.json` | 3,548 | git blob sha1 | yes |
| `config.json` | 846 | git blob sha1 | yes |
| `tokenizer_config.json` | 564 | git blob sha1 | yes |
| `generation_config.json` | 189 | git blob sha1 | yes |
| **Total** | **2,482,646,304** | | **7 of 7, 0 unverified** |

Weight sha256:
`c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42`.
Configuration sha256:
`f9b4081d3d108e9d06532ea8d92b932c04ed3a15ff2f87e6982f8e14db51fbc5`.

### Surprise 1: there is no safetensors file

The plan said "prefer official safetensors where available". At this revision
the repository publishes **no `model.safetensors`** -- only `pytorch_model.bin`.
This was checked against the repository listing before downloading rather than
assumed, and no duplicate weight format was fetched.

Transformers 5.26 still loads the `.bin`, through `torch.load(weights_only=True)`
behind its own `check_torch_load_is_safe()` guard, so the restricted unpickler
applies. That is not the same guarantee as safetensors, and the artifact record
says `safetensors_published_at_this_revision: false` rather than leaving a reader
to infer the format from silence. No remote model code is enabled anywhere;
`trust_remote_code` is never passed.

### Surprise 2: the Hub publishes two different digest kinds

An LFS file's `x-linked-etag` is a SHA-256 of its content. A small file's `ETag`
is a **git blob SHA-1**: `sha1("blob <size>\0" + content)`, which is not a hash
of the content alone.

Comparing a computed SHA-256 against a git blob SHA-1 fails for all four small
files here, which is how an integrity check becomes a check that always fails and
is therefore disabled. `PUBLISHED_DIGESTS` records which kind the publisher
serves per path and `ArtifactFile.verified_against` names which one was actually
compared, so an unverifiable file cannot be reported as verified.

### Surprise 3: the configuration claims two more rows than the tokenizer names

`config.json` sets `vocab_size: 256206`. A correctly loaded tokenizer reports
`len() == 256204`. The checkpoint carries two padded embedding rows no token
names, confirmed at load: `model.get_input_embeddings().weight.shape[0]` is
**256206**.

Both numbers are correct and they answer different questions. An id below 256206
indexes a real embedding row; an id below 256204 is also nameable. The
language-id check is written against the embedding size, because that is what
indexing would fail on.

## Model shape, from `config.json`

| Property | Value |
|---|---|
| `d_model` | 1024 |
| Encoder / decoder layers | 12 / 12 |
| Attention heads | 16 each side |
| FFN dimension | 4096 each side |
| `max_position_embeddings` | 1024 |
| `vocab_size` | 256,206 |
| `torch_dtype` | float32 |
| Dropout / attention dropout | 0.1 / 0.1 |
| `decoder_start_token_id` | 2 (`</s>`) |
| `pad_token_id` | 1 |
| `eos_token_id` | 2 |
| Default `max_length` | 200 |

NLLB conditions by forcing the target language token as the decoder's first
generated token after `decoder_start_token_id`, which is why
`forced_bos_token_id` is set per call and recorded per translation.

## Acquisition, as it actually went

The Hub's default Xet transfer stalled: 104 KB in 13 minutes with a zero-byte
`.incomplete` blob. Setting `HF_HUB_DISABLE_XET=1` fell back to plain HTTP and
sustained roughly 470 KB/s. Total wall clock for the 2.46 GB weight file was
about 90 minutes across a resumable retry loop, and one session interruption cost
a restart that resumed from the partial blob rather than from zero.

Recorded because it is the practical constraint on this round: re-acquiring the
checkpoint costs an hour and a half, so the cache is treated as the durable copy
and nothing deletes it.

Pre-flight checks before downloading, all passed: disk space, available RAM,
dependency compatibility (`transformers` 5.26.0 against `torch` 2.15.0+cpu),
existing cached artifacts, and the authoritative digests captured for later
verification.

## Measured load cost

| Quantity | Value | Kind |
|---|---|---|
| Cold model load | 8.3 s | measured, page cache warm from the download |
| Cold tokenizer load | ~1.9 s | measured, run-dependent |
| Embedding rows | 256,206 | code-determined |

Full latency, memory and throughput figures, and the cost estimate for a whole
benchmark, are in [baseline-results.md](baseline-results.md).

Pinning `tokenizer.json` dropped the tokenizer construction cost from roughly
12 s to under 2 s, because Transformers no longer converts the SentencePiece
protobuf at load time. That is a side effect of a correctness fix, not a
performance change that was sought; see
[ADR-005](../decisions/ADR-005-pretrained-tokenizer-retention.md) and the Round
04 corrections.

## Language conditioning, settled empirically

The published tokenizer assigns `amh_Ethi` **256009** and `gaz_Latn` **256135**.
Round 04 recorded 256010 and 256136. The checkpoint itself decides which is
right, and it was asked:

| Forced BOS token | Output for `ሰላም ነህ?` |
|---|---|
| 256135 (`gaz_Latn`, published) | `Nagaa kan qabdu si'a ta'u, nagaa kan qabdu si'a ta'u, ...` |
| 256136 (Round 04's id) | `ଶାନ୍ତି କ'ଣ?` |
| 256047 (`eng_Latn`, control) | `Are You Peaceful?` |

256136 produces **Odia script**, which is exactly what `ory_Orya` is, and
256135 produces Afaan Oromoo. The English control produces English, confirming
the mechanism rather than a coincidence. Round 04's ids would have trained the
model to translate Amharic as Arabic into Odia.

Command and full output: `docs/rounds/ROUND_05_EVIDENCE.md`.

The Afaan Oromoo output above also shows runaway phrase repetition at beam 4,
which is a quality observation and not a conditioning problem. It is why
`pipeline/05_eval/smoke_translate.py` detects repeated n-grams and not only repeated
adjacent tokens; see [error-analysis.md](../methodology/error-analysis.md).

## What this checkpoint is not

It is a research artifact under a non-commercial license. No measurement here
supports a claim of commercial production readiness or of certified translation
capability, and NLLB's own model card advises against consequential-domain
deployment without domain evaluation. See
[ethics-and-licensing.md](../methodology/ethics-and-licensing.md).

Larger translation checkpoints were not downloaded. No multilingual embedding
encoder was installed. No GPU was purchased.
