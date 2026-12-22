# Ethics and licensing: the training-data authorization gate

Round 04 added a distinction the earlier rounds did not make: the right to read a
corpus and the right to fit a model on it are different rights, resolved
separately.

This document covers the training-data gate specifically. The broader licensing
position is in `docs/methodology/ethics-and-licensing.md`.

## Why `MODEL_TRAINING` is a separate right

Watch Tower's terms of use address reading, copying and distributing the
publications. **They do not address fitting their text into a tokenizer
vocabulary or into model weights.** Neither does any other permission statement
collected for this corpus. Folding training into `ACADEMIC_RESEARCH` would
therefore have answered a question nobody asked, by assuming the answer.

`UsageRight.MODEL_TRAINING` is the second member of the enum, immediately after
`ACADEMIC_RESEARCH`, so every rights report shows the two side by side. Every
record in the registry states an explicit position on it, with the evidence it
already carried.

**In this registry the two rights happen to resolve the same way for all twelve
datasets.** Nobody's terms discuss training, and the sources that permit
everything permit both. That coincidence is asserted by a test rather than relied
on: a source whose licence permits study but not model fitting is the normal case
in the wild, and it has to be representable before it arrives.

## The authorized training corpus

| | |
|---|---|
| corpus records | 14,236 |
| **authorized training pairs** | **819** |
| authorized sentence sides | 1,638 |
| sources contributing | 1 (TICO-19, training split only) |
| threshold for custom vocabulary engineering | 10,000 sentence sides |
| **sufficient** | **no** |

Content hash
`efe240943a1744112a3c104f4e2cd9c2cd7cf100907876b5e9367e018b1a6b93`.
`pipeline/04_train/build_training_manifest.py` exits 1, by design, because the authorized
data is insufficient.

### Why not 14,236 − 11,251

The Round 03 governance gate fails on 11,251 pairs, and 14,236 − 11,251 = 2,985.
**2,985 is wrong for two separate reasons, and the subtraction itself is
correct.**

The real accounting, from `artifacts/round04/training-manifest.json`, over the
three datasets actually present in the corpus:

| dataset | training permission | bound by | records | authorized train | refusals |
|---|---|---|---|---|---|
| `aau_jw_bible` | unknown | Watch Tower Bible and Tract Society | 7,834 | 0 | permission unresolved 7,834; held-out split 784 |
| `aau_jw_daily` | unknown | Watch Tower Bible and Tract Society | 3,417 | 0 | permission unresolved 3,417; held-out split 354 |
| `tico19` | permitted | TICO-19 project | 2,985 | **819** | held-out split 2,166 |

**First reason: the coincidence.** The 11,251 blocked pairs are 7,834 + 3,417,
the two religious datasets, and those are exactly the two
permission-unresolved ones. Domain and permission coincide in this corpus. They
will stop coinciding the moment a fourth source lands, and a subtraction that
happens to work for a reason nobody checked is not a method.

**Second reason, and the larger one: 2,985 is TICO-19's entire record count, not
its authorized portion.** 2,166 of those records are in the validation and test
splits and cannot be trained on either. The authorized figure is 819, less than
28% of what the subtraction suggests. Anyone who had reasoned from 14,236 −
11,251 would have planned a round around three and a half times the data that
exists.

The nine other registered datasets contribute no rows to this table because they
contribute no rows to the corpus: they were registered in Round 03 and never
loaded. Their training permissions are recorded in
`fidelqubee.governance.registry` and matter for a future load, not for this
count. `opus_wikimedia` is the one worth watching — 748 pairs, CC-BY-SA,
training PERMITTED — and the last section of this document explains why it was
left out.

## Three refusal reasons, recorded separately

Collapsing them would make lifting one look like clearance.

**`PERMISSION_UNRESOLVED`.** No statement addresses model training. The honest
state for nine datasets, and the one a permission request could change.

**`RESERVED_BENCHMARK`.** FLORES-200 is CC-BY-SA and **its licence permits
training.** The block is this project's own reservation policy: a benchmark
trained on is not a benchmark. Recording this as a licence restriction would
misattribute a methodological decision to Meta.

**`HELD_OUT_SPLIT`.** Validation and test records from an otherwise authorized
dataset. A permission grant would not unblock them either.

A record can carry more than one reason, and `_refusals_for` collects all of them
rather than returning the first.

## What the gate actually prevents

`assert_authorized(sentences, manifest, purpose=...)` runs before any artifact is
written, and raises `UnauthorizedTrainingDataError` naming the count, the
manifest's content hash and the purpose. Verified by mutation:

- a single unauthorized sentence added to 8 authorized ones: **caught**
- a single FLORES-200 sentence added to 8 authorized ones: **caught**

**Both mutations are caught by the same gate for the same reason — the sentence
is not in the manifest — so they are not two independent protections.** Benchmark
exclusion is a property of how the manifest is built, not a separate check at
write time. That is adequate while the manifest is the only route to training
text, and it would not be adequate if a second route existed.

## What stays blocked

**The governance failure on 11,251 pairs is not lifted, weakened, or converted
into a passing gate.** Round 03's `assert_training_rights` still fails, with the
same count and the same reasons. Round 04 added a narrower gate beside it; it did
not widen the existing one.

**Human validation remains at zero.** 360 annotation worksheet rows exist, 0 have
been reviewed, 0 reviewers are recruited. Five of the twenty linguistic
requirements are undecidable without a native speaker and are labelled
`NATIVE_SPEAKER_REQUIRED`. No Round 04 measurement substitutes for that, and the
round's classification reflects it.

**`opus_wikimedia`'s 748 licence-clean pairs were deliberately not admitted.**
Its training permission is PERMITTED under CC-BY-SA, so admitting them would have
nearly doubled the authorized corpus. They were registered in Round 03 and never
loaded, so they have not been through the LID, deduplication and quality checks
every corpus record passed, and they are Wikipedia-derived like FLORES-200, which
carries an unmeasured benchmark-contamination risk. Admitting unvetted records to
make a number look better is the specific thing this gate exists to prevent.
Measuring that overlap and then admitting them is a Round 05 opportunity, with
the quality pipeline run first.

## Synthetic fixtures

Where a test needs a manifest, it builds one in memory with strings that are
**not translations of each other** and are labelled as fixtures in the helper's
docstring. No synthetic text is admitted to the corpus, to any manifest built
from the corpus, or to any measurement. No fabricated translation appears
anywhere in Round 04.
