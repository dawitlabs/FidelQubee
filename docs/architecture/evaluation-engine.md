# Evaluation engine

How a benchmark run survives interruption, and why a prediction is never matched
to a reference by position.

Code: `src/fidelqubee/evaluation/runner.py`, `metrics.py`, `baselines.py`.
Tests: `tests/test_evaluation.py` (27 tests).

## Identifiers, not positions

Every example gets `f"{pair_id}:{direction}"`. Predictions are stored keyed on
that identifier and `align()` reassembles hypotheses in the benchmark's own
order by lookup. Nothing anywhere zips two lists and hopes.

This matters because every realistic failure breaks positional alignment while
leaving both lists the same shape: a resumed run writes its predictions in a
different order, a batch is retried, one example raises and is skipped. The
symptom of broken alignment is not a crash. It is a believable score. The
`shuffled_reference` control exists to put a number on exactly that failure, and
that number is **chrF++ 16.4 for `amh_Ethi->gaz_Latn` and 5.7 for
`gaz_Latn->amh_Ethi`** (see below). There is no single floor; it depends on the
reference language.

`align()` raises on a missing prediction rather than scoring what remains,
because dropping unanswered examples raises the score of the rest. It also
raises on a prediction whose identifier is not in the benchmark, since such a
prediction was produced against different references.

## Partial runs

`RunReport.complete` is `predicted == expected`, and `describe()` emits
`status: "complete"` or `status: "PARTIAL"`. The CLI returns exit 1 for a
partial run and prints the two counts to stderr.

A partial run can still be scored, but only as its own thing: `subset()` returns
a new `Benchmark` named `<name>-subset` with its own recomputed content hash and
its own example count. There is no code path that scores 400 predictions and
labels the result with the 1,012-sentence split's name.

## Checkpointing and resume

Each batch appends to a JSONL file by rewriting it through `tempfile.mkstemp`,
`fsync` and `Path.replace`. Appending in place is cheaper and leaves a
half-written line when interrupted; the files are a few thousand short JSON
objects, so correctness is worth the rewrite.

`existing_predictions()` drops an unparseable final line and keeps the rest, so
a kill mid-write costs at most one example rather than the whole run.

Resume skips the identifiers already answered. **Skipping is driven by what has
been answered, never by what is hard**, which is what prevents "resume" from
becoming a way to drop difficult examples.

`configuration_hash()` covers the model id, revision, generation settings,
preparation, benchmark content hash and direction. A resume whose existing
records carry a different hash raises: mixing two configurations' output into one
score would report two systems as one. The CLI additionally writes each
configuration to its own path (`{split}.{src}-{tgt}.{prep}.beam{n}.jsonl`), so
the collision mostly cannot arise.

## Content addressing

`Benchmark.content_sha256` hashes every example's identifier, source and
reference in sorted order. It is invariant to file ordering and sensitive to any
edit of any sentence, so a score can be tied to the exact references it was
computed against. A `limit` produces a different hash, which is how a 50-sentence
development subset cannot be mistaken for a 997-sentence split.

## Official splits stay official

FLORES-200 ships 997 `dev` and 1,012 `devtest` sentences. In this repository's
benchmark file every row's project `split` field reads `test`, because all 2,009
are reserved from training. Keying an index on that field collapses the two
official splits into one.

`official_split()` therefore reads `doc_id` (`flores200:dev`, `flores200:devtest`)
and falls back to `source_record_id`. The two loaded benchmarks have
non-overlapping identifier sets and different content hashes, asserted by test.

`devtest` is read by exactly one script, the final benchmark run.
`scripts/research/decoding_experiments.py` hard-codes `dev` and records
`devtest_was_read: false`.

## Metrics

| Metric | Signature fragment | Why it is here |
|---|---|---|
| BLEU | `tok:13a\|smooth:exp\|eff:no` | the number everyone quotes |
| chrF++ | `nc:6\|nw:2` | the primary metric for these languages |
| chrF | `nc:6\|nw:0` | reported so the `nw` difference is visible, not asserted |
| spBLEU | `tok:flores200` | FLORES's own methodology, kept separate from BLEU |

Four properties, each enforced in code:

**Corpus-level means corpus-level.** No function returns a sentence-level BLEU.
`bootstrap()` resamples sentence *indices* and recomputes the corpus statistic
from pooled counts on each resample; resampling sentence scores would be cheaper
and would answer a different question.

**Signatures are read after scoring.** SacreBLEU's `get_signature()` raises
`ValueError: Number of references unknown` until a metric has seen data, because
the reference count is part of the signature. Every signature recorded here
therefore provably describes a computation that ran.

**chrF++ is not chrF.** Both are computed. A result labelled chrF++ whose
signature says `nw:0` is chrF, and having both in the output makes that visible.

**spBLEU is absent rather than substituted.** If the FLORES-200 tokenizer cannot
be loaded, the metric is missing from the result. A `tok:13a` number presented as
spBLEU is a wrong number.

## The controls, measured

On 200 FLORES-200 dev examples, **both directions**, because the controls are
direction-dependent:

| control | amh→gaz BLEU | amh→gaz chrF++ | gaz→amh BLEU | gaz→amh chrF++ |
|---|---|---|---|---|
| `reference` | 100.000 | 100.000 | 100.000 | 100.000 |
| `source_copy` | 0.347 | 0.871 | 0.348 | 1.182 |
| `shuffled_reference` | 0.103 | **16.389** | 0.052 | **5.665** |
| `empty` | 0.000 | 0.000 | 0.000 | 0.000 |

Commands: `pipeline/07_app/fq.py score --split dev --limit 200 --controls`, or
`pipeline/05_eval/run_baseline.py`, which runs both directions.

What each row establishes:

- `reference` at exactly 100 proves the scoring path is lossless end to end. A
  value below 100 would mean text is being mangled before comparison.
- `source_copy` near zero proves the two sides of the benchmark really are in
  different scripts. A high value here would indict the benchmark, not the
  system.
- `shuffled_reference` is the one to remember, and **it is not one number.**
  Completely wrong sentences in the correct language score **chrF++ 16.389**
  against Oromo references and **5.665** against Amharic ones. A baseline near
  its own direction's figure is indistinguishable from random pairing.

  **The factor of three is why the controls must be run per direction.** chrF++
  counts character n-grams, and Ge'ez syllabary characters are far more
  distinctive than Latin letters, so two random Amharic sentences share far
  fewer n-grams than two random Oromo ones. A single floor measured on one
  direction and applied to both would make the two directions look comparable
  when they are not, and would make the reverse direction look three times worse
  than it is.

  This was not anticipated when the engine was designed; `control_scores()` took
  a single direction until the measurement showed why it could not.
- `empty` at 0 proves no phantom credit for producing nothing.

## Not built, deliberately

Phase M permits a corpus-internal IBM Model 1 lexical diagnostic, and the
infrastructure for it exists in `fidelqubee.corpus`. It is not built: the
authorized training corpus is 1,034 pairs, and a word-translation table
estimated from 1,034 sentence pairs produces output whose score measures the
corpus size rather than the method. The omission is recorded in
`baselines.py`'s module docstring rather than left silent.
