# Corpus versioning

```bash
uv run python pipeline/02_clean/build_release.py            # builds the candidate
uv run python pipeline/02_clean/build_release.py --verify   # rebuilds and compares hashes
```

A release answers one question later: given this identifier, which exact
sentences, produced by which exact transformations, from which exact source
bytes?

## 1. The current candidate

**`fidelqubee-corpus-v1-rc1`**

| | |
|---|---|
| content hash | `dde7e1df3c4704053fa1dbf5653a82b7e85b5c712c9dd7707675451c2f546ef7` |
| records | 14,236 (10,932 train, 2,735 test, 569 validation) |
| source files | 12, each identified by SHA-256 |
| licences | 2,985 CC0-1.0, 11,251 none |
| schema version | 1 |
| published | **no** |

Manifest: [`../releases/fidelqubee-corpus-v1-rc1.json`](../releases/fidelqubee-corpus-v1-rc1.json).

## 2. The manifest is tracked; the corpus is not

Several sources carry no redistribution permission
([`ethics-and-licensing.md`](ethics-and-licensing.md)), so shipping the
sentences is not ours to do. The manifest identifies the data without containing
it: source checksums, configuration, counts, content hashes, open limitations. A
test asserts it holds **no Ethiopic character**, so the separation is enforced
rather than intended.

The corpus data is written to `data/releases/<id>/`, which `.gitignore` excludes.
Someone who obtains the sources under their own licences can rebuild and compare
hashes. That is what reproducible means here, and it is the only form of
reproducible that is available without redistributing restricted text.

## 3. What is recorded

Everything that determines the content, copied into the manifest explicitly even
where it duplicates a module constant. A release whose settings live in module
defaults cannot be rebuilt from its manifest.

- **Sources**: dataset id, canonical URL, version or revision, acquisition
  timestamp, file path, SHA-256, byte count, licence id, redistributable flag.
- **Normalization**: profile name, every rule name per language in order, the
  lossy steps, `reversible: false`, `raw_text_preserved: true`.
- **Language identification**: detector, `human_verified_labels: false`.
- **Alignment**: IBM Model 1 both directions, 8 iterations, min_count 2, fitted
  on the 10,932 training pairs only, and its role recorded as a ranking signal
  rather than verified equivalence.
- **Splits**: unit `doc_id`, method `SHA-256(seed, group)`, ratios 90/5/5, the
  seed string, and the sets reserved by construction.
- **Seeds**: split, annotation sampling, negative controls, embedding
  initialization.
- **Counts**: records by split, dataset, domain, licence, alignment method, and
  distinct `doc_id`.
- **Quality flags**: every flag with its count.
- **Human validation status**, carried verbatim from the annotation programme.
- **Known limitations**, each with its measurement.

## 4. Two content hashes

The **order-independent** hash hashes each record's canonical JSON, sorts those
digests, and hashes the sorted list. Two releases differing only in write order
are the same release, and hashing the concatenated file would have reported them
as different.

The **ordered** hash is reported beside it. When two builds agree on the first
and differ on the second, the difference is write order alone, which is worth
being able to state rather than having to investigate.

Verified both directions: a rebuild matches, and a release with one record added
fails the check. A verifier that has never failed is not a verifier.

## 5. Immutability is enforced, not promised

`write()` refuses an existing directory and exits 1, telling the caller to use
the next candidate identifier.

This matters because of §7. A candidate that can be rebuilt in place makes every
recorded defect unverifiable: nobody can tell whether `rc1` still has it. An
identifier is never reused, and a fix always arrives under a new one.

### 5.1 Content is immutable; the limitation register is append-only

The two are deliberately different. The **content** is pinned by the content
hash and never changes under an identifier. The **limitation register** has to
accept a defect discovered later, or it stops being an account of what is known
and becomes an account of what was known first.

This happened during Round 03. `rc1` was first written with six limitations and
omitted the licensing blocker, which is the most serious one. The register was
appended to and the manifest rewritten; the content hash was
`dde7e1df3c4704053fa1dbf5653a82b7e85b5c712c9dd7707675451c2f546ef7` before and
after, which is how a reader can tell that nothing about the corpus moved. A
change that alters the content hash is a new release; a change that does not is
a correction to the record.

## 6. Provenance checksums, fixed

Round 02 wrote `provenance.file_checksum` as an empty string on **all 14,236
records**. The acquisition manifest held the SHA-256 of every file and the loader
never copied it across, so provenance named a file without identifying its bytes,
which is the one thing provenance is for.

Now complete, with the two kinds of evidence counted apart because they are
different strengths:

| match | records | basis |
|---|---|---|
| exact file | 11,251 | the record names the file it was read from |
| source archive | 2,985 | the record names a directory unpacked from a single 15.2 MB zip |
| still empty | **0** | |

The archive fallback applies only when a dataset has exactly one source file.
With two it would be a guess, and a test holds that line.

## 7. Open limitations carried by rc1

A candidate earns the name by carrying these rather than by having none. Each
keeps its number so a later candidate can be compared against it.

| id | severity | measured |
|---|---|---|
| human-validation-absent | blocking for any quality claim | 0 of 360 worksheet rows reviewed, 0 reviewers recruited |
| licensing-decision-pending | blocking for publication | 11,251 pairs (79%) rest on a research exception, not a licence |
| train-test-domain-mismatch | high | train 92.51%, validation 99.47%, test 20.91% religious |
| non-religious-data-ceiling | high for generalization | 819 trainable pairs |
| dialect-coverage-unknown | medium | 0 of 14,236 records labelled |
| adjacent-sentence-exposure | low | 6 adjacent pairs straddle the train boundary |
| pretraining-contamination-inherited | unresolvable | not quantifiable from here |

## 8. What rc1 deliberately does not do

Phase I's `conservative_group_ids` would fix the six adjacent-sentence
exposures. It is implemented, measured, and **not applied**, because applying it
moves records between splits and would invalidate every Phase D, E, F and H
measurement taken on these splits. It belongs to the next candidate, measured
afresh, and the manifest says so rather than leaving the omission to be noticed.

Nothing is published or distributed. No model release exists.
