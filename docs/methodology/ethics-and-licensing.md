# Ethics and licensing

## 1. Licences — verified

### Models

| Model | Licence | Consequence |
|---|---|---|
| NLLB-200 (all variants) | **CC-BY-NC-4.0** | **Non-commercial.** Academic research is fine; any derivative inherits the restriction |
| mBART-50 | MIT | Permissive |
| M2M-100 418M | MIT | Permissive |
| mT5 | Apache-2.0 | Permissive |
| MMS-TTS voices `facebook/mms-tts-amh`, `facebook/mms-tts-orm` | **CC-BY-NC-4.0** | Non-commercial, like NLLB. Used only to read a translation aloud in the local web page; nothing is trained on them |
| MMS-1B-all speech recognizer `facebook/mms-1b-all`, adapters `amh` and `orm` | **CC-BY-NC-4.0** | Non-commercial, like NLLB. Used only to turn speech into text in the local web page; a recording is deleted five minutes after it is made |
| `uroman` romanizer (software) | MIT-style, with an attribution condition | Free to use. Any publication of a project that uses it must acknowledge it, in the words below |

**uroman acknowledgement.** The web page's Amharic voice was trained on romanized
text, so the page romanizes Amharic with uroman before reading it aloud. Its
licence asks every publication to say: *"This project uses the universal
romanizer software 'uroman' written by Ulf Hermjakob, USC Information Sciences
Institute (2015-2020)."* Cite: Ulf Hermjakob, Jonathan May, and Kevin Knight.
2018. Out-of-the-box universal romanization tool uroman. In *Proceedings of ACL
2018, System Demonstrations*.

**The primary model is non-commercial.** This is a real constraint, not a
footnote: any model we fine-tune from NLLB-200 inherits CC-BY-NC-4.0. The
project cannot produce a commercially usable translation system from this
checkpoint, and must say so wherever results are published. It is acceptable for
a university research project, which is what this is.

Noted for completeness: our MIT-licensed comparison model, mBART-50, does not
list either language, so the permissively licensed option is the one that needs
the work. Round 03 measured how much, and it is less than this sentence
originally implied: mBART-50's subword vocabulary already represents both
scripts, producing 4 unknown tokens in 503,588 on Amharic and none at all on
Afaan Oromoo. What it lacks is the language tokens, which is an embedding-table
change. What it also lacks, and no adaptation fixes, is any pretraining in
either language. See
[`../research/model-landscape.md`](../research/model-landscape.md) and
[`../rounds/ROUND_03_REPORT.md`](../rounds/ROUND_03_REPORT.md) §10.

### Datasets

| Dataset | Licence | Status |
|---|---|---|
| TICO-19 | **CC0** | Verified on tico-19.github.io: "All content is made publicly available through a Creative Commons CC0 license" |
| FLORES-200 | **CC-BY-SA-4.0** | Verified in the official README. **Share-alike**: derivatives of FLORES-200 content carry the licence |
| `Muennighoff/flores200` mirror | CC-BY-SA-4.0 | Ungated |
| `Henocke/afaan_oromo_english_parallel` | CC-BY-NC-4.0 | Non-commercial; 87 rows, not useful |
| **OPUS-NLLB mined bitext** | **Not declared** | **Unresolved.** Must be established before any redistribution |
| `michsethowusu/amharic-oromo_sentence-pairs` | **Not declared** | Cannot be redistributed |
| `Walelign/EthioMT` | Not declared | Not usable anyway — no Afaan Oromoo |
| EthioMT (paper corpus) | **Unknown** | Round 02 verification task |

**Operating rule:** an undeclared licence is treated as "no redistribution
rights", not as "public domain". We may use such data for research; we may not
rebundle it. This is why the registry stores identifiers and checksums instead
of corpora.

### Round 03: resolved per source, and the gate fails

```bash
uv run python src/research/audit_licensing.py   # artifacts/round03/licensing-inventory.json
```

Each source was resolved against its **underlying rights holder**, not its
distributor, across six separate rights: academic research, commercial use,
dataset redistribution, derived-dataset redistribution, model-weight
publication, attribution. Permissions intersect down the chain and the most
restrictive wins, with `unknown` outranking `conditional`. **Availability
through an aggregator is never a permission**: OPUS repackaging grants no
rights, so every OPUS corpus resolves against its own upstream.

| source | research use | quarantined | why |
|---|---|---|---|
| tico19 | **permitted** | no | CC0 |
| flores200 | **permitted** | no | CC-BY-SA-4.0 |
| opus_wikimedia | **permitted** | no | upstream licence readable |
| aau_jw_bible | **unknown** | **yes** | rights holder is Watch Tower, not AAU |
| aau_jw_daily | **unknown** | **yes** | same |
| opus_nllb | unknown | yes | web-mined; per-sentence copyright unestablishable |
| opus_multiccaligned | unknown | yes | same |
| opus_xlent | unknown | yes | same, and the units are entity pairs, not sentences |
| opus_ubuntu | unknown | yes | the licensing wiki page returned HTTP 404 on 2026-12-07 |
| jeremaion_mt | unknown | yes | machine-translated, double-pivoted through English |
| ethiomt | unknown | yes | not released; no direct am-om subset |
| yeswa_stories | unknown | yes | access blocked, licence unread |

**The governance gate does not pass.** Two datasets sit in a usable split
without a resolved research permission: `aau_jw_bible` (7,834 pairs) and
`aau_jw_daily` (3,417 pairs), together **11,251 pairs, 79.03% of the corpus and
92.51% of the training split**.

The reasoning, stated exactly: the AAU repository asks that users of the corpora
cite the papers for research and educational use, carries no LICENSE file, and
the GitHub API reports its licence as `null`. AAU compiled the corpora and is
not the rights holder of the underlying Jehovah's Witnesses publications, so it
cannot grant permissions over them. The jw.org Terms of Use grant personal,
non-commercial use to an individual reader and do not mention research or
redistribution.

So local research use of 79% of this corpus rests on a **text-and-data-mining or
research exception**, not on a licence. That may well be a sound basis in the
relevant jurisdiction and it is not ours to assert. Two decisions are recorded
as `pending` for the owner, with the question written out in full, in
`artifacts/round03/licensing-inventory.json`. The same source's
`model_weight_publication` right is also pending.

This is now carried with the corpus as the `licensing-decision-pending`
limitation at blocking-for-publication severity:
[`../releases/fidelqubee-corpus-v1-rc1.json`](../releases/fidelqubee-corpus-v1-rc1.json).

Consequences already in force: nothing is published, no dataset is distributed,
the corpus text stays out of git, and the release manifest ships checksums
rather than sentences ([`corpus-versioning.md`](corpus-versioning.md) §2).

`facebook/flores` is **gated** (`gated: auto`, 401 without a token). Access
terms must be accepted individually; we cannot accept them on anyone's behalf
or redistribute the data to bypass the gate.

## 2. Repository policy

Enforced by `.gitignore` and by a CI job, not by convention:

- No corpora, except the TICO-19 (CC0) and OPUS Wikimedia (CC-BY-SA-4.0) source
  archives listed in [`data/raw/README.md`](../../data/raw/README.md).
- No model checkpoints, tokenizer binaries, or adapters.
- No API keys or Hugging Face tokens. `.env` is ignored; [`environment-variables.md`](../environment-variables.md)
  holds placeholders only.
- No AI coding-agent instruction files, configurations, transcripts, prompts or
  session histories.

CI fails if any appear in `git ls-files`. Each gate was verified to fire against
a scratch repository that deliberately tracked such files.

**Repository licence: not yet chosen.** The brief requires owner approval before
finalizing it, so `pyproject.toml` declares no licence and the code is
all-rights-reserved until the owner decides. A recommendation, for the owner to
accept or reject: **CC-BY-NC-4.0 for any released model** (forced by NLLB's
licence) and a permissive licence such as **MIT or Apache-2.0 for the code**,
which is ours and carries no inherited restriction. **No licence file has been
added.**

## 3. Data ethics — a measured problem, not a disclaimer

**[SOURCED]** Nigatu et al. (2025, [arXiv:2511.03880](https://arxiv.org/abs/2511.03880))
audited MT datasets for **exactly our languages** — Afaan Oromoo, Amharic and
Tigrinya — and found:

- training data heavily **political and religious** in domain, while benchmarks
  focus on **news, health and sports**;
- a large skew toward the **male gender** in person names, grammatical gender of
  verbs, and stereotyped depictions;
- **harmful and toxic depictions of women**, most prominent in the language with
  the **most** data.

Their conclusion — quantity does not guarantee quality — is the governing
principle for our data work.

**[VERIFIED]** We observed the religious-domain skew independently, before
reading that paper: the highest-scoring rows of the OPUS-NLLB am–om corpus are
Qur'anic and Biblical text, and two of the three top rows had a
**wrong-language** target. See
[`../research/dataset-registry.md`](../research/dataset-registry.md) §3.

Required actions, in the pipeline rather than in a disclaimer:

1. **Report domain composition** of the final training set. An aggregate score
   over a religious-domain training set evaluated on Wikipedia text is
   misleading, so per-domain results are reported separately.
2. **Audit for gendered and toxic content** before training, following Nigatu
   et al.'s dimensions, and record what was found and what was removed.
3. **Mandatory language identification** on both sides of every mined pair.
4. **Native-speaker spot-check** of a random sample before mined data is
   trusted.
5. **Do not treat filtering as neutral.** Removing religious text changes what
   the model can translate; that is a documented trade-off, not a cleanup.

## 4. Representation and the dialect question

`gaz_Latn` is **West Central Oromo**, one variety. Building a system on it and
calling it "Afaan Oromoo translation" overclaims: speakers of other varieties
may receive worse output. There is exactly one Oromo code in NLLB-200, so we
have no alternative — but the limitation is ours to disclose, and it is recorded
in [`../research/linguistic-analysis.md`](../research/linguistic-analysis.md)
§2.6 pending native-speaker review.

Amharic homophone folding erases a real orthographic distinction. It is
justified by Belay et al. (2022) and can be switched off by flag before a run
(the **setting** is reversible; the **transformation applied to text is not**,
because the mapping is many-to-one), but a user whose spelling convention is
folded away is having their orthography normalized to someone else's. This is
why folding is a tested experiment with an off switch rather than a hardcoded
assumption.

Round 03 measured the cost instead of reasoning about it. Folding changes 8,892
of 14,236 Amharic sentences (62.46%) and removes 429 vocabulary types, and
causes **zero collisions**: no two distinct corpus sentences become the same
string, and no two distinct pairs become the same training example. The
`expanded` profile, which additionally folds the ኸ series and lowercases Afaan
Oromoo, costs 2,535 Oromo types and produces the first collision, so it is
measured and not adopted. See
[`normalization-study.md`](normalization-study.md).

## 5. Scraping

Round 03 performed a bounded discovery pass. 107 requests across 4 sites, every
one logged, robots.txt read first and **failed closed**: ENA, waltainfo and
press.et refuse our agent, so nothing was fetched from them. Rate limiter floor
2 seconds. Results in `artifacts/round03/discovery-report-full.json` and
[`../rounds/ROUND_03_REPORT.md`](../rounds/ROUND_03_REPORT.md) §4.

Rule 4 below was the governing constraint and it held: everything discovered is
**monolingual**, and no co-published article pair was treated as parallel. Zero
sentences entered the corpus from scraping. The acquisition demonstration
recorded `data_kind: monolingual`, `is_parallel: false`,
`enters_parallel_corpus: false` and left rights unresolved.

The original rules, which still govern any future pass:

1. Read `robots.txt` and the site's terms of use; respect both.
2. Rate-limit and identify the client generically. **No personal contact details
   in a User-Agent.**
3. Record source URL, retrieval date and licence per document.
4. **Do not assume independently published Amharic and Afaan Oromoo articles on
   the same site are translations of each other.** A bilingual outlet frequently
   publishes different content per language. Alignment must be verified, not
   inferred from co-publication. Treating co-published articles as parallel is
   the most likely way to poison this corpus.
5. Prefer sources with an explicit licence. Where none exists, collect for
   research use only and do not redistribute.

## 6. Claims and intellectual honesty

The standards this project is held to, restated as commitments:

- No invented citation, dataset size, score or paper finding. Every number in
  `docs/` carries the command or URL that produced it.
- Measured and estimated values are labelled differently, always.
- Verified linguistic facts and native-speaker hypotheses are labelled
  differently, always.
- A null or negative result is reported. "Fine-tuning did not help" and
  "mBART-50 adaptation was not feasible" are findings.
- Limitations are reported alongside results, not in a trailing section.
- Absence of evidence is not evidence of absence. **Round 01 broke this rule and
  it is the clearest instance of the failure mode this document exists to
  prevent.** Having searched arXiv and the ACL Anthology, and having explicitly
  recorded that Ethiopian university repositories were *not* searched, Round 01
  still reported "no published direct Amharic↔Afaan Oromoo score" as a finding.
  Prior direct results exist, including a published NLLB baseline on this exact
  pair. See [`../research/literature-review.md`](../research/literature-review.md)
  §11 and [`../rounds/ROUND_01_REMEDIATION.md`](../rounds/ROUND_01_REMEDIATION.md).
  **An unsearched source is a limitation, never a result.**

## 7. Round 05: the checkpoint is now on disk, which changes what is at stake

Until this round the CC-BY-NC-4.0 constraint in §1 was prospective. The weights
are now acquired, every number this project reports was produced by them, and the
constraint is operative.

### The acquired artifact

| | |
|---|---|
| Model | `facebook/nllb-200-distilled-600M` |
| Revision | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |
| License | CC-BY-NC-4.0, as §1 recorded |
| Weight file | `pytorch_model.bin`, 2,460,457,927 bytes |
| sha256 | `c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42` |
| Files verified against the publisher's digests | 7 of 7 |

The weights live in the Hugging Face cache, outside this repository. Nothing in
`.gitignore`'s coverage of `data/` and `artifacts/` was relaxed, and no
checkpoint, tokenizer binary or corpus is committed or published. Verified: the
only new tracked files this round are source, tests and documentation.

Two claims this round therefore does **not** make, restating §6 against concrete
results rather than against hypothetical ones:

- **Not commercially usable.** Every BLEU and chrF++ figure in
  [baseline-results.md](../research/baseline-results.md) came from a
  non-commercially-licensed model. A paid product on these weights is not
  possible without changing checkpoints.
- **Not certified translation.** NLLB-200 is a research artifact and its own
  model card advises against consequential-domain deployment without domain
  evaluation. A chrF++ number is not a safety argument.

Attribution to the NLLB team accompanies the model identifier, revision and
license wherever a result derived from it appears.

### Governance: the licensing blocker did not move

| Reason | Records |
|---|---|
| `training_permission_unresolved` | **11,251** |
| `reserved_benchmark` | 2,009 |
| Authorized training pairs after Round 05 | **1,034** (from 819) |
| Authorized sentence sides | **2,068** (from 1,638) |
| Project threshold for custom vocabulary work | 10,000 sides |

Round 05 grew the authorized corpus by vetting a separately licensed source, not
by resolving the 11,251 refusals. `src/04_train/build_training_manifest.py` still
exits 1 because `sufficient_for_custom_vocabulary` is still false, and the gate
was not weakened to let the new records through -- they passed it.

The OPUS `wikimedia` corpus was checked against the §1 criteria before admission:
canonical source and revision, license, model-training permission, attribution
requirement and original data provenance. 219 of 748 records were accepted; 527
were quarantined rather than discarded and 2 excluded.

### Benchmark integrity, measured rather than assumed

| Check | Result |
|---|---|
| Exact overlap with FLORES-200 dev or devtest | 0 |
| Near-duplicate Jaccard against either split (threshold 0.60) | 0; highest observed 0.1013 |
| Single-sided overlap | 0 |
| Cross-source pair duplicates | 0 |
| Reverse-direction leakage | 0 |

Shared Wikimedia provenance was treated as evidence of neither contamination nor
independence. FLORES-200 draws on Wikinews, Wikijunior and Wikivoyage; this
corpus on Wikipedia article text via Content Translation. That is an argument;
the measurements above are the demonstration.

### Human evaluation: still zero, and still load-bearing

0 of 360 prepared worksheet rows are complete, and the project has no bilingual
reviewers. The consequence for this round specifically:

**No output of the model is described as a correct translation anywhere.**
`src/05_eval/smoke_translate.py` reports only mechanical string properties and says
so inside its own output payload. The English glosses on its probe sentences are
labelled author-supplied and not native-speaker validated: they record what a
probe was *meant* to express, which is a different claim from what it does
express. `src/05_eval/error_inventory.py` keeps a `human_confirmed` evidence class
that is empty by construction, and reports the categories needing a reviewer as
unmeasured rather than as zero.

This is the §4 dialect caution in operational form: the model's Afaan Oromoo
output cannot be assessed for dialect appropriateness without a speaker, so it
is not assessed, rather than assessed by someone unqualified to.

### No personal data

No personal data is collected, stored or processed. The worksheets record
judgements about sentences and carry an opaque positional assignment id and no
reviewer identity.

## Round 06 addendum: training, adapters and remote compute

Round 06 trains a model for the first time, which raises three licensing
questions the earlier rounds did not have to answer.

### The base checkpoint's licence propagates to the adapter

`facebook/nllb-200-distilled-600M` is **CC-BY-NC-4.0**. A LoRA adapter is
meaningless without those weights: it is a 4.7 MB delta that only means anything
applied to that checkpoint. So the adapter inherits the non-commercial term, and
`fidelqubee-adapter.json` records the licence and the restriction in the
artifact itself rather than leaving it to a reader to infer.

**Nothing in this round publishes weights, adapters or derived datasets.** The
adapter card states that publication needs the owner's approval and a licence
review, and the remote package's README repeats it. No model, adapter or dataset
was pushed to any hub, and no public repository, notebook output or storage
bucket received any of it.

### Which data may be trained on, and which may leave the machine

These are two different permissions and Round 06 treats them separately.

`UsageRight.MODEL_TRAINING` gates entry to the training set. Measured over the
registry: permitted for `tico19`, `opus_wikimedia` and `flores200`; **unknown**
for nine datasets; the two `aau_jw_*` sources are prohibited for
redistribution. Only `tico19` and `opus_wikimedia` carry permitted training
rights and survive into the manifest, which is why 11,251 of 14,455 records are
refused with `training_permission_unresolved`. An unresolved licence is not
permission.

`UsageRight.DATASET_REDISTRIBUTION` gates transfer to a remote service, and
`src/06_export/export_remote_package.py` checks it before writing a single example out
of the repository. Measured: `permitted` for `tico19` (CC0-1.0),
`conditional` for `opus_wikimedia` (CC-BY-SA-4.0, and GFDL upstream),
`unknown` or `prohibited` for everything else. The transferable set is
`{permitted, conditional}` and a test asserts that `unknown` and `prohibited`
are both outside it, using the registry's real cases so the gate has something
to refuse.

The rule itself is `fidelqubee.governance.transfer` rather than a branch inside
that script, because for one round it was the latter and nothing could reach it:
the script cannot be imported without the training stack, so the only test over
the rule pinned a constant and never produced a refusal.
`tests/test_r06_chala.py` now drives the export's refusal end to end against a
corpus of records whose redistribution is prohibited, and a dataset missing from
the registry resolves `unknown` and is refused rather than raising `KeyError`.

### The remote GPU question, answered rather than assumed

The brief requires verifying that selected data may be transferred to and
processed by a remote service before remote execution. The answer for this
corpus is **conditionally yes, to a private session only**.

`opus_wikimedia`'s CC-BY-SA-4.0 carries attribution and share-alike
obligations. Uploading the examples as a public Kaggle dataset, a public
notebook output, a repository or public storage is redistribution, and a bare
JSONL upload would not discharge those obligations. Uploading them into a
private notebook session, used and discarded, is processing rather than
publication.

So the package's README states, in the file that travels with the data:

> **Upload these files to a private notebook session only.** Do not publish
> `round06-examples.jsonl` as a public Kaggle dataset, a public notebook output,
> a repository or public storage.

The package was generated (`artifacts/round06/remote-package`, 2,068 examples,
train hash `a2cabdad9083da13`, development hash `04ae4ee05466c0e5`) and **was not
uploaded anywhere**. Running it is the owner's decision, and the licensing
position above is what that decision rests on.

### No paid compute

No GPU time, storage or service was purchased. The remote path targets free
Kaggle and Colab tiers, and `src/06_export/remote_train.py` refuses to run on a device
with less than 7 GiB of VRAM rather than silently falling back to something that
would have to be paid for.

### mBART-50 was not downloaded

The assignment names mBART-50 and Round 06 assessed it from the Hub's file
metadata and from `config.json` instantiated on the `meta` device: 2.282 GiB of
weights, 56.6 minutes of download on this connection, 610,879,488 parameters.
No weights were fetched, so no licence question arises for this round, and
`docs/research/mbart-adaptation-results.md` records the blocker with the numbers
behind it rather than an assertion that it was infeasible.
