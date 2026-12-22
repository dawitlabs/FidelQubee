# Dataset registry

Candidate corpora for direct Amharic–Afaan Oromoo translation. Every sentence
count here was **read from an API**, never estimated or recalled. Commands are
in [`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md).

**No corpus is committed to this repository.** This file is the registry; the
data lives outside version control. See
[`../methodology/ethics-and-licensing.md`](../methodology/ethics-and-licensing.md).

---

## 1. Headline finding

**Direct Amharic–Afaan Oromoo parallel data is scarce, and most of what is
available through OPUS is machine-mined rather than human-translated.**

> **Round 02 correction to the scope of this section.** The table below is the
> complete **OPUS** inventory. Round 01 presented it as the complete *public*
> inventory, which it is not: it omits the **AAU corpus** (§2.8, 11,457 direct
> pairs reported, publicly downloadable from GitHub, not in OPUS) and
> **Yeswa-Stories** (§2.9, 1,300 human-translated pairs, access-blocked).
> Treat the figures below as *OPUS coverage*, never as the total that exists.

The OPUS API was queried for the `am`–`om` pair. This is the complete **OPUS**
inventory, with verified alignment counts:

| Corpus | Version | Alignment pairs | Size | Nature |
|---|---|---|---|---|
| **NLLB** | v1 | **109,805** | 5,593 KB | Machine-mined bitext |
| **tico-19** | 2020-10-28 | **3,071** | 394 KB | Human-translated |
| MultiCCAligned | v1.1 | 907 | 28 KB | Machine-mined |
| wikimedia | 20260327 | 748 | 154 KB | Mixed |
| XLEnt | v1.2 | 385 | 9 KB | Entity-level, not sentences |
| Ubuntu | v14.10 | (empty) | 5 KB | Localization strings |
| **Total** | | **114,916** | | |

For scale, the same API reports **am–en at 16,835,878** pairs and **om–en at
3,263,535**. Our pair has roughly **0.7%** of the data available for
Amharic–English.

**The honest position, restated after Round 02's corrections:** within OPUS, of
114,916 pairs only **3,071 are human-translated** (TICO-19), and about 95% of the
volume is a single mined corpus whose quality we inspected and found wanting
(§3). **Outside OPUS**, the AAU corpus (§2.8) reports a further **11,457** direct
pairs, which is roughly four times TICO-19, at the cost of being wholly
religious in domain and carrying no licence.

**What is not claimed here:** a total count of usable training pairs. That
depends on acquisition, language identification, deduplication and quality
filtering, all of which are measurements rather than estimates. See §4.

The scarcity itself remains the central constraint of the project, and it is
still why we adapt a pretrained multilingual model rather than train from
scratch, and why Koehn & Knowles's (2017) low-resource warnings apply. **The
correction changes the magnitude of the constraint, not its existence:** even on
the most favourable reading, this pair has well under 1% of the data available
for Amharic–English.

---

## 2. Registry

### 2.1 TICO-19 — highest-quality direct source

| Field | Value |
|---|---|
| Canonical source | https://tico-19.github.io/ |
| Paper | Anastasopoulos et al., [arXiv:2007.01788](https://arxiv.org/abs/2007.01788) |
| Language coverage | English into 36 languages, **including Amharic and Oromo** |
| Direct am–om pair | **Yes, via multi-parallel alignment** |
| Verified count | **3,071 sentences**, 30 documents, 69.7k words |
| Domain | COVID-19 public health |
| Licence | **CC0** — verified on the project page: "All content is made publicly available through a Creative Commons CC0 license" |
| Format | TSV and TMX; also OPUS-distributed |
| Accessibility | Open, no gating |
| Alignment quality | **High** — professional human translation |
| Contamination risk | Low, but must be deduplicated against FLORES-200 |
| Suitability | **Training and validation.** Small but trustworthy |

**Critical methodological caveat, verified from the project page.** TICO-19 is
"translated **from English** into 36 languages." The Amharic and Afaan Oromoo
sides are therefore each a translation of a common **English** source, not of
each other. The am–om pairs are **English-pivoted human translations**.

This is standard multi-parallel corpus construction and the pairs are
legitimately parallel. But it must be stated precisely, because the project
forbids English pivoting:

- **No conflict with the project rule.** That rule governs *translation time*:
  our model must map Amharic directly to Afaan Oromoo, with no English in the
  inference path. Verified present in the architecture via NLLB's
  `forced_bos_token_id`.
- **A real effect on the data.** Both sides inherit English phrasing and
  sentence structure ("translationese"). A model trained on it may translate
  English-shaped Amharic better than naturally-authored Amharic.
- **Consequence:** this is a limitation to disclose, and an argument for
  obtaining non-English-pivoted data where possible. The same caveat applies to
  FLORES-200.

### 2.2 FLORES-200 — evaluation benchmark

| Field | Value |
|---|---|
| Canonical source | https://github.com/facebookresearch/flores |
| Paper | NLLB Team et al., [arXiv:2207.04672](https://arxiv.org/abs/2207.04672) |
| Language coverage | **204 codes**, including `amh_Ethi` and `gaz_Latn` |
| Direct am–om pair | **Yes** — multi-parallel, so any pair of its languages aligns |
| Verified count | **3,001 sentences** total: **dev 997**, **devtest 1,012**, **hidden test 992** |
| Hidden test access | **We do not have it and do not claim it.** The 992-sentence `test` split's references are withheld by the maintainers |
| Domain | Wikipedia-derived (Wikinews, Wikijunior, Wikivoyage) |
| Licence | **CC-BY-SA-4.0** (official README, "Licenses" section) |
| Accessibility | `facebook/flores` is **gated** (`gated: auto`; the datasets-server returns **401 Unauthorized** without a token). `Muennighoff/flores200` is an ungated CC-BY-SA-4.0 mirror listing both `amh` and `gaz` |
| Alignment quality | **High** — professional translation with quality control |
| Contamination risk | **This is the contamination risk.** It is NLLB-200's own benchmark |
| Suitability | **Evaluation only. Never training.** |

**Three hard rules follow and are enforced in
[`../methodology/evaluation-protocol.md`](../methodology/evaluation-protocol.md):**

1. **FLORES-200 is never trained on.** Not dev, not devtest, and the hidden
   test split is not available to us in any case.
2. **Every training corpus is deduplicated against it** before use. OPUS-NLLB in
   particular is mined from web data that may contain Wikipedia text.
3. Because FLORES-200 is NLLB-200's benchmark, our baseline measurement is a
   *fine-tuning* comparison, not a claim about the model's general quality.

Note FLORES-200 is also English-pivoted multi-parallel (§2.1's caveat), and the
gating means `HF_TOKEN` is needed for the official repository.

### 2.3 OPUS-NLLB mined bitext — largest, and badly contaminated

| Field | Value |
|---|---|
| Canonical source | OPUS, corpus `NLLB` v1 — https://opus.nlpl.eu/ |
| Upstream | AllenAI/Meta NLLB bitext mining; `allenai/nllb` on the Hub |
| Verified count | **109,805 alignment pairs**; 651,635 Amharic tokens, 916,783 Oromo tokens |
| Domain | Web-crawled. **Observed: heavily religious** |
| Licence | **Not declared** on the Hub mirror |
| Alignment quality | **Low. See §3** |
| Contamination risk | High — web-mined, may contain Wikipedia |
| Suitability | **Training only, and only after aggressive filtering.** Not validation, never test |

### 2.4 `michsethowusu/amharic-oromo_sentence-pairs` — a repackaging, not a new corpus

| Field | Value |
|---|---|
| Source | Hugging Face Hub |
| Verified count | **109,805 rows** |
| Columns | `score`, `Amharic`, `Oromo` |
| Licence | **None declared** |
| Language metadata | **None declared** |
| Size | 16.1 MB |

**Verified provenance.** Its row count — 109,805 — is **exactly** the OPUS-NLLB
am–om alignment count. Combined with a `score` column holding descending values
around 1.24 (the signature of LASER-style bitext-mining margin scores), this
establishes that **it is a repackaging of OPUS-NLLB mined bitext, not an
independent corpus.**

This matters because it is the only Hub dataset whose name promises exactly what
the project needs, and its 109,805 rows could easily be mistaken for 109,805
human-translated sentence pairs. **It is not.** With no declared licence, it
also cannot be redistributed.

### 2.5 `Walelign/EthioMT` — **not** the EthioMT corpus

| Field | Value |
|---|---|
| Source | Hugging Face Hub, DOI `10.57967/hf/5356` |
| Columns | `No`, `English(Source)`, `Amharic (Human Translation Output)`, `Amharic (Google Translation Output)`, `Gender(M/F)`, `Profession` |
| Row count | datasets-server reports **0** for the size endpoint while first-rows returns data — metadata is inconsistent |
| Licence | None declared |
| Suitability | **Not usable.** No Afaan Oromoo at all |

**Name collision, verified by inspecting the columns.** This is an
English→Amharic **gender-bias evaluation** set contrasting human against Google
translations. It is **not** the EthioMT parallel corpus of Tonja et al. (2024,
[arXiv:2403.19365](https://arxiv.org/abs/2403.19365)). Recorded explicitly to
prevent the substitution.

### 2.6 EthioMT (the actual paper corpus) — **resolved: English-paired, no direct am–om**

| Field | Value |
|---|---|
| Paper | Tonja, Kolesnikova, Gelbukh, Kalita, 2024, [arXiv:2403.19365](https://arxiv.org/abs/2403.19365) |
| Claimed coverage | Parallel corpus for **15 Ethiopian languages**, plus a benchmark for 23 |
| Direct am–om pair | **UNVERIFIED** |
| Count | **UNKNOWN** — the abstract gives no per-pair counts |
| Licence | **UNKNOWN** |

**RESOLVED in Round 02: EthioMT contains no direct Amharic–Afaan Oromoo subset.**

Read from the paper's own statement of contributions: *"We create a new parallel
corpus for 15 Ethiopian languages **paired with English**."* Every pair in
EthioMT is X–English. The per-language sizes in the paper's Table 1 (Afaan Oromo
2.9M, Amharic 1.5M) are therefore **X–English pair counts, not am–om counts**.

| Field | Finding |
|---|---|
| Direct am–om pair | **No.** English-paired only |
| Could it yield am–om? | Only by pivoting through English, by aligning on shared English sides. That is **English-pivoted construction**, which this project's premise excludes as a translation-time path and which would need separate justification even as a *data* source |
| Public release URL | **None stated in the paper.** The only URL in the body is `https://www.bible.com/` |
| Licence | Still **unknown**, and moot while no release is located |
| Domain | Table 1 marks most languages "Religious"; Amharic and Afaan Oromo "Misc" |

**Consequence:** the Round 01 hope that EthioMT was "the only candidate that
might provide substantial non-mined direct data" was misplaced. The source that
actually fills that role is the **AAU corpus in §2.8**, which Round 01 recorded
as unlocated.

### 2.8 AAU Parallel Corpora — the direct am–om source Round 01 missed

| Field | Value |
|---|---|
| Repository | `AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages` |
| Canonical URL | https://github.com/AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages |
| Paper | Teferra Abate et al., 2018, [W18-3812](https://aclanthology.org/W18-3812/) |
| Default branch | `master` |
| Created / last pushed | 2019-12-06 / 2019-12-11 |
| Repository size | 12,079 KB, 81 files |
| **Licence** | **None.** No `LICENSE` file. The README states only: *"Whoever is using them for research and educational purposes, should cite the papers."* |
| Reported pair count (paper) | **11,457** Amharic–Afan Oromo sentence pairs |
| Alignment methodology | Not documented in the repository; the paper describes corpus construction |
| Domain | **Religious.** Jehovah's Witnesses Bible and JW daily texts |

**Round 01 recorded this as "no accessible canonical endpoint found". That was
wrong; the repository is public and directly downloadable.**

It holds **two direct Amharic–Afaan Oromoo directories** under
`Exp III Local to Local/` (a tree of genuinely local-to-local pairs, separate
from the `Exp I-English to Local Lang/` tree):

| Path | Files | Bytes |
|---|---|---|
| `Exp III Local to Local/Spritual/jw_bible/amh_oro/` | `amh_oa.txt`, `oro_oa.txt` | 1,571,194 / 1,157,814 |
| `Exp III Local to Local/Spritual/jw_daily/amh_oro/` | `amh_oa.txt`, `oro_oa.txt` | 655,790 / 430,155 |

Both are plain one-sentence-per-line files in matching order. Measured line
counts, after acquisition and verification, are recorded in
[`../rounds/ROUND_02_REPORT.md`](../rounds/ROUND_02_REPORT.md); the byte sizes
above are read from the GitHub tree API and are evidence the files exist, not a
sentence count.

**The repository also documents its own known defects**, in
`Exp III Local to Local/action_log`:

> New doamin (folder) deleted / Reason : No local to local pair
> Legal domain(Folder) deleted b/c it require re-work due to existence of
> repeated and un-aligned sentences

This is a maintainer's record that **repeated and unaligned sentences were a
known problem in a sibling domain**. It does not say the `amh_oro` files are
clean. We therefore treat alignment quality as **unverified and must-measure**,
not as given.

**Licensing assessment, stated carefully.** There is no licence, so no
redistribution permission is granted and none is assumed. The README grants
research and educational use conditional on citation, which is a permission
statement rather than a licence. Accordingly: we **acquire it locally for
research use and cite the paper**, we **do not redistribute it**, and **no file
from it is ever committed to this repository**. Any publication must state this
provenance. If redistribution ever becomes necessary, the authors must be asked.

### 2.9 Yeswa-Stories — human-translated, licence-restricted, access-blocked

| Field | Value |
|---|---|
| Paper | Mamo & Nigatu, 2026, [2026.gitt-1.7](https://aclanthology.org/2026.gitt-1.7/) |
| Code repository | https://github.com/hhnigatu/Yeswa-Stories (code only: `calculate_scores.py`, a notebook, README; **no data**) |
| Dataset location | Hugging Face `bethelhemyemane/yeswa-stories` |
| Reported size | **1,300** three-way aligned sentences (Amharic, Afaan Oromo, Tigrinya) |
| Alignment methodology | **Human translators**, from English Wikipedia source sentences, augmented with locally sourced content |
| Domain | Narratives about notable African women; Ethiopian cultural practices and festivals |
| **Licence** | **Nwulite Obodo Open Data License (NOODL)** — https://licensingafricandatasets.com/nwulite-obodo-license. Not a Creative Commons licence |
| **Acquisition status** | **BLOCKED.** The Hugging Face dataset endpoint returned *"does not exist, or is not accessible without authentication (private or gated)"* when queried in Round 02 |

**Why it matters disproportionately.** It is the only identified source that is
simultaneously **human-translated**, **direct am–om**, and **non-religious**. Our
other direct human-translated data is TICO-19 (public health) and the AAU corpus
(religious). Yeswa-Stories would be the only domain counterweight.

**Why it cannot simply be used.** Two independent obstacles, both unresolved:

1. **Access.** The dataset is not publicly readable. Obtaining it requires
   Hugging Face authentication and possibly the authors' approval.
2. **Licence.** NOODL is a tiered African data-sovereignty licence, not a
   permissive open licence. **Whether it permits use as MT training data has not
   been determined** and must be read before any such use. The *paper* is
   CC-BY-ND, which is a separate instrument from the dataset licence.

**Status: identified, documented, not acquired.** No count from it is included
in any corpus total. Its published NLLB scores are used only as the external
sanity check described in
[`../methodology/evaluation-protocol.md`](../methodology/evaluation-protocol.md).

### 2.10 `jeremaion/amharic-afan-oromo-parallel-text-dataset` — machine-translated, double-pivoted

| Field | Value |
|---|---|
| Repository | https://github.com/jeremaion/amharic-afan-oromo-parallel-text-dataset |
| Created / last pushed | 2023-03-02 / 2023-10-05 |
| Single data file | `amh_omo.txt`, 18,427,437 bytes, TSV |
| **Licence** | **None.** No `LICENSE` file |
| **Provenance** | **Google Translate output, pivoted twice through English** |
| **Suitability as parallel data** | **Unsuitable** |

The README documents the construction in the authors' own words:

> The corpus was first taken from ------ site by extracting all the English
> sentences from the English-to-french translation corpus. Then using Google's
> language translation service the English sentences were translated to Amharic
> Language. Finally, the Amharic sentences were translated into the Afaan Oromo
> language, and the parallel corpus for Amharic and English was created.

Four disqualifying problems, all read from the source rather than inferred:

1. **It is machine translation, not human parallel text.** Both target sides came
   from Google Translate. Neither side was written or checked by a human
   translator.
2. **It is double-pivoted.** English → Amharic → Afaan Oromoo. The Oromo side is
   a translation of a translation, so Amharic MT errors are baked into it.
3. **Its own README contradicts itself** about what it produced, ending "the
   parallel corpus for Amharic and **English** was created" in a dataset
   presented as Amharic–Afaan Oromoo.
4. **Heavy exact duplication is visible in the first 400 bytes.** The sampled
   head shows `ሂድ።\tDeemi.` four times, `ሩጡ!\tFiiguu!` eight times and
   `ሩጡ።\tFiiguu.` eight times. The English source is recognisable as a
   Tatoeba-style sentence list.

**Decision: excluded from training data.** Training on it would be distilling
Google Translate through an English pivot, which contradicts this project's
premise that the system must be a genuine model adaptation rather than a wrapper
around an external translation service, and would make any "no English pivot"
claim false at the data level.

**It is still registered here**, with its provenance, because it is discoverable
by anyone searching for am–om parallel data and its name does not reveal what it
is. **It may be useful as an adversarial fixture** for testing MT-output
detection and duplicate detection, clearly labelled as such.

### 2.11 Other sources assessed

| Source | Finding | Suitability |
|---|---|---|
| `Henocke/afaan_oromo_english_parallel` | **87 rows** (verified), en–om, CC-BY-NC-4.0 | Too small to matter |
| `EthioNLP/*` (EthioHate, EthioSenti, EthioPOS, Amharic_Instruction_dataset, Amharic_LLAMA_MT) | Classification, POS, instruction-tuning; `Amharic_LLAMA_MT` is am–en | Not am–om parallel |
| EthioLLM / Ethiobenchmark | Covers both languages; five downstream tasks | **Round 02:** check for an MT subset |
| MultiCCAligned v1.1 | 907 pairs (verified), mined | Marginal |
| wikimedia | 748 pairs (verified) | Marginal; **Wikipedia-derived → dedup against FLORES-200 first** |
| XLEnt v1.2 | 385 (verified), **entity-level not sentences** | Not sentence-parallel |
| Ubuntu v14.10 | Empty alignment field, 5 KB | Unusable |
| AAU Parallel Corpora | **Located in Round 02.** Public GitHub repository with two direct am–om directories | **Primary direct source** — see §2.8 |
| Bilingual news archives | Not surveyed in Round 01 | Deferred to Round 02 |

---

## 3. Verified quality problem in the mined bitext

**This is a direct observation, not a literature claim.** Inspecting the
**highest-scoring** rows of the OPUS-NLLB am–om data (via the first-rows
endpoint on the Hub repackaging) found that the column labelled `Oromo`
**contains text that is not Afaan Oromoo**.

The three top-scored rows returned:

| Score | `Oromo` column | Assessment |
|---|---|---|
| 1.2495 | `(7) Maad malaa'ig noo keentid haddaad run Sheegi.` | **Not Afaan Oromoo — appears to be Somali** |
| 1.2448 | `Miyaannaan u yeelin Laba indhood.` | **Not Afaan Oromoo — appears to be Somali** |
| 1.2397 | `Waaqayyo Addaamiin jalqaba uume itti aansuudhaan akka isheen Addaamiif "gargaartuu" taatutti Hewwaaniin uume.` | Genuine Afaan Oromoo |

**Confidence, stated honestly.** The *pattern* — language-identification failure
in mined bitext — is **[VERIFIED]** in the sense that rows 1 and 2 are
demonstrably not the same language as row 3, which is unambiguous Afaan Oromoo
(`Waaqayyo` "God", `uume` "created"). The specific identification as **Somali**
is a **[NEEDS VALIDATION]** high-confidence reading based on markers such as
`laba indhood` ("two eyes"; Afaan Oromoo would be `ija lama`), `haddaad` and
`malaa'ig`. Somali is plausible as a confusion: it is Cushitic, Latin-script and
spoken in the same region, and `som_Latn` is in NLLB-200.

**Findings:**

1. **Two of the three highest-margin pairs are wrong-language.** The contamination
   is not confined to the low-scoring tail, so **score-threshold filtering alone
   will not fix it.**
2. **The Amharic side of those rows is Qur'anic**, paired with a Somali
   Qur'an translation — religious-domain mined data.
3. This **independently corroborates** Nigatu et al. (2025,
   [arXiv:2511.03880](https://arxiv.org/abs/2511.03880)), who audited MT datasets
   for exactly Afaan Oromoo, Amharic and Tigrinya and found training data
   "a large representation of political and religious domain text" while
   benchmarks focus on "news, health, and sports". We observed the religious
   skew before reading their result.

**Consequences, now mandatory in [`../architecture/data-pipeline.md`](../architecture/data-pipeline.md):**

- **Language identification is a required filtering stage**, not optional. Every
  mined pair is LID-checked on both sides and rejected on mismatch.
- **Margin-score filtering is insufficient on its own.**
- A **native-speaker spot-check** of a random sample is required before any
  mined data is trusted.
- The **train/test domain mismatch is real and measured, not assumed**: mined
  training data is religious/political, while FLORES-200 is Wikipedia-derived
  and TICO-19 is public health. Our evaluation must report per-domain results
  rather than one aggregate number.

---

## 4. Suitability summary

| Corpus | Verified pairs | Quality | Train | Validation | Test |
|---|---|---|---|---|---|
| FLORES-200 dev | **997** | High | **Never** | Yes | No |
| FLORES-200 devtest | **1,012** | High | **Never** | No | **Yes** |
| FLORES-200 test (hidden) | **992** | High | **Never** | No | **Not accessible to us** |
| TICO-19 | 3,071 | High | Yes | Yes | Possible held-out slice |
| OPUS-NLLB | 109,805 | **Low** | Only after LID + dedup + filtering | No | **Never** |
| MultiCCAligned | 907 | Low | After filtering | No | No |
| wikimedia | 748 | Medium | After dedup vs FLORES | No | No |
| XLEnt | 385 | N/A (entities) | No | No | No |
| EthioMT (paper) | **unknown** | unknown | **To be determined** | TBD | TBD |

**Pre-acquisition inventory, not a conclusion about usable training data.**
Round 01 recorded roughly **3,000 verified human-translated direct pairs** from
TICO-19 plus about **110,000** mined pairs of demonstrated poor quality.

**That figure must not be stated as the amount of usable training data**, for
four reasons established since:

1. **It omits sources Round 01 missed.** The AAU corpus behind Teferra Abate et
   al. (2018) contains **two direct Amharic–Afaan Oromoo subsets**
   (`jw_bible/amh_oro`, `jw_daily/amh_oro`) that Round 01 never found. The paper
   reports **11,457 pairs** for this language pair, roughly four times the
   TICO-19 count, and it is publicly downloadable.
2. **Yeswa-Stories reports a further 1,300 human-translated pairs**, currently
   blocked on both access and licence interpretation (§2.9). Not counted.
3. **The mined yield is unmeasured.** How many of the ~110,000 survive LID,
   deduplication and quality filtering is an empirical question. It has not been
   measured, so neither "most" nor "almost none" may be asserted.
4. **Acquisition and filtering experiments had not been run** when the figure was
   written. A number produced before the measurement is an estimate.

**Therefore: no claim is made here about how many usable training pairs exist.**
Round 02 measures the acquired inventory and records the actual counts, however
small. Until then every downstream document must treat the data volume as
**unmeasured**, and any statement of the form "we only have N pairs" is
unsupported. Measured results land in
[`../rounds/ROUND_02_REPORT.md`](../rounds/ROUND_02_REPORT.md).

---

## 5. Blockers and unresolved questions

### Resolved in Round 02

1. ~~**EthioMT's actual release is unverified.**~~ **RESOLVED** (§2.6): EthioMT is
   English-paired for all 15 languages and contains **no direct am–om subset**.
   The paper states no public release URL. It is not a source for this project.
2. ~~**AAU Parallel Corpora could not be located.**~~ **RESOLVED** (§2.8): the
   repository is public on GitHub and holds **two** direct am–om directories. The
   Round 01 blocker was a search failure, not an access restriction. It carries
   **no licence**, so it is used locally and never redistributed.

### Open

3. **OPUS-NLLB's licence is undeclared** on the Hub mirror. The upstream licence
   must be established before any redistribution. It does not block *use* for
   research.
4. **The post-filtering yield of the mined data is unknown** until measured.
5. **Somali identification in §3 needs native-speaker confirmation.**
6. **Bilingual Ethiopian news archives are unsurveyed.** Any scraping requires a
   robots.txt and terms-of-use review first.
7. **Yeswa-Stories is access-blocked and its licence is uninterpreted** (§2.9).
   Two separate questions: can we obtain it, and does NOODL permit MT training
   use? Neither is answered. **Requires the owner to decide whether to contact
   the authors.**
8. **AAU alignment quality is unverified.** The repository's own `action_log`
   records that repeated and unaligned sentences caused a sibling domain to be
   withdrawn. Whether the `amh_oro` files share that defect must be **measured**,
   not assumed either way.
9. **The AAU corpus is entirely religious in domain.** If it becomes the bulk of
   our human-translated data, domain skew becomes the dominant threat to
   generalization, and must be reported as a limitation on every result.
7. **No non-English-pivoted direct am–om corpus has been found at all.** Every high-quality candidate is English-pivoted multi-parallel data.

---

## 5a. Measured outcomes, Round 02

Round 02 replaced every estimate in §4 with a measurement. Acquisition is
reproducible from `src/fidelqubee/collection/sources.py`, whose registry is the
machine-readable counterpart of this page.

### Acquisition result

| Source | `dataset_id` | Availability | Files | Acquired | Redistributable |
|---|---|---|---|---|---|
| AAU, JW Bible | `aau_jw_bible` | public | 2 | **yes** | **no** (no licence) |
| AAU, JW daily texts | `aau_jw_daily` | public | 2 | **yes** | **no** (no licence) |
| TICO-19 | `tico19` | public | 1 zip | **yes** | yes (CC0-1.0) |
| FLORES-200 | `flores200` | public | 1 tar.gz | **yes** | yes (CC-BY-SA-4.0) |
| `jeremaion/...` | `jeremaion_mt` | public | 1 | **yes** | no |
| Yeswa-Stories | `yeswa_stories` | **blocked** | — | **no** | undetermined (NOODL) |
| EthioMT | `ethiomt` | **not released** | — | **no** | n/a |

Total acquired ≈ **63 MB**. Every file's SHA-256, canonical URL, download date,
byte size and status is written to `data/raw/acquisition-manifest.json`. The
acquisition script **exits 1** when any registered source is incomplete, so a
partial acquisition can never be mistaken for a successful one.

### Measured record counts, after filtering

| `dataset_id` | Records | **Clean** | Quarantined | Excluded | Official splits honoured |
|---|---|---|---|---|---|
| `aau_jw_bible` | 7,917 | **7,834** | 51 | 32 | none exist |
| `aau_jw_daily` | 3,540 | **3,417** | 104 | 19 | none exist |
| `tico19` | 3,071 | **2,985** | 85 | 1 | **yes** — official `test` reserved, `dev` used for training and for fitting the LID model |
| `jeremaion_mt` | 208,906 | **0** | 0 | 208,906 | n/a |
| `flores200` | 2,009 | **reserved** | — | — | **yes** — `dev` (997) + `devtest` (1,012), both evaluation-only |
| **Total** | **223,434** | **14,236** | 240 | 208,958 | |

**The "~3,000 usable pairs" figure withdrawn in A2 is now refuted by
measurement: 14,236.**

### FLORES-200 splits, used correctly

| Split | Pairs | Use here |
|---|---|---|
| `dev` | 997 | reserved, evaluation only |
| `devtest` | 1,012 | reserved, evaluation only |
| hidden `test` | 992 | **not available**; no access is claimed |
| total | 3,001 | |

2,009 pairs are reserved and written to `data/benchmarks/flores200.jsonl`. The
hidden test references are not distributed and this project does not have them.

### TICO-19 split handling

TICO-19 ships official `dev` and `test` splits. Both are honoured:

- **`test` (2,100 pairs per language) is reserved** and never trained on.
- **`dev` (971) is used for training** *and* to fit the language-identification
  model. This dual use is recorded rather than hidden: the LID model is fitted on
  `dev` and measured on `test`, so its reported accuracy is honest, but it has
  seen text that also appears in the training corpus. That is acceptable because
  the LID model is a *filter*, not the translation model, and it is stated here
  so nobody later mistakes it for an independent measurement.

### Acquisition instructions

```bash
# 1. Acquire. Streams, verifies checksums, reuses existing files, exits 1 if
#    any registered source is incomplete.
uv run python pipeline/01_collect/acquire_corpora.py

# 2. Fit and measure the language-identification model.
uv run python scripts/research/evaluate_langid.py

# 3. Build the corpus. Reserves benchmarks first, then normalizes, identifies,
#    filters, deduplicates, decontaminates, splits and runs the leakage gate.
#    Writes nothing if the gate fails.
uv run python pipeline/02_clean/build_corpus.py

# 4. Tokenizer feasibility, on training-split records only.
uv run python scripts/research/tokenizer_feasibility.py

# 5. Charts and the human-review worksheet.
uv run python scripts/research/corpus_charts.py
uv run python scripts/research/review_sample.py --size 120 --include-quarantine
```

Re-running step 1 reports `reused` for every file and makes no network request,
so steps 2–5 are repeatable offline.

**Almost nothing in `data/` or `artifacts/` is committed.** Only `.gitkeep` files,
folder guides, aggregate statistics and the openly licensed archives in
[`data/raw/README.md`](../../data/raw/README.md) are tracked, and a gate fails the build if a corpus or checkpoint extension ever
appears in `git ls-files`.

## 6. Registry maintenance

When a corpus is added:

1. Record it here with the **command or URL** that produced its count.
2. Record the licence, or explicitly write "not declared".
3. Record whether pairs are human-translated, English-pivoted, or mined.
4. Deduplicate against FLORES-200 devtest and the held-out test set **before**
   any training use, and record the overlap count.
5. Store a checksum, not the data.
6. Never commit the corpus.
