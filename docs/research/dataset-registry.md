# Dataset registry

Candidate corpora for direct Amharic–Afaan Oromoo translation. Every sentence
count here was **read from an API**, never estimated or recalled. Commands are
in [`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md).

**No corpus is committed to this repository.** This file is the registry; the
data lives outside version control. See
[`../methodology/ethics-and-licensing.md`](../methodology/ethics-and-licensing.md).

---

## 1. Headline finding

**Direct Amharic–Afaan Oromoo parallel data is scarce, and most of what exists
is machine-mined rather than human-translated.**

The OPUS API was queried for the `am`–`om` pair. This is the complete public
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

**The honest position:** of 114,916 pairs, approximately **3,071 are
human-translated sentences** (TICO-19). About 95% of the volume is a single
mined corpus whose quality we have directly inspected and found wanting (§3).

This is the central constraint of the project. It is why we adapt a pretrained
multilingual model rather than train from scratch, and why Koehn & Knowles's
(2017) low-resource warnings apply to us.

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
| Verified count | **3,001 sentences** total, split into dev, devtest and a hidden test set (per the official README) |
| Domain | Wikipedia-derived (Wikinews, Wikijunior, Wikivoyage) |
| Licence | **CC-BY-SA-4.0** (official README, "Licenses" section) |
| Accessibility | `facebook/flores` is **gated** (`gated: auto`; the datasets-server returns **401 Unauthorized** without a token). `Muennighoff/flores200` is an ungated CC-BY-SA-4.0 mirror listing both `amh` and `gaz` |
| Alignment quality | **High** — professional translation with quality control |
| Contamination risk | **This is the contamination risk.** It is NLLB-200's own benchmark |
| Suitability | **Evaluation only. Never training.** |

**Three hard rules follow and are enforced in
[`../methodology/evaluation-protocol.md`](../methodology/evaluation-protocol.md):**

1. **FLORES-200 is never trained on.** Not dev, not devtest.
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

### 2.6 EthioMT (the actual paper corpus) — **unverified, highest priority**

| Field | Value |
|---|---|
| Paper | Tonja, Kolesnikova, Gelbukh, Kalita, 2024, [arXiv:2403.19365](https://arxiv.org/abs/2403.19365) |
| Claimed coverage | Parallel corpus for **15 Ethiopian languages**, plus a benchmark for 23 |
| Direct am–om pair | **UNVERIFIED** |
| Count | **UNKNOWN** — the abstract gives no per-pair counts |
| Licence | **UNKNOWN** |

**Round 01 did not locate the actual release.** The abstract does not state
which language pairings exist, so whether a **direct** Amharic–Afaan Oromoo
subset is included is genuinely unknown. We will not guess. **This is the single
highest-value Round 02 verification task**, because it is the only candidate
that might provide substantial non-mined direct data.

### 2.7 Other sources assessed

| Source | Finding | Suitability |
|---|---|---|
| `Henocke/afaan_oromo_english_parallel` | **87 rows** (verified), en–om, CC-BY-NC-4.0 | Too small to matter |
| `EthioNLP/*` (EthioHate, EthioSenti, EthioPOS, Amharic_Instruction_dataset, Amharic_LLAMA_MT) | Classification, POS, instruction-tuning; `Amharic_LLAMA_MT` is am–en | Not am–om parallel |
| EthioLLM / Ethiobenchmark | Covers both languages; five downstream tasks | **Round 02:** check for an MT subset |
| MultiCCAligned v1.1 | 907 pairs (verified), mined | Marginal |
| wikimedia | 748 pairs (verified) | Marginal; **Wikipedia-derived → dedup against FLORES-200 first** |
| XLEnt v1.2 | 385 (verified), **entity-level not sentences** | Not sentence-parallel |
| Ubuntu v14.10 | Empty alignment field, 5 KB | Unusable |
| AAU Parallel Corpora | **Not located in Round 01.** No accessible canonical endpoint found | **Unresolved** — see §5 |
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
| FLORES-200 (dev/devtest) | from 3,001 total | High | **Never** | Possible (dev) | **Yes (devtest)** |
| TICO-19 | 3,071 | High | Yes | Yes | Possible held-out slice |
| OPUS-NLLB | 109,805 | **Low** | Only after LID + dedup + filtering | No | **Never** |
| MultiCCAligned | 907 | Low | After filtering | No | No |
| wikimedia | 748 | Medium | After dedup vs FLORES | No | No |
| XLEnt | 385 | N/A (entities) | No | No | No |
| EthioMT (paper) | **unknown** | unknown | **To be determined** | TBD | TBD |

**Realistic assessment:** we have on the order of **3,000 trustworthy
human-translated direct pairs**, plus ~110,000 mined pairs of demonstrated poor
quality that may yield a usable subset after filtering. **How many survive
filtering is unknown until Round 02 measures it**, and we will not predict the
number.

---

## 5. Blockers and unresolved questions

1. **EthioMT's actual release is unverified** (§2.6). Highest priority. Does a direct am–om subset exist, how large, under what licence?
2. **AAU Parallel Corpora for Ethiopian Languages could not be located.** The assignment names it; Round 01 found no accessible canonical endpoint. Likely needs a direct institutional request. **Documented as a blocker rather than silently dropped.**
3. **OPUS-NLLB's licence is undeclared** on the Hub mirror. The upstream licence must be established before any redistribution. It does not block *use* for research.
4. **The post-filtering yield of the mined data is unknown.**
5. **Somali identification in §3 needs native-speaker confirmation.**
6. **Bilingual Ethiopian news archives are unsurveyed.** Any scraping requires a robots.txt and terms-of-use review first.
7. **No non-English-pivoted direct am–om corpus has been found at all.** Every high-quality candidate is English-pivoted multi-parallel data.

---

## 6. Registry maintenance

When a corpus is added:

1. Record it here with the **command or URL** that produced its count.
2. Record the licence, or explicitly write "not declared".
3. Record whether pairs are human-translated, English-pivoted, or mined.
4. Deduplicate against FLORES-200 devtest and the held-out test set **before**
   any training use, and record the overlap count.
5. Store a checksum, not the data.
6. Never commit the corpus.
