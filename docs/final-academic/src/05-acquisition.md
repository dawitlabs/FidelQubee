# Million-Scale Data Acquisition

## What "million-scale" means in this project, and what it does not

A million-scale programme is one whose pipeline, governance, tokenizer analysis, training
configuration and evaluation harness are all built to hold at one to two million bilingual
sentence pairs, and which reaches that scale through declared stages rather than by a single
acquisition event. That is the sense in which this project is million-scale, and the sense in
which Chapters 5 to 16 describe its ongoing methodology rather than its future work.

It is not a claim that a million pairs have been acquired. The honest position is stated here
once, in full, and the rest of the chapter is consistent with it:

!! The one sentence that governs this chapter :: Of the Amharic-Afaan Oromoo records this
project has discovered, **223,434 were read into the pipeline, 14,236 survived cleaning,
14,455 exist after the Round 05 acquisition, and 1,034 carry resolved permission to train
on.** Every larger number in this chapter is either a discovery count, a monolingual count,
an English-pivoted count, or a target, and each is labelled as such on the line where it
appears.

The reason to say this early is that the word "million" appears legitimately in several
places in this project with four different meanings, and conflating them would be the single
easiest way to produce a dishonest report. Section 5.2 separates them.

## The record taxonomy

Seven quantities are tracked separately and never collapsed into one another. A document that
reports only one of these numbers, without saying which, is uninterpretable.

@@tbl taxonomy | The seven record categories, their definition, and their measured value today. The right-hand column is **MEASURED** except where marked TARGET. The arithmetic between rows is not subtraction: a record can leave the funnel for more than one reason.
| Category | Definition | Value today |
|---|---|---|
| **Discovered** | Records that exist and are known to exist, whether or not obtained | 114,916 bilingual am-om pairs in OPUS; 31,948 Afaan Oromoo web URLs; plus the English-pivoted corpora of Section 5.8 |
| **Acquired** | Bytes on disk, checksummed, in `data/raw/` | 223,434 am-om records read into the pipeline; 2 English-pivoted parquet files, Section 5.8 |
| **Monolingual** | Text in one language only. Not translation data | 31,948 Afaan Oromoo URLs discovered; **0** records usable, Section 5.6 |
| **Aligned** | Sentence pairs with a correspondence asserted between the two sides | 223,434 as supplied by their sources; this project has aligned none itself yet |
| **Cleaned** | Pairs surviving all fifteen pipeline stages with disposition `clean` | **14,236** at Round 03, **14,455** after Round 05 |
| **Authorized** | Cleaned pairs whose source permits model training and which are not held out | **1,034** |
| **Utilized** | Examples a gradient was actually computed on | **640** of 1,820 directional training examples, once, in 0.3516 epochs |

Four rules follow from this table and are applied throughout the report.

1. **A monolingual record is never counted as a pair.** The 31,948 Afaan Oromoo URLs are a
   monolingual discovery and contribute zero pairs.
2. **An English-pivoted pair is never counted as an Amharic-Afaan Oromoo pair.** An
   English-Amharic corpus and an English-Oromo corpus are raw material for the mining of
   Chapter 7; until that mining runs and its output passes the pipeline, they contribute zero.
3. **Bidirectional expansion is never counted as acquisition.** 1,034 pairs become 2,068
   directional examples because each pair is used in both directions. That is a change of
   representation. The report says "2,068 directional examples from 1,034 pairs" and never
   "2,068 pairs".
4. **A generated translation is never counted as a reference.** Chapter 8's synthetic data is
   training input only, and is excluded from every evaluation set by construction.

## Registered sources and their rights

Twelve sources are registered. Registration records the identifier, the URL, the licence, the
training permission and the acquisition status, and it happens before a byte is read.

@@tbl sources | The registered sources that have contributed records, with their measured yield and their training permission. **MEASURED**: `docs/research/dataset-registry.md` section 5a. "Training permission" is the resolved state, where *unknown* means no statement in the terms addresses model training.
| Source | Records read | Clean | Quarantined | Excluded | Training permission |
|---|---:|---:|---:|---:|---|
| `aau_jw_bible` | 7,917 | 7,834 | 51 | 32 | unknown |
| `aau_jw_daily` | 3,540 | 3,417 | 104 | 19 | unknown |
| `tico19` | 3,071 | 2,985 | 85 | 1 | permitted |
| `jeremaion_mt` | 208,906 | **0** | 0 | 208,906 | not applicable, excluded entirely |
| `flores200` | 2,009 | reserved | — | — | refused by this project's own policy |
| `opus_wikimedia` (Round 05) | 748 | 219 | 527 | 2 | permitted, CC-BY-SA |
| **Total read** | **223,434** | **14,236** | **240** | **208,958** | |

Three readings of this table are the substance of the chapter.

**The largest source contributed nothing.** `jeremaion_mt` supplied 208,906 records, 93.5% of
everything read, and 208,906 of them were excluded. The source is a machine-translated,
double-pivoted dataset: text translated by machine into English and then by machine into the
target. Including it would have produced a corpus thirteen times larger whose content is the
output of other translation systems, which would have trained this project's model to imitate
them and would have made every evaluation meaningless. The exclusion is total and
deliberate, and it is the clearest case in the project of volume being worthless.

**The two largest usable sources cannot be trained on.** `aau_jw_bible` and `aau_jw_daily`
contribute 11,251 clean pairs and 0 authorized pairs. Their terms do not address model
training; the repository carries no licence file. Section 5.7 explains why this is recorded
as *unknown* rather than resolved either way.

**The yield of filtering is a result.** 240 quarantined and 208,958 excluded records are not
an implementation detail; they are the measured answer to "how much of what is available is
usable", and the answer is 6.4% of records read, before rights are considered at all.

## The quality of mined bitext, measured rather than assumed

95.6% of the OPUS inventory for this pair comes from one automatically mined corpus. Round 02
inspected its **highest-scoring** rows directly, and found that the column labelled Oromo
contains text that is not Afaan Oromoo.

@@tbl mined-contamination | The three top-scored rows of the mined am-om bitext, as returned by the dataset's first-rows endpoint. **VERIFIED**: rows 1 and 2 are demonstrably not the same language as row 3, which is unambiguous Afaan Oromoo. **NEEDS VALIDATION**: the specific identification of rows 1 and 2 as Somali is a high-confidence reading from lexical markers, not a native-speaker judgement.
| Margin score | Text in the Oromo column | Assessment |
|---:|---|---|
| 1.2495 | `(7) Maad malaa'ig noo keentid haddaad run Sheegi.` | Not Afaan Oromoo; markers suggest Somali |
| 1.2448 | `Miyaannaan u yeelin Laba indhood.` | Not Afaan Oromoo; markers suggest Somali |
| 1.2397 | `Waaqayyo Addaamiin jalqaba uume itti aansuudhaan akka isheen Addaamiif "gargaartuu" taatutti Hewwaaniin uume.` | Genuine Afaan Oromoo |

The identification is plausible rather than certain: Somali is Cushitic, Latin-script, spoken
in the same region, and `som_Latn` is one of NLLB-200's 200 languages, so a language
identifier that confuses it with `gaz_Latn` is making an understandable mistake. The
Amharic side of those two rows is Qur'anic, paired with a Somali Qur'an translation.

Three consequences became mandatory in the pipeline, and they are the reason Chapter 6's
stage order looks the way it does.

1. **Contamination is not confined to the low-scoring tail**, so margin-score thresholding
   alone cannot fix it. Two of the three highest-margin pairs are wrong-language.
2. **Language identification is a required stage**, run on both sides independently with a
   calibrated confidence, not an optional cleanup.
3. **A native-speaker spot check is required before any mined data is trusted**, and since
   zero reviewers are recruited, no mined data is currently trusted.

This observation also independently corroborates Nigatu et al. (2025), who audited machine
translation datasets for exactly these languages and found training data dominated by
political and religious domain text while benchmarks focus on news, health and sports. The
skew was observed here before that paper was read, which is the only reason it is worth
mentioning: two independent observations of the same problem.

## Web discovery: a measured negative result

Round 03 ran a discovery campaign against Ethiopian news sites publishing in Afaan Oromoo. It
is reported here in full because a negative acquisition result is as much a measurement as a
positive one, and because the method it produced is reusable.

@@tbl web-discovery | Afaan Oromoo URL discovery, sitemap against section-page crawling. **MEASURED**: `pipeline/01_collect/discover_oromo_sources.py`, 107 requests, every one logged, `robots.txt` read first and failed closed.
| Site | Afaan Oromoo URLs in sitemaps | Afaan Oromoo URLs via section pages |
|---|---:|---:|
| fanamc.com | **0** of 137,900 URLs across all 81 sitemaps | **202** |
| voaafaanoromoo.com | 31,629 | 31,658 |

The result that matters is the first row. fanamc.com publishes Afaan Oromoo content that its
own sitemaps omit entirely. An earlier round had concluded from sitemap evidence that the
site had no Afaan Oromoo content; that conclusion was a **discoverability limitation
mistaken for an absence**, and the correction is recorded as such.

The campaign's bottom line is nonetheless:

@@tbl web-yield | What the web discovery campaign produced. **MEASURED**. A discovery of 31,948 URLs that yields zero training pairs is the expected outcome of monolingual publishing, and it is recorded rather than quietly dropped.
| Quantity | Value |
|---|---:|
| HTTP requests made | 107 |
| Afaan Oromoo URLs discovered | 31,948 |
| Parallel pairs obtained | **0** |
| Usable monolingual records obtained | **0** |

Zero parallel pairs because the sites publish in one language at a time: there is no Amharic
article paired with its Afaan Oromoo translation, there are Afaan Oromoo articles and
separately Amharic articles. Zero usable monolingual records because the article bodies are
rendered client-side, so a compliant fetch returns the page shell rather than the text.

Both zeros are useful. The first says that the route to parallel data from these sites is
document alignment across language editions, which is Chapter 7's problem and not an
acquisition problem. The second says that any future monolingual acquisition from these sites
needs a different extraction method, and that the monolingual corpus required for Chapter 8's
back-translation does not yet exist.

## The rights ceiling

This section is the most consequential in the chapter, because it explains why a project with
14,455 cleaned pairs trained on 910.

The Round 03 governance gate fails on 11,251 pairs. The tempting arithmetic is
$14{,}236 - 11{,}251 = 2{,}985$. **That subtraction is correct and its answer is wrong**, for
two independent reasons.

**First, the coincidence.** The 11,251 blocked pairs are 7,834 + 3,417, the two religious
datasets, which are exactly the two permission-unresolved ones. Domain and permission
coincide in this corpus. They stop coinciding the moment a fourth source lands, and a
subtraction that happens to work for a reason nobody checked is not a method.

**Second, and larger.** 2,985 is TICO-19's entire record count, not its authorized portion.
2,166 of those records are in the validation and test splits and cannot be trained on either.
The authorized figure was 819 pairs, less than 28% of what the subtraction suggests. Anyone
planning a round from the subtraction would have planned for roughly three and a half times
the data that exists.

@@tbl authorized | How the authorized training corpus is actually computed. **MEASURED** from `artifacts/round04/training-manifest.json`. The refusal columns overlap: a record can be both permission-unresolved and held-out.
| Dataset | Training permission | Records | Authorized for training | Refusals recorded |
|---|---|---:|---:|---|
| `aau_jw_bible` | unknown | 7,834 | 0 | permission unresolved 7,834; held-out 784 |
| `aau_jw_daily` | unknown | 3,417 | 0 | permission unresolved 3,417; held-out 354 |
| `tico19` | permitted | 2,985 | **819** | held-out 2,166 |

Round 05 added `opus_wikimedia`, CC-BY-SA with training permitted, which raised the
authorized total from 819 to 1,034 pairs. That is a 26.3% increase in authorized training
data obtained from a 748-record source, which is a better return per record than any other
acquisition this project has made, and it is the clearest evidence for the chapter's main
methodological claim: **at this scale, licence resolution is a more productive acquisition
strategy than volume.**

## Acquisition routes for the remaining stages

Each stage of the ladder has a declared route. The table states what each route can plausibly
deliver and what has to be true for it to work. Everything in the right-hand column is a
**TARGET**, not an acquisition.

@@tbl routes | Acquisition routes by data stage. Status is **MEASURED**; the pair counts are **TARGETS** with the stated preconditions.
| Stage | Route | Precondition | Status |
|---|---|---|---|
| S1, 16K | OPUS direct am-om plus AAU plus TICO-19 | none | **Acquired.** 14,455 cleaned; 1,034 authorized |
| S2, 50K | Permission resolution on the 11,251 blocked pairs, plus the rest of the OPUS inventory with LID filtering | A written grant from the rights holder; a native-speaker spot check of mined data | Blocked on the grant; LID stage is built |
| S3, 100K | Pivot mining from English-Amharic and English-Oromo corpora, Chapter 7 | The two pivot corpora on disk; an alignment scorer and its negative controls | **In execution.** Corpora acquired, Section 5.8; mining not run |
| S4, 250K | Document alignment across language editions of news sites | An extractor that handles client-rendered pages | Not started |
| S5, 500K | Back-translation from monolingual Afaan Oromoo, Chapter 8 | A monolingual corpus, which does not yet exist, and a reverse model worth sampling from | Not started |
| S6, 1M | All of the above, plus community translation in the manner of Chala et al. (2021) | Funding and participants | Not started |
| S7, 2M | S6 plus a second pivot language | S6 delivered | Not started |

The honest summary of this table: one stage is acquired, one is in execution, one is blocked
on a permission request that is a letter rather than a line of code, and four have not
started. The project does not present S4 to S7 as work in progress.

## The pivot corpora, acquired and not yet processed

The S3 route needs English-Amharic and English-Oromo parallel data, from which Amharic-Afaan
Oromoo pairs can be derived by joining on the shared English side and then scoring the
resulting candidates. The two corpora were acquired on 2026-12-10.

@@tbl pivot-acquisition | The acquired English-pivoted corpora. **MEASURED**: byte counts and SHA-256 digests recorded by the acquisition job on 2026-12-10. Row counts are **not yet counted** and no Amharic-Afaan Oromoo pair has been derived from either file.
| Local path | Bytes | SHA-256 | Rows | Pairs derived |
|---|---:|---|---|---|
| `data/raw/mt560_en_amh/train-00000-of-00001.parquet` | 109,060,858 | `024ceba2628646f9...` | not counted | 0 |
| `data/raw/mt560_en_orm/train-00000-of-00001.parquet` | 20,435,333 | `01e71809f85b94cf...` | not counted | 0 |

Four statements about these files are made and no fifth is implied.

1. They are **acquired**, in the sense of the taxonomy in {{tbl:taxonomy}}: bytes on disk,
   checksummed.
2. They are **English-pivoted**, so they contribute **zero** Amharic-Afaan Oromoo pairs to
   any count in this report.
3. Their row counts have not been read, so this report quotes no row count for them. The
   byte sizes are given because bytes are what was measured.
4. Deriving pairs from them requires the join and the scoring of Chapter 7, the language
   identification and deduplication of Chapter 6, and the rights resolution of Section 5.7.
   None of those has run on this data.

The 5.3:1 ratio between the two file sizes is consistent with the resource asymmetry of
{{fig:opus-asymmetry}}: there is substantially more English-Amharic data in the world than
English-Oromo data, and the yield of a pivot join is bounded by the smaller side.

## What acquisition cannot fix

Three limits are structural, and more data does not touch them.

**Rights are not a volume problem.** A million unauthorized pairs train nothing. The binding
constraint today is a permission question about two datasets, and its resolution is a letter
to a rights holder, not a crawler.

**Domain skew compounds with volume.** The available data is religious, public health and
encyclopaedic. Acquiring more of the same makes the corpus bigger and the training-test
domain mismatch worse, which Chapter 6 measures per split rather than assuming away.

**Mined data inherits the errors of the miner.** The wrong-language rows in
{{tbl:mined-contamination}} are at the top of the score distribution, which means the
quality-volume trade-off for mined bitext is not a dial that can be turned toward quality by
raising a threshold. It requires language identification, deduplication, and eventually a
human who speaks the language.
