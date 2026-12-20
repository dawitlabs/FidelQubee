# Data Sources and Dataset Selection

## Why parallel data, not monolingual data

Supervised NMT learns $P(y \mid x)$ from pairs in which $y$ is a translation of $x$.
Monolingual text contains no such correspondence, so it cannot train the translation mapping
directly. It becomes useful only through back-translation (Sennrich et al., 2015a), which
first needs a reverse model good enough to generate synthetic sources. The project's own
web discovery confirmed the point: 31,948 Afaan Oromoo news URLs were discovered from 107
logged requests, and they yielded **0** parallel pairs, because the sites publish each
language separately rather than as translations. Parallel data is therefore the only
training signal available at this stage, and back-translation is planned for a later one.

## The record taxonomy

Seven quantities are tracked separately and never added together. Confusing them is the
easiest way to overstate a low-resource corpus.

@@tbl taxonomy | Data categories and their measured values. **MEASURED** from `docs/research/dataset-registry.md` and the Round 03 to 06 artifacts.
| Category | Definition | Value |
|---|---|---|
| Discovered | Known to exist, whether or not obtained | 114,916 am-om pairs in OPUS; 31,948 monolingual Oromo URLs |
| Collected (read) | Bytes on disk, checksummed, read into the pipeline | 223,434 records |
| Cleaned | Passed all pipeline stages with disposition `clean` | 14,236 (Round 03); **14,455** (Round 05) |
| Authorized | Cleaned, rights permit training, not held out | **1,034** pairs |
| Training examples | Authorized pairs in both directions | 2,068 directional examples: 1,820 train, 248 development |
| Utilized | Examples a gradient was computed on | 640 (0.3516 epochs) |
| Evaluation | Reserved benchmark, never trained on | FLORES-200 dev 997, devtest 1,012; 40 devtest rows scored |

Two counting rules follow. A pair used in both directions is still one pair: 1,034 pairs
become 2,068 directional examples, which is a change of representation, not new data. And a
monolingual or English-pivoted record contributes zero Amharic-Afaan Oromoo pairs.

## The sources

**OPUS** (opus.nlpl.eu) was the primary discovery inventory. It is the standard public
aggregation of parallel corpora, each with stated provenance and licence, so it gives a
complete, checkable picture of what exists for a language pair. Its Amharic-Afaan Oromoo
inventory is: NLLB mined bitext 109,805 pairs; TICO-19 3,071; MultiCCAligned 907; Wikimedia
748; XLEnt 385 (entities, not sentences). The AAU corpus was not in OPUS and was found in a
later search.

@@tbl sources | The sources read into the pipeline, their measured yield and their training permission. **MEASURED**, `docs/research/dataset-registry.md` section 5a.
| Source | Origin and domain | Read | Clean | Training permission |
|---|---|---:|---:|---|
| `aau_jw_bible` | AAU repository (Teferra Abate et al., 2018); religious | 7,917 | 7,834 | unknown (no licence file) |
| `aau_jw_daily` | AAU repository; religious daily texts | 3,540 | 3,417 | unknown (no licence file) |
| `tico19` | OPUS / TICO-19; human-translated public health (COVID-19) | 3,071 | 2,985 | permitted (CC0) |
| `opus_wikimedia` | OPUS; Wikipedia and Wikinews (Round 05) | 748 | 219 | permitted (CC-BY-SA) |
| `jeremaion_mt` | GitHub; machine-translated, double-pivoted | 208,906 | **0** | excluded entirely |
| `flores200` | FLORES-200 dev + devtest | 2,009 | reserved | refused by project policy |

**AAU JW Bible and JW Daily** together hold 11,457 pairs, the largest human-translated
direct corpus for the pair. They are religious text and the repository has no licence; its
README asks only for citation in research. Their training permission is recorded as
*unknown*, not *permitted*, so the governance gate refuses them.

**TICO-19** is professionally translated public-health text under CC0. It is the cleanest
source, but 2,166 of its 2,985 clean records sit in its official validation and test splits,
which the project honours, leaving 819 trainable pairs.

**OPUS Wikimedia** adds general-domain text under CC-BY-SA. Its 748 records raised the
authorized total from 819 to 1,034, a 26.3% increase from one small source with clear rights.

**NLLB mined bitext** (109,805 pairs, 95.6% of the OPUS inventory) was investigated and not
ingested. Its rows are aligned automatically by a margin score. The project inspected its
three highest-scoring rows: two had Oromo-column text that is not Afaan Oromoo (lexical
markers suggest Somali; **NEEDS VALIDATION**), paired with Qur'anic Amharic. Wrong language
at the top of the score distribution means a score threshold cannot clean it; it requires
language identification and a native-speaker sample check before use.

**jeremaion_mt** contributed 208,906 records (93.5% of everything read) and all were
excluded: it is machine-translated through English, so training on it would teach the model
to imitate other MT systems.

## Why FLORES-200 is reserved for evaluation

FLORES-200 (NLLB Team et al., 2022) is professionally translated, multi-domain, aligned
across 200 languages, and has published splits (dev 997, devtest 1,012, hidden test 992).
That makes scores comparable with other work. Its licence (CC-BY-SA) would permit training,
but the project refuses by its own policy: a benchmark seen in training no longer measures
generalization. It is reserved at stage 0 and checked against every training sentence by
hash. One limitation cannot be removed: FLORES-200 predates the NLLB checkpoint and is
probably inside its training data. This inflates baseline and adapted scores equally, so
paired differences remain interpretable while absolute scores are not claims about unseen
text.

## How much data, and why that size

@@fig funnel | From records read to examples a gradient was computed on. Log scale. **MEASURED**, Rounds 03 to 06. | corpus-funnel.svg | 64%

The size of the authorized corpus is set by rights, not by effort. 11,251 clean pairs (the
two AAU datasets) are blocked on one unanswered permission question. The tempting arithmetic
$14{,}236 - 11{,}251 = 2{,}985$ is wrong: 2,985 is all of TICO-19, including 2,166 held-out
records, and the true authorized figure was 819. The project therefore treats licence
resolution as an acquisition strategy, since one written permission would multiply the
training data roughly elevenfold.

## Limitations of the data

- **Domain skew.** The training split is 92.51% religious; the test split is 79.09% public
  health (**MEASURED**, Round 03). The model is trained on one domain and tested on another.
- **Rights.** 13,421 of 14,455 clean records cannot be trained on.
- **Variety.** `gaz_Latn` is West Central Oromo as FLORES-200 defines it; whether it covers
  all written Afaan Oromoo in the corpus needs native-speaker judgement.
- **Mined data quality.** Unusable without language identification and human sampling.
