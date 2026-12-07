# Round 01 — Evidence

Every factual claim in Round 01 documentation traces to a command here. All were
run on 2026-12-07. **No model weights or corpora were downloaded.**

---

## 1. Environment (measured)

```bash
cat /etc/os-release; uname -a; lscpu; free -h; df -h /home
lspci | grep -iE "vga|3d|display"; nvidia-smi; nvcc --version; ls /dev/dri
uv run python scripts/environment_report.py
```

**Result:**

```
OS                 Omarchy (ID_LIKE=arch, BUILD_ID=4.5.0)
Kernel             7.2.15-1-omarchy
Architecture       x86_64
CPU                Intel(R) Core(TM) i5-6300U CPU @ 2.40GHz
CPU logical cores  4          (2 physical cores, 2 threads each)
RAM total          15.49 GiB
RAM available      8.36 GiB
Swap total         30.98 GiB
Disk total (cwd)   236.46 GiB
Disk free (cwd)    65.32 GiB
Python             3.13.18    (venv)   Unicode database 15.1.0
System Python      3.14.8              Unicode database 16.0.0
PyTorch            not installed (expected: install the 'train' extra)
CUDA available     n/a
GPU devices        no CUDA device; 1 DRM render node(s) present
```

**GPU:** `lspci` reports only `Intel Corporation Skylake-U GT2 [HD Graphics 520]`.
`nvidia-smi`, `nvcc` and `rocm-smi` are all **not installed**. **There is no
CUDA GPU on this machine.**

**Tools:** git 2.56.0, uv 0.13.9, GNU Make 4.4.1, gh 2.104.0, curl 8.23.0,
docker 29.9.2, node 26.12.0, rustc 1.100.0, gcc 16.2.1. `wget` and `cmake` are
absent.

---

## 2. Language identifier verification — three independent sources

### Source 1: FLORES-200 official language list

```bash
curl -sSL https://raw.githubusercontent.com/facebookresearch/flores/main/flores200/README.md \
  -o flores200_README.md
grep -nE "amh_Ethi|gaz_Latn" flores200_README.md
```

```
79:Amharic | amh_Ethi
205:West Central Oromo | gaz_Latn
292:amh_Ethi | amh
358:gaz_Latn | orm
```

Lines 79 and 205 are the language table. Lines 292 and 358 are the **FLORES-101
→ FLORES-200 code map**, which shows FLORES-101's macrolanguage `orm` was
narrowed to `gaz_Latn` (West Central Oromo) in FLORES-200.

### Source 2: NLLB tokenizer source, `transformers` v5.26.0

```bash
curl -sSL https://raw.githubusercontent.com/huggingface/transformers/v5.26.0/\
src/transformers/models/nllb/tokenization_nllb.py -o nllb_tok.py
# parse FAIRSEQ_LANGUAGE_CODES with ast.literal_eval
```

```
NLLB codes: 202
  amh_Ethi   in NLLB -> True
  gaz_Latn   in NLLB -> True
  tir_Ethi   in NLLB -> True
NLLB Ethiopic-script codes: ['amh_Ethi', 'tir_Ethi']
```

### Source 3: dataset language metadata

`Muennighoff/flores200` `cardData.language` contains both `amh` and `gaz`.

**Both identifiers confirmed. `gaz_Latn` is the only Oromo code in NLLB-200.**

### FLORES-200 (204) vs NLLB tokenizer (202)

```
FLORES-200 codes parsed: 204
NLLB tokenizer codes:    202
in FLORES not in NLLB tokenizer: ['arb_Latn', 'min_Arab', 'sat_Olck']
in NLLB tokenizer not in FLORES: ['sat_Beng']
```

Neither affects our languages.

---

## 3. mBART-50 language coverage

```bash
curl -sSL https://raw.githubusercontent.com/huggingface/transformers/v5.26.0/\
src/transformers/models/mbart50/tokenization_mbart50.py -o mbart50_tok.py
# parse FAIRSEQ_LANGUAGE_CODES, filter for am/om/ti/so prefixes
```

```
mBART-50 codes: 52
  any amharic/oromo: []
  full list: ar_AR cs_CZ de_DE en_XX es_XX et_EE fi_FI fr_XX gu_IN hi_IN it_IT
  ja_XX kk_KZ ko_KR lt_LT lv_LV my_MM ne_NP nl_XX ro_RO ru_RU si_LK tr_TR vi_VN
  zh_CN af_ZA az_AZ bn_IN fa_IR he_IL hr_HR id_ID ka_GE km_KH mk_MK ml_IN mn_MN
  mr_IN pl_PL ps_AF pt_XX sv_SE sw_KE ta_IN te_IN th_TH tl_XX uk_UA ur_PK xh_ZA
  gl_ES sl_SI
```

**Confirmed: mBART-50 supports neither Amharic nor Afaan Oromoo** (nor Tigrinya
or Somali). The list holds 52 codes despite the name.

---

## 4. Transformers v5.26.0 API verification

```bash
curl -sSL .../v5.26.0/src/transformers/trainer_seq2seq.py -o t_seq2seq.py
grep -nE "^class |def (evaluate|predict|prediction_step)" t_seq2seq.py
```

```
55:class Seq2SeqTrainer(Trainer)
139:    def evaluate
195:    def predict
259:    def prediction_step
```

Model module presence (HTTP status at tag `v5.26.0`):

```
nllb 200   nllb_moe 200   mbart 200   m2m_100 200   mt5 200
mbart50/tokenization_mbart50.py          200
nllb/tokenization_nllb.py                200
nllb/tokenization_nllb_fast.py           404   <-- removed in v5
mbart/tokenization_mbart_fast.py         404   <-- removed in v5
```

Tokenizer base classes:

```
class NllbTokenizer(TokenizersBackend)
class MBart50Tokenizer(TokenizersBackend)
```

No-English-pivot mechanism, from `tokenization_nllb.py`:

```
197:  if src_lang is None or tgt_lang is None:
198:      raise ValueError("Translation requires a `src_lang` and a `tgt_lang` for this model")
202:      inputs["forced_bos_token_id"] = tgt_lang_id
```

---

## 5. Model configurations and licences

```bash
curl -sSL https://huggingface.co/<MODEL>/raw/main/config.json
curl -sSL https://huggingface.co/api/models/<MODEL>
curl -sSL "https://huggingface.co/api/models/<MODEL>?blobs=true"
```

| Model | model_type | vocab | d_model | enc/dec | FFN | Licence |
|---|---|---|---|---|---|---|
| nllb-200-distilled-600M | m2m_100 | 256,206 | 1024 | 12/12 | 4096 | cc-by-nc-4.0 |
| nllb-200-distilled-1.3B | m2m_100 | 256,206 | 1024 | 24/24 | 8192 | cc-by-nc-4.0 |
| mbart-large-50 | mbart | 250,054 | 1024 | 12/12 | 4096 | mit |
| m2m100_418M | m2m_100 | 128,112 | 1024 | 12/12 | 4096 | mit |
| mt5-base | mt5 | 250,112 | 768 | 12 layers | 2048 | apache-2.0 |

All NLLB-200 variants (600M, 1.3B, 1.3B dense, 3.3B) report **cc-by-nc-4.0**.

### Parameter derivation (file sizes measured; counts derived)

```
nllb-200-distilled-600M   2.460 GB  -> fp32: ~615M
nllb-200-distilled-1.3B   5.483 GB  -> fp32: ~1371M
nllb-200-3.3B            17.577 GB  -> fp32: ~4394M   <-- inconsistent with "3.3B"
mbart-large-50            2.445 GB  -> fp32: ~611M
m2m100_418M               1.936 GB  -> fp32: ~484M
mt5-base                  2.330 GB  -> fp32: ~582M
```

**Method validation:** `facebook/mbart-large-50-many-to-many-mmt` reports
`safetensors.total = 611,129,542` via the API. The same-architecture
`mbart-large-50` checkpoint derives to ~611M from its file size. The method
agrees to three significant figures.

The 3.3B discrepancy is **recorded as unexplained**, not rationalized.

---

## 6. Dataset verification

### OPUS API — complete am–om inventory

```bash
curl -sSL "https://opus.nlpl.eu/opusapi/?source=am&target=om&preprocessing=moses&version=latest"
```

```
MultiCCAligned v1.1        alignments=907     size=28KB
NLLB           v1          alignments=109805  size=5593KB  src_toks=651635 tgt_toks=916783
Ubuntu         v14.10      alignments=(empty) size=5KB
XLEnt          v1.2        alignments=385     size=9KB
tico-19        2020-10-28  alignments=3071    size=394KB   src_toks=60488  tgt_toks=62953
wikimedia      20260327    alignments=748     size=154KB
```

**Total 114,916 pairs.** Scale comparison from the same API:

```
am-en: 16,835,878     om-en: 3,263,535     om-am: 114,916
```

### Hugging Face row counts

```bash
curl -sSL "https://datasets-server.huggingface.co/size?dataset=<DS>"
curl -sSL "https://datasets-server.huggingface.co/first-rows?dataset=<DS>&config=default&split=train"
```

| Dataset | Rows | Columns | Licence |
|---|---|---|---|
| `michsethowusu/amharic-oromo_sentence-pairs` | **109,805** | `score`, `Amharic`, `Oromo` | **none declared** |
| `Walelign/EthioMT` | size endpoint reports 0; first-rows returns data | `No`, `English(Source)`, `Amharic (Human Translation Output)`, `Amharic (Google Translation Output)`, `Gender(M/F)`, `Profession` | none declared |
| `Henocke/afaan_oromo_english_parallel` | **87** | `en`, `om` | cc-by-nc-4.0 |
| `facebook/flores` | — | — | cc-by-sa-4.0, **gated: auto**, datasets-server returns **401** |
| `Muennighoff/flores200` | — | — | cc-by-sa-4.0, ungated, lists `amh` and `gaz` |

**Provenance conclusion:** `michsethowusu/amharic-oromo_sentence-pairs` has
**exactly** 109,805 rows — identical to the OPUS-NLLB alignment count — and a
`score` column of descending ~1.24 values characteristic of LASER-style margin
scores. It is a repackaging of OPUS-NLLB, not an independent corpus.

**Name collision:** `Walelign/EthioMT`'s columns show an English→Amharic
gender-bias set with **no Afaan Oromoo**. It is **not** the EthioMT corpus of
Tonja et al. (2024).

### Contamination observed in the highest-scoring mined rows

First three rows returned by `first-rows` (ordered by descending `score`):

| score | `Oromo` column | Assessment |
|---|---|---|
| 1.2495 | `(7) Maad malaa'ig noo keentid haddaad run Sheegi.` | **not Afaan Oromoo** (apparently Somali) |
| 1.2448 | `Miyaannaan u yeelin Laba indhood.` | **not Afaan Oromoo** (apparently Somali) |
| 1.2397 | `Waaqayyo Addaamiin jalqaba uume ... Hewwaaniin uume.` | genuine Afaan Oromoo |

The Amharic sides of rows 1–2 are Qur'anic. **Two of three top-scoring pairs are
wrong-language, so margin-score filtering alone cannot remove the problem.** The
Somali identification is high-confidence but awaits native-speaker confirmation;
that rows 1–2 are a different language from row 3 is directly observable.

### TICO-19 licence and scope — primary source

```bash
curl -sSL https://tico-19.github.io/ -o tico.html   # then strip tags
```

```
"All content is made publicly available through a Creative Commons CC0 license."
"30 documents (3071 sentences, 69.7k words) translated from English into 36
 languages: Amharic, ... Oromo, ... Tigrinya, ..."
```

**CC0 confirmed.** Note "translated **from English**": the am–om pairs are
English-pivoted human translations.

### FLORES-200 size and licence

```bash
grep -niE "sentences|license" flores200_README.md flores_main.md
```

```
flores200/README.md:15: 3001 sentences ... divided into three splits: dev, devtest, and test (hidden)
README.md:35: * FLORES-200: CC-BY-SA 4.0
```

---

## 7. Package versions (PyPI JSON API)

```bash
curl -sSL https://pypi.org/pypi/<PKG>/json   # 27 packages, parallel
```

| Package | Latest | requires_python | py3 classifiers |
|---|---|---|---|
| torch | 2.15.0 | >=3.11 | 3.11–3.15 (cp314, cp315 wheels) |
| transformers | 5.26.0 | >=3.11.0 | 3.11,3.12,3.13,3.14 |
| tokenizers | 0.23.3 | >=3.10 | 3.10–3.14 |
| datasets | 5.2.0 | >=3.10.0 | 3.10–3.14 |
| sentencepiece | 0.2.3 | >=3.10 | 3.10–3.15 |
| accelerate | 1.16.0 | >=3.11.0 | 3.11 |
| peft | 0.22.0 | >=3.11.0 | 3.11–3.14 |
| sacrebleu | 2.6.0 | >=3.9 | (none) |
| **gradio** | **6.33.0** | >=3.10 | **3.10,3.11,3.12,3.13** |
| pandas | 3.1.2 | >=3.11 | 3.11–3.15 |
| numpy | 2.5.5 | **>=3.12** | 3.12–3.15 |
| scrapy | 2.20.0 | >=3.11 | 3.11–3.15 |
| beautifulsoup4 | 4.15.0 | >=3.7.0 | (none) |
| tensorboard | 2.22.0 | >=3.9 | 3.9,3.10,3.11 |
| ruff | 0.17.6 | >=3.7 | 3.7–3.15 |
| mypy | 2.4.1 | >=3.10 | 3.10–3.15 |
| pytest | 9.2.0 | >=3.10 | 3.10–3.15 |

**Gradio is the only required package not declaring 3.14.** This decided ADR-001.

---

## 8. Linguistic verification (local, `unicodedata` 16.0.0)

### Unicode does not fold Amharic homophones

```
ሐ vs ሀ: NFC-equal=False  NFKC-equal=False  decomposition('ሐ')=''
ኀ vs ሀ: NFC-equal=False  NFKC-equal=False
ሠ vs ሰ: NFC-equal=False  NFKC-equal=False
ዐ vs አ: NFC-equal=False  NFKC-equal=False
ፀ vs ጸ: NFC-equal=False  NFKC-equal=False

Ethiopic chars that change under NFKC (U+1200..U+139F): count=0
```

So homophone folding must be an explicit project mapping, and NFKC is safe but
insufficient.

### Ethiopic block coverage

```
Ethiopic              U+1200..U+137F  assigned=358/384
Ethiopic Supplement   U+1380..U+139F  assigned=26/32
Ethiopic Extended     U+2D80..U+2DDF  assigned=79/96
Ethiopic Extended-A   U+AB00..U+AB2F  assigned=32/48
Ethiopic Extended-B   U+1E7E0..U+1E7FF assigned=28/32
```

### Syllable row alignment (basis of the homophone table)

```
U+1200  ሀ:HA  ሁ:HU  ሂ:HI  ሃ:HAA  ሄ:HEE  ህ:HE  ሆ:HO  ሇ:HOA
U+1210  ሐ:HHA ሑ:HHU ሒ:HHI ሓ:HHAA ሔ:HHEE ሕ:HHE ሖ:HHO ሗ:HHWA
U+1220  ሠ:SZA ሡ:SZU ሢ:SZI ሣ:SZAA ሤ:SZEE ሥ:SZE ሦ:SZO ሧ:SZWA
U+1230  ሰ:SA  ሱ:SU  ሲ:SI  ሳ:SAA  ሴ:SEE  ስ:SE  ሶ:SO  ሷ:SWA
U+1280  ኀ:XA  ኁ:XU  ኂ:XI  ኃ:XAA  ኄ:XEE  ኅ:XE  ኆ:XO  ኇ:XOA
U+12B8  ኸ:KXA ኹ:KXU ኺ:KXI ኻ:KXAA ኼ:KXEE ኽ:KXE ኾ:KXO  ኿:--
U+12A0  አ:GLOTTAL A ... ኧ:GLOTTAL WA
U+12D0  ዐ:PHARYNGEAL A ... ዖ:PHARYNGEAL O  ዗:--
U+1338  ጸ:TSA ... ጿ:TSWA
U+1340  ፀ:TZA ... ፇ:TZOA
```

Rows are 8 code points wide, so **syllable order = code point mod 8**. This is
what `test_homophone_mapping_preserves_syllable_order` asserts.

### Qubee: naive collapse destroys lexical contrast

```python
re.sub(r'(.)\1+', r'\1', word)
```

```
lafa   -> lafa      laafaa -> lafa
bade   -> bade      baddee -> bade
hara   -> hara      haaraa -> hara
jala   -> jala      jaala  -> jala
barre  -> bare      baree  -> bare
```

Six distinct words collapse to three. This is why `OromoNormalizer` has no
de-duplication rule and `assert_preserves_letter_doubling` runs on every call.

---

## 9. sacreBLEU chrF++ configuration

```bash
curl -sSL https://raw.githubusercontent.com/mjpost/sacrebleu/master/sacrebleu/metrics/chrf.py
```

```
74:    CHAR_ORDER = 6
77:    WORD_ORDER = 0        <-- default is ZERO
80:    BETA = 2
52:        name = f'chrF{self.beta}' + '+' * self.word_order
31:            'nc': args['char_order'],
32:            'nw': args['word_order'],
42:    :param word_order: ... If equals to 2, the metric is referred to as chrF++.
```

**`word_order` defaults to 0, so `chrf` computes chrF, not chrF++.** chrF++
requires `word_order=2`, and the signature must show `nw:2`.

---

## 10. Citation verification

### arXiv API, queried by `id_list`

A wrong identifier returns a different paper, so the query is self-verifying.
**All 22 identifiers returned the expected title and authors.**

```bash
curl "http://export.arxiv.org/api/query?id_list=1409.3215,1406.1078,1409.0473,..."
```

Verified: 1406.1078 (Cho), 1409.3215 (Sutskever), 1409.0473 (Bahdanau),
1508.04025 (Luong), 1706.03762 (Vaswani), 1611.04558 (Johnson), 2010.11125
(Fan), 2207.04672 (NLLB Team, 39 authors), 1511.06709 (Sennrich back-translation),
1706.03872 (Koehn & Knowles), 1604.02201 (Zoph), 1508.07909 (Sennrich BPE),
1808.06226 (Kudo & Richardson), 1804.10959 (Kudo), 2106.09685 (Hu LoRA),
1902.00751 (Houlsby), 2005.00052 (Pfeiffer MAD-X), 2305.14314 (Dettmers QLoRA),
2001.08210 (Liu mBART), 2008.00401 (Tang mBART-50), 2010.11934 (Xue mT5),
1804.08771 (Post sacreBLEU).

Ethiopian-language papers verified with abstracts: 2403.19365 (EthioMT),
2210.15224 (Belay, normalization), 2303.14406 (Tonja, survey), 2102.07539
(Chala, English-Oromo), 2511.03880 (Nigatu, gendered lens), 2003.14402 (Lakew,
five African languages), 2104.03543 (Gezmu), 2403.13737 (EthioLLM).

### ACL Anthology BibTeX

```bash
curl -sSL https://aclanthology.org/<ID>.bib
```

| ID | Title | Year | DOI |
|---|---|---|---|
| P02-1040 | Bleu: a Method for Automatic Evaluation of Machine Translation | 2002 | 10.3115/1073083.1073135 |
| W15-3049 | chrF: character n-gram F-score for automatic MT evaluation | 2015 | 10.18653/v1/W15-3049 |
| W17-4770 | chrF++: words helping character n-grams | 2017 | 10.18653/v1/W17-4770 |
| N03-1017 | Statistical Phrase-Based Translation | 2003 | — |
| J93-2003 | The Mathematics of Statistical Machine Translation: Parameter Estimation | 1993 | — |

### Quoted findings, with their source

| Claim | Source |
|---|---|
| BLEU 37.79 am→en, 32.74 en→am; homophone normalization improved both directions | Belay et al. 2022 abstract (arXiv:2210.15224) |
| NMT beat SMT by ~6–7 BLEU; subword beat word-based by 3–4 BLEU | Gezmu et al. 2021 abstract (arXiv:2104.03543) |
| Multilingual gave up to +5 BLEU in 6 of 10 directions | Lakew et al. 2020 abstract (arXiv:2003.14402) |
| ~40k English–Oromo pairs collected, ~1/4 crowdsourced | Chala et al. 2021 abstract (arXiv:2102.07539) |
| Training data political/religious; benchmarks news/health/sports; male skew; toxic depictions of women worst in the highest-resource language | Nigatu et al. 2025 abstract (arXiv:2511.03880) |

All are the authors' results for **their** language pairs. None is a target or
baseline for Amharic–Afaan Oromoo.

---

## 11. Verification gates — final run

```bash
uv sync --extra eval --group dev    # 160 packages resolved, CPython 3.13.18
uv run ruff check src tests scripts  ; echo "EXIT: $?"
uv run ruff format --check src tests scripts ; echo "EXIT: $?"
uv run mypy                          ; echo "EXIT: $?"
uv run pytest -m "not integration" --cov ; echo "EXIT: $?"
uv lock --check                      ; echo "EXIT: $?"
```

| Gate | Exit | Output |
|---|---|---|
| `ruff check` | **0** | `All checks passed!` |
| `ruff format --check` | **0** | `16 files already formatted` |
| `mypy` (strict) | **0** | `Success: no issues found in 16 source files` |
| `pytest` | **0** | `80 passed in 0.38s` |
| `uv lock --check` | **0** | `Resolved 160 packages` |

### Coverage

```
Name                                       Stmts   Miss Branch BrPart  Cover
src/fidelqubee/__init__.py                     1      0      0      0   100%
src/fidelqubee/normalization/__init__.py       4      0      0      0   100%
src/fidelqubee/normalization/amharic.py       71      0      6      1    99%
src/fidelqubee/normalization/oromo.py         61      1      6      1    97%
src/fidelqubee/normalization/rules.py         35      0      2      0   100%
TOTAL                                        172      1     14      2    98%
```

Test distribution: `test_oromo.py` 33, `test_amharic.py` 27,
`test_package.py` 16, `test_rules.py` 4 — **80 total**.

### A lint failure that caught a real defect

`ruff check` initially reported **46 findings**. 34 were `RUF001/002/003`
("ambiguous" non-ASCII), which fire on every Ethiopic character and are
disabled with a recorded reason. **Six were genuine:** `PLE2502`/`PLE2515`
reported literal zero-width characters in source, because `​` escapes were
decoded before reaching the file. Those tables were rebuilt from explicit
`chr(0x200B)` code points. `PLE2502`/`PLE2515` remain **enabled**.

---

## 12. Mutation testing — proving the gates fail

A gate never observed failing is not known to work. Mutations were reverted from
**file copies**, never `git checkout`.

### Qubee doubling invariant

Added a collapsing rule to `OromoNormalizer`:

```python
rules.append(Rule("MUTANT_collapse_letters", "MUTANT",
                  lambda t: _LETTER_RUN.subn(r"\1", t)))
```

**Result: `24 failed, 56 passed` (exit 1).** Failures included every minimal
pair, the full-sentence check, and the runtime `ValueError` guard firing through
unrelated tests. Restored; `grep MUTANT` returns nothing.

### Fidel row alignment

Changed one homophone row's target base by +1 (`_row_map(_SZA, _SA + 1, 8)`):

**Result: `3 failed, 77 passed` (exit 1).**

```
FAILED test_homophone_mapping_preserves_syllable_order
FAILED test_the_four_homophone_families_fold_across_orders[ሠ-ሰ]
FAILED test_the_four_homophone_families_fold_across_orders[ሣ-ሳ]
AssertionError: assert 'ሴ' == 'ሳ'
```

The code-point-derived order test caught the misalignment. Restored.

**A mutation that did nothing.** The first attempt's anchor had been reformatted
by `ruff format`, so the replacement matched **zero** times and the suite
reported `80 passed`. The `assert count == 1` caught it. Without that assertion,
a mutation that never applied would have read as proof the gate worked.

### Repository hygiene gates

Verified against a scratch git repository deliberately tracking bad files:

| Gate | Negative control | Result |
|---|---|---|
| Tracked binaries | `model.safetensors` | **FIRED** |
| Agent instruction files | `CLAUDE.md`, `.claude/settings.json` | **FIRED** |
| Secrets | `.env` | **FIRED** |

**A false positive found and fixed.** The secrets gate's regex
`(^|/)\.env($|\.)` also matched `.env.example`, which is intentionally tracked —
so the gate would have failed CI on **every run**. Found by running the negative
control, not by reading the regex. Fixed with
`| grep -vE '(^|/)\.env\.example$'`, then re-verified in both polarities:
fires on `.env`, passes `.env.example`.

---

## 13. Repository hygiene — current state

```bash
git check-ignore -v CLAUDE.md
```

```
.gitignore:37:CLAUDE.md	CLAUDE.md
```

`CLAUDE.md` exists locally and is **untracked**. `git status --porcelain` does
not list it.

```bash
git ls-files | grep -E '\.(bin|safetensors|ckpt|pt|pth|onnx|gguf|model|vocab)$'   # empty
git ls-files | grep -E 'CLAUDE|AGENTS|\.claude/'                                  # empty
git ls-files | grep -E '(^|/)\.env($|\.)' | grep -vE '\.env\.example$'            # empty
```

**No corpora, checkpoints, agent files or secrets are tracked.** The only `.env`
file tracked is `.env.example`, which contains placeholders.
