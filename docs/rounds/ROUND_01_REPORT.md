# Round 01 — Report

**Status: CONDITIONAL PASS** · **Superseded in part. Read the corrections below
before relying on anything in this report.**

Date: 2026-12-07 · Branch: `round-01-foundations` · Not pushed, awaiting approval

---

## 0. Corrections issued after this report was written

This document is **kept as the historical record of what Round 01 concluded**,
including its errors. It is not edited to look correct in hindsight. Three of its
findings are wrong, and the full analysis is in
[`ROUND_01_REMEDIATION.md`](ROUND_01_REMEDIATION.md).

| # | Claim in this report | Status | Correct position |
|---|---|---|---|
| 1 | "No published direct Amharic↔Afaan Oromoo translation score was found" (§1.2, §6, blocker B4) | **WRONG** | Prior direct results exist, including a **published NLLB baseline on this pair** (am→om BLEU 4.53 / chrF 40.29; om→am BLEU 1.31 / chrF 14.78) and a published SMT result (am→om 17.79, om→am 13.11). See [`../research/literature-review.md`](../research/literature-review.md) §11 |
| 2 | "Usable direct parallel data is roughly 3,000 sentence pairs" (§1.1) | **UNSUPPORTED, and an undercount** | The figure was stated before acquisition and filtering had been attempted. It also omits the AAU corpus (**11,457** direct pairs, publicly downloadable) and Yeswa-Stories (1,300 human-translated). No usable-pair total may be asserted until measured |
| 3 | Homophone folding described as "reversible by flag" (§3) | **WRONG** | The mapping is **many-to-one and therefore irreversible**. Reversibility, auditability and idempotence are three different properties; only the latter two hold |
| 4 | "AAU Parallel Corpora could not be located" (blockers) | **WRONG** | The repository is public on GitHub and contains two direct am–om directories. This was a search failure, not an access restriction |
| 5 | FLORES-200 split sizes given only as "3,001 total" | **IMPRECISE** | dev **997**, devtest **1,012**, hidden test **992**, total **3,001**. We have no access to the hidden test references and claim none |

**Root cause common to 1, 2 and 4:** absence of evidence was reported as
evidence of absence. In each case the search was incomplete, the incompleteness
was known and even written down, and the conclusion was still stated as a
finding.

---

## 1. Executive summary

Round 01 built the engineering foundation and the research basis for direct
bidirectional Amharic↔Afaan Oromoo NMT. Every acceptance criterion for this
round is met, and the foundational checks pass with evidence. The classification
is **CONDITIONAL PASS** rather than PASS because of four blockers that Round 01
could not resolve and that affect the project's feasibility, not merely its
polish.

**Built and verified:** a coherent repository; a reproducible Python 3.13
toolchain with a committed lockfile; a working, tested, stdlib-only
normalization package for both languages; CPU-only CI with repository hygiene
enforced as checks rather than conventions; and fourteen research and
methodology documents in which every number traces to a command.

**The four most consequential findings:**

1. **Usable direct parallel data is roughly 3,000 sentence pairs, not 110,000.**
   > **CORRECTED — see §0, correction 2.** The ~3,000 figure is an undercount and
   > was asserted before any acquisition or filtering had been run. The
   > mined-data quality finding in this item stands.
   OPUS reports 114,916 Amharic–Oromo alignment pairs, but ~95% come from one
   machine-mined corpus, and inspecting its **highest-scoring** rows found two
   of three had a target that is not Afaan Oromoo. Only TICO-19's 3,071 pairs
   are human-translated. This reframes the project from "fine-tune on 110k
   pairs" to "adapt a pretrained model under genuine low-resource conditions."

2. **No published direct Amharic↔Afaan Oromoo translation score was found.**
   > **WRONG — see §0, correction 1.** Prior direct results exist, including a
   > published NLLB baseline on this exact pair. What remains true is the
   > narrower claim that no *reproducible, directly comparable, signature-bearing*
   > baseline exists, so our own B0 is still required.

   Every Ethiopian MT paper located evaluates to or from English. There is **no
   external baseline**, so our own unadapted-model measurement must carry that
   weight, and no BLEU target can be set without inventing one.

3. **Both language identifiers verified; mBART-50's gap confirmed mechanically.**
   `amh_Ethi` and `gaz_Latn` were confirmed from three independent sources.
   mBART-50's 52 language codes were extracted from tokenizer source and contain
   neither language. `gaz_Latn` is **West Central Oromo** specifically, and is
   the only Oromo code NLLB offers.

4. **Two traps were found that would each have produced a wrong published
   number:** sacreBLEU's `word_order` defaults to 0, so `chrf` is not chrF++;
   and Unicode provides no homophone folding for Ethiopic, so normalization had
   to become an explicit, flag-controlled, experimentally tested decision rather than
   a preprocessing detail.

**Nothing was trained, and no translation quality is claimed anywhere in this
repository.**

---

## 2. Repository and branch status

| Item | Value |
|---|---|
| Path | `/home/dave/school/FidelQubee` |
| Remote | `https://github.com/dawitlabs/FidelQubee.git` |
| Branch | `round-01-foundations` (created from `main`) |
| Commits | 8 (plus this report) |
| Pushed | **No** — awaiting approval, per the brief |
| Working tree | Clean |
| Pre-existing work | None. The repository had **no commits**; nothing was overwritten |

`main` is untouched.

---

## 3. Environment inspection (measured)

| Property | Value |
|---|---|
| OS | Omarchy (Arch-like), BUILD_ID 4.5.0 |
| Kernel | 7.2.15-1-omarchy |
| Architecture | x86_64 |
| CPU | Intel i5-6300U @ 2.40GHz — 2 physical cores, **4 logical** |
| RAM | 15.49 GiB total, 8.36 GiB available |
| Swap | 30.98 GiB |
| Disk | 236.46 GiB total, **65.32 GiB free** |
| **GPU** | **Intel HD Graphics 520 only. No CUDA device.** |
| CUDA toolchain | `nvidia-smi`, `nvcc`, `rocm-smi` all **absent** |
| System Python | 3.14.8 (Unicode 16.0.0) |
| Project Python | **3.13.18** (Unicode **15.1.0**) |
| uv | 0.13.9 |
| Tools present | git 2.56.0, make 4.4.1, gh 2.104.0, curl 8.23.0, docker 29.9.2, node 26.12.0, rustc 1.100.0, gcc 16.2.1 |
| Tools absent | wget, cmake, conda, pyenv, pipx |

### Local capability vs remote requirement

| Task | Local (this machine) | Remote GPU |
|---|---|---|
| Normalization, tokenizer analysis | ✅ Yes | not needed |
| Data collection and filtering | ✅ Yes | not needed |
| Evaluation scripting, metric wiring | ✅ Yes | not needed |
| **Unadapted baseline (B0) inference** | ⚠️ Technically possible on CPU, impractically slow | ✅ Preferred |
| **Fine-tuning any candidate model** | ❌ **Impossible** — no CUDA GPU | ✅ **Required** |

**Nothing was assumed about hardware.** `scripts/environment_report.py`
reproduces all of the above, and reports PyTorch as "not installed" because the
base environment deliberately excludes it.

---

## 4. Files created

No files were modified or deleted; the repository was empty.

**Toolchain and hygiene (13):** `.gitignore`, `.python-version`,
`pyproject.toml`, `uv.lock`, `.env.example`, `Makefile`, `README.md`,
`CONTRIBUTING.md`, `.github/workflows/ci.yml`,
`scripts/environment_report.py`, plus `.gitkeep` in `data/{raw,interim,processed,benchmarks}`
and `artifacts/`.

**Source (11):** `src/fidelqubee/__init__.py`;
`normalization/{__init__,rules,amharic,oromo}.py` — **implemented**;
`{collection,tokenization,models,training,evaluation,inference}/__init__.py` —
docstring only, **no API**, enforced by test.

**Tests (4):** `tests/unit/{test_rules,test_amharic,test_oromo,test_package}.py`
— 80 tests.

**Documentation (16):** 4 research, 3 architecture, 4 methodology, 4 ADRs,
1 journal, plus this report and `ROUND_01_EVIDENCE.md`.

**Local but untracked:** `CLAUDE.md`, correctly ignored (`.gitignore:37`).

---

## 5. Research findings and verified citations

27 citations verified against primary sources: 22 arXiv identifiers via the
`id_list` API (self-verifying — a wrong identifier returns a different paper)
and 5 ACL Anthology BibTeX entries with DOIs. Full list in
[`ROUND_01_EVIDENCE.md`](ROUND_01_EVIDENCE.md) §10.

**No citation, dataset size, score or finding in this repository is invented.**

### Findings that changed our design

| Finding | Source | Effect |
|---|---|---|
| Amharic homophone normalization improved Amharic–English MT in both directions (BLEU 37.79 am→en, 32.74 en→am with M2M-100) | Belay et al. 2022 | Justifies folding **on by default**; its am–en scope is why E1 is still an experiment |
| Training data for Afaan Oromoo/Amharic/Tigrinya is political and religious; benchmarks are news/health/sports; large male skew; toxic depictions of women worst in the highest-resource language | Nigatu et al. 2025 | Mandates per-domain reporting and a bias audit; **independently corroborates contamination we observed first-hand** |
| mBART can be extended to new languages without retraining from scratch | Tang et al. 2020 | Makes the mBART-50 comparison a grounded research question rather than an invented one |
| Multilingual transfer gave up to +5 BLEU in 6 of 10 directions for Amharic, Oromo, Tigrinya, Somali, Swahili ↔ English | Lakew et al. 2020 | Closest prior work on our languages; **reports no am–om number** |
| Subword models beat word-based by 3–4 BLEU on Amharic | Gezmu et al. 2021 | Supports the tokenization experiments |
| NMT degrades sharply below a data threshold | Koehn & Knowles 2017 | Directly describes our regime; argues for adaptation over training from scratch |

### What the literature does not provide

1. **No published direct Amharic↔Afaan Oromoo BLEU or chrF++ score.** No
   external baseline exists.
2. **No corpus built specifically for the am–om pair.** Available direct data is
   mined or English-pivoted multi-parallel.
3. **No resolution of whether `gaz_Latn` covers our corpus variety.**

Absence of evidence is not evidence of absence: this reflects a Round 01 search
of arXiv and the ACL Anthology. Ethiopian university repositories and
non-English theses were not searched.

---

## 6. Model comparison

All values read from `config.json`, the HF API, or tokenizer source at
`transformers` v5.26.0. Parameter counts are **derived** from measured
checkpoint sizes assuming fp32 (method validated to three significant figures
against an API-reported count).

| | NLLB-200 600M | NLLB-200 1.3B | mBART-50 | M2M-100 418M | mT5-base |
|---|---|---|---|---|---|
| `model_type` | m2m_100 | m2m_100 | mbart | m2m_100 | mt5 |
| Params (derived) | ~615M | ~1,371M | ~611M | ~484M | ~582M |
| Vocab | 256,206 | 256,206 | 250,054 | 128,112 | 250,112 |
| `d_model` | 1024 | 1024 | 1024 | 1024 | 768 |
| Enc/Dec layers | 12/12 | 24/24 | 12/12 | 12/12 | 12 |
| Max positions | 1024 | 1024 | 1024 | 1024 | relative |
| Language codes | **202** | 202 | **52** | 100 | 101 |
| **`amh_Ethi`** | ✅ | ✅ | ❌ | unverified | — |
| **`gaz_Latn`** | ✅ | ✅ | ❌ | unverified | — |
| Tokenization | SentencePiece | SentencePiece | SentencePiece | SentencePiece | SentencePiece |
| Pretraining | Supervised MT (distilled) | Supervised MT | Denoising + MT | Supervised MT | Span corruption |
| Licence | **CC-BY-NC-4.0** | **CC-BY-NC-4.0** | MIT | MIT | Apache-2.0 |
| Direct am↔om | ✅ **Native** | ✅ Native | ❌ Needs extension | unverified | ✗ Not an MT model |
| Fine-tuning | `Seq2SeqTrainer` + LoRA | same | same | same | same |
| Role | **Primary** | Size comparison | Coverage comparison | Documented alternative | **Rejected** |

**Recommendation:** NLLB-200 distilled 600M primary, with mBART-50 (coverage)
and NLLB-200 1.3B (size) as comparisons, adapted with LoRA.

Rationale and seven unresolved feasibility issues:
[`../decisions/ADR-002-primary-model.md`](../decisions/ADR-002-primary-model.md).

### GPU memory — estimates, not measurements

At ~14 bytes per trainable parameter for AdamW in mixed precision, **before
activations**:

| Scenario | Estimate | Verdict |
|---|---|---|
| 600M full fine-tune | ~8.6 GB | Tight on a free-tier GPU |
| 600M + LoRA | ~1.2 GB frozen fp16 + small adapter state | ✅ Comfortable |
| 1.3B full fine-tune | ~19.2 GB | ❌ **Exceeds a 16 GB free-tier GPU** |
| 1.3B + LoRA | ~2.7 GB frozen fp16 + small adapter state | ✅ Feasible |

These decided LoRA. They must be replaced with
`torch.cuda.max_memory_allocated()` readings in Round 03.

---

## 7. Dataset candidate comparison

Counts read from the OPUS API and the HF datasets-server. **No corpus was
downloaded or committed.**

| Candidate | Verified pairs | Direct am–om | Domain | Licence | Quality | Role |
|---|---|---|---|---|---|---|
| **FLORES-200** | 3,001 total (dev/devtest/hidden) | ✅ multi-parallel | Wikipedia | CC-BY-SA-4.0 | High | **Evaluation only** |
| **TICO-19** | **3,071** | ✅ via English pivot | Public health | **CC0** | **High** | Train + validate |
| **OPUS-NLLB** | **109,805** | ✅ mined | Web, **religious-skewed** | **Not declared** | **Low** | Train after filtering |
| MultiCCAligned | 907 | ✅ mined | Web | — | Low | Marginal |
| wikimedia | 748 | ✅ | Wikipedia | — | Medium | Dedup vs FLORES first |
| XLEnt | 385 | entity-level | — | — | N/A | **Excluded** |
| Ubuntu | empty | — | Localization | — | N/A | **Excluded** |
| `michsethowusu/amharic-oromo_sentence-pairs` | 109,805 | **= OPUS-NLLB repackaged** | — | **None** | Low | Not an independent source |
| `Walelign/EthioMT` | — | ❌ **no Afaan Oromoo** | — | None | — | **Name collision, not EthioMT** |
| `Henocke/afaan_oromo_english_parallel` | 87 | ❌ en–om | — | CC-BY-NC-4.0 | — | Too small |
| **EthioMT (paper corpus)** | **unknown** | **unverified** | — | **unknown** | — | **Highest-priority Round 02 task** |
| AAU Parallel Corpora | **not located** | — | — | — | — | **Blocker** |

**Total public am–om: 114,916 pairs. Human-translated: ~3,071.**
For scale, am–en has 16,835,878.

### Contamination verified by direct observation

Two of the three **highest-scoring** OPUS-NLLB am–om rows have a target that is
not Afaan Oromoo (apparently Somali; the Amharic sides are Qur'anic).
Consequences, now mandatory in the pipeline:

- **Language identification on both sides is required**, not optional.
- **Margin-score thresholding is insufficient** — the contamination is at the top.
- A **native-speaker spot-check** is required before mined data is trusted.
- The train/test **domain mismatch is measured, not assumed**, so per-domain
  reporting is mandatory.

---

## 8. Architectural decisions

| ADR | Decision | Key reason |
|---|---|---|
| [001](../decisions/ADR-001-python-toolchain.md) | **Python 3.13** + uv + layered extras | **Gradio 6.33.0 declares only ≤3.13.** My initial assumption that PyTorch was the constraint was **wrong** — torch 2.15.0 ships cp314 wheels |
| [002](../decisions/ADR-002-primary-model.md) | **NLLB-200 600M** primary; mBART-50 + 1.3B comparisons; **LoRA** | Only candidate supporting both verified codes; memory arithmetic decides LoRA |
| [003](../decisions/ADR-003-dataset-strategy.md) | **Tiered trust**, evaluation structurally isolated | Mined corpus contaminated in its best rows |
| [004](../decisions/ADR-004-experiment-tracking.md) | **TensorBoard** default, W&B opt-in and off | No secret needed in a public repo; works offline on ephemeral GPU sessions |

Each ADR records context, alternatives considered, consequences (including
negative ones) and revisit conditions.

---

## 9. Verification commands and results

```bash
uv sync --extra eval --group dev    # 160 packages, CPython 3.13.18
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy
uv run pytest -m "not integration" --cov
uv lock --check
uv run python scripts/environment_report.py
```

| Gate | Exit | Output |
|---|---|---|
| `uv sync` | **0** | 22 packages installed, 160 resolved |
| `ruff check` | **0** | `All checks passed!` |
| `ruff format --check` | **0** | `16 files already formatted` |
| `mypy` (strict, `disallow_any_explicit`) | **0** | `Success: no issues found in 16 source files` |
| `pytest` | **0** | `80 passed in 0.38s` |
| `uv lock --check` | **0** | `Resolved 160 packages` |
| `environment_report.py` | **0** | Full measured report |

### A lint failure that caught a real defect

`ruff check` initially reported 46 findings. 34 were `RUF001/002/003`
("ambiguous" non-ASCII), which fire on every Ethiopic character and are disabled
with a recorded reason. **Six were genuine:** literal zero-width characters had
landed in source because `​` escapes were decoded before reaching the file.
Rebuilt from explicit `chr(0x200B)` code points; `PLE2502`/`PLE2515` stay
enabled so invisible characters remain banned.

---

## 10. Test results

**80 tests, all passing. 98% statement coverage of the implemented package.**

| File | Tests | Covers |
|---|---|---|
| `test_oromo.py` | 33 | Doubling invariant, minimal pairs, digraphs, hudhaa variants, case, negative control |
| `test_amharic.py` | 27 | Homophone table correctness, row alignment, NFKC behaviour, wordspace, numerals, idempotence |
| `test_package.py` | 16 | Imports without heavy deps; **planned packages expose no API** |
| `test_rules.py` | 4 | Audit trail: raw preserved, per-rule edit counts, ordering |

Coverage: `amharic.py` 99%, `oromo.py` 97%, `rules.py` 100%, **total 98%**.

### Tests that verify behaviour rather than inflate counts

- `test_homophone_mapping_preserves_syllable_order` derives the invariant from
  code-point arithmetic (order = code point mod 8), so a mistyped code point
  fails the suite. **Proven** by mutation.
- `test_unicode_normalization_alone_does_not_fold_homophones` encodes *why* the
  explicit mapping exists, so the rationale cannot rot.
- `test_the_doubling_guard_rejects_a_collapsing_transformation` is a **negative
  control** proving the Qubee guard fires.
- `test_planned_subpackages_expose_no_api_yet` prevents a stub from quietly
  looking implemented.

### Mutation testing — the gates were made to fail

| Mutation | Result |
|---|---|
| Collapsing rule added to `OromoNormalizer` | **24 failed, 56 passed** — every minimal pair plus the runtime guard |
| Fidel homophone row misaligned by +1 | **3 failed, 77 passed** — caught by the order test (`assert 'ሴ' == 'ሳ'`) |
| Scratch repo tracking `model.safetensors` | Binaries gate **fired** |
| Scratch repo tracking `CLAUDE.md`, `.claude/` | Agent-files gate **fired** |
| Scratch repo tracking `.env` | Secrets gate **fired** |

**Two process defects found this way, not by reading code:**

1. The secrets gate's regex also matched `.env.example`, which is intentionally
   tracked — it would have failed CI on **every run**. Fixed and re-verified in
   both polarities.
2. The first mutation attempt **silently did nothing**: its anchor had been
   reformatted by `ruff format`, so the replacement matched zero times and the
   suite reported `80 passed`. An `assert count == 1` caught it. Without that,
   a mutation that never ran would have read as proof the gate worked.

All mutations were reverted from **file copies**, never `git checkout`.

---

## 11. Commit hashes

| Hash | Message |
|---|---|
| `457a350` | `chore: establish repository structure, toolchain and hygiene policy` |
| `2939b26` | `feat(normalization): add auditable Amharic Fidel and Qubee normalizers` |
| `97a5803` | `ci: add CPU-only verification and repository hygiene gates` |
| `b451dbf` | `docs(research): add literature review, linguistics, model and dataset studies` |
| `021198f` | `docs(architecture): specify system design, pipeline and verified toolchain` |
| `bcfaaf6` | `docs(methodology): define evaluation protocol, experiments and ethics` |
| `e4e8acb` | `docs: add decision records and day-001 journal` |
| `86ab7b6` | `docs(rounds): record Round 01 verification evidence` |

Plus a final commit adding this report. **Not pushed**, per execution rule 10.

---

## 12. Known limitations

**Of the work:**

1. **Nothing was trained.** No translation quality is measured or claimed.
2. **GPU memory figures are estimates** with arithmetic shown, not measurements.
3. **No corpus was downloaded**, so all dataset counts come from provider APIs
   rather than from inspecting full files.
4. **The contamination finding rests on 3 preview rows**, not a systematic
   sample. It is sufficient to make LID mandatory; it does **not** quantify the
   contamination rate.
5. **Remote GPU environments are untested**, so our lockfile's behaviour on
   Colab/Kaggle is unverified.
6. **Literature search covered arXiv and the ACL Anthology only.** Ethiopian
   university repositories and non-English theses were not searched.

**Of the research:**

7. **No native-speaker validation of anything.** Every linguistic claim is
   labelled `[VERIFIED]` (mechanically checked), `[SOURCED]` (cited) or
   `[NEEDS VALIDATION]`. Six open questions are listed in
   [`../research/linguistic-analysis.md`](../research/linguistic-analysis.md).
8. **The Somali identification is high-confidence but unconfirmed.**
9. **Qubee minimal-pair glosses are unconfirmed.** The orthographic contrast the
   code relies on does not depend on them.
10. **`gaz_Latn`'s adequacy for our corpus is unresolved.**
11. **The NLLB-200 3.3B parameter discrepancy (~4,394M derived vs "3.3B") is
    unexplained.** Does not affect the project.

**Of the data:**

12. **Both high-quality sources are English-pivoted.** TICO-19 and FLORES-200
    are translations of common English sources, so training and evaluation data
    inherit English phrasing. This does **not** violate the no-pivot rule, which
    governs translation time, but it is a disclosed limitation.
13. **FLORES-200 is NLLB-200's own benchmark**, so our baseline is plausibly
    flattered. The B0-vs-B1 comparison stays valid; claims about NLLB's general
    quality do not.
14. **Post-filtering yield is unknown and deliberately unpredicted.**

---

## 13. Blockers and unresolved questions

### Blockers

| # | Blocker | Impact | Next step |
|---|---|---|---|
| **B1** | **No confirmed competent Afaan Oromoo speaker.** None for Amharic either | **Blocks** human evaluation, most morphological error analysis, the `gaz_Latn` question, and the Somali confirmation. **Largest methodological risk** | Recruit before Round 03; the assignment requires "human evaluation by competent language speakers" |
| **B2** | **EthioMT's actual release unverified** | The only candidate that might supply substantial non-mined direct data | Locate the release; check for an am–om subset, size, licence |
| **B3** | **AAU Parallel Corpora not located.** The assignment names it; no accessible canonical endpoint found | A named source is missing from the registry | Institutional request; **documented rather than silently dropped** |
| **B4** | **No external baseline exists for our pair** | Our own B0 must carry all comparative weight | Produce B0 first in Round 03 |

### Unresolved questions

**Models:** mBART-50's Ethiopic vocabulary coverage is unmeasured (measurable
without training); mBART-50 extension may exceed our budget; language-embedding
initialization is an open choice; no EthioLLM checkpoint assessed as an MT
initialization.

**Data:** OPUS-NLLB's upstream licence is undeclared; filtering yield unknown;
no non-English-pivoted direct am–om corpus found at all; bilingual news archives
unsurveyed (requires robots.txt and terms review).

**Linguistics:** should ኸ (KXA) be folded? How is digraph gemination written?
How should U+2019 be disambiguated in mixed text? Which Amharic orthographic
variants actually occur, and how often?

**Project:** the repository licence is **deliberately unset** pending the
owner's decision. Recommendation: CC-BY-NC-4.0 for any released model (forced by
NLLB's licence) and MIT or Apache-2.0 for the code. **No licence file added.**

---

## 14. Assignment requirement coverage

| Requirement | Round 01 status | Where |
|---|---|---|
| NLLB-200 | ✅ Investigated; selected primary; both codes verified | [model-landscape](../research/model-landscape.md), ADR-002 |
| mBART-50 | ✅ Investigated; 52 codes extracted; gap confirmed; extension method cited | [model-landscape](../research/model-landscape.md) §3 |
| SentencePiece tokenization | ✅ Researched; vocab sizes verified | Planned: E2, Round 02 |
| HF `Seq2SeqTrainer` | ✅ **Verified present at v5.26.0** | [ROUND_01_EVIDENCE](ROUND_01_EVIDENCE.md) §4 |
| Parallel sentence collection | ✅ Full inventory with verified counts | [dataset-registry](../research/dataset-registry.md) |
| Data scraping | ⏳ Not performed; ethics and alignment rules specified first | [ethics](../methodology/ethics-and-licensing.md) §5 |
| **Amharic Fidel normalization** | ✅ **Implemented and tested** | `normalization/amharic.py`, 27 tests |
| **Afaan Oromoo Qubee normalization** | ✅ **Implemented and tested** | `normalization/oromo.py`, 33 tests |
| Subword tokenizer training / vocab adaptation | ✅ Designed, with abort points | E2, E4 |
| PEFT / model adaptation | ✅ LoRA selected on memory arithmetic | ADR-002, E3 |
| **BLEU and chrF++ evaluation** | ✅ Protocol defined; **chrF++ `word_order=2` trap found and documented** | [evaluation-protocol](../methodology/evaluation-protocol.md) §2 |
| Morphological error analysis | ✅ 10-class taxonomy over observable categories | [evaluation-protocol](../methodology/evaluation-protocol.md) §8 |
| TensorBoard / W&B logs | ✅ Decided: TensorBoard default | ADR-004 |
| Gradio or Streamlit deployment | ⏳ Round 04. **Gradio already drove the Python version** | ADR-001 |
| **No English pivot** | ✅ **Mechanism verified in tokenizer source** | [system-architecture](../architecture/system-architecture.md) §3 |
| Demo: raw vs normalized | ✅ Enabled — `NormalizationResult` carries raw + per-rule edits | `normalization/rules.py` |
| Demo: subword visualization | ⏳ Round 02 (E2) | — |
| Demo: actual training curves | ⏳ Round 03 | ADR-004 |
| Demo: interactive translation | ⏳ Round 04 | — |

Round 01 deliberately excluded dataset downloads, GPU training and frontend
work, per §3 of the brief. ⏳ items are correctly out of scope for this round,
not omissions.

### Round 01 acceptance criteria

| Criterion | Met | Evidence |
|---|---|---|
| Coherent repository structure | ✅ | §4 |
| Reproducible Python toolchain | ✅ | `uv.lock`; `uv lock --check` exit 0; 160 packages |
| Foundational checks pass | ✅ | 5 gates, all exit 0; 80 tests; 98% coverage |
| Requirements mapped to milestones | ✅ | This section |
| Model support investigated and evidenced | ✅ | 3-source verification; mBART gap extracted from source |
| Dataset candidates documented | ✅ | 12 candidates with verified counts |
| Experimental methodology defined | ✅ | B0 + E1–E6, falsification criteria stated |
| Research limitations disclosed | ✅ | §12, §13; three-tier labelling throughout |
| No unsupported training/evaluation claims | ✅ | No score appears anywhere in the repository |
| Ready for Round 02 | ✅ | §15 |

---

## 15. Recommended Round 02 plan

Ordered so the cheapest decisive measurements come first.

**1 — Verify EthioMT (B2).** Highest value, lowest cost. Does a direct am–om
subset exist? Size, licence, alignment quality? This changes the data strategy
more than anything else available.

**2 — Measure tokenizer coverage (E2). No GPU, no training.**
Fertility, character coverage, digraph and doubling integrity for **both**
NLLB-200 and mBART-50. This answers the mBART-50 feasibility question in
ADR-002 before any compute is committed, and produces the subword visualization
the demonstration requires.

**3 — Acquire and register data.** TICO-19 (CC0, easy) and FLORES-200 (gated —
needs `HF_TOKEN` with accepted terms). Write manifests with checksums. Commit
no corpora.

**4 — Build `collection` and `collection.filtering`.** LID on both sides,
structural filters from measured distributions, cross-source deduplication,
decontamination against FLORES-200 devtest. **Report per-stage rejection
counts** — the yield is a deliverable, not an implementation detail.

**5 — Native-speaker spot-check.** A random sample of mined data, to quantify
the contamination rate and confirm the Somali reading. Depends on B1.

**6 — Begin recruiting for B1.** It gates human evaluation in Round 03, so
starting in Round 02 is already late.

**7 — Pursue AAU Parallel Corpora (B3)** via institutional request.

Deliberately deferred: all GPU training (Round 03), the Gradio app (Round 04),
back-translation (needs a working reverse model).

**Round 02 should not begin until this round is reviewed and the branch is
approved for push.**

---

## 16. Status: CONDITIONAL PASS

**Why not PASS.** Four blockers remain, and one is structural rather than
procedural: **no competent speaker of either language is confirmed** (B1). The
assignment requires human evaluation by competent speakers and a morphological
error analysis; neither is achievable without B1, and no amount of engineering
substitutes for it. B2 (EthioMT unverified) and B3 (AAU corpora not located)
mean the data picture is incomplete, and B4 means we have no external baseline.

**Why not FAIL.** Every Round 01 acceptance criterion is met with evidence. All
five verification gates pass; 80 tests pass with 98% coverage and the critical
invariants are mutation-proven; 27 citations are verified against primary
sources; both language identifiers are confirmed from three independent sources;
the complete public dataset inventory is established with API-verified counts;
the methodology is defined in advance, including what would falsify the premise;
and no unsupported claim appears anywhere in the repository.

Round 01 also found four things that would each have cost real time or produced
a wrong published number later: the Gradio version ceiling, the chrF++
`word_order` default, the absence of Unicode homophone folding, and the
contamination sitting in the mined corpus's best rows.

**The repository is ready for Round 02.** The blockers are recorded as blockers
rather than worked around, which is the correct state for a research project at
the end of its foundation round.
