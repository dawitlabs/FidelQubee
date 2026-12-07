# Round 02 report — Corpus Engineering

**Classification: CONDITIONAL PASS**

Every mandated deliverable was built, measured and tested. The condition is not
a gap in the work; it is that the central quality question of the round —
whether the Afaan Oromoo in this corpus is good, and whether it is the variety
`gaz_Latn` targets — **cannot be answered without native speakers, and none have
reviewed it.** The instrument is built and the sample drawn. No human has filled
a single cell.

Evidence for every number: [`ROUND_02_EVIDENCE.md`](ROUND_02_EVIDENCE.md).
Round 01 corrections: [`ROUND_01_REMEDIATION.md`](ROUND_01_REMEDIATION.md).

---

## 1. The headline results

| | Round 01 believed | Round 02 measured |
|---|---|---|
| Usable direct am–om pairs | "~3,000" | **14,236** |
| Prior direct am–om scores | "none exist" | **four studies, one with NLLB baselines on our exact pair** |
| AAU corpus | "could not be located" | public GitHub repo, **11,457 pairs**, acquired |
| EthioMT | "unverified, highest priority" | **resolved: English-paired only, no am–om subset** |
| mBART-50 Ethiopic support | open question | **resolved: declares neither language** |
| FLORES-200 splits | 997 / 1,012 / 992 / 3,001 misstated | **corrected and used correctly** |

The Round 01 figure of ~3,000 usable pairs was wrong by **4.7×**. It was wrong
because the inventory was OPUS-only and the AAU corpus was recorded as
unlocatable when it is a public GitHub repository.

## 2. What was delivered

| Phase | Deliverable | Status |
|---|---|---|
| A | Round 01 remediation, four items | Done, committed separately |
| B | Reproducible acquisition pipeline, 7 sources | Done; 5 complete, 2 blocked and **reported as failures** |
| C | Canonical schema, JSONL, atomic writes, validation | Done |
| D | Real web acquisition, robots-respecting | Done, with an unexpected finding (§5) |
| E | Language identification, measured, with a negative control | Done; 0.9985 accuracy |
| F | Normalization + filtering, evidence-driven thresholds | Done; one threshold changed by measurement |
| G | Leakage prevention | Done, **and it caught a real leak** (§4) |
| H | Measured statistics, machine-readable + charts | Done; 9 charts, local HTML |
| I | Tokenizer feasibility, no GPU, no large downloads | Done; settles the mBART question |
| J | Human-evaluation instrument + stratified sample | Built; **awaiting participants** |
| K | Unit + integration tests, adversarial fixtures, mutation-proven gates | Done; 389 tests |
| L | Documentation | Done |

## 3. The corpus

**14,236 clean direct Amharic ↔ Afaan Oromoo pairs**, from 223,434 candidates.

| Dataset | Records | Clean | Domain | Licence | Oromo/Amharic tokens |
|---|---|---|---|---|---|
| `aau_jw_bible` | 7,917 | 7,834 | religious | **none declared** | 1.345 |
| `aau_jw_daily` | 3,540 | 3,417 | religious | **none declared** | 1.216 |
| `tico19` | 3,071 | 2,985 | public health | CC0-1.0 | 1.040 |
| `jeremaion_mt` | 208,906 | **0** | mixed | none | 1.262 |

Splits: **train 10,932 · validation 569 · test 2,735**, assigned by hashing
`doc_id` with SHA-256 and a fixed seed. FLORES-200 dev + devtest (2,009 pairs)
reserved before anything else and never touched. TICO-19's official `test` split
is forced to `test` at load time, and the splitter never overrides an upstream
assignment.

Composition, because the headline totals hide something Round 03 needs to know:

| Dataset | train | validation | test |
|---|---|---|---|
| `aau_jw_bible` | 7,050 | 392 | 392 |
| `aau_jw_daily` | 3,063 | 174 | 180 |
| `tico19` | 819 | **3** | 2,163 |

**The validation split has only 3 TICO-19 records.** Two causes, both correct
behaviour: TICO-19's official test split is reserved whole, and TICO-19 is the
one source with real document structure (32 groups, largest 425), so its
remaining documents land together rather than spreading. The consequence is
real — model selection on public-health text is effectively impossible with 3
validation records, and Round 03 must either accept that or re-split TICO-19's
`dev` documents deliberately rather than by hash.

Two independent corroborations that the data is what it claims to be:

- The two AAU directories measure **7,917 + 3,540 = 11,457 lines**, *exactly* the
  count Teferra Abate et al. (2018) report for their corpus.
- `aau_jw_bible` measures **1.345** Oromo tokens per Amharic token; the same
  paper reports **1.31**. Two independent measurements within 3%.

## 4. The most important result: the leakage gate failed, for a real reason

Phase G asked for leakage prevention. The gate was built, reported zero, and
zero was not trustworthy — a check that has never failed is not a check.

So the gate was strengthened to look for **single-sided** overlap: a training
pair reusing a held-out *sentence* on one side, with a different translation on
the other. The pair-level check cannot see that, and the final gate must not be
weaker than the decontamination stage it backstops.

It then **failed the production build**:

```
LeakageError: 2 training record(s) reuse a held-out sentence on one side
```

Both are `aau_jw_bible` records in which **two different Amharic verses carry one
Afaan Oromoo translation**. Deduplication keys on the pair, so they are not
duplicates and both survived; `aau_jw_bible` has no document structure at all
(every record is its own group), so the splitter assigned the copies
independently and the Oromo target landed in training *and* in test.

A new pipeline stage demotes the training copy in favour of the held-out one, and
the gate now passes. The stage, the gate and the failure mode are all tested.

**This is the round's strongest evidence that the pipeline is real.** It found a
subtle, genuine contamination that every coarser check reported as clean.

## 5. Phase D produced a finding, not just a demonstration

The scraper works: `robots.txt` fetched and honoured (failing **closed** when
unreachable), rate limit at the declared crawl delay or our floor, bounded
sitemap discovery, real article text extracted, output quarantined as candidates
and never written to the corpus.

What it found was not the plan. Across **~15,000 sampled URLs** from
`fanamc.com` — a major Ethiopian broadcaster publishing in seven languages —
**zero Afaan Oromoo articles are sitemap-discoverable**, against tens of
thousands of Amharic ones. The `/afaanoromoo/` section exists in the site's
navigation; its content is in no sitemap.

That is this project's premise, measured on a live site: the low-resource
condition is not only a shortage of parallel data, it is a shortage of
*discoverable monolingual* data.

`assess_parallelism` returns `parallel = False` unconditionally, as the brief
requires. Co-publication is not translation.

## 6. Language identification: the negative control is the point

| Task | Accuracy |
|---|---|
| Five-way language identification (amh/gaz/som/tir/eng) | **0.9985** |
| Unicode script detection only (Ethiopic vs Latin) | **0.9169** |

Both on the same 10,500 held-out TICO-19 sentences. The second row is a
*different and easier question* and still gets 8.3% wrong — and even a perfect
score there would leave Oromoo/Somali and Amharic/Tigrinya untouched, because
those pairs share a script by definition. That is the measured content of
"script checks alone are insufficient".

Somali misidentified as Afaan Oromoo — the contamination ADR-003 found in
OPUS-NLLB's top-scoring rows — occurs **once in 10,500**. Short text degrades
predictably (0.713 at one word) and the detector **abstains** rather than
guessing.

Applied to the corpus, its disagreements concentrate exactly where provenance
predicts: `jeremaion_mt` shows **2.38%** Tigrinya on the Amharic side and
**1.22%** Somali on the Oromo side, against 0.06% and 0.13% for `aau_jw_bible`.

## 7. Tokenizer feasibility settles Round 01's open question

| | NLLB-200 distilled 600M | mBART-large-50 |
|---|---|---|
| Declared language codes | **202, incl. `amh_Ethi` + `gaz_Latn`** | **52, incl. neither** |
| Oromo tokens/word | **1.862** | **2.601** |
| Oromo single-piece words | **48.2%** | **18.6%** |
| Licence | **CC-BY-NC-4.0 (non-commercial)** | MIT |

**NLLB-200 is the only viable base**, and it fragments Oromo *less* than Amharic
(ratio 0.85) — the asymmetry runs opposite to the data asymmetry. mBART-50 would
need vocabulary extension, embedding adaptation **and** two new language tokens.

The licence matters for the final deliverable: NLLB-200 is **non-commercial**.
That is a constraint on what the Round 10 web application may be, and it needs
an explicit decision.

Coverage does not prove translation feasibility. Yeswa-Stories reports NLLB
scoring **BLEU 1.31–4.53** on this exact pair while representing both languages
in its vocabulary.

## 8. Quality evidence worth keeping

- **`jeremaion_mt` is excluded in full** — 208,906 records — because its own
  README says it is machine-translated. Training on another system's output
  would make this a distillation, not a model adaptation. Its measured
  properties confirm the claim: **30.96%** internal exact-duplicate rate against
  0.03–0.54% for every human-translated source.
- **A systematic defect in the AAU Oromo side**: the `digit_mismatch` rule found
  numerals stripped from the Oromo in **68 of 3,521** `aau_jw_daily` records and
  **0** in `aau_jw_bible`, consistent with the repository's own `action_log`.
- **One threshold was changed by measurement, not taste.**
  `min_expected_script_fraction` 0.80 → 0.50, after measuring that genuine
  Amharic prose never falls below 0.875 in the religious corpus while TICO-19's
  tail is legitimate technical vocabulary (`ACE2`, drug names). Flags 325 → 55.
- **Two corruption classes were found in TICO-19 and are now caught**: mojibake
  (`ያልሆነâ€`) and Python `bytes`-repr leaks (`b'Coronaviruses`). 13 records, all
  previously passing as clean. The `b'` pattern is deliberately narrow because
  Oromo writes the hudhaa with an apostrophe.
- **`om:normalize_hudhaa` fired 24,191 times**, confirming apostrophe-variant
  inconsistency as a real, large property of the data.

## 9. Limitations and blockers

**Blockers needing the owner:**

1. **No native speaker has reviewed anything.** The worksheet is drawn and
   empty. Until it is filled, no claim about Oromo quality, adequacy, fluency or
   dialect is supportable. *This is the condition on the CONDITIONAL PASS.*
2. **Whether the corpus is `gaz_Latn` (West Central Oromo) is unknown.** TICO-19
   labels its Oromo as the macrolanguage `om`. This decides whether NLLB's
   language token is even the right one.
3. **Yeswa-Stories is access-blocked** under a NOODL licence. It publishes NLLB
   baselines on our exact pair — the most directly comparable prior work there
   is. Whether to contact the authors is the owner's call.
4. **NLLB-200 is CC-BY-NC-4.0.** A decision is needed about the web application.
5. **The AAU corpus carries no licence.** Used locally, never redistributed. No
   repository licence has been added, as instructed.

**Limitations, stated plainly:**

6. **79% of the clean corpus is religious text** (11,251 of 14,236). No amount of
   filtering fixes domain skew.
7. **Both high-trust sources are English-pivoted.** Recorded per record in
   `align_method`, not hidden. The rule governs translation time, not corpus
   provenance, but the training data inherits English phrasing.
8. **LID accuracy on *this* corpus is unmeasured** — 0.9985 was measured on
   TICO-19's clean prose.
9. **Near-duplicate recall is unknown.** Shingle blocking can miss a pair whose
   beginnings differ entirely. Not described as exhaustive.
10. **Pretrained-model contamination cannot be ruled out.** NLLB-200 trained on
    web crawl. We can only say *our* pipeline does not leak.
11. **No comparison against NLLB LID or GlotLID.** Both ~1.1–1.2 GB on a
    ~705 KB/s link.
12. **Only one new dependency was added this round**: `beautifulsoup4`, for HTML
    extraction. `lxml` was briefly added and then **removed** once it proved
    unused — the scraper parses HTML with BeautifulSoup's built-in
    `html.parser` and sitemaps with the standard library's `ElementTree`.
    `sentencepiece` was added for the tokenizer analysis, which avoids pulling
    `torch`.

## 10. Constraints honoured

- No model trained. No web application built. No GPU purchased.
- Nothing pushed or merged. All work is local commits on
  `round-01-foundations`.
- No AI agent instructions, configs, logs or metadata committed — verified by
  gate.
- No repository licence added.
- No corpora, checkpoints or tokenizer binaries committed — verified by gate.
- The ten-round roadmap is unchanged. **Round 03 was not begun.**
- No fabricated citation, dataset size, score or human label anywhere.

## 11. What Round 03 will need

Not started, listed so the handover is clean:

1. A decision on items 1–4 of §9.
2. A measured B0 baseline: NLLB-200 zero-shot on the held-out test set, which is
   directly comparable to Yeswa-Stories' published 4.53 / 1.31.
3. Domain balance, which means either accepting religious skew as a stated
   limitation or acquiring non-religious direct pairs.
