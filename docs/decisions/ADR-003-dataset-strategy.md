# ADR-003: Dataset strategy

- **Status:** Accepted
- **Date:** 2026-12-07
- **Round:** 01

## Context

Verified in Round 01 from the OPUS API — this is the complete public inventory
for the `am`–`om` pair:

| Corpus | Alignment pairs | Nature |
|---|---|---|
| NLLB | **109,805** | Machine-mined |
| tico-19 | **3,071** | Human-translated (from English) |
| MultiCCAligned | 907 | Machine-mined |
| wikimedia | 748 | Mixed |
| XLEnt | 385 | Entity-level, not sentences |
| Ubuntu | (empty) | Localization strings |
| **Total** | **114,916** | |

For comparison, the same API reports **am–en at 16,835,878** pairs. Our pair has
roughly **0.7%** of that.

Three findings shape the decision:

1. **~95% of the volume is one mined corpus**, and only ~3,071 pairs are
   human-translated.
2. **The mined corpus is contaminated.** Inspecting its *highest-scoring* rows
   found two of three had a non-Afaan-Oromoo target (apparently Somali). So
   margin-score filtering alone cannot fix it.
3. **`michsethowusu/amharic-oromo_sentence-pairs` is not an independent corpus.**
   Its 109,805 rows exactly match the OPUS-NLLB count, and it carries a LASER-style
   `score` column. It is a repackaging, with no declared licence.

Also verified: `Walelign/EthioMT` on the Hub is **not** the EthioMT paper corpus
— it is an English→Amharic gender-bias set with no Afaan Oromoo at all.

## Decision

**A tiered strategy that separates trust levels, with evaluation data
structurally isolated from training data.**

| Tier | Sources | Use |
|---|---|---|
| **Evaluation only** | FLORES-200 dev + devtest | **Never trained on** |
| **High trust** | TICO-19 (3,071, CC0) | Train, validate, held-out slice |
| **Low trust** | OPUS-NLLB (109,805), MultiCCAligned (907), wikimedia (748) | Train **only** after LID + dedup + decontamination |
| **Excluded** | XLEnt (entity-level), Ubuntu (empty) | Not used |
| **To verify** | EthioMT paper corpus | **Highest-priority Round 02 task** |

Mandatory pipeline stages, in order: language identification on **both** sides →
structural filters → cross-source deduplication → decontamination against
FLORES-200 → normalization → document-level split.

**No corpus is committed.** The registry stores identifiers, counts, licences
and checksums.

## Rationale

1. **Score thresholds are demonstrably insufficient.** The contamination sits in
   the top-scoring rows, so LID on both sides is mandatory, not optional.
2. **Evaluation isolation must be structural.** FLORES-200 is NLLB-200's own
   benchmark and the mined data is web-crawled, so overlap is plausible.
   Decontamination is a pipeline stage, not a review step.
3. **Mixing trust levels would hide the problem.** Keeping TICO-19 separate lets
   us report in-domain results on trustworthy data and detect when mined data
   helps volume but hurts quality.
4. **Document-level splitting matters at this scale.** TICO-19 has 30 documents;
   sentence-level splitting would leak across the split and inflate scores.
5. **Undeclared licence means no redistribution.** Research use is fine;
   rebundling is not. Hence a registry rather than a data directory.
6. **We will not predict the filtering yield.** How many of the 109,805 pairs
   survive is a Round 02 measurement and a reportable result.

## Alternatives considered

| Option | Why rejected |
|---|---|
| Use all 114,916 pairs as-is | Verified wrong-language contamination; would train on broken data |
| Filter by margin score alone | Contamination is in the top-scoring rows |
| Use only TICO-19 (~3,071) | Safest but probably too little to fine-tune on; discards possibly-salvageable volume. Kept as a fallback arm |
| Trust `michsethowusu/...` as a 109,805-pair corpus | It is OPUS-NLLB repackaged, with no licence |
| Treat `Walelign/EthioMT` as EthioMT | Different dataset; no Afaan Oromoo |
| Scrape bilingual news immediately | Co-published articles are **not** necessarily translations. Needs alignment verification and a terms-of-use review first |
| Commit the corpora for reproducibility | Licences forbid it; also bloats a public repository |
| Back-translation now | Needs a working reverse model. Deferred past Round 02 |

## Consequences

**Positive:** evaluation integrity is structural; trust levels stay visible in
results; the registry makes provenance auditable without redistributing data;
the pipeline reports per-stage rejection counts as evidence.

**Negative:** usable training data may be far smaller than 114,916 — possibly
close to TICO-19's 3,071 — and **we will not know until filtering is
measured.** LID for Afaan Oromoo versus Somali is genuinely hard, since both are
Cushitic and Latin-script, so script checks cannot separate them. Both
high-quality sources are **English-pivoted**, so training data inherits English
phrasing; this is a disclosed limitation, not a rule violation, because the rule
governs translation time.

## Unresolved

1. **EthioMT's actual release is unverified** — does a direct am–om subset exist, how large, what licence?
2. **AAU Parallel Corpora could not be located.** The assignment names it; no accessible canonical endpoint was found. Likely needs an institutional request. **Documented as a blocker, not silently dropped.**
3. **OPUS-NLLB's upstream licence is undeclared.**
4. **Post-filtering yield is unknown.**
5. **The Somali identification needs native-speaker confirmation.**
6. **No non-English-pivoted direct am–om corpus has been found at all.**
