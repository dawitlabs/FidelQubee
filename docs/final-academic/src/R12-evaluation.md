# Benchmarking and Evaluation

## Benchmarking

Benchmarking scores a system on a fixed, public test set with a fixed metric configuration,
so the result can be reproduced and compared. Three conditions make a benchmark score
meaningful: the test sentences were never trained on, the metric configuration is published,
and the score is compared with a baseline measured the same way.

## Why FLORES-200

FLORES-200 provides professional human translations of the same English-origin sentences
into about 200 languages, including both `amh_Ethi` and `gaz_Latn`, in several domains
(news, travel, encyclopaedic). Because every language has the same sentences, it measures
the direct pair without an English reference. It has public dev (997) and devtest (1,012)
splits. The alternatives were weaker: TICO-19's test split is single-domain (COVID-19);
the project's own test split is mostly public health and religious text; and published
prior-work test sets are unavailable or unspecified.

## Training, validation and test data

@@tbl splits | The three roles of data and where each comes from.
| Role | Data | Size | Used for |
|---|---|---:|---|
| Training | authorized pairs (TICO-19 train, Wikimedia) | 1,820 directional examples | gradient updates |
| Validation (development) | authorized development examples | 248 examples (eval loss); 32 sentences per direction scored | checkpoint selection only |
| Test | FLORES-200 devtest | 1,012 per direction; 40 scored | the final comparison only |

The test set never influences any decision. Checkpoints are selected on development data
with a registered rule (greedy decoding, balanced on the weaker direction, 0.5-point
regression tolerance).

## Metrics

**BLEU** (Papineni et al., 2002) is the geometric mean of clipped n-gram precisions
$p_n$ for $n = 1 \ldots 4$, times a brevity penalty BP that punishes short output:

@@eq bleu
$$\mathrm{BLEU} = \mathrm{BP} \cdot \exp\left(\frac{1}{4}\sum_{n=1}^{4} \log p_n\right), \qquad \mathrm{BP} = \min\left(1,\; e^{1 - r/c}\right)$$

where $c$ is the hypothesis length and $r$ the reference length. **chrF** (Popovic, 2015) is
an F-score over character n-grams (up to 6), weighting recall $\beta = 2$ times as much as
precision:

@@eq chrf
$$\mathrm{chrF}_{\beta} = (1 + \beta^{2})\, \frac{\mathrm{chrP} \cdot \mathrm{chrR}}{\beta^{2}\, \mathrm{chrP} + \mathrm{chrR}}$$

**chrF++** (Popovic, 2017) adds word unigrams and bigrams to chrF. **spBLEU** (NLLB Team et
al., 2022) computes BLEU after tokenizing with the FLORES-200 SentencePiece model, so
languages without whitespace conventions are scored consistently.

## Why chrF++ is the primary metric

Amharic and Afaan Oromoo build long words from stems and affixes. A translation with the
right stem and a wrong suffix scores zero for that word in BLEU but keeps most of its
character n-grams in chrF++. At low quality this is the difference between a metric that can
rank systems and one that cannot: Mamo and Nigatu (2026) report BLEU 4.53 with chrF 40.29 for
the same direction. The project reports chrF++ as primary, sets `word_order=2` explicitly
(sacreBLEU's `CHRF` defaults to 0, which is plain chrF), and publishes the sacreBLEU
signature with every score (Post, 2018).

A score is read against its own floor: the score obtained by pairing each output with a
random reference. Measured floors are 16.39 chrF++ into Afaan Oromoo and 5.67 into Amharic;
copying the source scores under 1.2.

## Paired bootstrap confidence intervals

The two systems are scored on the same sentences, aligned by identifier. The sentences are
resampled with replacement 1,000 times; for each resample $S^{(b)}$ the score difference is
computed, and the 2.5th and 97.5th percentiles form a 95% confidence interval:

@@eq bootstrap
$$\Delta^{(b)} = \mathrm{score}_{B1}(S^{(b)}) - \mathrm{score}_{B0}(S^{(b)}), \qquad \mathrm{CI}_{95} = [\Delta^{(25)},\; \Delta^{(975)}]$$

**Decision rule (registered before measurement):** an improvement is claimed only if the
interval excludes zero.

## Approximate randomization testing

Under the null hypothesis that the systems are interchangeable, swapping their outputs on
any sentence should not matter. Each sentence's outputs are swapped with probability one
half, $R = 1{,}000$ times, and the p-value is the share of shuffles whose difference is at
least as large as the observed one:

@@eq ar
$$p \approx \frac{1 + \#\{ r : |\Delta^{(r)}| \geq |\Delta_{\mathrm{obs}}| \}}{1 + R}$$

With $R = 1{,}000$ the smallest reportable p is about 0.001. With 40 sentences, the bootstrap
cannot resolve differences smaller than about half a chrF++ point.
