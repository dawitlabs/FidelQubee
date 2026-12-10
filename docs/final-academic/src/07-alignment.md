# Parallel Alignment and Data Mining

Chapter 5 established that direct Amharic-Afaan Oromoo parallel data is scarce and that the
largest available collection is machine-mined and contaminated. This chapter is about
manufacturing parallel data from material that is not yet parallel: aligning documents,
aligning sentences within them, scoring candidate pairs, and mining pairs out of two
English-pivoted corpora by joining on their shared English side.

The chapter states what is built and measured, and what is specified and not yet run. The
alignment scorer and its negative controls are built and measured. The pivot join is
specified, its input corpora are on disk, and it has not been run.

## From comparable to parallel

Three kinds of material exist, and they need different work.

- **Parallel.** Sentence pairs already asserted to be translations. The project's acquired
  corpus is of this kind; the work is verification, not alignment.
- **Comparable.** Documents about the same topic in two languages, not translations of each
  other. The Afaan Oromoo and Amharic sections of a news site are comparable at best.
- **Pivoted.** Two parallel corpora sharing a third language. English-Amharic and
  English-Oromo data together imply Amharic-Oromo pairs wherever the English sides coincide.

The project's measured web discovery (Chapter 5) found comparable material and zero parallel
pairs, which is why the pivot route is the one being built: it converts data that exists into
data that is needed, without asking anyone for new translations.

## Document alignment

Before sentences can be aligned, documents must be. The signals available, in increasing
order of cost:

1. **URL structure.** Many multilingual sites encode the language in the path or host, so a
   document and its counterpart differ by one path segment. This is nearly free and nearly
   always available where it applies at all.
2. **Publication date and metadata.** A narrow date window plus matching numerals in the body
   is a strong filter in news text.
3. **Structural fingerprints.** Paragraph counts, sentence counts and the sequence of
   numerals form a signature that survives translation.
4. **Lexical overlap through a dictionary or a pivot.** The most expensive and the most
   reliable, and the only one that works when the sites are not mirrors of each other.

For the pivot route, document alignment is free: the English sides are already aligned to
their respective targets inside each source corpus, so joining on English gives document
correspondence for nothing.

## Sentence alignment

Within an aligned document pair, sentence correspondence is not one-to-one: translators
split, merge and reorder. The classical formulation searches for the alignment that maximizes
a product of per-bead probabilities, where a bead is a group of sentences on each side, and
is solved by dynamic programming over the two sentence sequences. The cost of a bead combines
a length model and, where available, a lexical model.

The length model exploits the fact that translations have correlated lengths. The project
measured this correlation for the pair directly: 214,335 Afaan Oromoo tokens against 163,816
Amharic tokens over the same 11,457 sentences in the 2018 corpus, a token ratio of 1.31,
against a ratio of 1.41 measured independently on OPUS data in Round 01. The two agree in
direction and in rough magnitude, which is what a length model needs.

The lexical model is where IBM Model 1 enters.

## IBM Model 1

IBM Model 1 is the simplest of the five models of Brown et al. (1993), and the one this
project uses, because what is wanted is not a translation system but a measure of how well
two sentences explain each other lexically.

### The model

Let $e = (e_1, \ldots, e_l)$ be a sentence in one language and $f = (f_1, \ldots, f_m)$ a
candidate translation. An alignment $a = (a_1, \ldots, a_m)$ assigns each target position
$j$ a source position $a_j \in \{0, 1, \ldots, l\}$, where 0 is a null source token.
Model 1 assumes every alignment is equally likely a priori and that each target word depends
only on the source word it is aligned to:

@@eq m1-joint
$$P(f, a \mid e) = \frac{\epsilon}{(l+1)^{m}} \prod_{j=1}^{m} t(f_j \mid e_{a_j})$$

Summing over all alignments would be exponential, but because each target word's alignment is
independent of the others, the sum factorizes:

@@eq m1-marginal
$$P(f \mid e) = \sum_{a} P(f, a \mid e) = \frac{\epsilon}{(l+1)^{m}} \prod_{j=1}^{m} \sum_{i=0}^{l} t(f_j \mid e_i)$$

This swap of a sum over alignments for a product of sums is the property that makes Model 1
tractable, and it is the reason Model 1 and not a higher model is the right tool for scoring
millions of candidate pairs.

### Training by expectation-maximization

The translation table $t(f \mid e)$ is unknown and so are the alignments. EM estimates both,
alternating between computing expected alignments under the current table and re-estimating
the table from those expectations.

**E step.** For each sentence pair, the posterior probability that target word $f_j$ aligns
to source word $e_i$ is the normalized translation probability:

@@eq m1-estep
$$P(a_j = i \mid f, e) = \frac{t(f_j \mid e_i)}{\sum_{i'=0}^{l} t(f_j \mid e_{i'})}$$

**M step.** Accumulate those posteriors as expected counts and normalize:

@@eq m1-mstep
$$t(f \mid e) \leftarrow \frac{c(f \mid e)}{\sum_{f'} c(f' \mid e)}, \quad c(f \mid e) = \sum_{(e,f) \in D} \sum_{j : f_j = f} \sum_{i : e_i = e} P(a_j = i \mid f, e)$$

@@fig em-loop | The expectation-maximization loop for IBM Model 1, as this project uses it. The output is a translation table used as an alignment score, not as a translation system. Model 1's objective is convex, so the loop converges to a global optimum regardless of where it starts. **CONCEPTUAL.** | em-loop.dot | 56%

Model 1's likelihood is convex in $t$, so EM converges to a global optimum and the uniform
initialization is not a limitation. That is a property Models 2 and above lose, and another
reason to stop at Model 1 for a scoring application.

### A worked micro-example

Two sentence pairs, two words each, to make the mechanism concrete.

```
pair 1:   e = (the, house)      f = (das, Haus)
pair 2:   e = (the, book)       f = (das, Buch)
```

Initialize every $t(f \mid e)$ uniformly at 1/3 over the three target types. In the first
E step, `das` is equally explained by both source words in both pairs, so it contributes 0.5
to each; `Haus` is equally explained by `the` and `house`, and `Buch` by `the` and `book`.
After the M step, `the` has accumulated counts from `das` twice and from `Haus` and `Buch`
once each, so $t(\mathrm{das} \mid \mathrm{the})$ rises while
$t(\mathrm{Haus} \mid \mathrm{the})$ falls. By the third iteration
$t(\mathrm{Haus} \mid \mathrm{house})$ dominates, because `house` only ever co-occurs with
`Haus`. The model learns the correspondence from co-occurrence alone, with no dictionary and
no supervision, which is exactly what is needed for a language pair with no dictionary.

## From a score to a mining decision

A candidate pair is scored by combining, with the weights fixed before measurement:

- the Model 1 log probability in both directions, averaged, so the score is symmetric;
- the length ratio, against the measured 1.31 to 1.41 band;
- the digit-sequence agreement, which is near-free and highly discriminative in news text;
- language identification confidence on both sides, which is mandatory and not a tiebreak.

A threshold on this score decides acceptance. The threshold is where mining goes wrong, and
Chapter 5 established why: in the OPUS mined corpus, two of the three *highest*-scoring pairs
are wrong-language. **A margin score cannot be trusted to rank by correctness if the scorer
is blind to the error in question.** The project's response is to validate the scorer against
the errors it must catch, before using it.

## What the alignment scorer actually detects

Eight negative controls were constructed, each a corruption of genuine pairs that a scorer
must be able to detect. The scorer was fitted and then measured on held-out data.

@@fig alignment-controls | Alignment scorer performance against eight negative controls, fitted and held out. **MEASURED**, Round 03. The last two controls fall below chance on held-out data: the scorer cannot detect a flipped negation. | charts/round-03/alignment-negative-controls.svg | 92%

@@tbl alignment-controls | The eight negative controls and the scorer's area under the ROC curve on each. **MEASURED**: `docs/charts/round-03/statistics.json`. An AUC of 0.5 is chance. The two bold rows are the chapter's most important result.
| Negative control | Fitted AUC | Held-out AUC | Below chance |
|---|---:|---:|---|
| shuffled | 1.0000 | 0.9185 | no |
| length-matched | 1.0000 | 0.9079 | no |
| lexical neighbour | 0.9994 | 0.8443 | no |
| same document | 1.0000 | 0.8323 | no |
| truncated target | 0.8178 | 0.6137 | no |
| numeral corrupted | 0.6148 | 0.5243 | no |
| **negation flipped** | 0.5078 | **0.4870** | **yes** |
| **Amharic negation removed** | 0.6207 | **0.4902** | **yes** |

Read from the top, the table says the scorer does what it was built to do: it separates
genuine pairs from shuffled ones, from length-matched impostors, from lexical neighbours and
from other sentences in the same document, all with held-out AUC above 0.83.

Read from the bottom, it says something much more important. **The scorer cannot tell a
sentence from its negation.** Removing the Amharic negation marker, or flipping a negation,
produces a pair that scores no worse than the genuine one; on held-out data it scores
fractionally *better*, which is a sampling fluctuation around chance rather than a signal.
A sentence and its opposite share almost every word, and a lexical scorer sees almost every
word.

Three consequences are recorded and binding.

1. **Mined data cannot be accepted on alignment score alone**, at any threshold, because the
   most dangerous error class is invisible to the score.
2. **A native-speaker sample check is mandatory before mined data enters training.** This is
   the second place the project's zero recruited reviewers becomes a hard blocker rather than
   a caveat.
3. **The numeral-corruption control at 0.5243 is only barely above chance**, which is why
   digit-sequence agreement is implemented as a separate hard flag (Chapter 6) rather than
   being left to the combined score.

This is the most useful kind of measurement a mining stage can produce: not a claim that the
scorer works, but a specification of the errors it will let through.

## Pivot mining

@@fig pivot-mining | Mining Amharic-Afaan Oromoo pairs from two English-pivoted corpora. The English side is used to find candidates and is discarded before scoring; no English text reaches the training data. Every candidate still passes the full pipeline, including the governance gate. **CONCEPTUAL**; the join has not been run. | pivot-mining.dot | 100%

The procedure, as specified:

1. **Normalize the English sides** of both corpora identically, including case folding and
   punctuation normalization, because the join is on the English string.
2. **Join on exact English match first.** This is cheap, high precision and low recall.
3. **Extend with near matches**, by minhash over English shingles, which recovers pairs whose
   English sides differ by punctuation or a function word.
4. **Discard the English.** From this point the candidate is an Amharic-Oromo pair with a
   provenance record naming the two source corpora and the English sentence that joined them.
5. **Score and filter** as above, with language identification mandatory.
6. **Run the full pipeline**, Chapter 6's fifteen stages, including benchmark decontamination
   against FLORES-200, which is essential here because both source corpora may contain
   benchmark sentences.
7. **Resolve rights**, per source, before any pair enters a training manifest. A pivot pair
   inherits the *more restrictive* of its two parents' permissions, because it is derived
   from both.

Rule 7 is where mining meets Chapter 5's binding constraint, and it is stated as a rule
precisely because it would be easy to lose: a derived pair is not a new work with fresh
rights.

### Yield, as arithmetic rather than as a promise

If corpus A contains $N_A$ English-Amharic pairs over $U_A$ unique English sentences, and
corpus B contains $N_B$ English-Oromo pairs over $U_B$ unique English sentences, the exact
join yields

@@eq pivot-yield
$$Y = \sum_{s \in U_A \cap U_B} n_A(s) \cdot n_B(s)$$

where $n_A(s)$ is the number of Amharic translations of English sentence $s$. The product
inside the sum is why a multi-parallel corpus can yield more pairs than either side contains,
and the intersection outside it is why the yield is usually far smaller than either side: two
corpora built independently rarely share English sentences at all.

**This project does not estimate $Y$ for its acquired corpora**, because the only honest
inputs are $|U_A \cap U_B|$ and the multiplicities, and neither has been counted. The two
files are on disk (Chapter 5, {{tbl:pivot-acquisition}}) and the row counts have not been
read. What can be said without counting is that the yield is bounded above by the smaller
corpus, and that the Oromo-side file is 5.3 times smaller than the Amharic-side file.

## Status

@@tbl mining-status | The state of each component of this chapter. The distinction between *specified*, *built* and *measured* is kept throughout.
| Component | State |
|---|---|
| Length model and the measured token ratio | Measured: 1.31 and 1.41 from two independent corpora |
| IBM Model 1 and EM | Specified in full here; implemented as a scoring component |
| Alignment scorer | Built and measured against eight negative controls |
| Negative-control finding on negation | Measured; binding on every future mining decision |
| Document alignment for web sources | Specified; not built, pending an extractor for client-rendered pages |
| Pivot join | Specified; input corpora acquired; **not run** |
| Pairs produced by mining to date | **0** |
