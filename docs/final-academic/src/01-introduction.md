# Introduction and Problem Formulation

## The problem this project exists to solve

Amharic and Afaan Oromoo are two of the most widely spoken languages of Ethiopia. They are
used side by side in federal administration, in regional government, in broadcasting, in
health communication and in commerce. Speakers of the two languages work in the same offices,
read the same public health notices and vote in the same elections. Machine translation
between them should therefore be an ordinary, solved utility, in the way translation between
Spanish and Portuguese is an ordinary utility.

It is not. For a user who needs an Amharic document in Afaan Oromoo today, the practical
options are a human translator, or a general-purpose online system that routes the sentence
through English. The first does not scale and the second degrades in ways the user cannot
see. This project builds the third option: a single neural model that translates directly in
both directions, trained on Amharic-Oromo data rather than on two separate English-centred
datasets.

!! A deliberate omission :: This report quotes no speaker-population figure for either
language. Population counts are easy to find and hard to verify, this project has not
verified one against a primary source, and the project's own rules forbid stating an
unverified quantity. The argument for the work does not need the number: the two languages
are both official working languages in Ethiopian regional administration, and that is
sufficient and checkable.

@@fig pair-overview | The translation problem. One encoder-decoder model serves both directions; the target language is selected by the decoder's first forced token, not by choosing a different model. The English pivot, drawn faint, is used nowhere in the translation path. **CONCEPTUAL.** | pair-overview.dot | 93%

## What "direct bidirectional translation" means here, precisely

Three words in the project's title carry technical weight, and each one is a decision that
Chapter 11 and Chapter 12 justify in full.

**Direct** means that at translation time no English text is produced, consumed or scored.
The model maps Amharic surface forms to Afaan Oromoo surface forms in one pass of one
network. This is a statement about the *inference path*, and it is worth being exact about
what it does not claim: the pretrained checkpoint the system adapts, NLLB-200, was itself
trained on a corpus in which English is heavily represented, and Chapter 7 describes a mining
technique that uses English-pivoted corpora as *raw material* for discovering Amharic-Oromo
pairs offline. Using English to find training data is not the same as using English to
translate a user's sentence, and the project keeps the two strictly apart.

**Bidirectional** means one model and one set of weights serves `amh_Ethi -> gaz_Latn` and
`gaz_Latn -> amh_Ethi`. The direction is selected at decode time by forcing the decoder's
first generated token to the target language code, a mechanism introduced for multilingual
models by Johnson et al. (2016) and retained by NLLB-200. Chapter 12 shows the exact tensor
layout, and ADR-008 in this repository records what happens when the wrong language id is
used: the project shipped the wrong ids in an earlier round, discovered it, and now reads
them from the tokenizer and asserts them.

**Neural machine translation** means the conditional-probability formulation of Section 1.3,
trained by maximum likelihood over parallel sentences, rather than the phrase-table and
word-alignment formulation of statistical machine translation. Chapter 3 covers why the field
moved, and why the one directly comparable prior system for this language pair, built with
Moses in 2018, is nonetheless the most important baseline in the literature for this work.

## Formal problem statement

Let $x = (x_1, \ldots, x_n)$ be a source sentence, a sequence of tokens drawn from a shared
subword vocabulary $V$, and let $y = (y_1, \ldots, y_m)$ be its translation. A neural
translation model with parameters $\theta$ defines a conditional distribution over target
sequences that factorizes left to right:

@@eq chain
$$P(y \mid x; \theta) = \prod_{t=1}^{m} P(y_t \mid y_{1:t-1},\, x;\, \theta)$$

Each factor is a categorical distribution over the whole vocabulary, produced by a softmax
over the decoder's output projection. Training maximizes the likelihood of observed
translations, which is the same thing as minimizing the token-level cross-entropy over a
parallel corpus $D$:

@@eq objective
$$\mathcal{L}(\theta) = -\frac{1}{\sum_{(x,y) \in D} |y|} \sum_{(x,y) \in D} \sum_{t=1}^{|y|} \log P(y_t \mid y_{1:t-1},\, x;\, \theta)$$

Translation at inference time is the search for the most probable target sequence, which is
intractable to solve exactly over a vocabulary of 256,206 subwords and so is approximated by
beam search:

@@eq decode
$$\hat{y} = \arg\max_{y \in V^{*}} \log P(y \mid x; \theta) \;\approx\; \mathrm{beam}_k(P(\cdot \mid x; \theta))$$

Bidirectionality is expressed inside the same model rather than by two models. Let $\ell$ be
a language code and $b(\ell)$ its token id. The system computes

@@eq bidir
$$P(y \mid x, \ell; \theta) = P(y_1 = b(\ell) \mid x; \theta)^{\,\mathrm{forced}} \cdot \prod_{t=2}^{m} P(y_t \mid y_{1:t-1},\, x;\, \theta)$$

where the first factor is not sampled but *forced*: the decoder's first token is fixed to
$b(\ell)$ before generation begins. For this project
$b(\texttt{amh\_Ethi}) = 256009$ and $b(\texttt{gaz\_Latn}) = 256135$, read from the
tokenizer and asserted in `src/fidelqubee/tokenization/verify_language_ids`. The practical
consequence of {{eq:bidir}} is that one trained artifact must be good at two different
tasks, and that a training batch must contain both directions, which is why the project's
unit of training data is a *directional example* and not a pair. A corpus of $N$ pairs yields
$2N$ directional examples, and Chapter 6 is explicit that this doubling is a change of
representation and not an acquisition of new information.

### The pivot alternative, and why it was rejected

Pivot translation composes two models through a third language, usually English:

@@eq pivot
$$P(y \mid x) = \sum_{z} P(y \mid z)\, P(z \mid x) \;\approx\; P(y \mid \hat{z}), \quad \hat{z} = \arg\max_{z} P(z \mid x)$$

The approximation on the right is what deployed pivot systems actually compute: the best
English sentence is produced, and then translated onward as though it were the input. Two
properties of that approximation decide this project's architecture.

- **Errors compose.** If the first leg's probability of producing an adequate English
  sentence is $p_1$ and the second leg's is $p_2$, the composed system's adequacy is bounded
  above by $p_1 p_2$. At $p_1 = p_2 = 0.8$ the composed system is at best 0.64.
- **Information not expressible in the pivot is lost at the pivot, permanently.** Both
  Amharic and Afaan Oromoo mark distinctions that standard written English does not force a
  speaker to mark. Afaan Oromoo distinguishes words solely by vowel length and consonant
  gemination, and Chapter 9 documents the measured case of `laafaa` (soft) versus `lafa`
  (earth); Amharic verb morphology encodes politeness and gender agreement in forms that
  English flattens to "you". Once the sentence is English, the second leg has nothing to
  recover the distinction from and must guess.

Direct translation does not remove these problems. It relocates them into a single model that
can, in principle, learn the correspondence between the two languages' own distinctions
without passing through a language that lacks them. Whether it does so in practice is an
empirical question, and Chapter 16 reports that at the data scale reached so far the question
remains open.

## Why this is a hard problem: four measured obstacles

### Obstacle one: the data is not merely scarce, it is asymmetrically scarce

The OPUS collection is the standard public aggregation of parallel corpora. Its inventory for
this language pair, measured against its inventory for Amharic-English, is the single number
that most shapes this project.

@@fig opus-asymmetry | Parallel sentence pairs available in OPUS for Amharic-English against Amharic-Afaan Oromoo. Log scale. **MEASURED**, inventory read in Round 03 and recorded in `docs/research/dataset-registry.md` section 2. | opus-asymmetry.svg | 97%

@@tbl opus-inventory | The complete OPUS Amharic-Afaan Oromoo inventory, by corpus. **MEASURED** in Round 03. The NLLB row is itself machine-mined and is the reason Chapter 5 treats mined corpora as a quality problem rather than a volume win.
| Corpus | Pairs | Nature |
|---|---:|---|
| NLLB | 109,805 | automatically mined from web crawl, bitext-scored |
| TICO-19 | 3,071 | human-translated public health, COVID-19 response |
| MultiCCAligned | 907 | automatically aligned from Common Crawl |
| wikimedia | 748 | human-edited Wikipedia and Wikinews content |
| XLEnt | 385 | entity-level, not sentence-level |
| Ubuntu | 0 | empty for this pair |
| **Total** | **114,916** | |
| *Amharic-English, for comparison* | *16,835,878* | |

Three readings of {{tbl:opus-inventory}} matter, and the project's six rounds have acted on
all three. First, the pair's total is 0.68% of the Amharic-English total, so any method that
depends on abundance is unavailable. Second, 95.6% of the pair's pairs come from one
automatically mined corpus, so corpus quality is not an afterthought: Chapter 5 reports
verified wrong-language content among the *highest-scoring* mined rows. Third, the
human-translated portion that is unambiguously usable is roughly three thousand pairs, which
is smaller than the test sets used to evaluate well-resourced pairs.

### Obstacle two: the writing systems do not forgive careless preprocessing

Amharic is written in the Ethiopic script, an abugida in which each character encodes a
consonant and a vowel together; the project measured 358 of the 384 code points in the
Ethiopic block as attested in its corpus. Afaan Oromoo is written in Qubee, a Latin
orthography in which doubled vowels and doubled consonants are phonemic, not emphatic.

The standard text-normalization moves of the NLP toolchain are actively dangerous here.
Unicode NFKC does not fold the Ethiopic homophone families, so it cannot be relied on to
normalize them; conversely, the common "collapse repeated characters" cleanup, applied to
Qubee, destroys word identity. Chapter 9 gives the full 20-requirement specification and the
measured edit counts, and `OromoNormalizer` enforces the no-collapse rule at runtime with
property tests that assert letter doubling survives every transformation.

### Obstacle three: usage rights, not disk space, bound the training set

This is the obstacle the project did not anticipate at the start and which now shapes its
methodology more than any other. Of the records acquired and cleaned at the first data stage,
only a small minority carry resolved permission to fit a model on them.

@@fig corpus-funnel | From records read to examples a gradient was actually computed on. Log scale. **MEASURED**: the first two bars in Round 03, the third in Round 05, the remainder in Round 06. | corpus-funnel.svg | 97%

@@fig refusal-reasons | The three recorded dispositions over the Round 06 corpus. **MEASURED**. These are dispositions and not a partition: a record can carry more than one refusal reason, so the counts do not sum to the corpus total. | refusal-reasons.svg | 97%

The 11,251 permission-unresolved records are two religious datasets whose terms say nothing
about model training. The honest state of those records is *unknown*, not *permitted*, and
the project's governance gate therefore refuses them. Chapter 5 Section 5.7 explains why the
arithmetic $14{,}236 - 11{,}251 = 2{,}985$ is the wrong way to compute what remains, and why
the right answer was 819 pairs and not 2,985.

### Obstacle four: there is no reliable yardstick, and the obvious one is a trap

FLORES-200 provides professionally translated dev, devtest and test splits covering both
languages, and it is the project's benchmark. Two properties make it harder to use than it
looks. It is published, so it is almost certainly inside the training data of any pretrained
multilingual checkpoint, including the one this project adapts; Chapter 15 treats this as a
threat to validity and records it rather than ignoring it. And it is CC-BY-SA, meaning its
licence *permits* training on it. The project forbids training on it anyway, by its own
policy, and Chapter 5 is careful to record that refusal as a methodological decision of this
project rather than as a restriction imposed by its publisher.

Beyond the benchmark, the published scores for this language pair are not comparable with
each other. Chapter 3 Section 3.11 tabulates prior work and finds BLEU scores for
Amharic-Oromoo ranging from 1.31 to 61.49 across five studies, differing in test set, in
tokenization, in direction and in whether the figure is a BLEU score at all. Two of those
numbers are implausible on their face and the report says so, with the reason.

## The million-scale programme

The obstacles above imply the shape of the project. A method that works at three thousand
usable pairs is not the method that works at a million, and a project that reaches a million
pairs by relaxing its quality or rights discipline has not reached a million usable pairs. So
the programme is organized as a ladder of data stages, each with the same pipeline, the same
protected benchmark and the same governance gate, and each with its own training
configuration registered before it runs.

@@fig stage-ladder | The data stage ladder and the 90/5/5 split applied at each stage. **PLANNING CALCULATION**: only stage S1 has been acquired, and only 1,034 of its pairs are authorized for training. S2 to S7 are targets with specified acquisition routes, not acquired data. | stage-ladder.svg | 97%

Chapter 6 gives the stage table with its split arithmetic, Chapter 5 the acquisition routes
that must deliver each stage, and Chapter 13 the training configuration and the compute each
stage requires. The reason for presenting stages rather than a single target is that each
stage answers a different question: S1 answers "does the pipeline hold", S3 answers "does
adaptation beat the frozen baseline at all", and only S6 and S7 can answer "is direct
translation better than pivoting" with intervals narrow enough to separate systems.

## Contributions

This project's contributions are, in the order the report presents them, and with their
status stated:

1. **A 20-requirement linguistic specification** for Amharic Fidel and Afaan Oromoo Qubee
   normalization, each requirement with a measured effect on the corpus and a property test.
   *Complete.* Chapter 9.
2. **A measured 15-stage corpus pipeline** with 14 quality flags, recorded dispositions and
   content-addressed releases. *Complete.* Chapters 5 and 6.
3. **A governance model for training rights** in which permission is resolved per source and
   per purpose, refusals are recorded with separate reasons, and an assertion gate refuses
   unauthorized text before any artifact is written. *Complete, and currently the binding
   constraint on the project.* Chapter 5.
4. **A 12-candidate tokenizer study** for this language pair, including the measured failure
   of custom vocabulary training at the corpus size available and the fertility and
   round-trip evidence that settled the decision to retain the pretrained vocabulary.
   *Complete.* Chapter 10.
5. **A reproducible evaluation harness** built on sacreBLEU with published metric signatures,
   paired bootstrap and approximate randomization, explicit PARTIAL handling, and a
   documented trap in chrF++ configuration that silently reports chrF instead.
   *Complete.* Chapter 15.
6. **A defect found and fixed in a released training library**, with its negative control:
   Transformers 5.26 does not divide the loss by the gradient accumulation steps for this
   model family, which multiplies the effective learning rate by the accumulation factor.
   *Complete, with a gate.* Chapter 13.
7. **A first parameter-efficient adaptation run and its honest measurement.** Six paired
   comparisons, all six intervals containing zero. *Complete, and negative.* Chapter 16.
8. **A command-line application and inference library** with explicit direction control and a
   refusal path for unsupported input. *Complete.* Chapter 17.

## What this report does not claim

Stated here rather than buried in Chapter 20, because a reader is entitled to know the
boundaries before reading two hundred pages.

- No trained model of this project is fit for use. The only adapter that exists is a 39-step
  pilot artifact, it is not published, and its base checkpoint is CC-BY-NC-4.0.
- No score in this report is a human evaluation. Zero bilingual reviewers have annotated
  anything; 0 of the 2 required reviewers are recruited. Automated error inspection is
  labelled as automated everywhere it appears.
- The web application described in Chapter 18 is specified and not built. The directory that
  would hold it is empty, and Chapter 18 says so in its first paragraph.
- No GPU training has happened. Every training number in this report was measured on four CPU
  cores, and every projection beyond that is labelled as a projection.

## How the rest of this report is organized

Chapter 2 states the objectives and the scope. Chapter 3 reviews the literature, including
the five prior studies on this exact language pair and why their numbers cannot be compared.
Chapter 4 gives the methodology end to end. Chapters 5 to 8 are the data programme:
acquisition, dataset construction and scaling, alignment and mining, and synthetic data.
Chapters 9 and 10 are preprocessing and tokenization. Chapter 11 selects the model and
Chapter 12 describes its architecture component by component. Chapter 13 is the longest
chapter and covers training at scale. Chapter 14 covers optimization and inference.
Chapters 15 and 16 are evaluation methodology and results. Chapters 17 to 19 cover the
application, its deployment and its tests. Chapter 20 is limitations and Chapter 21 the
conclusion. Appendix D teaches the project in plain English, and the two companion documents
carry the study guide and the demonstration script.
