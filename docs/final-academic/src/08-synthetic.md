# Synthetic Data and Back-Translation

Back-translation is the standard answer to scarce parallel data, and it is the route by which
this project's stage S5 is meant to reach half a million pairs. This chapter specifies the
method, the rules that keep it honest, and the two prerequisites this project does not yet
have. Nothing in this chapter has been executed; the status table at the end says so in one
place rather than hedging in every paragraph.

## The idea

Sennrich et al. (2015b) observed that monolingual target-language text is far more abundant
than parallel text, and that a reverse-direction model can convert it into usable training
data. Train a model from target to source, run it over monolingual target text, and pair each
machine-produced source sentence with the genuine target sentence it came from. The result is
a pair whose **target side is human-written** and whose source side is machine output.

The direction is the whole trick, and it is worth stating why.

## The direction rule

A translation model is trained to produce its target side. Everything it learns about how to
*generate* language comes from the target. If the synthetic side were the target, the model
would be trained to imitate another model's output, inheriting its errors and its register,
and quality would converge to the teacher's rather than to human text.

With the synthetic side as the source, the model learns to produce human-written Afaan
Oromoo, and the machine-made Amharic merely teaches it to be robust to varied, sometimes
awkward input. Robustness to imperfect input is a property a deployed translator wants
anyway.

@@fig back-translation | The back-translation loop as specified for this project. The synthetic side is always the source side. The dashed line is a prohibition rather than a path: machine output never reaches an evaluation set. The red box is the prerequisite this project does not have. **CONCEPTUAL**; not executed. | back-translation.dot | 100%

## The objective

With genuine pairs $D$ and synthetic pairs $D'$, training minimizes a mixture:

@@eq bt-objective
$$\mathcal{L}(\theta) = -\sum_{(x,y) \in D} \log P(y \mid x; \theta) \; - \; \lambda \sum_{(x',y) \in D'} \log P(y \mid x'; \theta)$$

where $x'$ is machine-produced and $\lambda$ weights the synthetic contribution. In practice
$\lambda$ is implemented by the mixing ratio rather than by a loss weight: including synthetic
pairs once per epoch against genuine pairs oversampled $k$ times is the same thing and is
easier to audit, because the count of examples the model saw is a measurable quantity and a
loss weight is not.

The project's registered starting ratio is **1:1 genuine to synthetic**, with the genuine
pairs oversampled to reach it, and the ratio recorded in the experiment registration before
the run. The literature supports higher synthetic proportions for larger monolingual
corpora; this project will not adopt one without measuring it, because every published ratio
comes from a setting with more genuine data than this one has.

## Generation strategy

How the synthetic source is produced changes what the student learns.

@@tbl bt-strategies | Back-translation generation strategies, their effect, and this project's registered position. **PLANNED**; none has been run here.
| Strategy | What it produces | Position |
|---|---|---|
| Beam search | The most likely sentence; fluent, low diversity, systematically unlike natural input | Not preferred: too regular, teaches the model a narrow input distribution |
| Sampling | Diverse, noisier output that covers more of the input space | **Registered default**, consistent with the literature on noised back-translation |
| Noised beam | Beam output with dropped and swapped words | Fallback if sampling degrades quality below usability |
| Tagged back-translation | Any of the above, with a tag marking synthetic pairs | **Registered**: the tag is added, so the model can distinguish synthetic from genuine input, and is dropped at inference |

The tag deserves a note because it is cheap and it protects the experiment. Marking synthetic
pairs lets a later analysis ask whether the model behaves differently on them, and lets the
training mixture be changed without retraining the tokenizer. The cost is one token per
synthetic example.

## Iterative back-translation

Back-translation can be run in both directions and repeated: the improved forward model
produces better synthetic data for the reverse model, which produces better synthetic data
for the forward model. Each round's gains are smaller than the last.

For this project the first iteration is the only one planned, for a reason specific to its
position: the reverse model that would generate the synthetic data is the same model whose
quality Chapter 16 could not distinguish from the frozen baseline. Iterating a process whose
first step has not been shown to work would compound an unmeasured effect, and the
registration therefore requires that iteration 1 produce a measurable improvement before
iteration 2 is permitted.

## Forward translation, and why it is not used

The symmetric idea, translating monolingual *source* text and using the machine output as the
target, is self-training. It is rejected here for the reason the direction rule gives: the
model would be trained to produce machine output. It is listed because it is easy to
implement by accident when a pipeline is written without the direction in mind, and the
project's data schema records which side of every synthetic pair is machine-produced
precisely so that the mistake is visible.

## Four rules that keep synthetic data honest

These are binding, and they exist because synthetic data is the easiest way for a project to
accidentally inflate its own results.

1. **A generated translation is never a reference.** Synthetic pairs are excluded from every
   evaluation set by construction, not by filtering. {{fig:back-translation}} shows this as a
   prohibition rather than a path.
2. **Synthetic pairs are never counted as acquired data.** In the taxonomy of
   {{tbl:taxonomy}}, they are neither discovered nor acquired; they are generated, and a
   report that says "500,000 pairs" without separating them is dishonest. The registered
   form is "$N$ genuine, $M$ synthetic".
3. **The monolingual source must pass benchmark decontamination.** A FLORES-200 target
   sentence that enters as monolingual text and comes back as a synthetic pair is
   contamination with extra steps. The check is the same stage 8 that the parallel corpus
   passes.
4. **The reverse model's training data must exclude the test set**, or the synthetic data
   carries information about it. This is the subtlest of the four, and the reason the project
   requires the reverse model to be trained from the same registered manifest as the forward
   model.

## What this project does not have

Two prerequisites are missing, and both are measured absences rather than oversights.

**A monolingual Afaan Oromoo corpus.** Chapter 5 reports the discovery of 31,948 Afaan Oromoo
URLs and **zero usable records**, because the article bodies are rendered client-side and a
compliant fetch returns the page shell. Back-translation needs target-language text, and the
project currently has none beyond the Oromo side of its 14,455 parallel records, which are
already in training and would add nothing.

**A reverse model worth sampling from.** Chapter 16 reports that the adapted model is not
measurably different from the frozen baseline, and the published zero-shot scores for this
model family on this pair are BLEU 1.31 to 4.53. Sampling synthetic Amharic from a model at
that quality would produce input noise rather than useful variety. The registered
precondition is that the reverse model beat the frozen baseline with an interval excluding
zero before its output is used to train anything.

## The planned protocol at S5

Stated with its arithmetic so it can be checked when it runs.

@@tbl bt-plan | The planned back-translation protocol for stage S5. **PLANNING CALCULATION** throughout. Every quantity here is a target with a stated precondition, not a measurement.
| Quantity | Planned value | Precondition |
|---|---|---|
| Monolingual Afaan Oromoo sentences | 250,000 | an extractor that handles client-rendered pages |
| Generation | sampling, tagged | a reverse model that beats the baseline measurably |
| Synthetic pairs produced | 250,000 | one per monolingual sentence, deduplicated |
| Genuine pairs at S5 | 250,000 | stages S1 to S4 delivered |
| Mixing ratio | 1:1 | registered before the run |
| Directional training examples | 1,000,000 | 2 per pair, both directions |
| Evaluation set | unchanged | FLORES-200 devtest, zero synthetic sentences |

## Risks

**Error amplification.** A reverse model with a systematic error produces 250,000 examples
of it. The tagged-pair design is the mitigation that makes the question answerable after the
fact.

**Domain lock-in.** Monolingual text scraped from news sites is news text. Back-translation
at scale would make the training distribution more news-heavy, which interacts badly with the
domain composition already measured in {{tbl:domain-split}}. The mitigation is to report
domain composition of the synthetic portion separately, exactly as Chapter 6 does for the
genuine corpus.

**The appearance of progress.** This is the risk the project takes most seriously. Synthetic
data makes a corpus count rise quickly, and a corpus count is the number most likely to be
quoted out of context. Rule 2 above exists for that reason.

@@tbl bt-status | Status of every component in this chapter. The honest summary of Chapter 8.
| Component | State |
|---|---|
| Method, direction rule, objective, mixing | Specified in full |
| Generation strategy and tagging | Registered, not run |
| Monolingual corpus | **Does not exist.** 0 usable records |
| Reverse model of sufficient quality | **Does not exist.** Precondition not met |
| Synthetic pairs generated to date | **0** |
