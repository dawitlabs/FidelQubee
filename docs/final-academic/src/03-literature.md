# Literature Review

This chapter reviews the work this project builds on, in the order the ideas arrived, and
ends with the five studies that attempted this exact language pair before. Every citation
here was verified against a primary source during Round 01 and Round 02 and is recorded with
its arXiv identifier, ACL Anthology URL or DOI in `docs/research/literature-review.md`;
Appendix A reproduces the full list. No paper is cited that was not read at its source, and
where only an abstract was read, the text says so.

## From word-based to phrase-based statistical translation

Brown et al. (1993) formulated translation as a noisy-channel problem: given a source
sentence $f$, find the target sentence $e$ maximising $P(e \mid f) \propto P(f \mid e) P(e)$,
with the translation model $P(f \mid e)$ estimated from a parallel corpus and the language
model $P(e)$ from monolingual target text. The lasting contribution for this project is not
the architecture but the estimation procedure: the IBM models and the expectation-maximization
algorithm that trains them from unaligned sentence pairs. Chapter 7 implements IBM Model 1
for exactly the purpose Brown et al. designed it for, discovering word correspondences
without supervision, and uses it as a scoring component in parallel-sentence mining rather
than as a translation system.

Koehn et al. (2003) replaced words with contiguous phrases as the unit of translation, which
captured local reordering and short idioms that word-based models could not. Phrase-based
statistical machine translation remained the state of the art for a decade, and it is the
technique behind the 2018 corpus paper that produced the only plausible published score for
Amharic-Afaan Oromoo, reviewed in Section 3.11.

**Why this matters here.** Two of the five prior systems for this language pair are
phrase-based SMT built with Moses, GIZA++ and SRILM or IRSTLM. Understanding what those
systems could and could not do is the only way to read their reported numbers critically, and
Section 3.11 shows that reading them uncritically would set this project a target of
BLEU 91.56, which is not a real number for this task.

## Neural sequence-to-sequence translation

Cho et al. (2014) and Sutskever et al. (2014) independently proposed encoding a source
sentence into a fixed-length vector with one recurrent network and decoding the target from
that vector with another. The encoder-decoder formulation is the one this project uses, in
the modern form of {{eq:chain}} in Chapter 1: a single model, trained end to end by maximum
likelihood, with no separately estimated translation and language models.

The fixed-length bottleneck was that architecture's defining weakness. All information about
a sentence of any length had to survive compression into one vector, and translation quality
degraded sharply as sentences grew.

## Attention

Bahdanau et al. (2014) removed the bottleneck by letting the decoder compute, at each output
step, a weighted average over all encoder states rather than reading a single summary vector.
The weights are produced by a small learned network, so the model learns where to look.
Luong et al. (2015) simplified the scoring function to a dot product and compared global and
local variants.

Attention is what makes translation between morphologically distant languages tractable,
because the correspondence between an Amharic word and its Afaan Oromoo counterpart is
neither monotonic nor one-to-one. Chapter 12 derives the exact form this project's model
uses, and Chapter 7 shows that the same alignment intuition, implemented statistically rather
than neurally, is what IBM Model 1 computes.

## The Transformer

Vaswani et al. (2017) removed recurrence entirely, keeping only attention and feed-forward
layers, and added positional encodings so that a model with no sequential structure could
still know word order. Three consequences decide this project's architecture.

- **Parallelism.** Every position in a sequence is computed simultaneously, so training uses
  hardware that recurrent models could not saturate. This is why a 600M-parameter translation
  model is trainable at all.
- **Constant path length.** Any two positions interact in one attention operation rather than
  through a chain of recurrent steps, removing the long-distance degradation that attention
  had patched over in recurrent models.
- **Scale.** Every multilingual model this project considered, including NLLB-200, mBART-50,
  M2M-100 and mT5, is a Transformer encoder-decoder. Choosing another architecture would have
  meant forgoing every available pretrained checkpoint.

Chapter 12 enumerates the twenty-five components of this architecture as implemented in the
checkpoint this project adapts, with measured dimensions rather than the paper's.

## Multilingual and zero-shot translation

Johnson et al. (2016) showed that a single model can translate many language pairs if a token
identifying the target language is prepended to the input, and that such a model produces
usable translations for pairs it never saw in training. This is the mechanism FidelQubee uses
for bidirectionality: one model, two directions, selected by a forced token, as derived in
{{eq:bidir}}.

Fan et al. (2020) built M2M-100, the first large many-to-many model trained without English
at the centre, explicitly to address the failure mode this project is concerned with: that
English-centric training produces systems which translate non-English pairs badly because
they have only ever seen each language against English.

The NLLB team (2022) scaled that programme to 200 languages, including both `amh_Ethi` and
`gaz_Latn`, with a mixture-of-experts model, a mined bitext pipeline and the FLORES-200
benchmark. Three products of that work are used directly here: the distilled 600M checkpoint
this project adapts, the FLORES-200 benchmark it evaluates on, and the NLLB bitext corpus
that supplies 109,805 of the 114,916 OPUS pairs for this language pair. The third is used
with caution, for reasons Chapter 5 measures.

## What works when data is scarce

Koehn and Knowles (2017) enumerated six challenges for neural machine translation and
established the finding that governs this project's expectations: neural models are worse
than phrase-based models below roughly one million parallel words and better above it.
FidelQubee's authorized corpus is orders of magnitude below that crossing point, which is the
single most important piece of context for Chapter 16's negative result.

Sennrich et al. (2015b) introduced back-translation: train a reverse-direction model, use it
to translate monolingual target text into synthetic source text, and add the synthetic pairs
to training. The technique is the standard answer to scarce parallel data and is the basis of
Chapter 8. Two properties matter here. The synthetic side must be the *source* side, so the
model never learns to produce machine output; and the resulting pairs are not human
references and must never be scored as though they were.

Zoph et al. (2016) showed that a model trained on a high-resource pair transfers usefully to
a low-resource pair, which is the general principle behind adapting a pretrained multilingual
checkpoint rather than training from scratch. Lakew et al. (2020) benchmarked five African
languages, including Amharic, and documented the same scarcity effects in this region.

## Subword segmentation

Sennrich et al. (2015a) applied byte pair encoding to translation, replacing a closed word
vocabulary with a learned inventory of subword units, which removes the unknown-word problem
and lets a fixed vocabulary cover an open one. Kudo (2018) introduced unigram language model
segmentation and subword regularization, sampling among several valid segmentations of the
same word during training. Kudo and Richardson (2018) packaged both algorithms as
SentencePiece, which operates on raw text without language-specific pre-tokenization and is
therefore usable for a script, like Ethiopic, whose conventions differ from Latin ones.

Chapter 10 is an entire chapter on this topic because the decision is not obvious for this
pair. Amharic is morphologically rich and written in an abugida where one character carries a
consonant and a vowel together; Afaan Oromoo is agglutinative and written in a Latin
orthography where doubled letters are phonemic. That chapter reports measured fertility,
vocabulary utilization, round-trip fidelity and a vocabulary-training failure, and the
decision it reaches, recorded as ADR-005, is to retain the pretrained vocabulary.

## Parameter-efficient adaptation

Houlsby et al. (2019) inserted small trainable bottleneck layers into a frozen pretrained
network, achieving most of the quality of full fine-tuning while training under 4% of the
parameters. Pfeiffer et al. (2020) extended adapters to cross-lingual transfer with MAD-X,
separating language adapters from task adapters.

Hu et al. (2021) proposed LoRA, the method this project uses. Instead of inserting new
layers, LoRA freezes a pretrained weight matrix $W_0$ of shape $d \times k$ and learns a
low-rank update:

@@eq lora
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} B A, \quad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}, \; r \ll \min(d, k)$$

with $B$ initialized to zero, so the adapted model starts exactly at the pretrained one. The
properties that make this the right choice on a machine with no GPU are developed in
Chapter 13; the measured consequence is that 1,179,648 of 616,253,440 parameters were
trainable, which is 0.191423%.

Dettmers et al. (2023) combined LoRA with 4-bit quantization in QLoRA, reducing memory
further. This project did not quantize, because the bottleneck was data and authorization
rather than memory, and because quantization would have added a confound to a measurement
that was already hard to interpret.

## Pretrained multilingual sequence-to-sequence models

Liu et al. (2020) pretrained mBART by denoising full documents in 25 languages, establishing
that a multilingual denoising objective transfers to translation. Tang et al. (2020) extended
it to 50 languages as mBART-50. Xue et al. (2020) released mT5, a multilingual text-to-text
model covering 101 languages.

Chapter 11 compares four candidates on measured properties rather than on reputation, and
records the decisive fact for this project: mBART-50's 52 language codes include neither
Amharic nor Afaan Oromoo, while NLLB-200 supports both. The comparison is still run, because
RQ5 asks whether a model can be adapted to languages it does not support; the honest answer
in this project is that the question remains unanswered, because the weights were never
downloaded, and Chapter 11 reports the measured download cost behind that decision.

## Evaluation metrics

Papineni et al. (2002) introduced BLEU, a modified n-gram precision with a brevity penalty:

@@eq bleu
$$\mathrm{BLEU} = \mathrm{BP} \cdot \exp\left(\sum_{n=1}^{N} w_n \log p_n\right), \quad \mathrm{BP} = \min\left(1, \; e^{1 - r/c}\right)$$

Popović (2015) introduced chrF, an F-score over character n-grams, and Popović (2017) added
word n-grams to produce chrF++. Character-level metrics are the appropriate primary metric
for morphologically rich languages, because a word-level metric scores a correct stem with a
wrong suffix as a complete miss. Section 3.11 provides independent support: a published
evaluation of NLLB on this exact pair reports BLEU 4.53 against chrF 40.29 in the same
direction, which is two metrics telling different stories about the same outputs.

Post (2018) demonstrated that reported BLEU scores are not comparable across papers because
tokenization, smoothing and reference handling differ silently, and released sacreBLEU with
version signatures. This project reports signatures for every metric, and Chapter 15
documents a trap found in practice: sacreBLEU's `CHRF` class defaults to `word_order=0`,
which silently computes chrF while the caller believes it is computing chrF++.

## Ethiopian-language natural language processing

Tonja et al. (2023) surveyed the state of NLP for Ethiopian languages and documented the
resource gap this project works inside. Tonja et al. (2024) released EthioMT, a parallel
corpus for low-resource Ethiopian languages, and a companion paper released EthioLLM with
task evaluations.

Belay et al. (2022) measured the effect of Amharic text normalization on bidirectional
Amharic-English translation and found that normalizing homophone characters improved results.
This is the direct motivation for RQ2 and the four-arm experiment E1 in Chapter 15.
FidelQubee does not assume the result transfers to this language pair; it treats it as a
hypothesis to test, because the target language is different and because the project's own
normalizer is configurable precisely so the question can be asked.

Gezmu et al. (2021) extended the Amharic-English parallel corpus. Chala et al. (2021)
crowdsourced an English-Oromo corpus through a community engagement platform, which is the
most relevant precedent for this project's acquisition problem: the practical route to Afaan
Oromoo parallel data has historically been to build it, not to find it.

Nigatu et al. (2025) evaluated machine translation datasets for low-web-data languages
through a gendered lens and found representational problems in widely used corpora. The
finding that bears on this project is methodological: a corpus that passes automatic quality
filters can still be unrepresentative in ways those filters do not measure, which is part of
why Chapter 6 reports domain composition per split rather than only corpus size.

## Prior work on this exact language pair

Five studies have attempted direct Amharic-Afaan Oromoo translation. They are reviewed here
with their numbers, and then with the rules that govern how those numbers may be used.

@@tbl prior-work | The five prior direct Amharic-Afaan Oromoo systems and their reported scores. **The scores in this table are not comparable with each other**: different systems, different test sets, different metric implementations. Full assessment: `docs/research/literature-review.md` section 11.
| Study | Method | Test data | am to om | om to am | Assessment |
|---|---|---|---|---|---|
| Teferra Abate et al. (2018) | Moses phrase-based SMT, GIZA++, SRILM | own 10% split of an 11,457-pair religious corpus | BLEU 17.79 | BLEU 13.11 | Plausible; no sacreBLEU signature, split not published |
| Mamo and Nigatu (2026) | NLLB, zero-shot | Yeswa-Stories, 1,300 human-translated sentences | BLEU 4.53, chrF 40.29 | BLEU 1.31, chrF 14.78 | Plausible; the single most relevant external result |
| Mamo and Nigatu (2026) | Google Translate | same | BLEU 13.65, chrF 49.61 | BLEU 12.43, chrF 36.76 | Plausible; a commercial system on the same set |
| Gashaw (Jimma University, MSc) | BiGRU encoder-decoder with attention | not stated | BLEU 67.82 | not attempted | **Not plausible.** Recorded, never used as a target |
| Tulu (Addis Ababa University, 2020) | rule-based reordering plus SMT | not stated | 91.56% | 82.24% | **Not plausible.** Written as percentages; quantity unclear |

Three observations follow, and this project acts on all three.

**The asymmetry replicates.** Every study, including the two whose magnitudes are not
credible, reports Amharic to Afaan Oromoo scoring higher than Afaan Oromoo to Amharic. The
2018 paper attributes this to the morphological complexity of the Ethio-Semitic target.
FidelQubee's own baseline reproduces the ordering, with chrF++ 29.89 into Afaan Oromoo
against 22.73 into Amharic. The direction of this asymmetry is the one finding that survives
across every study on this pair.

**Zero-shot NLLB on this pair is weak, and that is an external check on this project's own
baseline.** Mamo and Nigatu's BLEU 1.31 to 4.53 is the closest published analogue to
FidelQubee's B0. This project's measured B0 BLEU is 3.19 and 4.42 on FLORES-200 devtest,
which lands in the same range. Had B0 come out far higher, the first hypothesis would have
been contamination or a bug in the evaluation path, not success.

**Character metrics and word metrics disagree at this quality level.** BLEU 4.53 with
chrF 40.29 in the same direction is not a contradiction; it is what happens when a system
produces roughly right material with wrong morphology. This independently supports the
project's decision, registered before measurement, to report chrF++ as the primary metric.

### The six comparability rules

Round 02 adopted six rules binding on every later round. They are reproduced here because
they govern how Chapter 16 may report its results.

1. **Never compare BLEU across test corpora.** 17.79, 4.53 and 91.56 are not three
   measurements of one quantity.
2. **The only controlled baseline is one measured by this project**, on a reserved test set,
   with sacreBLEU signatures and the normalization configuration recorded.
3. **Mamo and Nigatu (2026) is the one usable external sanity check**, because it evaluates
   the same model family in the same two directions.
4. **The two implausible theses must never be quoted as targets.**
5. **Domain is a confound across every entry.** One corpus is religious, one is
   female-centred narrative, two state no domain at all.
6. **When any of these numbers appears, it carries its test set.** "BLEU 17.79" alone is not
   acceptable; "BLEU 17.79 (Teferra Abate et al. 2018, own 10% split of an 11,457-pair
   religious corpus, no sacreBLEU signature)" is.

!! A correction this project made to itself :: Round 01 concluded that no published direct
Amharic-Afaan Oromoo translation score existed. **That conclusion was wrong.** The search had
covered arXiv and the ACL Anthology, a caveat correctly recorded that Ethiopian university
repositories had not been searched, and the absence was nonetheless written up as a finding.
Round 02 searched them and found five prior systems. The error, its root cause and its
remediation are recorded in `docs/rounds/ROUND_01_REMEDIATION.md`. It appears here because a
literature review that hides its own mistakes is not a literature review.

## The gap this project addresses

Stated as four specific absences, each one something the methodology is designed to fill, and
three of which it has filled.

1. **No published, reproducible, signature-bearing baseline exists for this pair.** Prior
   direct results exist; none carries a sacreBLEU signature, a specified tokenization and an
   available test split together. *Addressed:* Chapter 16 reports B0 and B1 with four
   signatures, on a published benchmark, with the subset hashes recorded.
2. **No parallel corpus for this pair exists that was built independently of English and of
   religious text.** The available bitext is mined, English-pivoted, religious, or partly
   English-sourced. *Partially addressed:* Chapter 5 documents the acquisition programme and
   its measured discovery results, including a discovery effort that produced zero usable
   pairs.
3. **No prior work reports chrF++ on this pair.** *Addressed:* this project reports chrF++ as
   primary, with its signature, and documents the configuration trap that makes chrF++ easy
   to report by accident as chrF.
4. **Whether `gaz_Latn` as defined by FLORES-200 adequately covers the written Afaan Oromoo
   of this corpus is unsettled.** It requires native-speaker judgement. *Not addressed:* zero
   bilingual reviewers are recruited, and Chapter 20 lists this as the project's most
   significant open threat to validity.
