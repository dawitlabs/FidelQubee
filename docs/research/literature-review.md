# Literature review

Every citation below was verified against a primary source during Round 01: the
arXiv API (`id_list` query, which returns the real title and author list for an
identifier, so a wrong guess exposes itself) or the ACL Anthology BibTeX
endpoint. The exact commands are in
[`../rounds/ROUND_01_EVIDENCE.md`](../rounds/ROUND_01_EVIDENCE.md).

Findings are summarized from each paper's abstract and, where stated, its
reported numbers. Where a paper's result is quoted, it is the authors' number
for *their* language pair, never a prediction for Amharic–Afaan Oromoo.

---

## 1. Statistical machine translation

### The Mathematics of Statistical Machine Translation: Parameter Estimation
- **Authors:** Brown, Della Pietra, Della Pietra, Mercer
- **Year:** 1993
- **Venue:** *Computational Linguistics* 19(2), pp. 263–311
- **URL:** https://aclanthology.org/J93-2003/
- **Objective:** Define a series of probabilistic models (IBM Models 1–5) for translation as a noisy-channel process and estimate their parameters from parallel text.
- **Methodology:** Word-level alignment models of increasing complexity, trained by expectation-maximization on a bilingual corpus.
- **Main findings:** Translation can be decomposed into a translation model and a language model, with word alignments as latent variables learned without supervision.
- **Limitations:** Word-level; no phrase or syntactic structure; requires large parallel corpora; produces fluent-but-wrong output when the language model dominates.
- **Relevance to FidelQubee:** The source of the alignment machinery still used to build parallel corpora. It also explains *why* our mined data is noisy: bitext mining inherits the assumption that aligned segments are genuine translations.

### Statistical Phrase-Based Translation
- **Authors:** Koehn, Och, Marcu
- **Year:** 2003
- **Venue:** NAACL-HLT 2003, pp. 127–133
- **URL:** https://aclanthology.org/N03-1017/
- **Objective:** Establish phrases rather than words as the unit of translation.
- **Methodology:** Extract phrase pairs consistent with word alignments; weight them in a log-linear model.
- **Main findings:** Phrase-based models outperform word-based models; the gain comes largely from local reordering and multi-word correspondences.
- **Limitations:** No long-distance reordering; fixed phrase inventory; no generalization to unseen phrases.
- **Relevance to FidelQubee:** The baseline paradigm that NMT displaced, and the reason morphologically rich languages were hard for SMT: each inflected form was a separate phrase entry. Our morphological error analysis asks whether NMT subwords actually solve that.

---

## 2. Neural machine translation and encoder–decoder architectures

### Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation
- **Authors:** Cho, van Merrienboer, Gulcehre, Bahdanau, Bougares, Schwenk, Bengio
- **Year:** 2014 — **arXiv:** [1406.1078](https://arxiv.org/abs/1406.1078)
- **Objective:** Learn fixed-length representations of phrases with an RNN encoder–decoder.
- **Methodology:** Introduces the GRU; the encoder compresses a source sequence into a vector that the decoder expands.
- **Main findings:** The learned representations capture semantic and syntactic structure, and rescoring phrase pairs with them improves SMT.
- **Limitations:** The fixed-length bottleneck degrades on long sentences; used as an SMT feature rather than a standalone translator.
- **Relevance to FidelQubee:** Defines the encoder–decoder shape that NLLB-200 and mBART still use, now with Transformer blocks.

### Sequence to Sequence Learning with Neural Networks
- **Authors:** Sutskever, Vinyals, Le
- **Year:** 2014 — **arXiv:** [1409.3215](https://arxiv.org/abs/1409.3215)
- **Objective:** Translate end-to-end with a single neural network.
- **Methodology:** Deep LSTM encoder and decoder; source sentences reversed to shorten dependency paths.
- **Main findings:** End-to-end neural translation is competitive with strong SMT systems.
- **Limitations:** Still a fixed-length bottleneck; large data requirement; slow.
- **Relevance to FidelQubee:** Establishes that translation can be learned as one differentiable model, which is what makes direct Amharic↔Afaan Oromoo adaptation possible without a pivot.

---

## 3. Attention mechanisms

### Neural Machine Translation by Jointly Learning to Align and Translate
- **Authors:** Bahdanau, Cho, Bengio
- **Year:** 2014 — **arXiv:** [1409.0473](https://arxiv.org/abs/1409.0473)
- **Objective:** Remove the fixed-length bottleneck.
- **Methodology:** The decoder computes a weighted sum over all encoder states, learning a soft alignment.
- **Main findings:** Large gains, concentrated on long sentences; the attention weights recover linguistically plausible alignments.
- **Limitations:** Sequential recurrence limits parallelism; attention is quadratic in sequence length.
- **Relevance to FidelQubee:** Soft alignment is what lets a model relate an Amharic word carrying several morphemes to a multi-word Afaan Oromoo span, and conversely.

### Effective Approaches to Attention-based Neural Machine Translation
- **Authors:** Luong, Pham, Manning
- **Year:** 2015 — **arXiv:** [1508.04025](https://arxiv.org/abs/1508.04025)
- **Objective:** Compare attention formulations.
- **Methodology:** Global vs. local attention; dot, general and concat scoring.
- **Main findings:** Simpler multiplicative scoring works well; local attention helps on long sentences.
- **Limitations:** Still recurrent; gains are architecture-specific.
- **Relevance to FidelQubee:** Background for reading the scaled dot-product attention that our models actually use.

---

## 4. Transformer architecture

### Attention Is All You Need
- **Authors:** Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin
- **Year:** 2017 — **arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762)
- **Objective:** Replace recurrence entirely with attention.
- **Methodology:** Encoder–decoder of stacked self-attention and feed-forward blocks, multi-head attention, positional encodings, residual connections and layer normalization.
- **Main findings:** Better quality than recurrent and convolutional models at substantially lower training cost, because the encoder parallelizes over positions.
- **Limitations:** Quadratic attention cost; needs large data and careful optimization; positional encoding is an added mechanism rather than an inductive bias.
- **Relevance to FidelQubee:** The architecture of every model we consider. Our parameter and memory arithmetic in [`model-landscape.md`](model-landscape.md) is derived from this structure.

---

## 5. Multilingual, zero-shot and low-resource translation

### Google's Multilingual Neural Machine Translation System: Enabling Zero-Shot Translation
- **Authors:** Johnson, Schuster, Le, Krikun, Wu, Chen, et al. (12 authors)
- **Year:** 2016 — **arXiv:** [1611.04558](https://arxiv.org/abs/1611.04558)
- **Objective:** Serve many language pairs with one model.
- **Methodology:** A single encoder–decoder with a target-language token prepended to the source; shared wordpiece vocabulary.
- **Main findings:** One model handles many pairs; low-resource pairs improve through transfer; the model can translate pairs it never saw in training (zero-shot), though below supervised quality.
- **Limitations:** Zero-shot quality is unreliable and can collapse into the wrong target language; high-resource pairs can lose quality to capacity sharing.
- **Relevance to FidelQubee:** **Directly load-bearing.** This is the mechanism by which NLLB-200 can emit Afaan Oromoo given an Amharic source without pivoting through English. It is also the honest baseline: zero-shot/unadapted NLLB-200 on `amh_Ethi`↔`gaz_Latn` is the number our fine-tuning must beat.

### Beyond English-Centric Multilingual Machine Translation
- **Authors:** Fan, Bhosale, Schwenk, Ma, El-Kishky, Goyal, et al. (17 authors)
- **Year:** 2020 — **arXiv:** [2010.11125](https://arxiv.org/abs/2010.11125)
- **Objective:** Translate directly between non-English pairs (M2M-100).
- **Methodology:** Large-scale bitext mining for thousands of directions; a 100-language many-to-many model trained on non-English-centric data.
- **Main findings:** Direct non-English translation beats English-pivot systems on the pairs studied.
- **Limitations:** Mined data is noisy; quality remains uneven for the lowest-resource languages.
- **Relevance to FidelQubee:** The evidential basis for the project's core premise that direct Amharic↔Afaan Oromoo should beat an English pivot. Also the architecture class our NLLB checkpoints are implemented as (`M2M100ForConditionalGeneration`).

### No Language Left Behind: Scaling Human-Centered Machine Translation
- **Authors:** NLLB Team; Costa-jussà, Cross, Çelebi, Elbayad, Heafield, et al. (39 authors)
- **Year:** 2022 — **arXiv:** [2207.04672](https://arxiv.org/abs/2207.04672)
- **Objective:** Extend high-quality translation to 200 languages, prioritizing low-resource ones.
- **Methodology:** Language-identification and mining pipeline, Sparsely Gated Mixture-of-Experts, curriculum and back-translation; FLORES-200 as evaluation; human evaluation via XSTS.
- **Main findings:** Large average gains over prior work across 200 languages; distilled dense models retain much of the quality at far lower cost.
- **Limitations:** Mined bitext is noisy; quality varies widely by language; the models are released under a non-commercial licence.
- **Relevance to FidelQubee:** Our primary model family, the source of both language codes (`amh_Ethi`, `gaz_Latn`), our evaluation benchmark, and — through OPUS-NLLB — the bulk of the available Amharic–Afaan Oromoo bitext.

### Six Challenges for Neural Machine Translation
- **Authors:** Koehn, Knowles
- **Year:** 2017 — **arXiv:** [1706.03872](https://arxiv.org/abs/1706.03872)
- **Objective:** Identify where NMT underperforms SMT.
- **Methodology:** Controlled comparisons across domain, data size, rare words, long sentences, word alignment and search.
- **Main findings:** NMT degrades sharply out of domain and in low-resource conditions; below a data threshold SMT can win.
- **Limitations:** Predates Transformers and large-scale multilingual pretraining, so the thresholds reported are not current.
- **Relevance to FidelQubee:** Sets expectations. Our usable high-quality direct bitext is on the order of thousands of sentence pairs, which is squarely in the regime this paper warns about, and is the central argument for adapting a pretrained multilingual model instead of training from scratch.

### Improving Neural Machine Translation Models with Monolingual Data
- **Authors:** Sennrich, Haddow, Birch
- **Year:** 2015 — **arXiv:** [1511.06709](https://arxiv.org/abs/1511.06709)
- **Objective:** Exploit monolingual target data.
- **Methodology:** Back-translation: translate monolingual target text into the source language and add the synthetic pairs to training.
- **Main findings:** Substantial gains without architecture changes.
- **Limitations:** Quality depends on the reverse system; synthetic noise can be learned; risks reinforcing the reverse model's biases.
- **Relevance to FidelQubee:** The most promising route to more training data, since Amharic and Afaan Oromoo monolingual text is far more plentiful than parallel text. Deferred past Round 02 and conditional on a usable reverse model.

### Transfer Learning for Low-Resource Neural Machine Translation
- **Authors:** Zoph, Yuret, May, Knight
- **Year:** 2016 — **arXiv:** [1604.02201](https://arxiv.org/abs/1604.02201)
- **Objective:** Improve low-resource NMT by reusing a high-resource model.
- **Methodology:** Train a parent model on a high-resource pair, then fine-tune on the low-resource child pair.
- **Main findings:** Large BLEU gains over training the child pair alone.
- **Limitations:** Gains depend on parent–child relatedness; vocabulary mismatch must be handled.
- **Relevance to FidelQubee:** The template for our whole approach, with NLLB-200 as a massively multilingual parent that already contains both of our languages — which is a stronger starting point than this paper's bilingual parent.

### Low Resource Neural Machine Translation: A Benchmark for Five African Languages
- **Authors:** Lakew, Negri, Turchi
- **Year:** 2020 — **arXiv:** [2003.14402](https://arxiv.org/abs/2003.14402)
- **Objective:** Benchmark NMT between English and Swahili, Amharic, Tigrinya, Oromo and Somali.
- **Methodology:** Compare a bilingual baseline against semi-supervised learning, transfer learning and multilingual modelling; report multi-domain test results.
- **Main findings:** All three strategies beat the bilingual baseline; the multilingual approach gives the largest average gain, **up to +5 BLEU in six of ten directions**.
- **Limitations:** All directions are to/from English, so it provides no Amharic–Oromo result; data is small and domain-restricted.
- **Relevance to FidelQubee:** The closest prior work on our two languages, and evidence that multilingual transfer helps them specifically. It does **not** report an Amharic↔Oromo number, so it cannot serve as our baseline.

---

## 6. Subword tokenization

### Neural Machine Translation of Rare Words with Subword Units
- **Authors:** Sennrich, Haddow, Birch
- **Year:** 2015 — **arXiv:** [1508.07909](https://arxiv.org/abs/1508.07909)
- **Objective:** Translate open vocabulary with a fixed, small vocabulary.
- **Methodology:** Byte-pair encoding over characters, merging frequent pairs.
- **Main findings:** Removes the unknown-word problem and improves rare-word translation.
- **Limitations:** Segmentation is frequency-driven, not morphological; deterministic; merges can cut across morpheme boundaries.
- **Relevance to FidelQubee:** The reason a fixed 256k NLLB vocabulary can represent Amharic and Afaan Oromoo at all, and the reason our tokenization analysis must measure how badly those merges fall inside morphemes.

### SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing
- **Authors:** Kudo, Richardson
- **Year:** 2018 — **arXiv:** [1808.06226](https://arxiv.org/abs/1808.06226)
- **Objective:** Tokenize raw text without language-specific pre-tokenization.
- **Methodology:** BPE and unigram models trained directly on raw text; whitespace encoded as a meta symbol so detokenization is lossless.
- **Main findings:** Fully reversible, language-independent segmentation with no pre-tokenizer.
- **Limitations:** Vocabulary quality still depends on training-data balance; low-resource languages get few merges and fragment heavily.
- **Relevance to FidelQubee:** The tokenizer our models use, and an assignment requirement. Lossless detokenization matters because Ethiopic does not use spaces the way Latin script does.

### Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates
- **Author:** Kudo
- **Year:** 2018 — **arXiv:** [1804.10959](https://arxiv.org/abs/1804.10959)
- **Objective:** Regularize training against segmentation ambiguity.
- **Methodology:** Sample from multiple segmentations of the same sentence using a unigram language model.
- **Main findings:** Consistent gains, largest in low-resource and out-of-domain settings.
- **Limitations:** Slower training; adds a sampling hyperparameter.
- **Relevance to FidelQubee:** A cheap, directly applicable regularizer for exactly our data regime. A candidate controlled experiment, not an assumed win.

---

## 7. Parameter-efficient fine-tuning

### Parameter-Efficient Transfer Learning for NLP
- **Authors:** Houlsby, Giurgiu, Jastrzebski, Morrone, de Laroussilhe, Gesmundo, et al.
- **Year:** 2019 — **arXiv:** [1902.00751](https://arxiv.org/abs/1902.00751)
- **Objective:** Adapt a large model without updating all of its weights.
- **Methodology:** Small bottleneck adapter modules inserted between frozen Transformer layers.
- **Main findings:** Near full fine-tuning quality while training a few percent of parameters.
- **Limitations:** Adds inference latency; adapter placement and width need tuning.
- **Relevance to FidelQubee:** Establishes that adaptation need not touch every weight, which is what makes a 600M-parameter model trainable on free-tier GPUs.

### MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer
- **Authors:** Pfeiffer, Vulić, Gurevych, Ruder
- **Year:** 2020 — **arXiv:** [2005.00052](https://arxiv.org/abs/2005.00052)
- **Objective:** Transfer to languages absent or weak in pretraining.
- **Methodology:** Separate language, task and invertible adapters, composed at inference.
- **Main findings:** Strong gains for low-resource and unseen languages.
- **Limitations:** Multi-stage training; needs monolingual data per language.
- **Relevance to FidelQubee:** The principled answer to mBART-50's missing languages, and the reason we treat "add a language to mBART-50" as a research question with a known method rather than an impossibility or a triviality.

### LoRA: Low-Rank Adaptation of Large Language Models
- **Authors:** Hu, Shen, Wallis, Allen-Zhu, Li, Wang, et al.
- **Year:** 2021 — **arXiv:** [2106.09685](https://arxiv.org/abs/2106.09685)
- **Objective:** Adapt large models with far fewer trainable parameters.
- **Methodology:** Freeze the base weights; learn low-rank update matrices for selected projections. Updates can be merged at inference.
- **Main findings:** Matches or exceeds full fine-tuning on the tasks studied with orders of magnitude fewer trainable parameters, and no added inference latency once merged.
- **Limitations:** Rank and target-module choice matter; very large distribution shifts may still need full fine-tuning.
- **Relevance to FidelQubee:** Our primary adaptation method, via `peft`. It removes optimizer state for frozen weights, which is the dominant memory cost in our GPU estimates.

### QLoRA: Efficient Finetuning of Quantized LLMs
- **Authors:** Dettmers, Pagnoni, Holtzman, Zettlemoyer
- **Year:** 2023 — **arXiv:** [2305.14314](https://arxiv.org/abs/2305.14314)
- **Objective:** Fine-tune on a single consumer GPU.
- **Methodology:** 4-bit NormalFloat quantization of frozen weights, double quantization, paged optimizers, LoRA on top.
- **Main findings:** Large models fine-tuned on one GPU with little quality loss relative to 16-bit.
- **Limitations:** Quantization overhead; designed for decoder-only LLMs, so transfer to a 600M encoder–decoder is not automatic.
- **Relevance to FidelQubee:** The fallback if the 1.3B comparison model will not fit in free-tier GPU memory. Listed as a contingency, not a plan.

---

## 8. Pretrained multilingual sequence-to-sequence models

### Multilingual Denoising Pre-training for Neural Machine Translation (mBART)
- **Authors:** Liu, Gu, Goyal, Li, Edunov, Ghazvininejad, et al.
- **Year:** 2020 — **arXiv:** [2001.08210](https://arxiv.org/abs/2001.08210)
- **Objective:** Pretrain a full seq2seq model for translation.
- **Methodology:** Denoising autoencoding (sentence permutation, span masking) over monolingual corpora in 25 languages.
- **Main findings:** Large gains when fine-tuned for translation, especially for low-resource pairs; enables transfer to pairs unseen in pretraining.
- **Limitations:** Fixed language set; gains shrink for high-resource pairs.
- **Relevance to FidelQubee:** The pretraining objective behind our comparison model, and the basis for asking whether a language outside the pretraining set can be added.

### Multilingual Translation with Extensible Multilingual Pretraining and Finetuning (mBART-50)
- **Authors:** Tang, Tran, Li, Chen, Goyal, Chaudhary, et al.
- **Year:** 2020 — **arXiv:** [2008.00401](https://arxiv.org/abs/2008.00401)
- **Objective:** Extend an existing multilingual pretrained model to more languages.
- **Methodology:** Extend mBART-25 to 50 languages by continued pretraining, then multilingual fine-tuning.
- **Main findings:** A pretrained multilingual model **can be extended to additional languages** without retraining from scratch, and multilingual fine-tuning is competitive with bilingual.
- **Limitations:** The extension still requires monolingual data at pretraining scale for each new language; the released 50-language set does not include Amharic or Afaan Oromoo.
- **Relevance to FidelQubee:** **The key citation for ADR-002.** It is the published precedent that mBART's language set is extensible, which makes "adapt mBART-50 to two unsupported languages" a scientifically grounded comparison rather than an invented one — while also documenting the cost that makes it our secondary, not primary, model.

### mT5: A massively multilingual pre-trained text-to-text transformer
- **Authors:** Xue, Constant, Roberts, Kale, Al-Rfou, Siddhant, et al.
- **Year:** 2020 — **arXiv:** [2010.11934](https://arxiv.org/abs/2010.11934)
- **Objective:** A multilingual text-to-text model covering 101 languages.
- **Methodology:** T5 architecture and span-corruption objective trained on mC4.
- **Main findings:** Strong multilingual benchmark results; performance scales with size.
- **Limitations:** Pretrained only on span corruption, so it is not a translation model out of the box and needs substantial supervised data to become one.
- **Relevance to FidelQubee:** Considered and rejected as a primary or comparison model: with only thousands of high-quality pairs, a model with no translation pretraining is the wrong bet. Recorded in [`model-landscape.md`](model-landscape.md).

---

## 9. Evaluation metrics

### Bleu: a Method for Automatic Evaluation of Machine Translation
- **Authors:** Papineni, Roukos, Ward, Zhu
- **Year:** 2002 — ACL 2002, pp. 311–318 — **DOI:** [10.3115/1073083.1073135](https://doi.org/10.3115/1073083.1073135)
- **Objective:** Automatic, reusable MT evaluation.
- **Methodology:** Modified n-gram precision against references with a brevity penalty.
- **Main findings:** Correlates with human judgement at corpus level.
- **Limitations:** Word-level and tokenization-sensitive; weak at sentence level; penalizes legitimate variation; **structurally unfavourable to morphologically rich languages**, where one wrong affix invalidates a whole token.
- **Relevance to FidelQubee:** Required by the assignment and reported, but it cannot be our only metric. Both of our languages are morphologically rich, Amharic especially.

### chrF: character n-gram F-score for automatic MT evaluation
- **Author:** Popović — **Year:** 2015 — WMT15, pp. 392–395
- **DOI:** [10.18653/v1/W15-3049](https://doi.org/10.18653/v1/W15-3049)
- **Objective:** Evaluate at character level instead of word level.
- **Methodology:** F-score over character n-grams, recall weighted by β.
- **Main findings:** Better human correlation than word-level metrics, particularly for morphologically rich languages.
- **Limitations:** Less interpretable; still reference-based.
- **Relevance to FidelQubee:** The metric most appropriate to our languages, because it gives partial credit for a correct stem with a wrong affix — exactly the error type our morphological analysis targets.

### chrF++: words helping character n-grams
- **Author:** Popović — **Year:** 2017 — WMT17, pp. 612–618
- **DOI:** [10.18653/v1/W17-4770](https://doi.org/10.18653/v1/W17-4770)
- **Objective:** Add limited word-level information to chrF.
- **Methodology:** Combine character n-grams with word unigrams and bigrams.
- **Main findings:** Improves correlation with human judgement over chrF.
- **Limitations:** Adds word-order sensitivity and so some tokenization sensitivity.
- **Relevance to FidelQubee:** Required by the assignment. Note the implementation trap recorded in [`../methodology/evaluation-protocol.md`](../methodology/evaluation-protocol.md): in sacreBLEU, `word_order` defaults to **0**, so asking for `chrf` yields chrF, not chrF++. chrF++ requires `word_order=2`.

### A Call for Clarity in Reporting BLEU Scores
- **Author:** Post — **Year:** 2018 — WMT18 — **arXiv:** [1804.08771](https://arxiv.org/abs/1804.08771)
- **Objective:** Make BLEU scores comparable across papers.
- **Methodology:** Identify tokenization and preprocessing as the source of incomparability; release sacreBLEU, which computes BLEU from detokenized output and emits a version signature.
- **Main findings:** Published BLEU scores are frequently not comparable; a signature makes the configuration explicit.
- **Limitations:** Does not fix BLEU's own weaknesses, only its reporting.
- **Relevance to FidelQubee:** Why we report sacreBLEU signatures rather than bare numbers, and why we evaluate on detokenized text. Our own normalization choices are a tokenization decision in disguise, so the signature plus the normalization configuration must be reported together.

---

## 10. Ethiopian language NLP

### Natural Language Processing in Ethiopian Languages: Current State, Challenges, and Opportunities
- **Authors:** Tonja, Belay, Azime, Ayele, Mehamed, Kolesnikova, Yimam
- **Year:** 2023 — **arXiv:** [2303.14406](https://arxiv.org/abs/2303.14406)
- **Objective:** Survey NLP for Amharic, Afaan Oromoo, Tigrinya and Wolaytta, and catalogue resources.
- **Methodology:** Literature survey plus a maintained public repository of available resources.
- **Main findings:** Identifies research gaps and the scarcity of public resources across these languages.
- **Limitations:** A survey, so it reports no new experimental result; resource lists age quickly.
- **Relevance to FidelQubee:** The best single entry point for our two languages, and corroboration that resource scarcity, not method novelty, is the binding constraint.

### EthioMT: Parallel Corpus for Low-resource Ethiopian Languages
- **Authors:** Tonja, Kolesnikova, Gelbukh, Kalita
- **Year:** 2024 — **arXiv:** [2403.19365](https://arxiv.org/abs/2403.19365)
- **Objective:** Release a parallel corpus for 15 Ethiopian languages and a benchmark for better-resourced ones.
- **Methodology:** Corpus collection, plus evaluation of 23 Ethiopian languages with Transformer and fine-tuning approaches.
- **Main findings:** Provides parallel data and baselines where almost none existed publicly.
- **Limitations:** The abstract does not state per-pair sentence counts or which pairings exist, so whether a **direct** Amharic–Afaan Oromoo subset is included is **unresolved** and must be checked against the release itself. See the open question in [`dataset-registry.md`](dataset-registry.md).
- **Relevance to FidelQubee:** The highest-value dataset candidate to verify in Round 02. Note that a Hugging Face dataset named `Walelign/EthioMT` is **not** this corpus (verified in Round 01; it is an English→Amharic gender-bias set).

### The Effect of Normalization for Bi-directional Amharic-English Neural Machine Translation
- **Authors:** Belay, Tonja, Kolesnikova, Yimam, Ayele, Haile, Sidorov, Gelbukh
- **Year:** 2022 — **arXiv:** [2210.15224](https://arxiv.org/abs/2210.15224)
- **Objective:** Build Amharic–English NMT and measure the effect of Amharic homophone normalization.
- **Methodology:** Compile an Amharic–English parallel dataset; fine-tune M2M-100 in both directions; compare with and without homophone normalization.
- **Main findings:** Reported **BLEU 37.79 (am→en)** and **32.74 (en→am)**; **homophone normalization improved translation in both directions**.
- **Limitations:** Amharic–English only; a single architecture; the normalization gain is reported without an ablation over which homophone families matter.
- **Relevance to FidelQubee:** **The direct precedent for our normalization experiment** and the published justification for folding Fidel homophones. Its scores are for Amharic–English and are **not** a target or baseline for Amharic–Afaan Oromoo.

### Extended Parallel Corpus for Amharic-English Machine Translation
- **Authors:** Gezmu, Nürnberger, Bati
- **Year:** 2021 — **arXiv:** [2104.03543](https://arxiv.org/abs/2104.03543)
- **Objective:** Build and release an Amharic–English parallel corpus with baselines.
- **Methodology:** Acquisition, preprocessing, segmentation and alignment; SMT and NMT baselines; back-translation and a large monolingual language model.
- **Main findings:** NMT beat SMT by roughly **six to seven BLEU**; among NMT models, **subword models beat word-based models by three to four BLEU**.
- **Limitations:** Amharic–English only.
- **Relevance to FidelQubee:** Independent evidence from Amharic specifically that subword segmentation is worth its complexity, which supports our tokenization experiments.

### Crowdsourcing Parallel Corpus for English-Oromo Neural Machine Translation using Community Engagement Platform
- **Authors:** Chala, Debisa, Diriba, Getachew, Getu, Shiferaw
- **Year:** 2021 — **arXiv:** [2102.07539](https://arxiv.org/abs/2102.07539)
- **Objective:** Build English↔Afaan Oromoo NMT and grow the corpus by crowdsourcing.
- **Methodology:** Collect **just over 40k sentence pairs**, about a quarter via a Community Engagement Platform; train NMT.
- **Main findings:** Promising results from a corpus of that size; crowdsourcing is a viable enrichment route.
- **Limitations:** English–Oromo only; limited corpus size and diversity, which the authors state constrained the work.
- **Relevance to FidelQubee:** The clearest statement of Afaan Oromoo's resource position, and a precedent for human-in-the-loop data collection if we need more pairs.

### EthioLLM: Multilingual Large Language Models for Ethiopian Languages with Task Evaluation
- **Authors:** Tonja, Azime, Belay, Yigezu, Mehamed, Ayele, Jibril, Woldeyohannis, Kolesnikova, Slusallek, Klakow, Xiong, Yimam
- **Year:** 2024 — **arXiv:** [2403.13737](https://arxiv.org/abs/2403.13737)
- **Objective:** Release multilingual LLMs for five Ethiopian languages plus English, and a benchmark.
- **Methodology:** Train and open-source models for **Amharic, Ge'ez, Afaan Oromoo, Somali and Tigrinya**; evaluate on five downstream tasks; release via the EthioNLP Hugging Face organization.
- **Main findings:** Open models and benchmarks for languages that previously had few.
- **Limitations:** Covers five downstream tasks; not a dedicated bidirectional MT system for our pair.
- **Relevance to FidelQubee:** Confirms both our languages are actively worked on and points to EthioNLP as a resource source. Not a substitute for a direct Amharic↔Afaan Oromoo translation model.

### Evaluating Machine Translation Datasets for Low-Web Data Languages: A Gendered Lens
- **Authors:** Nigatu, Mamo, Balcha, Tesfaye, Zewdie, Nesiru, Hailu, Yayo
- **Year:** 2025 — **arXiv:** [2511.03880](https://arxiv.org/abs/2511.03880)
- **Objective:** Audit the quality of MT datasets for **Afaan Oromoo, Amharic and Tigrinya**, focusing on gender representation.
- **Methodology:** Qualitative and quantitative analysis of domain coverage and gender representation in existing MT datasets for these three languages.
- **Main findings:** Training data is heavily **political and religious** in domain while benchmarks concentrate on **news, health and sports**; a large **skew toward the male gender** in person names, grammatical gender of verbs and stereotyped depictions; **harmful and toxic depictions of women**, most prominent in the language with the *most* data. Quantity does not guarantee quality.
- **Limitations:** Three languages; focused on gender rather than all quality axes.
- **Relevance to FidelQubee:** **The most operationally important paper for our data work.** It covers exactly our two languages, it independently predicts the religious-domain skew we observed first-hand in the OPUS-NLLB Amharic–Oromo bitext (see [`dataset-registry.md`](dataset-registry.md)), and it establishes a train/test domain mismatch we must measure rather than assume away. It drives the domain and bias audit in [`../methodology/ethics-and-licensing.md`](../methodology/ethics-and-licensing.md).

---

## What this review does not establish

Stated plainly, because the gap defines the project:

1. **No published BLEU or chrF++ score for direct Amharic↔Afaan Oromoo translation was found in Round 01.** Every Ethiopian MT paper located here evaluates to or from English. We therefore have **no external baseline to compare against**, and must produce our own unadapted-model baseline before any fine-tuning claim can mean anything.
2. **No paper located here reports a direct Amharic–Afaan Oromoo parallel corpus built for that pair.** The available direct bitext is either mined (OPUS-NLLB) or English-pivoted multi-parallel data (TICO-19, FLORES-200).
3. **Whether `gaz_Latn` (West Central Oromo) adequately covers the written Afaan Oromoo our corpus contains is not settled by any source found here.** It requires native-speaker judgement; see [`linguistic-analysis.md`](linguistic-analysis.md).
4. The absence of a result is not evidence that none exists. These are the limits of a Round 01 search of arXiv and the ACL Anthology, not a claim about the whole literature. Non-English-language theses and Ethiopian university repositories were not searched and may well contain relevant work.
