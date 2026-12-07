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

## 11. Direct Amharic-Afaan Oromoo machine translation: prior work

> **Round 01 correction.** Round 01 concluded that no published direct
> Amharic-Afaan Oromoo translation score existed. **That conclusion was wrong.**
> Prior direct work exists, including a published NLLB baseline on this exact
> pair. Caveat 4 of the old closing section had correctly flagged that Ethiopian
> university repositories were not searched; the search was then not extended,
> and the unproven absence was written up as a finding. The error and its root
> cause are recorded in
> [`../rounds/ROUND_01_REMEDIATION.md`](../rounds/ROUND_01_REMEDIATION.md).

### 11.1 Parallel Corpora for bi-Directional SMT for Seven Ethiopian Language Pairs

- **Citation key:** `teferra-abate-etal-2018-parallel`
- **Authors:** Teferra Abate, Melese, Yifiru Tachbelie, Meshesha, Atinafu, Mulugeta, Assabie, Abera, Ephrem, Abebe, Tsegaye, Lemma, Andargie, Shifaw (14 authors)
- **Venue:** First Workshop on Linguistic Resources for NLP, August 2018, Santa Fe, pp. 83-90
- **URL:** https://aclanthology.org/W18-3812/
- **Objective:** Build parallel corpora for Amharic, Tigrigna, Afan-Oromo, Wolaytta and Geez, and verify usability through baseline bidirectional SMT on seven pairs.
- **Methodology:** Phrase-based SMT with **Moses**, **GIZA++** word alignment and **SRILM** language models. Each corpus split **80% train / 10% tune / 10% test**. BLEU for automatic scoring.
- **Amharic-Afan Oromo specifics, read from the paper's Tables 1 and 2:**

  | Property | Value |
  |---|---|
  | Sentence pairs | **11,457** |
  | Amharic tokens / types | 163,816 / 37,283 |
  | Afan-Oromo tokens / types | 214,335 / 24,005 |
  | Average sentence length | Amharic 14, Afan-Oromo 18 |
  | Approximate test split size | ~1,146 sentences (10%) |
  | **BLEU Amharic to Afan Oromo** | **17.79** |
  | **BLEU Afan Oromo to Amharic** | **13.11** |

- **Findings:** All corpora are usable for MT research. Performance **drops when an Ethio-Semitic language is the target**, which the authors attribute to its morphological complexity. Our direction pair shows exactly this asymmetry: 17.79 into Oromo against 13.11 into Amharic.
- **Reproducibility issues:** BLEU is reported with no tokenizer specification and no sacreBLEU signature (the paper predates that norm), so the figures are not reproducible as stated. The test split is the authors' own 10% of their own corpus and is not published as a split. Domain is narrow.
- **Availability and licensing:** This is the **corpus paper behind the AAU GitHub repository** (`AAUThematic4LT/Parallel-Corpora-for-Ethiopian-Languages`), whose README asks users of the data to cite the papers. The repository carries **no license file**. See [`dataset-registry.md`](dataset-registry.md).
- **Independent corroboration of our own measurement:** 214,335 Oromo tokens against 163,816 Amharic tokens over the same 11,457 sentences is a token ratio of **1.31**, consistent in direction and rough magnitude with the **1.41** we measured on OPUS data in Round 01.

### 11.2 Yeswa-Stories: A Three-Way Parallel Dataset of Female African Figures in Low-Web Data Languages

- **Citation key:** `mamo-nigatu-2026-yeswa`
- **Authors:** Mamo, Bethelhem; Nigatu, Hellina
- **Venue:** GITT 2026 (Gender-Inclusive Translation Technologies), EAMT, June 2026, Tilburg, pp. 81-86
- **URL:** https://aclanthology.org/2026.gitt-1.7/
- **Objective:** Build a culturally grounded three-way parallel benchmark for studying gender representation in MT for Amharic, Afaan Oromo and Tigrinya.
- **Methodology:** **1,300 aligned sentences.** English sentences drawn from Wikipedia articles about notable African women and translated into all three target languages by **human translators**, then augmented with **locally sourced content** reflecting local cultural context. NLLB and Google Translate were evaluated against the human references across all six directions.
- **Reported results, Table 1 of the paper. These are the most directly relevant published numbers for this project:**

  | Direction | #Sents | NLLB BLEU | NLLB chrF | Google BLEU | Google chrF |
  |---|---|---|---|---|---|
  | **Amharic to Afaan Oromo** | 1,300 | **4.53** | **40.29** | 13.65 | 49.61 |
  | **Afaan Oromo to Amharic** | 1,287 | **1.31** | **14.78** | 12.43 | 36.76 |
  | Amharic to Tigrinya | 1,300 | 5.71 | 29.01 | 6.99 | 30.44 |
  | Tigrinya to Amharic | 1,300 | 8.80 | 36.64 | 15.80 | 42.27 |
  | Afaan Oromo to Tigrinya | 1,299 | 0.87 | 12.18 | 4.79 | 25.78 |
  | Tigrinya to Afaan Oromo | 1,300 | 3.26 | 36.86 | 9.22 | 45.52 |

- **Findings:** Google Translate outperforms NLLB in **every** direction on both metrics, with the largest gaps when Afaan Oromo is the source (chrF difference of 22.0 points for Oromo to Amharic). The authors further report **NLLB hallucinating content wholly unrelated to the source**.
- **Why this matters more than any other entry here:** it is **effectively a published version of our own planned B0 baseline**, for the same model family and the same two directions. It establishes four things we had treated as unknown:
  1. Unadapted NLLB on this pair is **very weak**: BLEU 1.31 to 4.53.
  2. The **om to am direction is markedly harder** for NLLB than am to om, the *same* asymmetry direction as §11.1's SMT result.
  3. **chrF is far more informative than BLEU at this quality level** (chrF 40.29 against BLEU 4.53), which independently supports our decision to report a character-level metric as primary.
  4. NLLB failure on this pair is partly **hallucination**, not just lexical error, which is a qualitative error category our Round 02 human-evaluation templates must capture.
- **Reproducibility issues:** The NLLB variant (600M / 1.3B / 3.3B), generation settings and chrF parameters are not restated in the sections retrieved. chrF is reported, not chrF++.
- **Availability and licensing:** The paper's own text is CC-BY-ND. The **dataset** is published separately on Hugging Face as `bethelhemyemane/yeswa-stories` under the **Nwulite Obodo Open Data License (NOODL)**, not a Creative Commons license. The dataset repository was **not publicly accessible** when checked in Round 02. Full status in [`dataset-registry.md`](dataset-registry.md).

### 11.3 Attention-based Amharic-to-Afaan Oromo Neural Machine Translation

- **Author:** Gashaw, Meron — **Institution:** Jimma University, MSc thesis
- **URL:** https://repository.ju.edu.et/handle/123456789/6168
- **Objective:** Build an NMT system translating Amharic to Afaan Oromo and quantify the contribution of attention.
- **Methodology:** Encoder-decoder using a **bidirectional GRU**, built both with and without an attention mechanism for comparison. Direction: **Amharic to Afaan Oromo only.**
- **Reported results:** **BLEU 61.49** without attention, **BLEU 67.82** with attention.
- **Findings:** Attention resolved the long-sentence degradation and the growing word-vector dimensionality the plain encoder-decoder suffered from. The abstract states that prior to this work no other NMT system translated Amharic to Afaan Oromo.
- **Dataset provenance, size, and train/test separation:** **not stated in the abstract.** The full text was not retrieved in this round.
- **Reproducibility assessment, stated plainly:** **BLEU 67.82 is not plausible as a corpus-level score on held-out low-resource Amharic to Afaan Oromoo data.** Phrase-based SMT on a comparable corpus scored 17.79 (§11.1) and a published NLLB evaluation scored 4.53 (§11.2). A 50 to 63 point gap is not attributable to adding attention to a BiGRU. The likeliest explanations are test data overlapping training data, evaluation performed on training data, a very small and highly repetitive test set, or a non-standard BLEU implementation. We cannot say which, because the full text was not obtained. **Recorded as an unverified historical result. Not a baseline and not a target.**

### 11.4 Bidirectional Amharic-Afaan Oromo Machine Translation Using Hybrid Approach

- **Author:** Tulu, Gelan — **Institution:** Addis Ababa University — **Date:** 2020-03-03
- **URL:** https://etd.aau.edu.et/items/a8a5d74d-1211-4262-b621-46729c7ec29f (handle http://etd.aau.edu.et/handle/123456789/22101)
- **Objective:** Build a bidirectional Amharic-Afaan Oromo system combining rule-based reordering with SMT.
- **Methodology:** Four components: POS-driven **sentence reordering** that pre-processes source structure to resemble target structure, a language model built with **IRSTLM**, a translation model built with **GIZA++**, and a decoder. Because no public POS tagger exists for either language, a **tagged corpus was prepared manually**. Reordering rules were designed from a study of both languages' syntax.
- **Reported results:**

  | Approach | Amharic to Afaan Oromo | Afaan Oromo to Amharic |
  |---|---|---|
  | Statistical | **89.39%** | **80.33%** |
  | Hybrid | **91.56%** | **82.24%** |

- **Findings:** The hybrid approach is slightly better than pure SMT in both directions.
- **Dataset provenance, size, and train/test separation:** **not stated in the abstract.** The full text was not retrieved in this round.
- **Reproducibility assessment, stated plainly:** **BLEU 91.56 is not a credible corpus-level score on held-out data for any language pair**, and far less so for a low-resource one: it would imply near-perfect output, above typical inter-human agreement. The scores are written as percentages, which may signal a different quantity from corpus BLEU (for example an accuracy or a per-sentence average). Against §11.1's 17.79 and §11.2's 4.53 on this same pair, the most probable explanations are train/test overlap or a non-standard metric. **Recorded as an unverified historical result. Not a baseline and not a target.**
- **Note on the asymmetry:** both §11.3 and §11.4 preserve the am to om > om to am ordering seen in §11.1 and §11.2. The *direction* of the asymmetry replicates across every study found, even where the *magnitudes* are not credible. That ordering is the one robust cross-study finding in this literature.

### 11.5 Further related work

Found via §11.1's reference list and a literature search. Each row carries the
verification status actually achieved, because several could not be confirmed at
a primary source within this round.

| Work | Reported result | Verification status |
|---|---|---|
| Bi-directional Amharic-Afaan Oromo MT using a statistical approach (Emebet; St. Mary's University) | am to om **19.77%**, om to am **16.14%** average BLEU; morpheme-level alignment beat word-level | **Unverified at primary source.** Located via search; PDF not retrieved. Magnitude is consistent with §11.1 |
| NMT for Afaan Oromo-Amharic using Transformer and RNN (LSTM), Springer, listed 2025 | Transformer om to am **18.5%**, am to om **21.2%**; LSTM **8.72%** / **10.39%** | **Unverified at primary source.** The Springer chapter page returned a block response to our request. Magnitude is consistent with §11.1 |
| Gasser (2011), *HornMorpho: a system for morphological processing of Amharic, Oromo, and Tigrinya* | A morphological analyser covering **both** our languages | Cited in §11.1's references. **High priority** for the morphological error analysis planned in later rounds |
| Griefenow-Mewis (2001), *A grammatical sketch of written Oromo*, Rudiger Koppe | Reference grammar | Cited in §11.1's references. This is a published grammar for the language whose absence [`linguistic-analysis.md`](linguistic-analysis.md) gives as the reason several Afaan Oromoo morphology claims are left unasserted |
| Daba Jabesa (2013), bi-directional English-Afaan Oromo MT, hybrid approach, MSc | Not extracted | Cited in §11.1's references. English-paired, so not a direct baseline |
| Adugna Sisay (2009), English-Afan Oromo SMT, MSc | Not extracted | Cited in §11.1's references. English-paired, so not a direct baseline |

The morpheme-level finding in the first row and the Transformer-over-LSTM
finding in the second are both consistent with §11.1's conclusion that
morphological complexity is the dominant difficulty on this pair. Neither is
asserted here as established, because neither was read at its source.

### 11.6 Historical results versus directly comparable baselines

**This section governs how everything above may be used.**

None of §11.1 to §11.5 is a directly comparable experimental baseline for this
project. Each differs from our planned evaluation in at least one way that makes
a numeric comparison invalid:

| Requirement for comparability | §11.1 SMT | §11.2 Yeswa / NLLB | §11.3 JU | §11.4 AAU | §11.5 |
|---|---|---|---|---|---|
| Same test corpus as ours | No, own 10% split | No, Yeswa-Stories | Unstated | Unstated | No |
| Test set publicly available | Corpus yes, split no | **Dataset published, access gated** | No | No | No |
| Tokenization specified | No | Partly | No | No | No |
| sacreBLEU signature given | No | No | No | No | No |
| chrF or chrF++ reported | No | **chrF only** | No | No | No |
| Train/test separation documented | Yes, 80/10/10 | Not applicable, zero-shot | **No** | **No** | No |
| Magnitude plausible | Yes | Yes | **No** | **No** | Yes |

**Rules adopted as a consequence, binding on all later rounds:**

1. **Never compare BLEU across test corpora.** 17.79 (§11.1), 4.53 (§11.2) and 91.56 (§11.4) are **not three measurements of one quantity**. They are different systems, on different test sets, scored by different metric implementations. Ranking them, or reporting them in one column without the test set named, would be a category error.
2. **The only controlled baseline is one we measure ourselves**, on a fixed test set we have reserved before training, with sacreBLEU signatures and the normalization configuration recorded. That is B0 in [`../methodology/experimental-design.md`](../methodology/experimental-design.md). Prior work does not remove the need for it.
3. **§11.2 is the one usable external sanity check**, because it evaluates the same model family in the same two directions. If our B0 on a comparable set lands far above NLLB BLEU 1.31 to 4.53, the first hypothesis is a bug or contamination in our pipeline, not success.
4. **§11.3 and §11.4 must never be quoted as targets.** Treating BLEU 91.56 as a number to beat would mean building on an unverified and implausible figure.
5. **Domain is a confound across every entry.** §11.1's corpus is religious (the AAU repository layout shows JW Bible and JW daily texts), §11.2 is female-centred narrative, and §11.3 and §11.4 state no domain. Any gap between two of these may be a domain difference rather than a system difference.
6. **When any of these numbers appears in a report, it carries its test set.** "BLEU 17.79 (Teferra Abate et al. 2018, own 10% split of an 11,457-pair religious corpus, no sacreBLEU signature)" is acceptable. "BLEU 17.79" alone is not.

### 11.7 What §11 still does not establish

1. **No published, reproducible, signature-bearing baseline exists for direct Amharic-Afaan Oromoo translation.** Prior direct results exist, but none meets the bar in §11.6.
2. **No prior work found reports chrF++** on this pair. §11.2 reports chrF.
3. **The two implausible thesis results could not be diagnosed**, because their full texts were not retrieved. The concern and its basis are stated; the cause is not asserted.
4. **No corpus for this pair built independently of both English and religious text has been found.** §11.1's is religious, §11.2's is partly English-sourced and partly locally sourced.
5. **The two §11.5 rows marked unverified remain unverified.** They are recorded so a later round can retrieve them, not relied upon.

---

## What this review does not establish

Stated plainly, because the gap defines the project:

1. **No published *reproducible and directly comparable* baseline for direct Amharic-Afaan Oromoo translation was found.** Direct prior results do exist and are documented in §11; the Round 01 claim that none existed was wrong. None of them carries a sacreBLEU signature, a specified tokenization and an available test split together, so none can serve as a controlled comparison. Our own unadapted-model baseline is still required before any fine-tuning claim can mean anything.
2. **No paper located here reports an Amharic-Afaan Oromoo parallel corpus built for that pair independently of English and of religious text.** The direct bitext available to us is mined (OPUS-NLLB), English-pivoted multi-parallel data (TICO-19, FLORES-200), religious (the AAU corpus of §11.1), or partly English-sourced (§11.2).
3. **Whether `gaz_Latn` (West Central Oromo) adequately covers the written Afaan Oromoo in our corpus is not settled by any source found here.** It requires native-speaker judgement; see [`linguistic-analysis.md`](linguistic-analysis.md). Note that §11.2 evaluated NLLB on this pair without reporting a dialect-coverage caveat, which is not evidence that none applies.
4. The absence of a result is not evidence that none exists. **Round 01 violated this caveat while stating it**: the search covered arXiv and the ACL Anthology, the caveat correctly named Ethiopian university repositories as unsearched, and the conclusion was nonetheless written as an absence. §11 is the result of searching them. Non-English-language publications remain unsearched.
