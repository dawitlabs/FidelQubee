# 160 Questions an Instructor Might Ask

Every answer here is consistent with the final project report. Numbers are the measured ones.

## The problem and the approach

**Q1. What does this project do?** It translates directly between Amharic (`amh_Ethi`) and
Afaan Oromoo (`gaz_Latn`) in both directions, with one model and no English pivot.

**Q2. What does "direct" mean?** The model takes Amharic in and produces Afaan Oromoo out, in
one pass of one model. No English appears anywhere in the inference path.

**Q3. What is a pivot system?** Two models chained through a third language, usually English.

**Q4. Why not pivot?** Errors compose, and information that English does not mark is lost at
the English step and cannot be recovered afterwards.

**Q5. Give an example of information lost at the English pivot.** Afaan Oromoo distinguishes
`laafaa` (soft) from `lafa` (earth) by vowel length; English has one spelling for the
translation of each in context and does not force the distinction.

**Q6. Quantify error composition.** If the first leg has adequacy $p_1$ and the second $p_2$,
the composed system is bounded above by $p_1 p_2$. At 0.8 each, 0.64.

**Q7. Which scripts are involved?** Fidel (Ge'ez) for Amharic, Qubee (Latin-based) for Afaan
Oromoo.

**Q8. What language family does each belong to?** Amharic is Semitic; Afaan Oromoo is
Cushitic. Both are Afroasiatic.

**Q9. Why is this pair hard?** Very little parallel data, most of it with unresolved training
rights, rich morphology in both languages, and no GPU.

**Q10. What is the single most binding constraint?** Usage rights. 13,421 of 14,455 cleaned
records cannot be trained on.

**Q11. Is it a crawling problem?** No. A discovery campaign that evaluated public sources
yielded zero additional usable pairs. The blockage is permissions.

**Q12. How many pairs is the project authorized to train on?** 1,034.

**Q13. How many directional examples is that?** 2,068, because each pair is used in both
directions.

**Q14. Does that doubling create new data?** No. It is a change of representation. The
project states this explicitly everywhere the number appears.

## Data and the pipeline

**Q15. How many stages does the corpus pipeline have?** Fifteen.

**Q16. Name the main ones.** Load, normalize, language identification, script validation,
exact deduplication, near-deduplication, quality flagging, rights resolution, splitting, and
leakage verification.

**Q17. What is exact deduplication?** Removing pairs whose normalized text is identical.

**Q18. What is near-deduplication?** Removing pairs that are very similar but not identical.
It is quadratic in corpus size and will need minhash with locality-sensitive hashing above
roughly 250,000 pairs.

**Q19. How many quality flags are there?** Fourteen, each with a recorded disposition.

**Q20. What does "disposition" mean?** What was done about the flag: accepted, quarantined or
excluded, recorded rather than implied.

**Q21. What is leakage?** Benchmark sentences appearing in training data, which makes
evaluation scores meaningless.

**Q22. How is leakage prevented here?** By a pipeline gate that fails the build, verified by
deliberately inserting a reserved sentence and confirming the failure.

**Q23. How many sentences are reserved?** 4,018, and the executed run's training set was
verified disjoint from all of them.

**Q24. What is the authorization gate?** `assert_authorized`, which raises before any
artifact is written if a sentence is not on the training manifest.

**Q25. Why assert rather than filter?** A filter silently drops data and the run proceeds; an
assertion stops and names the problem.

**Q26. What is a training manifest?** A content-hashed list of exactly which sentences a run
may read.

**Q27. Why hash it?** So a later round can prove which data a result came from.

**Q28. What was the executed run's manifest hash?** The manifest hash is recorded in the
round artifacts; the training set hash of the remote package is `a2cabdad9083da13`.

**Q29. How many records were cleaned in total?** 14,455.

**Q30. Why is 14,236 minus 11,251 not the authorized count?** Because the sets overlap and the
categories are not disjoint; the project documents this specifically because the subtraction
is tempting and wrong. The authorized count is 1,034.

**Q31. Which datasets survived into training?** `tico19` with 1,638 sentence sides and
`opus_wikimedia` with 430.

**Q32. What is TICO-19?** A translation initiative dataset from the COVID-19 period,
released CC0.

**Q33. What is the domain mix of the splits?** Training 92.51% religious, validation 99.47%
religious, test 79.09% public health.

**Q34. Why does that matter?** A model selected on a validation split that is almost entirely
one domain is selected on a domain that barely appears in the test split.

**Q35. What is OPUS?** The standard public aggregation of parallel corpora.

**Q36. What does OPUS show for this pair?** Over a million Amharic-English pairs against
under thirty thousand Amharic-Oromo, measured against the same inventory.

**Q37. Were there wrong-language rows in public mined data?** Yes. Two of the three
highest-scoring rows in a public mined corpus for this pair are not in the expected language.

**Q38. What does that imply about margin filtering?** That a high score does not establish
that a row is in the right language, so filtering by score alone does not fix contamination.

**Q39. What is MT560?** A large multilingual translation dataset. Its English-Amharic and
English-Oromo parts were downloaded and verified by hash; **no Amharic-Oromoo pairs have been
derived from them**, and the rows were not counted.

**Q40. Is the corpus committed to the repository?** Only the two source corpora whose licences
permit redistribution: TICO-19 (CC0) and OPUS Wikimedia (CC-BY-SA-4.0). The other corpora, the
processed corpus, checkpoints, tokenizer binaries and tokens are not committed.

## Normalization and linguistics

**Q41. What is normalization here?** An auditable transformation over raw text, with the raw
text preserved.

**Q42. Give an Amharic normalization example.** Unifying homophone characters that are
encoded differently but render the same.

**Q43. What must never be done to Afaan Oromoo text?** Collapsing repeated vowels or
consonants.

**Q44. Why?** Vowel length and gemination are phonemic: they change the word.

**Q45. How is that enforced?** `OromoNormalizer` enforces it at runtime, and a property test
checks the invariant over every word in the corpus rather than over chosen examples.

**Q46. What is the hudhaa?** The Afaan Oromoo glottal stop, written with an apostrophe.

**Q47. What goes wrong with it?** Written as U+2019 it is lost by the tokenizer.

**Q48. What is the fix?** Normalizing to U+0027, which restores 819 of 819 round trips.

**Q49. How many linguistic requirements does the project specify?** Twenty, across both
languages.

**Q50. What is the difference between a verified fact and a hypothesis here?** Verified
linguistic facts and native-speaker-validation hypotheses are labelled differently
throughout, always.

## Tokenization

**Q51. What is subword tokenization?** Splitting text into pieces smaller than words so that
rare words are composed of seen pieces.

**Q52. Why not words?** Both languages have enormous numbers of word forms; most would be
seen once or never.

**Q53. Why not characters?** Sequences become very long and attention is quadratic in length.

**Q54. What algorithm does the base model use?** SentencePiece.

**Q55. BPE versus Unigram?** BPE merges frequent pairs greedily; Unigram starts large and
prunes by likelihood. The project compared both.

**Q56. How many tokenizer candidates were studied?** Twelve.

**Q57. What is fertility?** Tokens per word. Measured at 2.27 on Amharic here.

**Q58. How large is the base vocabulary?** 256,206 pieces.

**Q59. Why not train a custom vocabulary?** It would discard the pretrained embedding matrix,
which is 262,352,896 parameters, 42.6% of the model, and the project has about a thousand
pairs with which to relearn it.

**Q60. Which tokenizer requirements fail?** Two. Three rare Ethiopic syllables are lost with
no byte-fallback recovery, and the hudhaa written as U+2019 is lost.

**Q61. Which of those is mitigated?** The hudhaa, fully, by normalization. The three Ethiopic
syllables are not.

## Architecture

**Q62. What architecture is used?** A Transformer encoder-decoder.

**Q63. Which model exactly?** `facebook/nllb-200-distilled-600M`, implemented as
`M2M100ForConditionalGeneration`.

**Q64. How many layers?** Twelve encoder, twelve decoder.

**Q65. What is the model dimension?** 1,024.

**Q66. How many attention heads?** Sixteen, of 64 dimensions each.

**Q67. What is the feed-forward dimension?** 4,096.

**Q68. How many parameters in total?** 616,253,440.

**Q69. Write the attention equation.** $\mathrm{softmax}(QK^{\top}/\sqrt{d_k})V$.

**Q70. Why divide by $\sqrt{d_k}$?** Large dot products saturate the softmax and kill
gradients.

**Q71. What is multi-head attention for?** Different heads can attend to different kinds of
relationship at the same time.

**Q72. What is self-attention?** Attention of a sequence to itself.

**Q73. What is cross-attention?** Decoder queries against encoder keys and values; the path
by which source information enters generation.

**Q74. What is the causal mask?** An additive mask of $-\infty$ above the diagonal, so the
decoder cannot see future tokens.

**Q75. What happens without it?** The model sees the answer while predicting it, the loss
collapses, and the model is useless at inference.

**Q76. How is position encoded?** Sinusoidal positional embeddings, computed rather than
learned, up to 1,024 positions.

**Q77. Why multiply embeddings by $\sqrt{d_{\text{model}}}$?** Otherwise the positional signal
dominates the token signal at the start of training.

**Q78. What is layer normalization?** Normalizing each position over its feature dimension,
with learned scale and shift.

**Q79. Pre-norm or post-norm?** Pre-norm, which trains stably at depth.

**Q80. What are residual connections for?** They give gradients a direct path to early
layers, which is what makes a twelve-layer stack trainable.

**Q81. Is the output projection tied to the embedding?** Yes, which is why it adds no
parameters.

**Q82. How is the output language selected?** `forced_bos_token_id` set to the target
language id.

**Q83. What are the two language ids?** `amh_Ethi` is 256009, `gaz_Latn` is 256135.

**Q84. What went wrong with those ids?** Round 04 used 256010 and 256136, which are North
Levantine Arabic and Odia.

**Q85. Did anything crash?** No. A language token is an embedding row; the model produced
output.

**Q86. How was it fixed?** The ids are read from the tokenizer and asserted, never written in
source. ADR-008 records it.

**Q87. What is the input contract?** `input_ids` starts with the source language id and ends
with EOS before padding; `labels` starts with the target language id and is padded with -100.

**Q88. What is the pad id and the EOS id?** 1 and 2.

**Q89. Why is label padding -100 and not the pad id?** -100 is `CrossEntropyLoss`'s ignore
index. Padding labels with the pad id would train the model to emit padding and would lower
the loss while making the model worse.

**Q90. How many properties are asserted per batch?** Twelve, measured on 16 development pairs
per direction, all holding in both directions with zero truncations.

## LoRA and model selection

**Q91. What is LoRA?** Low-rank adaptation: freeze $W_0$ and train $A$ and $B$ so the
effective weight is $W_0 + BA$.

**Q92. What rank and alpha?** r=8, alpha=16, dropout 0.05.

**Q93. Which matrices are adapted?** `q_proj` and `v_proj`.

**Q94. In how many modules?** 72: 24 encoder self-attention, 24 decoder self-attention, 24
decoder cross-attention.

**Q95. How many adapter tensors?** 144.

**Q96. How many trainable parameters?** 1,179,648, which is 0.191423%.

**Q97. Why is $B$ initialized to zero?** So $BA = 0$ and the adapted model starts exactly at
the pretrained one.

**Q98. How do you know the base model was not trained?** 144 of 144 adapter tensors received
a gradient, 0 base tensors did, and the base weights were bit-identical after training.

**Q99. Which candidate models were compared?** NLLB-200 distilled 600M, mBART-50, M2M-100 and
mT5.

**Q100. Why NLLB-200?** It covers both languages with published language codes, it is the
smallest of the candidates that does, and a published zero-shot evaluation of its family on
this pair exists for comparison.

**Q101. Was mBART-50 tested?** No. Its weights were never downloaded.

**Q102. What is the base model's licence?** CC-BY-NC-4.0, non-commercial.

**Q103. What does that imply?** Any published derivative is a licensing question the project
has not resolved, which is one reason nothing is deployed.

## Training

**Q104. What is the training objective?** Token-level cross-entropy over directional
examples, with padding excluded by the ignore index.

**Q105. What optimizer?** AdamW.

**Q106. How much optimizer memory does Adam need?** Roughly fourteen bytes per trainable
parameter: four for the parameter, four for the gradient, eight for two moments.

**Q107. What does that mean here?** About 8.6 GB for full fine-tuning against about 16 MB for
LoRA.

**Q108. What is gradient accumulation?** Summing gradients over several micro-batches before
one optimizer step, to simulate a larger effective batch.

**Q109. What must be divided?** The loss, by the accumulation count, so that the gradient is
the gradient of the mean.

**Q110. What was the library defect?** Transformers 5.26 does not perform that division for
this model family, because `model_accepts_loss_kwargs` is set from the presence of `**kwargs`
in the model's forward signature alone.

**Q111. What is the consequence?** The effective learning rate is multiplied by the
accumulation factor.

**Q112. How was it detected?** The loss was 12.087 at step 5 when the measured pretrained
cross-entropy on the same data was 3.34 to 4.13.

**Q113. What measurement proved it?** A grid at fixed effective batch 8: logged loss 3.7421,
7.6645, 16.0362, 31.5891 at accumulation 1, 2, 4, 8, ratios up to 8.44 against a correct
value of 1.0.

**Q114. And after the fix?** Ratios 1.0000, 1.0241, 1.0714, 1.0552.

**Q115. Why is the residual not zero?** `num_items_in_batch` is counted per micro-batch, so
padding differs between batch sizes. The project does not claim exact invariance.

**Q116. Was the fix applied everywhere?** Yes, in both the local and the remote trainer, in
separate commits.

**Q117. What is the registered configuration?** Batch 8 with accumulation 2, effective batch
16, three epochs, 342 optimizer steps, config hash `14b8db6f46af404e...`.

**Q118. What actually ran?** Batch 4 with accumulation 4, 40 optimizer steps, 0.3516 epochs,
config hash `78dcb572109b66a6...`.

**Q119. Why the difference?** No GPU. The pilot was reduced to fit available CPU time.

**Q120. How long did it take?** 3,673 seconds on four cores.

**Q121. What was the final training loss?** 3.208, with evaluation loss 3.0248 at step 20 and
3.0160 at step 40.

**Q122. Does that indicate learning?** Yes. Evaluation loss fell and the values match the
measured pretrained cross-entropy range.

**Q123. What is the measured step time?** 7.904 seconds at batch 8, sequence length 21.

**Q124. What does length grouping do?** It batches similar-length examples, cutting padded
tokens per example from 176.1 to 102.0, a 42% reduction.

**Q125. How long would three epochs at a million pairs take on this CPU?** About 1,482 hours,
roughly 62 days. It is a planning calculation from the measured step time.

**Q126. And on a GPU?** 37 to 59 hours **if** a GPU step were 25 to 40 times faster, which
this project has never measured.

**Q127. Was a remote training package built?** Yes, 2,068 examples, train hash
`a2cabdad9083da13`. **It was not uploaded and not executed.**

**Q128. Were computing resources purchased?** No.

## Evaluation

**Q129. What benchmark is used?** FLORES-200, devtest split, 1,012 sentences.

**Q130. What is the primary metric?** chrF++.

**Q131. Why not BLEU?** BLEU is word-level and scores a right stem with a wrong suffix as
entirely wrong, which is the common case in both of these languages.

**Q132. What is the sacreBLEU configuration trap?** The `CHRF` class defaults `word_order` to
0, so `CHRF()` computes chrF and not chrF++. The project sets `word_order=2` and asserts it.

**Q133. What is a signature?** A string recording metric version, tokenizer and settings,
published with every score so that scores are comparable.

**Q134. What is the random-pairing floor?** The score obtained by pairing each source with a
random reference: 16.39 chrF++ into Afaan Oromoo, 5.67 into Amharic.

**Q135. Why do the floors differ?** Random Afaan Oromoo sentences share more character n-grams
with each other than random Amharic sentences do.

**Q136. What does the source-copy control show?** Under 1.2 chrF++ in both directions, so the
model is not scoring by copying its input.

**Q137. Is FLORES-200 in the pretrained model's training data?** Almost certainly. It is
public and predates the checkpoint.

**Q138. Does that invalidate the comparison?** It inflates both systems equally, so the
paired difference remains interpretable while absolute values do not support claims about
unseen data.

**Q139. Does the project train on FLORES-200?** No, although its licence would permit it.
That is the project's own reservation policy.

**Q140. What does PARTIAL mean?** A score computed on fewer rows than the full split, labelled
with the count and percentage everywhere it appears. Here 40 of 1,012, 3.95%.

**Q141. Why only 40 rows?** A full devtest pass in both directions is an estimated 26.08
hours on four CPU cores.

**Q142. What is the paired bootstrap?** Resampling aligned examples with replacement 1,000
times and taking the 2.5th and 97.5th percentiles of the difference distribution.

**Q143. What is approximate randomization?** Randomly swapping each example's system
assignment and counting how often the shuffled difference is at least as extreme as the
observed one.

**Q144. What is the decision rule?** An improvement is claimed only if the 95% interval
excludes zero. It was registered before measurement.

**Q145. What can this test not resolve?** Differences below roughly half a chrF++ point at
this sample size, and p-values below $2^{-40}$.

## Results

**Q146. What is the baseline score?** chrF++ 29.8940 amh to gaz and 22.7260 gaz to amh;
BLEU 3.1889 and 4.4187. PARTIAL, 40 of 1,012.

**Q147. Do those agree with the literature?** Yes. A published zero-shot evaluation of the
same model family on this pair reports BLEU 1.31 to 4.53.

**Q148. What is the adapted model's score?** chrF++ 30.1369 and 22.6607.

**Q149. What are the differences?** +0.2429 and -0.0652 chrF++.

**Q150. What do the intervals say?** All six intervals across three metrics and two
directions contain zero, with p from 0.448 to 0.826.

**Q151. So what is the result?** No measurable improvement and no measurable regression.
Criterion C5 is not met.

**Q152. Why did development and test disagree?** On development, gaz to amh improved by
+0.0563; on test it was -0.0652. Both are noise at these sample sizes, and they disagree
because that is what noise does.

**Q153. What did that near-miss demonstrate?** That the registered selection rule, which
forbids the test set from influencing selection, prevented a claim about a direction that
does not exist.

**Q154. Why is no improvement expected here?** 40 steps, 0.3516 epochs, 1,820 examples from
two datasets, 0.19% of parameters trainable, one seed, 40 test sentences.

**Q155. What did the error analysis find?** Four findings per system in one direction and
zero in the other, with identical classes before and after adaptation.

**Q156. Was there a qualitative observation?** One: on one sentence the pretrained output
renders an imperative and the adapted output flattens it to a declarative. One example, found
by a machine, recorded as a hypothesis.

**Q157. How many human evaluations have been done?** Zero. No bilingual reviewer has
annotated anything; 0 of 2 are recruited.

## Engineering, limits and next steps

**Q158. How is the project tested?** 894 test functions across 45 files, with ruff, ruff
format, mypy and pytest as the commit gate, and mutation testing that broke 20 of 20
mutations in the last round.

**Q159. What is a blind gate, and did this project have one?** A test that passes even when
the code it protects is removed. Yes: both tests for the loss-scaling fix called the helper
directly, so deleting the call from the production path left them green. The replacement
asserts on the trainer that `build_trainer` returns.

**Q160. What is the single most important next step?** Resolving the licensing question on
the 11,251 blocked pairs. It unlocks more training data than any technical work available.
