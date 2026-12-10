# Glossary

**Adapter.** A small set of trainable parameters added to a frozen pretrained model. See
LoRA.

**Afaan Oromoo.** A Cushitic language of Ethiopia, written in the Latin-based Qubee
orthography. Language code `gaz_Latn` in FLORES-200, where `gaz` is West Central Oromo.

**Alignment.** A correspondence between words or sentences in two languages. Word alignment
is computed here with IBM Model 1; sentence alignment is the output of mining.

**Amharic.** A Semitic language of Ethiopia, written in the Fidel (Ge'ez) script. Language
code `amh_Ethi`.

**Attention.** The operation that lets a model weight all positions of one sequence when
computing a representation of another. The scaled dot-product form is given in Chapter 12.

**Back-translation.** Generating synthetic parallel data by translating target-language
monolingual text into the source language, so that the human-written side is the target.

**BLEU.** A word n-gram precision metric with a brevity penalty. Reported here as a secondary
metric because it is blind to partial morphological correctness.

**chrF++.** An F-score over character n-grams plus word bigrams. This project's primary
metric. Note that sacreBLEU's `CHRF` class defaults `word_order` to 0, which computes chrF
and not chrF++.

**Content hash.** A hash of a dataset's content, used so that two runs can be shown to have
used byte-identical data.

**Cross-attention.** Decoder attention whose queries come from the decoder and whose keys and
values come from the encoder. The component that carries source information into generation.

**Deduplication.** Removing repeated pairs. Exact deduplication compares normalized text;
near-deduplication compares similarity and is quadratic in the corpus size.

**Devtest.** The public held-out split of FLORES-200, 1,012 sentences, used here for final
evaluation.

**Directional example.** One pair used in one direction. A pair yields two directional
examples. This is a change of representation and not additional data.

**EM, Expectation-Maximization.** The iterative algorithm that estimates IBM Model 1's
translation probabilities without supervised alignments.

**Fertility.** Tokens per word after subword tokenization. Measured here at 2.27 on Amharic.

**Fidel.** The Ge'ez script used for Amharic, in which each character encodes a consonant and
a vowel.

**FLORES-200.** A multi-way parallel evaluation benchmark covering 204 languages, including
both of this project's.

**Gemination.** Consonant doubling that changes meaning. Phonemic in Afaan Oromoo, which is
why normalization must never collapse repeated letters.

**Gradient accumulation.** Summing gradients over several micro-batches before one optimizer
step, to simulate a larger batch. Requires division by the accumulation count; see
Section 13.7.

**Hudhaa.** The Afaan Oromoo glottal stop, written with an apostrophe. Normalized here to
U+0027 because U+2019 is lost by the tokenizer.

**IBM Model 1.** A word-alignment model that assumes uniform distortion, used here for
alignment scoring.

**Language token.** A vocabulary item naming a language, placed at the start of the input and
forced as the first decoder token to select the output language.

**Leakage.** Benchmark sentences present in training data. Prevented here by a pipeline gate
rather than by assumption.

**LoRA, Low-Rank Adaptation.** Training two small matrices $A$ and $B$ whose product is added
to a frozen weight matrix. Here r=8, alpha=16, on `q_proj` and `v_proj`, 0.19% of parameters.

**Margin over floor.** A score minus the random-pairing floor for that direction. The form in
which a low absolute score becomes interpretable.

**Mining.** Extracting parallel sentences from non-parallel or pivot-linked data.

**NLLB-200.** No Language Left Behind, a multilingual translation model family covering 202
languages. The distilled 600M variant is this project's base model.

**Normalization.** An auditable transformation over raw text. Raw text is always preserved.

**PARTIAL.** A label this project attaches to any score computed on fewer rows than the full
split, with the count and percentage.

**Paired bootstrap.** Resampling aligned examples with replacement to estimate a confidence
interval on the difference between two systems.

**Pivot translation.** Translating through a third language, usually English. Rejected by
this project; see Section 1.3.

**Qubee.** The Latin-based orthography of Afaan Oromoo.

**Random-pairing floor.** The score obtained by pairing each source with a random reference.
16.39 chrF++ into Afaan Oromoo and 5.67 into Amharic here.

**sacreBLEU signature.** A string recording metric version, tokenizer, smoothing and other
settings, published with every score so that scores are comparable.

**SentencePiece.** A subword tokenizer that operates on raw text without pre-tokenization.

**spBLEU.** BLEU computed after SentencePiece tokenization with the FLORES-200 tokenizer.

**Teacher forcing.** Feeding the true previous target token during training rather than the
model's own prediction.

**Vocabulary fertility.** See fertility.

**Zero-shot.** Translating a pair the model was never explicitly trained on.
