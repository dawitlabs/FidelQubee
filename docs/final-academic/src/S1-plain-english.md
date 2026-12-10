# The Whole Project in Plain English

## 1. The problem

Two languages are spoken by most people in Ethiopia: Amharic, written in the Fidel script
(ሰላም), and Afaan Oromoo, written in a Latin-based alphabet called Qubee (nagaa). Millions of
people speak one and not the other. Machine translation between them barely exists.

Where translation does exist, it works by going through English: Amharic to English, English
to Afaan Oromoo. This project refuses that route and translates directly.

## 2. Why going through English is a bad idea

Two reasons, and the second is the serious one.

**Errors multiply.** If the first step is 80% adequate and the second is 80% adequate, the
result is 64% adequate. Two decent steps make one poor system.

**Information dies at the English step.** English does not mark things these two languages
mark. Afaan Oromoo distinguishes `laafaa` (soft) from `lafa` (earth) by vowel length. Amharic
marks politeness and gender in its verb forms. Translate either into English and that
distinction is simply gone, and no amount of skill on the second leg can recover it. English
has no word that carries it.

So the project trains one model to go directly between the two.

## 3. Why it is hard

**There is almost no data.** OPUS, the standard public collection of parallel text, holds
over a million Amharic-English sentence pairs and under thirty thousand Amharic-Oromo ones.
That asymmetry, measured against the same source, is the single number that shapes this
project.

**Most of the data that exists cannot legally be used for training.** This is the real
constraint. The project cleaned 14,455 records and is authorized to train on 1,034 of them.
11,251 of the blocked ones are blocked by one unresolved question: two datasets whose terms
say nothing at all about training a model.

**Both languages are morphologically rich.** One word can carry what English needs a phrase
for. That makes vocabularies huge and rare words common.

**There is no GPU.** All training in this project ran on a four-core laptop CPU.

## 4. How a translation model works

A modern translation model is a Transformer. It has two halves.

The **encoder** reads the source sentence and turns it into a set of vectors, one per
position, each of which has been allowed to look at every other position. The **decoder**
writes the target sentence one piece at a time, and at each step it looks at two things: what
it has written so far, and the encoder's vectors.

The mechanism that does the looking is **attention**. For each position, the model computes a
query, and every other position advertises a key. Matching the query against the keys gives a
set of weights, and those weights mix the positions' values. Nothing in that assumes the two
languages put words in the same order, which is exactly why it suits this pair.

Text is first cut into **subwords**. Not words, because there are too many word forms in
these languages, and not characters, because sequences would become very long. Pieces. A rare
Amharic word arrives as two or three pieces the model has seen in other words. This project
measured 2.27 pieces per Amharic word.

The output language is chosen by **forcing the decoder's first token** to be a special item
naming the language: `gaz_Latn` for Afaan Oromoo, `amh_Ethi` for Amharic. That one mechanism
is what lets a single model be bidirectional.

## 5. The model this project starts from

Training a translation model from nothing needs millions of sentence pairs. The project has
about a thousand. So it starts from a model that someone else trained on a very large
multilingual corpus: **NLLB-200 distilled 600M**, which covers 202 languages including both
of these.

That model has 616,253,440 parameters. Training all of them would need a GPU for days and
would also overwrite, with a thousand examples, knowledge built from billions.

So the project uses **LoRA**. Freeze all 616 million. Beside two of the matrices in every
attention module, add two small matrices, $A$ and $B$, whose product is added to the frozen
one. Train only those. That is 1,179,648 parameters, **0.19%** of the model. $B$ starts at
zero, so the adapted model starts exactly at the pretrained one, and the frozen weights come
out of training bit-identical, which the project checked.

## 6. The data pipeline

Raw text becomes training data through fifteen stages: load, normalize, detect the language,
check the scripts, deduplicate exactly, deduplicate approximately, apply quality flags,
resolve rights, split, and verify that nothing from the benchmark leaked in.

Three ideas in that pipeline are worth knowing.

**Normalization never destroys information.** Amharic has characters that look identical and
are encoded differently, and those are unified. Afaan Oromoo repeated letters are **never**
collapsed, because `lafa` and `laafaa` are different words. The raw text is always kept
beside the normalized text.

**Rights are resolved per source and per purpose.** A dataset you may read is not necessarily
a dataset you may train on. The pipeline produces a manifest of what may be trained on, and
the trainer **asserts** against it before writing anything. It does not filter; it refuses.

**Benchmark protection is a gate, not an assumption.** Before a split is written, the pipeline
checks that no reserved benchmark sentence is in it. Break the check deliberately and the
build fails, which is how the project knows the check works.

## 7. What was trained

One pilot run. 1,820 directional training examples, batch 4 with 4-step accumulation, 39
optimizer steps, **0.3516 of one epoch**, 3,673 seconds on four CPU cores. The registered
three-epoch experiment was never run because there is no GPU.

During that work the project found a real bug in the training library: Transformers 5.26 does
not divide the training loss by the gradient accumulation steps for this model family, which
multiplies the effective learning rate by the accumulation factor. It was caught because the
project had measured in advance what the loss ought to be, saw 12.087 instead of around 3.3,
and investigated instead of waiting.

## 8. How quality is measured

**BLEU** counts matching word sequences. It is the traditional metric and it is nearly blind
to partial correctness, which matters enormously when one wrong suffix makes a whole word
count as wrong.

**chrF++** counts matching character sequences plus word pairs. A right stem with a wrong
ending keeps most of its character matches. This is the project's primary metric.

A score is meaningless without a floor. The project measured what a system scores if it pairs
each source with a **random** reference: 16.39 chrF++ into Afaan Oromoo, 5.67 into Amharic.
Different floors, because random Afaan Oromoo sentences resemble each other more than random
Amharic ones do. Every score is read against its own floor.

Comparing two systems uses a **paired bootstrap**: resample the same sentences a thousand
times, score both systems on each resample, and look at the spread of the differences. If the
95% interval contains zero, there is no detectable difference. **This project decided that
rule before it measured.**

## 9. What the measurements say

The frozen pretrained model, on 40 held-out FLORES-200 sentences per direction:

- Amharic to Afaan Oromoo: **29.89 chrF++**, against a floor of 16.39.
- Afaan Oromoo to Amharic: **22.73 chrF++**, against a floor of 5.67.

After LoRA adaptation: **30.14** and **22.66**. The differences are **+0.24** and **-0.07**,
and all six confidence intervals, across three metrics and two directions, contain zero, with
p between 0.448 and 0.826.

**No improvement was detected.** The project reports this as its result.

That is the expected outcome at this scale: 39 steps, 1,820 examples, one seed, and a test on
40 sentences that cannot resolve anything smaller than about half a chrF++ point. The model
was learning, visibly, in the loss. Thirty-nine steps of learning is not visible in chrF++.

## 10. The honest state of the project

**Built and measured:** the fifteen-stage pipeline, the linguistic specification with its
property tests, the governance gate, the tokenizer study, the model comparison, the evaluation
harness with floors and intervals, the command-line application, 894 test functions with
mutation-verified gates.

**Done once, small:** one training run, 39 steps; one paired comparison, 40 rows per
direction.

**Not done:** GPU training, the registered three-epoch experiment, the full 1,012-row
evaluation, pivot mining, back-translation, human evaluation, the web interface.

**Blocked, and the most important thing on the list:** the licensing question on 11,251
pairs. Resolving it unlocks more training data than any technical work available.

## 11. What to take away

The project's most valuable output is not a model. It is a set of measurements that can be
checked, including the ones that are unflattering: a negative result reported with its
intervals, a discovery campaign that produced zero usable pairs, a vocabulary experiment that
could not be trained, an alignment scorer measured at below-chance on negation, and two test
gates that were catching nothing until someone broke them on purpose.
