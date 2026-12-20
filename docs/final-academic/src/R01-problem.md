# Problem Formulation

## The machine translation problem

Machine translation maps a sentence in a source language to a sentence with the same meaning
in a target language. Neural machine translation treats this as conditional probability
estimation. Let $x = (x_1, \ldots, x_n)$ be a source sentence and $y = (y_1, \ldots, y_m)$ its
translation, both sequences of subword tokens from a shared vocabulary $V$. A model with
parameters $\theta$ factorizes the probability of the translation from left to right:

@@eq chain
$$P(y \mid x; \theta) = \prod_{t=1}^{m} P(y_t \mid y_{1:t-1},\, x;\, \theta)$$

Training maximizes this probability over a parallel corpus of sentence pairs. Translation
is the search for the most probable output, which is intractable over 256,206 subwords and is
approximated by beam search (Section 7.8):

@@eq decode
$$\hat{y} = \arg\max_{y \in V^{*}} \log P(y \mid x; \theta)$$

Bidirectionality is expressed inside one model. The decoder's first token is forced to the
target language code $b(\ell)$, so the same weights translate either way (Johnson et al.,
2016):

@@eq bidir
$$P(y \mid x, \ell; \theta) = \mathbb{1}[y_1 = b(\ell)] \cdot \prod_{t=2}^{m} P(y_t \mid y_{1:t-1},\, x;\, \theta)$$

For this project $b(\texttt{amh\_Ethi}) = 256009$ and $b(\texttt{gaz\_Latn}) = 256135$, read
from the tokenizer and asserted in code.

## Challenges of this language pair

**Asymmetric data scarcity.** OPUS lists 114,916 Amharic-Afaan Oromoo pairs against
16,835,878 Amharic-English pairs, which is 0.68% (**MEASURED**, Round 03). 95.6% of the pair's
data is one automatically mined corpus, and only 3,071 pairs (TICO-19) in OPUS are
human-translated.

**Two unrelated writing systems.** Amharic uses Ethiopic Fidel, an abugida in which one
character encodes a consonant and a vowel; the corpus attests 358 of the 384 code points in
the Ethiopic block. Several Fidel characters are homophones, so one word has several
spellings. Afaan Oromoo uses Qubee, a Latin alphabet in which doubled vowels (length) and
doubled consonants (gemination) change meaning: `laafaa` "soft" is not `lafa` "earth". The
apostrophe (hudhaa) is a consonant: `ja'a` "six" is not `jaa` "love".

**Rich morphology.** Amharic is Semitic and Afaan Oromoo is Cushitic, and both build many
surface forms per word. A word-level vocabulary sees most forms once; subword modelling is
required (Chapter 6).

**Usage rights.** Most of the available clean data carries no statement permitting model
training, so the trainable corpus is far smaller than the cleaned corpus (Chapter 4).

**No reliable yardstick.** Published scores for this pair range from BLEU 1.31 to 67.82
across studies that differ in test set, direction and metric, so they cannot be compared
with each other or with this project (Section 1.3).

## Research gap and motivation

Five prior studies attempted direct Amharic-Afaan Oromoo translation.

@@tbl prior | Prior direct Amharic-Afaan Oromoo systems. Their scores are **not comparable** with each other: different test sets and metric implementations.
| Study | Method | am to om | om to am | Assessment |
|---|---|---|---|---|
| Teferra Abate et al. (2018) | Moses phrase-based SMT | BLEU 17.79 | BLEU 13.11 | Plausible; own 10% split, no signature |
| Mamo and Nigatu (2026) | NLLB zero-shot | BLEU 4.53, chrF 40.29 | BLEU 1.31, chrF 14.78 | Plausible; closest external check |
| Mamo and Nigatu (2026) | Google Translate | BLEU 13.65 | BLEU 12.43 | Commercial system, same test set |
| Gashaw (Jimma Univ. MSc) | BiGRU with attention | BLEU 67.82 | not attempted | Not plausible; never used as target |
| Tulu (AAU MSc, 2020) | rule-based + SMT | "91.56%" | "82.24%" | Not plausible; unit unclear |

The gap this project addresses has four parts: (1) no reproducible, signature-bearing
baseline exists for the pair; (2) no prior work reports chrF++, the metric suited to these
morphologically rich languages; (3) no pipeline handles Fidel and Qubee orthography safely
and auditably; and (4) no prior system separates authorized from unauthorized training data.
Every study, including this project's baseline, agrees on one direction effect: translation
into Afaan Oromoo scores higher than translation into Amharic.

## Why direct bidirectional translation

The common alternative is pivot translation through English: translate Amharic to English,
then English to Afaan Oromoo.

@@eq pivot
$$P(y \mid x) = \sum_{z} P(y \mid z)\, P(z \mid x) \;\approx\; P(y \mid \hat{z}), \quad \hat{z} = \arg\max_{z} P(z \mid x)$$

Two properties of this approximation decide against it.

- **Errors compound.** If each leg produces an adequate sentence with probability 0.8, the
  composed system is adequate with probability at most $0.8 \times 0.8 = 0.64$.
- **Information absent from English is lost permanently.** Amharic encodes gender and
  politeness in verb forms that English flattens to "you"; once the sentence is English, the
  second leg must guess.

A direct model learns the correspondence between the two languages' own distinctions. One
bidirectional model also shares parameters: what it learns about Amharic while translating
into Afaan Oromoo is available when translating out of it. With 1,034 authorized pairs,
sharing is the only way both directions get trained. English is used offline only, as raw
material for mining candidate pairs (Chapter 4), never in the translation path.
