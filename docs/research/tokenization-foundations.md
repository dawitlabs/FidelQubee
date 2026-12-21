# Tokenization foundations

How text becomes integers, why the subword answer is the right one for Amharic
and Afaan Oromoo, and what the algorithms do and do not tell you about
morphology.

Every number below was produced by `scripts/research/demonstrate_algorithms.py` on the
653 authorized fitting pairs and is recorded in
`artifacts/round04/algorithms-demonstration.json`. The implementations are in
`src/fidelqubee/tokenization/algorithms.py`; they exist to be read and run, not
to be used in production, where SentencePiece does the work.

## The problem a tokenizer solves

A Transformer consumes a sequence of integers drawn from a fixed vocabulary
$V$. Text is not that. The tokenizer is the function

$$T : \Sigma^* \to \{0, 1, \dots, |V|-1\}^n$$

and its design fixes three things at once: the sequence length $n$ the model
pays for, the vocabulary size $|V|$ the embedding table pays for, and which
distinctions the model can represent at all. A character the tokenizer cannot
encode is a character the model cannot translate, however much data arrives
later.

## Three granularities

| Unit | Vocabulary | Unknown tokens | Sequence length |
|---|---|---|---|
| character | bounded by the script | none | longest |
| word | unbounded | many | shortest |
| subword | bounded by configuration | none with byte fallback | between |

The authorized fitting portion makes the trade-off concrete. 653 sentence pairs
give:

| | Amharic | Afaan Oromoo |
|---|---|---|
| character types | 277 | 83 |
| word types | 5,227 | 5,427 |
| word tokens | 12,394 | 13,512 |
| word types seen exactly once | 3,753 | 3,872 |
| hapax share of word types | 0.718 | 0.714 |

Read the last row first. **In 653 sentences, 72% of Amharic word types and 71%
of Afaan Oromoo word types occur exactly once.** A word-level vocabulary fitted
here would hold one example for three quarters of its entries, and would meet an
unknown word almost immediately in use. For a morphologically rich language that
unknown word is usually not a new concept: it is a known stem wearing a suffix
the sample happened not to contain.

Character types behave in the opposite way, and the ratio between the two
languages is the interesting part. Afaan Oromoo uses 83 character types, the
Latin alphabet in two cases plus punctuation and digits, and that count will
barely move with more text. Amharic uses 277, because the Fidel is a syllabary:
each symbol encodes a consonant and a vowel together, so the inventory is
roughly $\text{consonants} \times \text{vowels}$ rather than their sum. 277 is
3.3 times Afaan Oromoo's inventory, still bounded, and still 19 times smaller
than the word-type count on the same text.

The two languages reach almost the same word-type count from different
directions: Afaan Oromoo has 13,512 word tokens producing 5,427 types, Amharic
12,394 producing 5,227. Afaan Oromoo needs more tokens to say the same thing,
which is what the fertility measurements show from the tokenizer's side.

Subword tokenization takes the bounded vocabulary of the first row and the
tolerable sequence length of the second.

## Byte-pair encoding

BPE starts from characters and repeatedly merges the most frequent adjacent
pair, recording each merge in order. Segmentation replays those merges on a new
word.

Learning, on a corpus $C$ of word counts:

1. Split every word into characters, with an end-of-word marker.
2. Count every adjacent symbol pair across the corpus, weighted by word
   frequency.
3. Merge the most frequent pair everywhere; record it with its rank.
4. Repeat until the merge budget is spent.

The first twelve merges learned on the authorized Amharic side, in order, with
400 merges budgeted:

| rank | merge | result | frequency |
|---|---|---|---|
| 1 | `ት` + `</w>` | `ት</w>` | 1,324 |
| 2 | `ን` + `</w>` | `ን</w>` | 989 |
| 3 | `ች` + `</w>` | `ች</w>` | 942 |
| 4 | `ና` + `</w>` | `ና</w>` | 642 |
| 5 | `ም` + `</w>` | `ም</w>` | 611 |
| 6 | `።` + `</w>` | `።</w>` | 602 |
| 7 | `፣` + `</w>` | `፣</w>` | 480 |
| 8 | `ው` + `</w>` | `ው</w>` | 441 |
| 9 | `ር` + `</w>` | `ር</w>` | 394 |
| 10 | `እ` + `ና</w>` | `እና</w>` | 390 |
| 11 | `ዎ` + `ች</w>` | `ዎች</w>` | 371 |
| 12 | `ል` + `</w>` | `ል</w>` | 368 |

Nine of the first twelve merges attach a single character to the end-of-word
marker. That is what the algorithm is for: it is learning which characters end
words, which is a fact about Amharic orthography and inflection and not a
morphological analysis of anything.

Two merges are more interesting. Rank 10 is `እና`, the conjunction "and", a whole
word. Rank 11 is `ዎች`, the Amharic plural suffix, assembled out of rank 3's
`ች</w>`. **Rank 11 is the most seductive result in the round and the one most
worth distrusting**; see the morphology section below.

Replay order is why BPE is deterministic and why it can be locally wrong. Once a
high-ranked merge has joined two symbols, no later merge can separate them, even
in a word that wanted the boundary there.

## Unigram language model

Unigram works in the other direction. It assumes a distribution over pieces and
scores a whole segmentation $s = (s_1, \dots, s_k)$ of a word as

$$\log P(s) = \sum_{i=1}^{k} \log p(s_i)$$

then picks the best segmentation by Viterbi over the word's positions. Training
starts from a large seed vocabulary and prunes pieces whose removal costs the
corpus likelihood least, which is the reverse of BPE's growth.

The practical difference is that Unigram optimizes a whole segmentation rather
than replaying local decisions, and that it defines a distribution over
segmentations rather than one answer, which is what makes subword regularization
possible.

## Where the two disagree

The same eleven probe words, segmented by both algorithms fitted on the same
653 pairs, with 400 merges and a Unigram seed vocabulary of the same size:

| word | gloss | BPE | Unigram (Viterbi) |
|---|---|---|---|
| `mana` | house | `mana` | `mana` |
| `manatti` | to/at the house | `man\|atti` | `man\|atti` |
| `laafaa` | soft | `l\|aa\|f\|aa` | `laafa\|a` |
| `baddaa` | highland | `b\|add\|aa` | `ba\|ddaa` |
| `dhaga'amaa` | being heard | `dh\|ag\|a'\|amaa` | `dhaga'\|amaa` |
| `barsiisaa` | teacher | `bar\|s\|iis\|aa` | `barsii\|saa` |
| `ትምህርት` | education | `ትምህርት` | `ትምህርት` |
| `ተማሪዎች` | students | `ተማሪዎች` | `ተማሪዎች` |
| `አልመጣም` | I did not come | `አል\|መ\|ጣ\|ም` | `አል\|መ\|ጣም` |
| `ቤታችን` | our house | `ቤ\|ታ\|ችን` | `ቤታ\|ችን` |
| `ጤና` | health | `ጤና` | `ጤና` |

Four observations, in descending order of how much they should be trusted.

**Both algorithms are lossless.** Every segmentation above rejoins to its input
exactly. This is the only property in the table that is guaranteed rather than
observed.

**Frequent whole words survive intact.** `mana`, `ትምህርት`, `ተማሪዎች` and `ጤና` are
single pieces in both. A frequent word costs one token, which is the entire
point of a subword vocabulary over a character one.

**The two algorithms disagree about where to cut, and neither is uniformly
better.** Unigram keeps the geminate `dd` together in `baddaa` and recovers
`dhaga'` in `dhaga'amaa`; BPE keeps both long vowels as `aa` units in `laafaa`
where Unigram splits the final one across two pieces as `laafa|a`. Both keep the
Amharic negation prefix `አል` whole, and Unigram additionally keeps `ቤታ` and the
possessive `ችን` where BPE cuts the stem.

**On `manatti` both cut through the stem, consistently.** `man|atti` loses the
boundary between `mana` and the locative suffix, under both algorithms, on this
corpus and on the four-sentence fixture in
`tests/test_tokenization_algorithms.py` as well. An earlier draft of this
document and the commit message at `95f480c` claim that Viterbi recovers
`mana|t|t|i` where BPE gives `man|a|t|t|i`. **That claim is wrong and does not
reproduce anywhere**: BPE on the fixture returns the whole word `manatti`,
because the fixture contains it, and Viterbi returns `man|atti`. The error was
written from memory rather than from a run, and it is left recorded here rather
than quietly deleted, because it is the exact failure mode this document warns
about two sections down.

## What this does not establish

**A statistically learned boundary is not a morpheme.** The table above is a
record of two algorithms disagreeing, not a morphological analysis. Four separate
reasons to withhold the stronger claim:

- Neither algorithm was given any morphological information. Both optimize
  frequency or likelihood over this sample.
- The agreements are selected. `ዎች` and `አል` are presented because they are
  recognizable; nine of the same run's first twelve merges attach one character
  to the end-of-word marker, and `laafa|a` splits a phonemic long vowel. Picking
  the recognizable results out of that is how a frequency count comes to look
  like a linguist.
- Amharic morphology is root-and-pattern. `ሰበረ` (he broke) and `ይሰብራል` (he
  breaks) share a consonantal root with vowels interleaved, and no contiguous
  substring segmentation can represent that relationship. A tokenizer that
  appears to find Amharic morphemes is finding the concatenative part of it and
  silently missing the rest.
- The segmentations have not been shown to a speaker of either language.

Round 04 therefore reports **observed token boundaries**. Native-speaker-verified
morphological segmentation does not exist in this project yet, and the
distinction is carried in the code: every requirement in
`src/fidelqubee/tokenization/requirements.py` is labelled `OBSERVED` or
`NATIVE_SPEAKER_REQUIRED`, and five of the twenty are undecidable by measurement
for exactly this reason.

## SentencePiece

SentencePiece is the implementation both production candidates use. Three
properties matter here.

**It is whitespace-agnostic.** It replaces spaces with `▁` (U+2581) and treats
the result as one character stream, so detokenization is a string operation
rather than a language-specific rule. This matters for Amharic, where the
traditional word separator `፡` (U+1361) is a character rather than a space.

**It can be lossless.** With `byte_fallback` enabled, a character absent from the
vocabulary is encoded as its UTF-8 bytes rather than as `<unk>`, so no input is
unrepresentable. Both custom vocabularies in this round enable it. NLLB-200's
published model does not, which is why it loses three rare Ethiopic syllables and
the Afaan Oromoo hudhaa written as U+2019 (see
`docs/research/tokenizer-comparison.md`).

**It normalizes by default, and that is a trap here.** `normalization_rule_name`
defaults to `nmt_nfkc`, which would apply NFKC on top of this project's own
normalization pipeline. Every configuration in `src/fidelqubee/tokenization/spm.py`
sets it to `identity` so that a normalization measurement describes one
normalizer rather than the composition of two.

## Why this matters more for these languages than for English

English gets away with a lot. Its inflectional morphology is thin, its
orthography is Latin and widely represented in every pretrained vocabulary, and
large corpora exist. None of that holds here:

- **Morphological productivity.** One Afaan Oromoo verb stem generates dozens of
  surface forms by suffixing; one Amharic root generates dozens by interleaving
  vowels and adding affixes. The hapax rates above are the measurable
  consequence.
- **Script representation.** A pretrained vocabulary built mostly from
  high-resource text allocates few pieces to Ethiopic, which shows up as
  fertility: NLLB-200 spends 2.27 tokens per Amharic word against roughly 1.1 for
  English.
- **Corpus size.** 819 authorized pairs cannot support a 16,000-piece
  vocabulary; SentencePiece's Unigram trainer refuses sizes above 5,779 on this
  data and says so. The measurement is in
  `docs/research/tokenizer-comparison.md`.

Subword tokenization does not solve the data problem. It makes the vocabulary
bounded, keeps every input representable, and lets a model generalize across
surface forms of a stem it has seen. That is necessary, and it is not
sufficient.
