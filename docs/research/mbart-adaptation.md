# mBART-50 adaptation, and vocabulary extension in general

What it would mechanically take to use `facebook/mbart-large-50` for a language
pair it does not declare, what it would take to extend NLLB-200's vocabulary
instead, and which parameter-efficient strategy actually lets the new embedding
rows learn.

Source artifact: `artifacts/round04/model-compatibility.json`. Every model in
this document is a tiny `MBartConfig` instantiated from scratch with random
weights: one layer, two heads, sixteen dimensions. **No pretrained translation
weights were downloaded and nothing was trained.** A passing result here means
shapes, ids, masks and gradients line up. It says nothing about translation
quality, and the distinction is not rhetorical: a tiny model with random weights
produces fluent-shaped nonsense, and every mechanical check in this document
would pass on a model that translates nothing.

Probed against Transformers 5.26.0. Two of the four findings below are
version-specific, so the version is recorded with them rather than assumed.

## mBART-50 declares neither language

`MBart50Tokenizer` carries 52 language codes in the class. `amh_Ethi` and
`gaz_Latn` are not among them, and neither is any Amharic or Oromo identifier
under any spelling. Using mBART-50 for this pair therefore means adding
identifiers, not selecting them.

That part works cleanly. Adding `amh_Ethi` and `gaz_Latn` as special tokens
takes the tokenizer from 250,054 to 250,056 entries, allocates ids 250,054 and
250,055, leaves every probed existing id unchanged, leaves the existing special
tokens unchanged, and preserves the round trip on all six probe sentences.

mBART-50's vocabulary also covers U+2019, so it keeps the Afaan Oromoo hudhaa
where NLLB-200 loses it. Against that it spends 2.8979 tokens per Afaan Oromoo
word to NLLB's 2.2723, represents one Afaan Oromoo word in seven as a single
piece against NLLB's one in three, and loses the same three rare Ethiopic
syllables. The comparison is in `docs/research/tokenizer-comparison.md`.

## Two ways to extend a vocabulary, and they fail in opposite directions

### `add_tokens` keeps every id and makes tokenization worse

Adding the 2,000 commonest authorized words to NLLB-200 with `add_tokens` takes
it from 256,204 to 258,033 entries. Token identity is perfect: 64 evenly spaced
probe ids unchanged, special tokens unchanged, new ids contiguous and appended,
round trip exact on all six probes.

Fertility goes the wrong way. Amharic rises from 2.2666 to 2.4208 tokens per
word, 6.8% worse, on a change intended to shorten sequences. The mechanism is the
added-token matcher, which runs ahead of the SentencePiece model and splits the
input around every match, so each surrounding segment is encoded independently
and the whitespace marker becomes a token of its own at every boundary:

```
base      ['▁ወደ','ዚያ','▁ሰው','▁ምንም','▁እርምጃ', ...]            18 tokens
extended  ['▁ወደ','ዚያ','▁','ሰው','▁','ምንም','▁','እርምጃ', ...]  23 tokens
```

Before this was understood it was worse. A plain string passed to `add_tokens`
becomes an `AddedToken` with `single_word=False`, so the matcher fires on that
string *anywhere* in the input. `f` stands alone as a token in this corpus, which
made `lafa` tokenize as `▁la | f | ▁a` and decode as `'laf a'`: Afaan Oromoo
vowel length and gemination destroyed, requirements OM-01 and OM-02 failing
outright, and Amharic fertility at 2.8362. Passing
`AddedToken(word, single_word=True, normalized=False)` fixes it, and
`IdentityAudit` now measures the round trip on six probe sentences so the defect
cannot recur silently.

**`add_tokens` also disagrees with itself about how many tokens it added.** It
reported 2,000 for a request of 2,000 words while `len(tokenizer)` grew by 1,829:
171 of the words were already pieces. The length delta is authoritative and is
what `tokens_added` carries; the reported figure is kept beside it rather than
quietly reconciled.

### Merging into the SentencePiece proto works and moves 203 ids

Appending the same words as `▁`-prefixed pieces directly to the 256,000-piece
model proto gives 1,406 new pieces (594 of the 2,000 were already present) and
takes Amharic fertility from 2.2666 to 2.1125, a 6.8% reduction, with exact round
trip on all 166 development sentences and every original piece still at its
original id. Merged model SHA-256
`c2481ef036193fb4ff8166644bf438729bca2020f506e4c24e12bdbe5a25388c`.

The cost is in the layout above the SentencePiece range. `NllbTokenizer` places
`<mask>` and the 202 language codes immediately after the pieces, so 1,406 new
pieces land exactly where those 203 tokens live:

| token | old id | new id |
|---|---|---|
| `<mask>` | 256,001 | 257,407 |
| `amh_Ethi` | 256,009 | 257,415 |
| `eng_Latn` | 256,047 | 257,453 |
| `gaz_Latn` | 256,135 | 257,541 |

**This is a change to pretrained token ids, so it is not a resize.**
`resize_token_embeddings` appends rows and leaves every existing id alone; here
203 existing ids change. The operation needed is a permutation that carries those
203 trained embedding rows to their new positions and leaves the 256,000 below
them untouched, so that only the 1,406 vacated ids are genuinely new.
`merge.plan_relocation` computes it and `merge.apply_relocation` verifies it row
by row against a clone of the original matrix, rather than against the
expectation that a permutation is correct by construction.

Doing this deliberately, with the permutation checked, is a different act from
doing it by accident. Round 04 does neither to a real checkpoint: it establishes
that the operation is well defined and bounded, and leaves the decision to
Round 05.

### The score of an appended piece makes no difference, and that is worth knowing

The same 1,406 pieces were appended three times with scores at `min - 1`,
`max + 1` and `0`. All three produced identical segmentation and the same 2.1125
fertility. NLLB's model is `model_type=2` (BPE), whose segmentation does not
consult piece scores the way a Unigram model's Viterbi pass does. The usual
advice to initialize a new piece's score from its frequency applies to Unigram
models and is inert here. It is recorded because following it would look like
diligence and change nothing.

## Embedding resize and initialization

On a tiny model, resizing 256 → 264 rows at 16 dimensions:

| | |
|---|---|
| rows added | 8 |
| parameters added | 128 |
| float32 bytes added | 512 |
| input and output embeddings tied before | yes |
| tied after | yes |
| output projection resized | yes |
| pretrained rows bit-identical | yes |

The last row is the one that matters. A resize that reinitialized the existing
rows would leave a model of exactly the right shape with no pretraining in it,
and would be indistinguishable from a correct resize by every check except that
one.

**New rows are initialized from the mean of referenced existing subword
embeddings, plus noise.** For a new whole-word piece, the references are the
pieces that word currently segments into: a reasonable prior, since the word's
meaning is related to its parts in a way a random vector is not. Measured on
eight new rows: distance to the vocabulary mean 0.0408, distance to the reference
mean 0.0039, all eight rows distinct. So the rows sit near their references
rather than near the global centroid, and the noise term keeps them from
collapsing onto each other, which would make them one parameter wearing eight
ids.

At NLLB-200's real scale, 1,406 new rows at 1,024 dimensions cost 1.44 million
parameters and 5.8 MB in float32.

## Which parameter-efficient strategy lets the new rows learn

The brief's sharpest question: can newly introduced embedding rows receive
gradients under LoRA? Three strategies, measured rather than argued about, on the
tiny model with inputs and labels drawn from the new rows so that the loss
necessarily depends on them.

| strategy | usable | one tensor | distinct embedding tensors | new-row grad | old-row grad | pretrained rows identical | trainable params |
|---|---|---|---|---|---|---|---|
| `lora_attention_only` | **no** | yes | 1 | none | none | yes | 768 |
| `lora_plus_modules_to_save` | **no** | no | 3 | none | none | yes | 13,056 |
| `lora_plus_masked_tied_embedding` | **yes** | yes | 1 | 1.9170 | 0.0000 | yes | 4,864 |

**`lora_attention_only` is the configuration a reader reaches for first, and the
new rows receive no gradient at all.** Not a small gradient: `none`. The
embedding is frozen, so the appended rows keep their initialization for the whole
run and the model is asked to translate using word vectors nobody trained. This
negative result is reported rather than omitted because it is the default
mistake.

**`lora_plus_modules_to_save` unties the embeddings and still does not train the
appended rows.** peft's `ModulesToSaveWrapper` makes independent copies, so one
tied tensor becomes three — encoder input, decoder input, output projection — and
a model whose weights were tied in pretraining is silently no longer tied. Under
this measurement the tensor reported as the model's input embedding received no
gradient either. Two independent reasons to reject it.

There is a Transformers 5 trap underneath this. The widely cited incantation is
`modules_to_save=["shared"]`, and in Transformers 5 `model.shared` no longer
exists: the modules are `encoder.embed_tokens` and `decoder.embed_tokens`. **A
`modules_to_save` entry that matches no module raises nothing and saves
nothing.** The configuration looks correct, the run completes, and the embeddings
were never trainable. `EMBEDDING_MODULES` in
`src/fidelqubee/models/parameter_efficient.py` records the current names.

**`lora_plus_masked_tied_embedding` is the strategy that works.** Unfreeze the
single tied embedding tensor and register a gradient hook that multiplies by a
mask selecting only the appended rows. Measured: embeddings still one tensor,
new-row gradient norm 1.9170, old-row gradient norm exactly 0.0000, pretrained
rows bit-identical after an optimizer step, 4,864 trainable parameters. The
appended rows learn and nothing else in the embedding moves.

The masked tensor also survives a real training loop.
`Seq2SeqTrainer` over four steps: loss recorded, new rows changed, pretrained
rows bit-identical, embeddings still tied, adapter saved to safetensors, adapter
reloaded. That is a different failure surface from a gradient check and the one
that costs a session to discover in a Colab notebook.

## What Round 05 would still have to settle

- Whether to extend NLLB-200's vocabulary at all, given that `add_tokens` costs
  fertility and the proto merge costs an id permutation. The default is not to:
  see `docs/decisions/ADR-005-pretrained-tokenizer-retention.md`.
- Whether the masked-embedding strategy still behaves on a 615-million-parameter
  checkpoint with 1,406 new rows rather than a tiny model with 8. The mechanism
  is a gradient hook on one tensor and has no obvious scale dependence, but that
  is an argument, not a measurement.
- Whether mBART-50 with two added language identifiers can learn this pair at
  all. Nothing here speaks to it. Its vocabulary is measurably worse for Afaan
  Oromoo, which is a reason to expect less, not evidence of how much less.

## What Round 05 settled, and what it did not

**Settled: the vocabulary is not extended.** NLLB-200's original tokenizer and
pretrained token ids are retained, per
[ADR-005](../decisions/ADR-005-pretrained-tokenizer-retention.md). The relocation
table above is therefore documentation of a path not taken rather than a plan.

**Settled: the id arithmetic in this document was wrong by one.** Every id in
the relocation table has been corrected. `amh_Ethi` is 256,009 before the merge
and 257,415 after, not 256,010 and 257,416. The cause was an incomplete pinned
artifact set, and the correction is empirically confirmed against the checkpoint
itself: forcing 256,136 as the decoder's first token produces Odia script. See
[baseline-model.md](baseline-model.md) and the Round 04 corrections.

The *structural* findings survive unchanged: 203 tokens relocate, the shift is
1,406, and the permutation is still what a proto merge would force.

**Not settled, and not attempted: mBART-50 weights were not downloaded.** Only
its tokenizer artifacts are pinned, which is what the fertility and coverage
comparison needed. There is no mBART-50 baseline in this round, and claiming one
for `amh_Ethi` and `gaz_Latn` would be claiming a baseline for languages the
checkpoint does not declare.

**Not done, on purpose: no unrelated language identifier was repurposed.** The
tempting shortcut is to reuse, say, `hi_IN` or `sw_KE` for Afaan Oromoo and
avoid vocabulary extension altogether. That trains the model to associate an
existing, trained language embedding with a different language, and any later
comparison against published numbers for that identifier becomes meaningless. It
is not done here and is not recommended.

## The procedure for a later full adaptation

Written from the Round 04 mechanical evidence in
`artifacts/round04/model-compatibility.json`, which was re-measured in Round 05
after the id correction. Every step below has been executed on a tiny model;
none has been executed on real mBART-50 weights.

1. **Register the language tokens.** `tokenizer.add_special_tokens({"additional_special_tokens": [...]})`. In Transformers 5 the keyword is
   `additional_special_tokens`, not the 4.x `replace_additional_special_tokens`.
   Verify the resulting ids against the checkpoint rather than against the call,
   which is the whole lesson of Round 05.
2. **Extend the embedding.** `model.resize_token_embeddings(len(tokenizer))`.
   Confirm `model.config.tie_word_embeddings` is still true afterwards and that
   input and output embeddings are the same tensor object, since mBART ties
   them and a resize can break the tie silently.
3. **Initialize the new rows.** Not from the default normal distribution.
   Initialize each new language row from the mean of the existing language-code
   rows, which places it in the region the model already uses for that role.
   Record the initialization so it is reproducible.
4. **Mask the gradient on the tied tensor.** The usable strategy from Round 04,
   and the only one of three that worked: register a gradient hook on the single
   tied embedding tensor that zeroes every row except the new ones. Verified
   measurements: new-row gradient norm 1.9170, pretrained-row gradient norm
   0.0000, pretrained rows byte-identical after training, embeddings still tied.
   `modules_to_save` does **not** work here -- it produced three separate
   tensors and no gradient on either old or new rows.
5. **Check save and reload.** Round 04 verified `adapter_saved`, `reload` and
   that pretrained rows survive a round trip. Repeat on the real checkpoint:
   a tie that survives training can still break on reload.
6. **Integrate with `Seq2SeqTrainer`.** Verified mechanically on a tiny model:
   4 steps, loss recorded, new rows changed, pretrained rows identical, still
   tied. The trainer does not interfere with the hook.
7. **Budget the resources.** mBART-large-50 is 610M parameters, comparable to
   NLLB-200-distilled-600M. The measured CPU inference cost for the NLLB
   checkpoint (see [baseline-results.md](baseline-results.md)) rules out CPU
   fine-tuning of either, so this step requires the remote GPU path.

## Round 06 or an approved change of scope

The controlled experiment this prepares for is: NLLB-200 LoRA fine-tuning
against mBART-50 with two added language identifiers, both on the 1,034
authorized pairs, both evaluated on FLORES-200 devtest in both directions.

Two reasons that experiment may need instructor-approved rescoping, both
measured rather than feared:

**The corpus is 1,034 pairs.** That is 2,068 sentence sides against the
project's own 10,000-side threshold for custom vocabulary work, and the
governance gate still refuses 11,251 records with unresolved training
permissions. A fine-tuning run on 1,034 pairs will overfit quickly and its
result will characterize the corpus, not the method. This is the binding
constraint on Round 06 and it is a licensing problem, not an engineering one.

**mBART-50's Afaan Oromoo vocabulary is measurably worse** (Round 04 fertility
and coverage comparison). Adding two language identifiers does not fix a
subword inventory. Expecting a weaker result is reasonable; the experiment
measures how much weaker, which is a legitimate finding either way.

If the licensing blocker does not move, the honest alternative scope is to run
the NLLB LoRA arm only, report it against the frozen baseline, and document
mBART-50 as prepared-but-unrun with this procedure as the evidence that it was
prepared rather than abandoned.
