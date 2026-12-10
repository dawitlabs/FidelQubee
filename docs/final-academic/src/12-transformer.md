# The Transformer Architecture in Detail

This chapter describes the model FidelQubee adapts, component by component, with the
dimensions measured from the loaded checkpoint rather than quoted from a paper. The model is
`facebook/nllb-200-distilled-600M`, implemented in Transformers as
`M2M100ForConditionalGeneration`: a dense Transformer encoder-decoder with twelve layers on
each side, a model dimension of 1,024, sixteen attention heads, a feed-forward dimension of
4,096 and a shared vocabulary of 256,206 pieces.

@@fig transformer-stack | The architecture, with the adapter placement measured in Chapter 11 overlaid. The blue edge is the encoder-decoder connection: encoder states enter every decoder layer's cross-attention as keys and values. The amber box is the forced first decoder token that selects the output language. **CONCEPTUAL** layout; **MEASURED** dimensions and adapter counts. | transformer-stack.dot | 88%

## The twenty-five components

Each component is numbered, described with its function, its measured size where it has
parameters, and why it matters for this language pair where that is not obvious.

**1. SentencePiece tokenizer.** 256,206 pieces, shared across all 202 languages. Converts
text to ids. Chapter 10 measured its behaviour on both languages, including the two
requirements it fails.

**2. Token embedding matrix.** 256,206 × 1,024 = **262,352,896 parameters**, which is 42.6%
of the whole model. Each id becomes a 1,024-dimensional vector. These rows are what a custom
vocabulary would discard, and the reason Chapter 10 decided not to.

**3. Embedding scale.** The embedding output is multiplied by $\sqrt{d_{\text{model}}} = 32$.
Without it the embeddings are small relative to the positional signal added next, and the
model starts by attending mostly to position.

**4. Sinusoidal positional embeddings.** Position is injected additively with fixed sinusoids
of geometrically spaced frequencies:

@@eq posenc
$$PE_{(p, 2i)} = \sin\left(\frac{p}{10000^{2i/d}}\right), \qquad PE_{(p, 2i+1)} = \cos\left(\frac{p}{10000^{2i/d}}\right)$$

These are computed, not learned, so they cost no parameters and extend to any position up to
the configured maximum of 1,024. That maximum is a hard limit for this project: a source
sentence longer than 1,024 tokens cannot be encoded, and at a measured fertility of 2.27
tokens per word that is roughly 450 words, which is far more than a sentence and far less
than a document.

**5. Encoder embedding dropout.** Regularization on the embedded sequence before the first
layer.

**6. The encoder stack.** Twelve identical layers. Each refines a representation of every
source position using all other source positions.

**7. Encoder self-attention, sixteen heads.** Each head works in 64 dimensions,
$1024 / 16 = 64$. The heads are computed in parallel and concatenated.

**8. Query, key and value projections.** `q_proj`, `k_proj`, `v_proj`, each 1,024 × 1,024
with bias. These produce the three roles every position plays: what it is looking for, how it
advertises itself, and what it contributes when attended to. **`q_proj` and `v_proj` are the
two matrices this project adapts**, in all 72 attention modules.

**9. Scaled dot-product attention.** The operation at the centre of the architecture:

@@eq attention
$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

The $\sqrt{d_k}$ division, with $d_k = 64$, keeps the dot products in a range where the
softmax has usable gradients; without it, large dot products saturate the softmax and
gradients vanish.

@@eq multihead
$$\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_{16}) W^{O}, \quad \mathrm{head}_i = \mathrm{Attention}(QW_i^{Q}, KW_i^{K}, VW_i^{V})$$

@@fig attention-head | One multi-head attention module, from input to output. The mask step is active only in decoder self-attention, where it is causal. **CONCEPTUAL**; the dimensions are measured. | attention-head.dot | 100%

**10. Attention output projection.** `out_proj`, 1,024 × 1,024, mixing the concatenated heads
back into the model dimension.

**11. Residual connections.** Each sublayer computes $x + \mathrm{Sublayer}(x)$. The residual
path is what lets gradients reach layer 1 from the loss, and it is why a twelve-layer stack
trains at all.

**12. Layer normalization.** Applied per position over the feature dimension:

@@eq layernorm
$$\mathrm{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^{2} + \epsilon}} + \beta$$

with learned $\gamma$ and $\beta$ of 1,024 elements each. This model uses the pre-norm
arrangement, normalizing before each sublayer rather than after, which is the variant that
trains stably at depth without a learning-rate warmup as delicate as the original post-norm
design needed.

**13. Encoder feed-forward network.** Two linear layers, 1,024 to 4,096 and back, applied
identically at every position:

@@eq ffn
$$\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2$$

This is **8,392,704 parameters per layer** and is where most of the non-embedding parameters
live. It is often described as the model's memory: attention moves information between
positions, the feed-forward network transforms it in place.

**14. Feed-forward dropout and activation dropout.** Regularization inside and after the
feed-forward block.

**15. Encoder final layer normalization.** One normalization over the stack's output, giving
the encoder states that the decoder will attend to.

**16. Decoder token embedding.** Shared with the encoder embedding, so one matrix serves
both languages and both roles. Sharing is what makes a 256,206-piece vocabulary affordable
at all.

**17. The decoder stack.** Twelve layers, each with three sublayers rather than two.

**18. Masked self-attention.** The decoder attends to its own previous positions only. The
mask is additive, applied before the softmax:

@@eq causal
$$\mathrm{Attention} = \mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}} + M\right)V, \qquad M_{ij} = 0 \;\; \mathrm{if} \;\; j \leq i, \qquad M_{ij} = -\infty \;\; \mathrm{if} \;\; j > i$$

Without this mask the model sees the answer while predicting it, training loss collapses to
near zero, and the model produces nothing usable at inference. It is the single most
consequential line of the architecture and the easiest to get silently wrong.

**19. Cross-attention.** Queries come from the decoder, keys and values from the encoder's
final states. This is where the source sentence enters the generation of the target, and it
is the component that performs the alignment that Chapter 7 computes statistically. This
project adapts cross-attention too: 24 of the 72 adapted modules are cross-attention.

**20. Decoder feed-forward network.** As component 13.

**21. Decoder final layer normalization.**

**22. Output projection.** 1,024 × 256,206, **tied to the input embedding matrix**, so it
adds no parameters. Tying is standard for translation models and halves what would otherwise
be the model's largest cost.

**23. Softmax over the vocabulary.** Produces $P(y_t \mid y_{<t}, x)$ over 256,206 pieces,
the factor in {{eq:chain}}.

**24. Language conditioning.** The decoder's first token is forced to the target language id.
This is the mechanism that makes one model bidirectional, and this project uses
$b(\texttt{amh\_Ethi}) = 256009$ and $b(\texttt{gaz\_Latn}) = 256135$, read from the tokenizer
rather than hardcoded. Section 12.3 is about what happened when they were hardcoded wrongly.

**25. LoRA adapters.** 144 tensors across 72 modules, 1,179,648 trainable parameters, 0.1914%
of the model.

@@fig lora-injection | LoRA on one 1,024 × 1,024 projection. The frozen matrix holds 1,048,576 parameters; the adapter holds 16,384, and B starts at zero so the adapted model begins exactly at the pretrained one. **CONCEPTUAL**; the dimensions are this project's measured configuration, r=8 and alpha=16. | lora-injection.dot | 92%

## The input contract

An architecture description is incomplete without the exact tensors. This project verified
the arrangement by encoding real text and reading the result, rather than by trusting
documentation, because the position of the language token changed between fairseq,
Transformers 4.x with `legacy_behaviour`, and current Transformers. A project that guesses
wrong trains a model that works and is conditioned on nothing.

```
amh_Ethi -> gaz_Latn, one example of a padded batch

input_ids      : [256009, 10234, 7781, ..., 2,      1,  1,  1]
                   amh_Ethi  <source pieces>   </s>  <pad>
attention_mask : [1,      1,     1,    ..., 1,      0,  0,  0]
labels         : [256135, 8812,  443,  ..., 2,   -100, -100, -100]
                   gaz_Latn  <target pieces>  </s>  ignored
```

@@tbl input-contract | The model input contract, verified against Transformers 5.26.0. **MEASURED**: `artifacts/round04/model-compatibility.json`.
| Element | Value | Why |
|---|---|---|
| source language token | first position of `input_ids` | the current NLLB arrangement, verified rather than assumed |
| end of sequence | id 2, after the last content piece | before padding, never after |
| padding | id 1, `tokenizer.pad_token_id` | |
| attention mask | 1 on content and EOS, 0 on padding | must match the padding exactly |
| target language token | first position of `labels` | the model learns to emit it, which is how generation is forced |
| label padding | **-100** | `CrossEntropyLoss(ignore_index=-100)` skips it |
| decoder start | `config.decoder_start_token_id` | read from the config, never hardcoded |

**Label padding is -100 and never the pad token.** Padding labels with id 1 would train the
model to emit padding, and the training loss would fall while the model got worse at the task.
The project asserts `no_label_padded_with_pad_token` separately from
`labels_pad_with_ignore_index` because the two failures look identical in a loss curve and
different in the tensor.

Twelve properties are asserted on every batch, and were measured on 16 authorized development
pairs per direction with all twelve holding in both directions: every sequence starts with
the source language token, every label starts with the target language token, every sequence
ends with EOS before padding, the attention mask matches padding exactly, label padding is
-100, no label is padded with the pad token, and zero sequences were truncated.

## The language ids, and getting them wrong

Round 04 used 256010 for `amh_Ethi` and 256136 for `gaz_Latn`. Those ids exist; they are
`apc_Arab` and `ory_Orya`, North Levantine Arabic and Odia. The model was being asked to
translate into the wrong languages, and it did not crash: it produced output, because a
language token is just an embedding row.

ADR-008 records the correction and the mechanism that prevents a recurrence. The published
ids are read from the tokenizer and asserted, rather than written in source:

@@tbl language-ids | The verified language token ids. **MEASURED**, read from the tokenizer and asserted by `verify_language_ids`. The third and fourth rows are the ids Round 04 used by mistake.
| Code | Id | Language |
|---|---:|---|
| `amh_Ethi` | 256009 | Amharic, correct |
| `gaz_Latn` | 256135 | West Central Oromo, correct |
| `apc_Arab` | 256010 | North Levantine Arabic, used by mistake |
| `ory_Orya` | 256136 | Odia, used by mistake |
| `eng_Latn` | 256047 | English, never forced by this project |
| `<mask>` | 256203 | |

This is the clearest example in the project of a failure that no test of the *shape* of the
output would catch. The tensors were the right size, the loss was finite, the model generated
text. Only reading the ids back out of the tokenizer and comparing them against the published
list found it.

## Why this architecture suits this language pair

Three properties, each with a reason specific to Amharic and Afaan Oromoo.

**Attention handles non-monotonic alignment.** The two languages differ in constituent order,
and a translation is not a word-by-word rewriting. Attention imposes no ordering assumption.

**The subword vocabulary absorbs morphology.** Both languages build words from parts;
Chapter 10 measured 2.27 tokens per word, meaning the average word arrives as two or three
pieces that can recur in other words. A word-level model would see most forms once.

**One model, two directions, shared parameters.** Everything the model learns about Amharic
morphology while translating into Afaan Oromoo is available when translating out of it. With
1,034 authorized pairs, parameter sharing between the directions is not an optimization, it
is the only way both directions get trained at all.

## What this architecture does not do

- **No document context.** Each sentence is translated independently; pronouns and discourse
  reference are decided without the previous sentence.
- **No explicit morphological analysis.** The model has no morpheme inventory, only subwords
  learned from frequency.
- **No lexical constraint mechanism.** There is no way to require that a term be translated a
  particular way.
- **Hard length limit.** 1,024 positions, which the inference path enforces at 512 input
  tokens with an explicit refusal rather than a silent truncation, as Chapter 17 describes.
