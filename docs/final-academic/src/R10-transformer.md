# Transformer Architecture and Internal Components

## Configuration

The model is `facebook/nllb-200-distilled-600M`, implemented in Transformers as
`M2M100ForConditionalGeneration`.

@@tbl config | NLLB-200-distilled-600M configuration. **MEASURED** from the loaded checkpoint.
| Parameter | Value | Meaning |
|---|---:|---|
| Encoder layers | 12 | stacked encoder blocks |
| Decoder layers | 12 | stacked decoder blocks |
| Model dimension $d_{\mathrm{model}}$ | 1,024 | size of every token vector |
| Attention heads | 16 | 64 dimensions per head |
| Feed-forward dimension | 4,096 | inner width of each FFN |
| Vocabulary size | 256,206 | shared across 202 languages |
| Maximum positions | 1,024 | longest sequence the model accepts |
| Total parameters | 616,253,440 | with the LoRA adapter attached |

@@fig stack | The encoder-decoder stack with the measured adapter placement. Encoder states enter every decoder layer's cross-attention. **CONCEPTUAL** layout, **MEASURED** dimensions. | transformer-stack.dot | 44%

## Components and their functions

**Encoder and decoder.** The encoder reads the whole source sentence and produces one
1,024-dimensional contextual vector per token. The decoder generates the translation one
token at a time, reading its own previous outputs and the encoder's vectors.

**Token embeddings.** A 256,206 x 1,024 matrix (262,352,896 parameters, 42.6% of the model)
maps each token id to a vector, scaled by $\sqrt{d_{\mathrm{model}}} = 32$. It is shared by
encoder and decoder and tied to the output projection.

**Positional information.** Attention has no sense of order, so fixed sinusoids are added to
the embeddings:

@@eq posenc
$$PE_{(p, 2i)} = \sin\left(\frac{p}{10000^{2i/d}}\right), \qquad PE_{(p, 2i+1)} = \cos\left(\frac{p}{10000^{2i/d}}\right)$$

They cost no parameters and cover positions up to 1,024.

**Query, key and value.** Each attention layer projects its input with three 1,024 x 1,024
matrices (`q_proj`, `k_proj`, `v_proj`). The query says what a position is looking for, the
key how it is found, and the value what it contributes. `q_proj` and `v_proj` are the
matrices this project adapts.

**Self-attention.** Every position attends to every other position with Equation {{eq:attention}}. The
division by $\sqrt{d_k} = 8$ keeps the softmax out of saturation.

**Multi-head attention.** Sixteen heads of 64 dimensions run in parallel, each free to learn a
different relation (for example agreement or word order), and are concatenated:

@@eq multihead
$$\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_{16})\, W^{O}$$

**Feed-forward network.** Two linear layers, 1,024 to 4,096 and back, applied to each
position separately (8,392,704 parameters per layer):

@@eq ffn
$$\mathrm{FFN}(x) = \max(0,\; xW_1 + b_1)\,W_2 + b_2$$

**Residual connections.** Each sublayer computes $x + \mathrm{Sublayer}(x)$, giving gradients
a direct path through 24 layers.

**Layer normalization.** Each position is normalized to zero mean and unit variance, then
rescaled by learned $\gamma$ and $\beta$. NLLB applies it before each sublayer (pre-norm),
which trains stably at depth:

@@eq layernorm
$$\mathrm{LayerNorm}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^{2} + \epsilon}} + \beta$$

**Masked self-attention.** In the decoder, position $i$ may attend only to positions
$j \leq i$, so the model cannot see the word it is predicting:

@@eq causal
$$M_{ij} = 0 \;\; \mathrm{if} \;\; j \leq i, \qquad M_{ij} = -\infty \;\; \mathrm{if} \;\; j > i$$

**Cross-attention.** Queries come from the decoder and keys and values from the encoder's
output. This is where the source sentence enters each target step, and it performs the soft
word alignment that IBM Model 1 computes statistically. 24 of the 72 adapted modules are
cross-attention.

**Output projection and softmax.** A 1,024 x 256,206 projection (tied to the embedding
matrix) produces a score for each vocabulary item; softmax turns scores into the
probability $P(y_t \mid y_{<t}, x)$:

@@eq softmax
$$\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$$

## Information flow

1. The source sentence is tokenized as `[amh_Ethi] pieces </s>` and embedded with positions.
2. Twelve encoder layers apply self-attention and feed-forward blocks, each wrapped in
   residual connections and layer normalization.
3. The decoder starts with the forced target language token (256135 for Afaan Oromoo).
4. Each decoder layer applies masked self-attention, then cross-attention to the encoder
   output, then a feed-forward block.
5. The output projection and softmax give a distribution over 256,206 pieces; beam search
   picks the continuation; steps 4 and 5 repeat until `</s>`.

The language-id lesson is recorded in ADR-008: Round 04 used ids 256010 and 256136, which are
North Levantine Arabic and Odia. The model ran without error and translated into the wrong
languages. Ids are now read from the tokenizer and asserted.
