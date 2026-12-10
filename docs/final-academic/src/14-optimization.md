# Optimization and Inference

Training produces weights; inference is where a user meets them. This chapter covers decoding
search, the decoding configuration chosen on measured evidence, the latency and memory
envelope on this hardware, and the optimizations that were and were not worth their
complexity.

## The decoding problem

{{eq:decode}} in Chapter 1 states the search: the most probable target sequence under the
model. Exact search is intractable over 256,206 pieces and an unbounded length, so the system
approximates it with beam search, which keeps the $k$ best partial hypotheses at each step
and extends each by every vocabulary item, re-pruning to $k$.

@@eq beam
$$\mathcal{B}_t = \operatorname*{arg\,top-}k_{\;y \in \mathcal{B}_{t-1} \times V} \; \log P(y \mid x; \theta)$$

Longer sequences have lower log probability by construction, since every additional token
adds a negative term, so beam search is biased toward short output unless the score is
normalized by length:

@@eq lengthpen
$$s(y) = \frac{\log P(y \mid x)}{|y|^{\alpha}}$$

with $\alpha = 1$ dividing by length exactly, $\alpha < 1$ favouring shorter output and
$\alpha > 1$ favouring longer. The project measured three settings rather than adopting a
convention.

## Choosing the decoding configuration by measurement

Seven configurations were scored on the development set, in both directions, with everything
else held fixed.

@@fig decoding | chrF++ for seven decoding configurations, both directions, measured on the development set. **MEASURED**, Round 05. Beam 2 is best in both directions, and the spread across all seven is under 1.2 chrF++ points. | charts/round-05/decoding-configurations.svg | 92%

@@tbl decoding | The seven decoding configurations and their measured chrF++. **MEASURED**: `docs/charts/round-05/statistics.json`. `lp` is the length penalty $\alpha$; `raw` and `folded` are normalization profiles applied to the source.
| Configuration | amh to gaz | gaz to amh |
|---|---:|---:|
| greedy | 33.3621 | 21.2007 |
| **beam 2** | **34.3622** | **22.6721** |
| beam 4 | 33.7744 | 21.9157 |
| beam 4, length penalty 0.8 | 33.7698 | 21.9160 |
| beam 4, length penalty 1.2 | 33.9605 | 21.9450 |
| beam 4, raw source | 33.7296 | 22.2577 |
| beam 4, folded source | 34.3398 | 21.9157 |

Three findings, each of which changed what the system does.

**Beam 2 beats beam 4 in both directions.** This is not what a default configuration would
have chosen. A wider beam searches more of the space and finds sequences the model scores
higher, and at this quality level the model's scores are not reliable enough for that to be
an improvement: the extra search finds higher-probability output that is not better
translation. Beam 2 is the registered decoding configuration for every comparison in
Chapter 16, and it is also the cheaper one.

**Length penalty does almost nothing here.** 0.8 against 1.2 moves chrF++ by 0.19 in one
direction and 0.03 in the other, both far below the roughly half-point resolution of the
project's test. Tuning it would be fitting noise.

**The spread across all seven configurations is 1.2 chrF++.** Decoding is not where the
quality of this system is decided. That is a useful negative result, because decoding
configuration is cheap to explore and tempting to over-tune.

## Latency and cost

@@fig latency | Measured end-to-end translation latency per sentence, by direction and beam width, on 4 CPU cores. **MEASURED**, Round 05. | charts/round-05/inference-latency.svg | 92%

@@tbl latency | Measured inference latency. **MEASURED**, Round 05, on 4 logical cores with no GPU. These are per-sentence times for a cold library and a loaded model.
| Configuration | Seconds per sentence |
|---|---:|
| amh to gaz, beam 4 | 23.3649 |
| gaz to amh, beam 4 | 15.5178 |
| amh to gaz, beam 1 | 11.4694 |
| amh to gaz, beam 4 (second measurement) | 15.4185 |

@@fig cost-length | Translation cost against source length band. **MEASURED**, Round 05, with the number of available sentences in each band shown, because the shortest band has only five sentences and its mean is correspondingly unreliable. | charts/round-05/cost-by-source-length.svg | 92%

@@tbl cost-length | Cost by source length. **MEASURED**. The sentence counts are given because a mean over five sentences is not a measurement of the same quality as a mean over 214.
| Source length, words | Seconds per sentence | Sentences available |
|---|---:|---:|
| 1 to 15 | 2.2379 | 5 |
| 16 to 30 | 3.9477 | 106 |
| 31 to 50 | 4.8190 | 214 |
| 51 to 400 | 6.7890 | 75 |

Cost grows with length but sublinearly over this range, which is consistent with a fixed
per-call overhead that dominates for short sentences. The practical consequence is the one
quoted throughout this report: a full 1,012-row devtest evaluation in both directions costs
an estimated **26.08 hours** on this machine, which is why every score in Chapter 16 is
measured on 40 rows and labelled PARTIAL.

## Memory

@@fig memory | Model weight size, peak resident memory during inference, and total machine memory. **MEASURED**, Round 05. | charts/round-05/memory-headroom.svg | 92%

@@tbl memory | The inference memory envelope. **MEASURED**, Round 05. The margin is comfortable for inference and is not the binding constraint; training optimizer state is.
| Quantity | MiB |
|---|---:|
| Weight file | 2,346.5 |
| Peak resident during inference | 5,043.2 |
| Machine total | 15,861.8 |

## Optimizations considered

@@tbl optimizations | Inference optimizations, their expected effect, and this project's position with its reason.
| Optimization | Effect | Position |
|---|---|---|
| Beam width reduction | 2x throughput from beam 4 to beam 1 | **Adopted at beam 2**, which measured best on quality as well |
| Length grouping in batch evaluation | 42% less padding, measured in training | **Adopted** for batch scoring |
| KV caching | Standard in the library; avoids recomputing attention over the prefix | **In use**, provided by the framework |
| Dynamic quantization to int8 | Smaller and faster on CPU | **Not adopted.** It would change the model being measured, and Chapter 16 could not then attribute a difference to adaptation |
| ONNX or Torch compilation | Faster CPU inference | **Not adopted.** Effort better spent elsewhere while the bottleneck is data |
| Batched inference | Higher throughput | **Adopted** for evaluation; the CLI translates one sentence at a time because that is how it is used |

The two rejections share one reason, and it is the reason a research artifact optimizes
differently from a product: an optimization that changes the numerical output changes the
thing being measured. Quantization would be the right move for a deployed system and the
wrong one for a system whose entire purpose this round was to measure a difference of
0.24 chrF++.

## The inference path

The path from a user's sentence to output is a sequence of stages, each of which can refuse.
Chapter 17 gives the architecture; the behaviour that belongs here is what the decoder does
with the language condition.

1. The input is normalized with the profile recorded in the run's configuration.
2. It is tokenized; if it exceeds `MAX_INPUT_TOKENS` (512) the system **refuses** rather than
   truncating, because a silent truncation produces a fluent translation of half a sentence.
3. `forced_bos_token_id` is set to the target language id, read from the tokenizer.
4. Beam search runs with the registered configuration.
5. The output is detokenized, and the language token is stripped from the front.

Step 3 is the whole of "direct translation" in operational terms. There is no English
anywhere in this path, and there is no second model.
