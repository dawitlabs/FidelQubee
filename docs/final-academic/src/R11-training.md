# Training and Fine-Tuning

## Supervised NMT in both directions

Training is supervised: each example is a source sentence with its reference translation,
and the model learns to predict the reference token by token. Each authorized pair becomes
two directional examples, one per direction, so one batch trains both directions of the same
model.

@@tbl directions | How one pair becomes two examples. Language ids are **MEASURED** from the tokenizer.
| Direction | `input_ids` begins with | `labels` begin with | Label padding |
|---|---|---|---|
| Amharic to Afaan Oromoo | `amh_Ethi` (256009) | `gaz_Latn` (256135) | -100 (ignored) |
| Afaan Oromoo to Amharic | `gaz_Latn` (256135) | `amh_Ethi` (256009) | -100 (ignored) |

The 1,034 authorized pairs give 2,068 examples: 1,820 for training and 248 for development.
Before training, twelve properties are asserted on every batch (language tokens first,
end-of-sequence before padding, label padding -100, no truncation), and 4,018 reserved
sentences are checked for overlap with the training set.

## LoRA configuration and parameter reduction

LoRA (Equation {{eq:lora}}) was applied with the following registered configuration.

@@tbl loraconfig | The LoRA configuration. **MEASURED**, Round 06, `docs/charts/round-06/statistics.json`.
| Setting | Value | Reason |
|---|---|---|
| Rank $r$ | 8 | small update capacity suited to about 1,000 pairs |
| Alpha $\alpha$ | 16 | scaling $\alpha / r = 2$ |
| Dropout | 0.05 | light regularization on the adapter input |
| Target modules | `q_proj`, `v_proj` | the query and value projections of every attention layer |
| Adapted modules | 72 | 24 encoder self-attention, 24 decoder self-attention, 24 cross-attention |
| Adapter tensors | 144 | one $A$ and one $B$ per module |

@@eq loracount
$$72 \times 8 \times (1024 + 1024) = 1{,}179{,}648 \text{ trainable parameters}$$

@@tbl params | Frozen and trainable parameters. **MEASURED** from the loaded model.
| Quantity | Value |
|---|---:|
| Total parameters | 616,253,440 |
| Trainable (LoRA) | 1,179,648 |
| Frozen (pretrained) | 615,073,792 |
| Trainable share | 0.191423% |

**Why LoRA was appropriate.** Full fine-tuning needs weights, gradients and two Adam moments,
roughly 14 bytes per trainable parameter: about 8.6 GB for this model, against 15.5 GiB of
RAM shared with a desktop. LoRA's state is about 16 MB. Because $B$ starts at zero, the
adapted model starts exactly at the pretrained model and cannot be worse at step 0; and with
only about 1,000 pairs, a low-capacity update limits overfitting. After the run, all 144
adapter tensors had received gradients, no base tensor had, and the base weights were
bit-identical to the originals.

## Optimizer, loss and learning-rate schedule

The loss is token-level cross-entropy (Equation {{eq:ce}}) and the optimizer is AdamW
(Equation {{eq:adamwstep}}) over the LoRA parameters only. The learning rate warms up
linearly for 2 steps and then decays linearly towards zero:

@@eq schedule
$$\eta_t = \eta_{\max} \cdot \min\left(\frac{t}{t_w},\; \frac{T - t}{T - t_w}\right)$$

Warmup avoids large, badly directed early updates while Adam's moment estimates are still
unreliable; decay lets the model settle. Measured values in the pilot: 9.474e-05 at step 5,
decaying to 2.632e-06 at step 40.

## Gradient accumulation

When the desired batch does not fit in memory, gradients of $k$ micro-batches are averaged
before one optimizer step:

@@eq accum
$$g = \frac{1}{k} \sum_{i=1}^{k} \nabla_{\theta} \mathcal{L}_i$$

Without the $1/k$ the gradient is $k$ times too large, which is the same as multiplying the
learning rate by $k$.

## The library defect found during training

The first pilot logged a loss of 12.087 at step 5, rising to 15.450. The frozen model's
measured cross-entropy on the same data was 3.34 to 4.13, so a loss of 12 was impossible.
The cause: **Transformers 5.26 skips the $1/k$ division for this model family**, because it
decides from the model's `forward` signature alone that the model handles it. The project
measured this at a fixed effective batch of 8.

@@tbl accumulation | Logged loss at a fixed effective batch of 8. **MEASURED**, Round 06. A correct loss is flat across columns.
| Accumulation steps $k$ | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Logged loss, library default | 3.7421 | 7.6645 | 16.0362 | 31.5891 |
| Ratio to $k = 1$ | 1.0000 | 2.0482 | 4.2853 | 8.4415 |
| Ratio with the project's fix | 1.0000 | 1.0241 | 1.0714 | 1.0552 |

The trainer now divides by $k$ itself; after the fix the step-5 loss was 3.0216, in the
predicted range. A test that passes a tiny model through `build_trainer` guards the fix and
was shown to fail when the fix is removed.

## Configuration and what actually ran

@@tbl hyper | Registered configuration against the executed pilot. **MEASURED**; both configuration hashes are recorded.
| Setting | Registered experiment | Pilot actually run |
|---|---|---|
| Base model | NLLB-200-distilled-600M | same |
| LoRA | r=8, alpha=16, dropout 0.05, q/v | same |
| Batch x accumulation | 8 x 2 | 4 x 4 |
| Effective batch | 16 | 16 |
| Epochs | 3.0 | **0.3516** |
| Optimizer steps | 342 | **40** |
| Maximum sequence length | 256 tokens | same; 0 truncated |
| Seeds | 1 | 1 |
| Wall clock | not run | 3,673 s on 4 CPU cores |
| Final train loss / eval loss | not run | 3.208 / 3.0248 to 3.0160 |

The registered three-epoch experiment was **not run**: no GPU was available. The pilot saw
640 of 1,820 training examples once. TensorBoard logs (two event files) and checkpoints at
steps 20 and 40 are in `experiments/round06-nllb-lora-r8-pilot-b/`.

## Computational requirements

@@tbl compute | Training cost by data stage. **ESTIMATE** from the measured CPU step of 7.904 s at batch 8 (pairs x 2 directions x 3 epochs / 8 per step). The GPU column assumes a 25x to 40x speed-up, which has **not** been measured.
| Stage | Train pairs | Steps (3 epochs) | CPU time | GPU time (assumed) |
|---|---:|---:|---:|---|
| S1 | 14,400 | 10,800 | 23.7 h | 36 to 57 min |
| S3 | 90,000 | 67,500 | 148.2 h | 3.7 to 5.9 h |
| S6 | 900,000 | 675,000 | 1,482.0 h | 37.1 to 59.3 h |

Measured envelope: peak memory 5,070 MiB during the pilot; grouping examples of similar
length cut padding from 176.1 to 102.0 tokens per example (42%). Any stage beyond the pilot
needs rented GPU time.
