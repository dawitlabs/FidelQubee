# Training at Million Scale

This is the longest chapter because training is where the programme's data stages, its
governance, its hardware limits and its one substantive technical finding all meet. It covers
how a training run is assembled, the algorithm and its mathematics, the registered
hyperparameters, the compute each data stage requires, the defect found in the training
library, and what the one executed run actually did.

## What a training run is made of

@@fig training-step | One optimizer step, from the training manifest to a checkpoint. Amber marks the governance gate, which refuses rather than filters; red marks the step Transformers 5.26 omits for this model family, which Section 13.7 is about. **MEASURED structure**, read from the implementation; the numbers are from the executed pilot. | training-step.dot | 62%

### Data preparation

Training data is assembled in five steps, each of which is checkable.

1. **The manifest decides what may be read.** `assert_authorized` runs before any artifact is
   written, with the manifest's content hash recorded. Of 14,455 corpus records, 1,034 pairs
   are authorized.
2. **Pairs become directional examples.** Each pair yields two examples, one per direction.
   1,034 pairs become 2,068 examples. This is a change of representation, not acquisition.
3. **Examples are split into train and development.** 1,820 train, 248 development, from the
   training splits of `tico19` (1,638 sentence sides) and `opus_wikimedia` (430).
4. **Examples are tokenized with language conditioning.** `input_ids` begins with the source
   language id, `labels` begins with the target language id and is padded with -100. The
   twelve-property contract of Chapter 12 is asserted on the batch.
5. **Disjointness from the held-out data is verified.** 4,018 reserved sentences were checked
   against the training set: PASS. Truncation at 256 tokens affected 0 source and 0 target
   sequences.

Step 5 is the one most projects skip. It is cheap, it is the difference between believing and
knowing that the test set is clean, and it is run on every training assembly.

### Initialization

The base model is loaded from `facebook/nllb-200-distilled-600M` at a pinned revision and
frozen. LoRA adapters are attached to `q_proj` and `v_proj` in all 72 attention modules, with
$A$ initialized randomly and $B$ initialized to zero, so that $\Delta W = BA = 0$ and the
adapted model begins **exactly** at the pretrained model. This is why the first evaluation of
an adapted model should reproduce the baseline, and the project uses that as a sanity check
rather than as an assumption.

### Frameworks

@@tbl frameworks | The measured software environment of the executed run. **MEASURED**: recorded by `make env-report` and in the Round 06 artifacts. Versions are recorded because a major version changed behaviour that this chapter had to work around.
| Component | Version | Note |
|---|---|---|
| PyTorch | 2.15.0+cpu | no CUDA build installed |
| Transformers | 5.26.0 | a major version; API changes documented in Section 13.7 |
| PEFT | installed, verified present | LoRA implementation |
| Python | 3.13 | |
| Hardware | 4 logical cores, 15.49 GiB RAM | no GPU; `nvidia-smi` absent |
| Free disk | 50.25 GiB | |

## The training algorithm

### The objective

Training minimizes token-level cross-entropy over the directional examples, with padding
positions excluded by `ignore_index`:

@@eq train-loss
$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{b=1}^{B} \sum_{t=1}^{T_b} \mathbb{1}[y_{b,t} \neq -100] \, \log P(y_{b,t} \mid y_{b,<t}, x_b; \theta)$$

where $N$ is the number of non-ignored label positions in the batch. Because only the LoRA
parameters require gradients, the gradient is taken with respect to $A$ and $B$ alone:

@@eq lora-grad
$$\frac{\partial \mathcal{L}}{\partial A} = B^{\top} \frac{\partial \mathcal{L}}{\partial (\Delta W)}, \qquad \frac{\partial \mathcal{L}}{\partial B} = \frac{\partial \mathcal{L}}{\partial (\Delta W)} A^{\top}$$

The frozen matrix $W_0$ still participates in the forward pass and in backpropagation through
the layer; it simply accumulates no gradient of its own. This is why LoRA saves optimizer
memory and not activation memory, which matters on a machine with no GPU.

### Gradient accumulation

With a micro-batch that fits in memory and an effective batch that does not, gradients are
accumulated over $k$ micro-batches before one optimizer step:

@@eq accumulation
$$g = \sum_{i=1}^{k} \nabla_{\theta} \mathcal{L}_i \quad \text{is wrong}; \qquad g = \frac{1}{k} \sum_{i=1}^{k} \nabla_{\theta} \mathcal{L}_i \quad \text{is the gradient of the mean loss}$$

The division is not cosmetic. Without it the gradient is $k$ times too large, which is
arithmetically identical to multiplying the learning rate by $k$. Section 13.7 reports what
happened when a library omitted it.

### The optimizer

AdamW, with the standard moment estimates and decoupled weight decay:

@@eq adamw
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^{2}$$

@@eq adamw-step
$$\theta_t = \theta_{t-1} - \eta_t \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_{t-1} \right)$$

Adam keeps two state tensors per trainable parameter, which is the arithmetic behind the
memory estimate of roughly fourteen bytes per trainable parameter: four for the parameter,
four for its gradient, and eight for the two moments. At 616,253,440 parameters that is about
8.6 GB; at 1,179,648 it is about 16 MB. That ratio is the entire reason this project can
train at all.

### The schedule

The learning rate warms up and then decays linearly. The executed run's measured values were
**9.474e-05 at step 5**, decaying to **2.632e-06 at step 40**, read from the training log.
Both are reported as measured rather than as configuration, because the project's gotchas
document records that a hand-edited learning rate cannot be presented as the registered one.

## Registered hyperparameters, and what actually ran

@@tbl hyperparameters | The registered configuration against the pilot that ran. **MEASURED**: both config hashes are recorded. The right column is not the registered experiment and the report never presents it as one.
| | Registered | Pilot actually run |
|---|---|---|
| Config hash | `14b8db6f46af404e...` | `78dcb572109b66a6...` |
| Base model | `facebook/nllb-200-distilled-600M` | same |
| Method | LoRA r=8, alpha=16, dropout 0.05, on `q_proj` and `v_proj` | same |
| Batch x accumulation | 8 x 2 | 4 x 4 |
| Effective batch | 16 | 16 |
| Epochs | 3.0 | **0.3516** |
| Optimizer steps | 342 | **40** |
| Evaluation interval | per epoch | every 20 steps |
| Maximum sequence length | 256 tokens | same; 0 sequences truncated |
| Seeds | 1 | 1 |

**The registered three-epoch experiment was never run.** No GPU was available and none was
purchased. What ran is a pilot reduced to fit an evening of CPU time, and it saw 640 of its
1,820 training examples once. Every result in Chapter 16 carries that qualification.

**Both step counts in that table were corrected after Round 06.** They read 339 and 39, and
both came from the project's own `optimizer_steps`, which truncated the product of the epoch
budget and the updates per epoch where the Trainer rounds it up. For the pilot's fractional
budget that is short by one: 113 updates per epoch at 0.35 epochs is 39.55, so the Trainer ran
40, and the run's own artifacts said so throughout -- `checkpoint-40`, an evaluation at step
40, and 0.3516 epochs, which is 160 of 455 micro-batches and is not 39 steps at accumulation
4. The registered figure was computed by hand from the effective batch instead, dropping the
228th micro-batch of four examples, which still forms a 114th optimizer step. **No measured
value changed.** The step count was never a measurement, and the warmup length it feeds is 2
steps under either arithmetic, so nothing that ran would have run differently. The projection
is now pinned against the Trainer's own formula by a test, with the registered configuration
-- where truncation and ceiling agree -- as its control.

## The defect in the training library

This is the round's substantive technical contribution, and it is reported with its evidence,
its fix and its control.

### What was observed

The first pilot's training loss was 12.087 at step 5 and rose to 15.450 by step 30. The
project had already measured the frozen model's teacher-forced cross-entropy on the same data
at 3.3434 to 4.1253 nats per token (Chapter 11). A model starting from that checkpoint cannot
have a loss of 12 unless something other than the data is driving it. The run was stopped at
step 30 of 113.

### The cause

**Transformers 5.26 does not divide the training loss by the gradient accumulation steps for
this model family.** `trainer.py:518` sets `model_accepts_loss_kwargs` from the presence of
`**kwargs` in the model's `forward` signature alone. `M2M100ForConditionalGeneration` has
`**kwargs` and normalizes its loss per micro-batch rather than over the accumulation window,
so the trainer at `trainer.py:2152` skips a division that is still required.

The factor lands on the gradient as well as on the logged number. The effective learning rate
was the registered one multiplied by the accumulation steps.

### The measurement that proved it

A loss that is correctly normalized is invariant to how an effective batch is divided into
micro-batches. The project measured a grid at a fixed effective batch of 8.

@@fig accumulation | Logged training loss at a fixed effective batch of 8, across four accumulation settings, before and after the fix. **MEASURED**, Round 06. Without the fix the logged loss scales almost exactly with the accumulation factor; with it, the curve is flat to within padding noise. | charts/round-06/accumulation-scaling.svg | 92%

@@tbl accumulation | The accumulation grid. **MEASURED**: `docs/charts/round-06/statistics.json`. A correctly normalized loss has a ratio of 1.0 in every column.
| Accumulation steps | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Logged training loss | 3.7421 | 7.6645 | 16.0362 | 31.5891 |
| Ratio to accumulation 1 | 1.0000 | 2.0482 | 4.2853 | **8.4415** |
| Ratio with the fix applied | 1.0000 | 1.0241 | 1.0714 | **1.0552** |

Without the override the largest deviation from flat is +7.4415. With it, +0.0714. The
residual is not a leftover of the defect: `num_items_in_batch` is counted per micro-batch, so
a batch of 1 and a batch of 8 pad differently, and the project states explicitly that it does
not claim the loss is exactly invariant.

### The fix and its consequences

The trainer divides the loss by the accumulation steps itself. After the fix, the corrected
pilot's loss at step 5 was **3.0216** with a gradient norm of 0.0624, against **12.087** and
0.245 before, and the value is now in the range the pretrained cross-entropy measurement
predicted.

The same defect was present in the remote trainer and was fixed there too, in a separate
commit. That matters as a methodological point: a seam fixed in one entry point is not fixed
in the others, and listing the entry points is part of the fix.

A gate now holds the behaviour, and the gate is verified by mutation rather than by review.
The first version of that gate was **blind**: both of its tests called the scaling helper
directly, so deleting the call from `build_trainer` left them passing. The gate that replaced
it passes a tiny model through `build_trainer` and asserts the attribute on the trainer that
comes back, so the mutation that removes the call fails the test.

!! Why this is worth a section in a project report :: The defect did not crash anything. It
produced a finite loss, a converging-looking curve and a model that generated text. It was
found because the project had measured what the loss *should* be before training started, and
because a number that disagreed with that measurement was treated as a problem rather than as
a slow start. Measuring the baseline before training is normally justified as evaluation
hygiene; here it paid for itself as debugging.

## The CPU training envelope

@@tbl envelope | The measured compute envelope of training on this machine. **MEASURED**, Round 06. Length grouping is the one optimization that is unambiguously worth its complexity here.
| Quantity | Value |
|---|---:|
| Median step time, batch 8, sequence length 21 | 7.904 s |
| Padded tokens per example, random order, batch 8 | 176.1 |
| Padded tokens per example, length-grouped, batch 8 | 102.0 |
| Peak resident memory, stage 2, batch 8 | 11,734 MiB |
| Peak resident memory, stage 3, batch 2 | 5,677 MiB |
| Peak resident memory, executed pilot | 5,070 MiB |

**Length grouping removes 42% of the padding.** Batching examples of similar length together
means fewer positions are padding, and padding costs exactly as much compute as content. The
measured drop from 176.1 to 102.0 padded tokens per example is the difference between
computing attention over 176 positions and over 102, which is quadratic in the attention
layers.

The memory rows explain a non-obvious result: batch 4 measures *less* peak memory than batch
2 in some configurations, because activation memory interacts with how the length-grouped
sampler fills a batch. The project records the measurement rather than the intuition.

## Compute requirements per data stage

This is the arithmetic that turns the stage ladder into a hardware requirement.

@@fig compute | Projected wall-clock training time for three epochs at each data stage, from the measured CPU step time, with a band showing what a GPU would mean under a stated and unmeasured assumption. Log scale. **PLANNING CALCULATION.** | compute-projection.svg | 97%

@@tbl compute | Training cost per stage. **PLANNING CALCULATION** from one measured quantity: the 7.904 s median step at batch 8. Arithmetic: train pairs x 2 directions x 3 epochs / 8 per step x 7.904 s. The GPU column assumes a 25x to 40x faster step, which **this project has not measured**: no GPU step has ever been timed here.
| Stage | Train pairs | Directional examples | Steps for 3 epochs | CPU wall clock | If a GPU were 25-40x faster |
|---|---:|---:|---:|---:|---|
| S1 | 14,400 | 28,800 | 10,800 | 23.7 h | 36 min to 57 min |
| S2 | 45,000 | 90,000 | 33,750 | 74.1 h | 1.9 h to 3.0 h |
| S3 | 90,000 | 180,000 | 67,500 | 148.2 h | 3.7 h to 5.9 h |
| S4 | 225,000 | 450,000 | 168,750 | 370.5 h | 9.3 h to 14.8 h |
| S5 | 450,000 | 900,000 | 337,500 | 741.0 h | 18.5 h to 29.6 h |
| S6 | 900,000 | 1,800,000 | 675,000 | 1,482.0 h | 37.1 h to 59.3 h |
| S7 | 1,800,000 | 3,600,000 | 1,350,000 | 2,964.0 h | 74.1 h to 118.6 h |

Three readings.

**The CPU column ends the argument.** Even stage S1 at three full epochs is 23.7 hours of
uninterrupted compute on a laptop that is also someone's desktop. S6 is 62 days. The project
does not have a CPU path to a million pairs and says so rather than implying one.

**The GPU column is a labelled assumption and nothing more.** A 25x to 40x speedup is the
range this kind of workload commonly shows; it is not a measurement made here. The honest
form of the claim is: *if* a GPU step is 25 to 40 times faster, S6 is one to two days of
compute, which is affordable on rented hardware.

**The step count is exact and useful on its own.** Unlike the time columns, steps follow from
the data size and the batch size with no assumption at all, and they are what a remote
training job would be configured with.

## What the executed run did

@@tbl pilot-run | The executed pilot. **MEASURED**, Round 06. Status COMPLETED means the run finished its configured steps, not that it achieved its objective.
| Quantity | Value |
|---|---|
| Status | COMPLETED |
| Optimizer steps | 40 |
| Epochs | 0.3516 |
| Wall clock | 3,673 s on 4 CPU cores |
| Final `train_loss` | 3.208 |
| `eval_loss` | 3.0248 at step 20, 3.0160 at step 40 |
| Learning rate | 9.474e-05 at step 5 to 2.632e-06 at step 40 |
| Checkpoints | `checkpoint-20`, `checkpoint-40` |
| TensorBoard logs | `experiments/round06-nllb-lora-r8-pilot-b/logs`, 2 event files |
| Adapter tensors receiving a gradient | 144 of 144 |
| Base tensors receiving a gradient | **0** |
| Base weights bit-identical after training | **yes** |

The last three rows are the verification that the method did what it claimed: every adapter
tensor was trained, no base tensor was, and the frozen weights came out of the run
bit-identical to the way they went in. A LoRA run that silently unfroze the base would look
similar in a loss curve and would invalidate every claim about parameter efficiency.

The loss behaved correctly: 3.0216 at step 5 against a measured pretrained cross-entropy of
3.34 to 4.13 on the same corpus, and evaluation loss fell from 3.0248 to 3.0160. **The model
was learning something.** Chapter 16 reports that 40 steps of it is not visible in chrF++.

## Checkpointing and selection

Checkpoints are written every 20 steps with the development evaluation attached. Selection
uses the registered rule: the balanced score across both directions, with a 0.5-point
tolerance, computed on the development set **only**. The test set never influences selection.

A resume is refused when the configuration does not match the one the checkpoints came from.
That gate exists because resuming under a changed configuration produces a model whose
training history does not correspond to any registered experiment, and nothing downstream
would detect it.

## Remote training, packaged and not run

A portable training package was built for a remote session, containing 2,068 examples with
train hash `a2cabdad9083da13`. **It was not uploaded and not executed.** No remote job is
reported as complete because none was started, and no computing resources were purchased.

The package exists because the path to S3 and beyond runs through rented GPU time, and
because the governance constraint travels with the data: a package that leaves this machine
carries only authorized examples, and the manifest hash is what proves it.

## What S3 would require

Stated concretely, so the next stage is a plan rather than an intention.

1. **Permission resolution** on the 11,251 blocked pairs, or acquisition of an equivalent
   volume with resolved rights.
2. **The pivot mining of Chapter 7 executed**, with its language identification and its
   native-speaker sample check.
3. **A GPU**, rented, for an estimated 3.7 to 5.9 hours of training at S3 under the stated
   assumption.
4. **Seed variance measured**, because at S3 a difference of a point or two becomes plausible
   and cannot be attributed to adaptation without knowing the spread across seeds.
5. **The full devtest evaluation**, 1,012 rows rather than 40, which removes the PARTIAL
   label from every score in Chapter 16.
