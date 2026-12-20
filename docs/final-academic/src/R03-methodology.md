# Methodology

## Principles

The methodology follows four principles, each chosen because it prevents a specific failure
seen in low-resource MT work.

1. **Measure before deciding.** Tokenizer, model and decoding settings were chosen from
   measurements, not convention.
2. **Reserve the benchmark first.** FLORES-200 is set aside before any data is read, so no
   later stage can leak it into training.
3. **Refuse rather than filter silently.** Unauthorized or unsafe data stops the build with a
   named reason.
4. **Register experiments before running them.** Each configuration is hashed, so a reported
   result can be traced to the exact settings that produced it.

## Project stages in order

@@tbl stages | The project stages in execution order, the purpose of each and why it comes at that point.
| # | Stage | Purpose | Why at this point |
|---|---|---|---|
| 1 | Problem and linguistic analysis | Write 20 requirements for Fidel and Qubee | Normalization rules must exist before code touches text |
| 2 | Source discovery and registration | Record each source's URL, licence and training permission | Rights are checked before acquisition, not after |
| 3 | Benchmark reservation | Set FLORES-200 aside | Must precede acquisition to make leakage impossible |
| 4 | Acquisition | Download raw bytes, record SHA-256 checksums | Raw data must be immutable and verifiable |
| 5 | 15-stage corpus pipeline | Validate, normalize, identify language, filter, deduplicate, split | Produces a clean, leak-free corpus |
| 6 | Governance gate | Admit only rights-resolved, non-held-out pairs | Training may only read authorized data |
| 7 | Tokenizer study | Compare 12 tokenizers | The vocabulary bounds what the model can learn |
| 8 | Model selection | Compare 4 pretrained architectures | Starting point must already know both languages |
| 9 | Baseline (B0) | Score the frozen model | Without it no improvement can be measured |
| 10 | LoRA adaptation (B1) | Train adapters on authorized pairs | The project's contribution to the model |
| 11 | Paired evaluation | Bootstrap CIs and randomization tests | Decides whether B1 differs from B0 |
| 12 | Application | CLI and inference library; web UI specified | Makes the model usable |

## The 15-stage corpus pipeline

The pipeline's stages are numbered 0 to 14: reserve benchmarks, acquire, validate schema,
normalize, identify language, apply quality filters, exact deduplication, near
deduplication, benchmark decontamination, reverse-direction leakage check, partition into
clean, quarantined or excluded, deterministic split, held-out collision resolution, a hard
leakage gate, and validated output. Chapter 5 explains each operation and why it is needed.

## Round-based execution

The work ran in six rounds, each closing with an evidence file and a report in
`docs/rounds/`. Round 01 specified the linguistics; Round 02 reviewed literature and models;
Round 03 built the corpus; Round 04 studied tokenizers; Round 05 measured the baseline and
decoding; Round 06 ran the LoRA pilot and the paired comparison. A round closes only when its
gates pass, and a blocked objective is recorded as blocked rather than declared done.

## Data stages

The data programme scales through declared stages, from S1 (16,000 pairs) to S7 (2,000,000
pairs). Only S1 is acquired. The pipeline, split rule and governance gate are designed to hold
unchanged at every stage, so that growing the corpus changes the data, not the method.
Chapter 16 lists the routes to each later stage and their status.
