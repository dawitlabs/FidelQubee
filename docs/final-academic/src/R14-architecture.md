# Complete End-to-End Architecture

The system has four flows. Each diagram is followed by a table giving the input, the
processing and the output of every component. All four flows are implemented except where a
table says otherwise.

## A. Data preparation

@@fig e2e-data | Data preparation flow, from sources to the authorized training set. **MEASURED structure** (`pipeline/02_clean/build_corpus.py`). | e2e-data.dot | 92%

@@tbl flow-data | Data preparation components.
| Component | Input | Processing | Output |
|---|---|---|---|
| Data sources | registry entries | licence and permission recorded before download | approved source list |
| Acquisition | source URLs | download, SHA-256 checksum, manifest | 223,434 raw records |
| Validation | raw records | schema check: both sides, source id, document id | valid records |
| Normalization | valid records | Fidel homophone folding; Qubee hudhaa fold; raw kept | normalized + raw text |
| Filtering | normalized records | language ID, 14 quality flags, disposition | clean / quarantined / excluded |
| Deduplication | clean candidates | exact (raw and normalized), near (Jaccard), reversed pairs | 14,455 clean records |
| Splitting | clean records | SHA-256 of document id; official splits honoured; leakage gate | train / validation / test |
| Governance gate | splits + licences | refuse unauthorized or held-out pairs | 1,034 authorized pairs |

## B. Model training

@@fig e2e-train | Model training flow. Amber marks the trainable LoRA adapter. **MEASURED** values from Round 06. | e2e-training.dot | 100%

@@tbl flow-train | Model training components.
| Component | Input | Processing | Output |
|---|---|---|---|
| Parallel dataset | 1,034 authorized pairs | expand to both directions; split | 1,820 train + 248 development examples |
| Tokenization | sentence pairs | NLLB SentencePiece; language tokens; labels padded -100 | `input_ids`, `attention_mask`, `labels` |
| NLLB-200 | pinned checkpoint | load and freeze all 615,073,792 base parameters | frozen model |
| LoRA adaptation | frozen model | attach r=8 adapters to `q_proj`, `v_proj` in 72 modules | 1,179,648 trainable parameters |
| Training | batches | cross-entropy, AdamW, warmup and linear decay, accumulation fix | checkpoints every 20 steps |
| Fine-tuned model | checkpoints | selection on development data only | `checkpoint-40` adapter |

## C. Translation (inference)

@@fig e2e-translate | Translation flow from user input to output. Amber marks the refusal point. **MEASURED structure** (`fidelqubee.inference`, `pipeline/07_app/fq.py`). | e2e-translation.dot | 92%

@@tbl flow-infer | Translation components. Each stage either passes a value on or refuses with a named error.
| Component | Input | Processing | Output |
|---|---|---|---|
| User input | text typed in the terminal | none | raw sentence |
| Language selection | command verb `amharic` or `oromo` | maps to source and target codes; never guesses; never defaults to English | direction, or `DirectionError` |
| Normalization | raw sentence | same profile as training | normalized sentence |
| Tokenization | normalized sentence | SentencePiece; prefix source token; refuse above 512 tokens | token ids, or refusal |
| Encoder | token ids | 12 layers of self-attention and FFN | 1,024-dim states per token |
| Decoder | encoder states | forced target token; masked self-attention; cross-attention | next-token probabilities |
| Beam search | probabilities | keep the 2 best hypotheses per step | best token sequence |
| Detokenization | token ids | strip language token, join pieces | translation output |

Measured cost on 4 CPU cores: 11.5 to 23.4 seconds per sentence depending on direction and
beam width; peak memory 5,043 MiB. The interface today is the command line (`fq amharic`,
`fq oromo`); the Gradio web interface is **PLANNED** (Chapter 16).

## D. Bidirectional translation

@@fig e2e-bidir | Both directions through one model. Only the forced first decoder token differs. **MEASURED** token ids. | e2e-bidirectional.dot | 80%

@@tbl flow-bidir | The two directions compared.
| Aspect | Amharic to Afaan Oromoo | Afaan Oromoo to Amharic |
|---|---|---|
| CLI command | `fq amharic` | `fq oromo` |
| Input script | Ethiopic Fidel | Latin Qubee |
| Source token | `amh_Ethi` (256009) | `gaz_Latn` (256135) |
| Forced target token | `gaz_Latn` (256135) | `amh_Ethi` (256009) |
| Normalizer applied | `AmharicNormalizer` | `OromoNormalizer` |
| Weights used | shared | shared |
| Baseline chrF++ (PARTIAL) | 29.89 | 22.73 |
