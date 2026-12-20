# Challenges, Limitations and Future Work

## Challenges and limitations

**Limited authorized parallel data.** 13,421 of 14,455 clean records cannot be trained on;
the model trained on 1,820 directional examples from 910 pairs. This, not engineering, bounds
the result.

**Licensing restrictions.** The AAU corpus (11,251 clean pairs) has no licence that addresses
training. The base model is CC-BY-NC-4.0, so any derived model may not be distributed
commercially, and public deployment of the adapter is refused until this is resolved.

**Language-specific challenges.** Three rare Ethiopic syllables are lost by the NLLB
tokenizer (no byte fallback). Afaan Oromoo dialect coverage of `gaz_Latn` is unverified.
The alignment scorer cannot detect negation (held-out AUC 0.4870), and automatic metrics
cannot see meaning changes such as a dropped imperative, observed once by a machine and
recorded as a hypothesis.

**Hardware limitations.** Four CPU cores, no GPU, 15.5 GiB RAM and a 705 KiB/s line. Full
fine-tuning, the 1.3B model, mBART-50 and a full devtest evaluation (26.08 hours) were all
out of reach.

**Training limitations.** One 40-step pilot (0.3516 epochs), one seed. The registered 342-step
experiment did not run. A defect in Transformers 5.26 inflated the loss by the accumulation
factor until the project fixed it.

**Evaluation limitations.** 40 of 1,012 devtest sentences; differences below about 0.5
chrF++ unresolvable; FLORES-200 likely seen by NLLB in pretraining; training and test domains
differ (92.51% religious training, 79.09% public-health test in the project's own split).

**Native-speaker validation.** 0 of 2 bilingual reviewers recruited. Blinded worksheets (40
rows per direction, separate key, randomized order) are prepared and empty. No human has
judged any output, and mined data cannot be trusted without a human sample check.

**Web application.** The Gradio interface is specified (two panes, explicit direction
buttons, 512-token limit, visible model metadata, a queue for 11 to 23 s latency) but not
built; `app/` is empty. The live demonstration runs in the terminal (`fq amharic`,
`fq oromo`).

## Status of all activities

@@tbl activity-status | Activities by status. *Completed* means executed and measured; *investigated* means studied with measurements but not adopted; *planned* means specified with preconditions; *future* means not yet specified in detail.
| Activity | Completed | Investigated | Planned | Future |
|---|:---:|:---:|:---:|:---:|
| Linguistic specification, normalizers, property tests | x | | | |
| 15-stage pipeline, 16K stage (14,455 clean, 1,034 authorized) | x | | | |
| Tokenizer study (12 candidates) | x | | | |
| Model comparison (4 architectures) | x | | | |
| Baseline B0 (40 rows) and LoRA pilot B1 with paired tests | x | | | |
| CLI translator and inference library | x | | | |
| TensorBoard training logs (40 steps) | x | | | |
| Custom BPE / Unigram vocabularies | | x | | |
| NLLB mined bitext (109,805 pairs) | | x | | |
| Afaan Oromoo web discovery (31,948 URLs, 0 pairs) | | x | | |
| IBM Model 1 alignment scorer, 8 negative controls | | x | | |
| Permission request for the AAU corpus (stage S2, 50K) | | | x | |
| Pivot mining from MT560 English-Amharic and English-Oromo files (S3) | | | x | |
| Full three-epoch training on rented GPU | | | x | |
| Full 1,012-row devtest evaluation, several seeds | | | x | |
| Gradio web interface | | | x | |
| Native-speaker review of outputs and mined samples | | | x | |
| Back-translation from monolingual Afaan Oromoo (S5) | | | | x |
| Vocabulary extension; mBART-50 and 1.3B comparisons | | | | x |
| Document alignment of news sites; scale to 1M to 2M pairs | | | | x |

## Future work in priority order

1. **Resolve rights** for the 11,251 AAU pairs (a letter, not code; about elevenfold data).
2. **Recruit two bilingual reviewers** for outputs, dialect coverage and mined samples.
3. **Run the registered experiment on a GPU** with the full devtest and several seeds.
4. **Mine direct pairs** from the acquired MT560 files, with language ID and human sampling.
5. **Build the Gradio interface** once the deployed model's licensing is settled.

## Conclusion

FidelQubee delivers a complete, reproducible pipeline for direct bidirectional
Amharic-Afaan Oromoo translation: safe normalization for Fidel and Qubee, a leak-proof and
rights-aware corpus, a measured choice of tokenizer and model, LoRA adaptation, and a
statistically sound evaluation. Its first adaptation produced no measurable change, and this
document reports that as measured. The project's main findings are that usage rights, not
data volume, bound this language pair, and that measuring the baseline first exposed a
training-library defect that would otherwise have gone unnoticed.
