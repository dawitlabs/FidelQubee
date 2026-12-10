# Slide Outline

Eighteen slides, roughly fifteen minutes. One idea per slide. Every number on a slide carries
its label.

**1. Title.** FidelQubee: Direct Bidirectional Neural Machine Translation Between Amharic and
Afaan Oromoo. Group 02.

**2. The problem.** Two large language communities, almost no translation between them, and
what exists goes through English.

**3. Why not English.** Errors compose: 0.8 by 0.8 is 0.64. Information dies at the pivot:
`laafaa` against `lafa`.

**4. The honest status.** Method built and measured; 1,034 authorized pairs; one 39-step
training run; result negative. **Put this slide fourth, not last.**

**5. The data reality.** OPUS: over a million Amharic-English against under thirty thousand
Amharic-Oromo. 14,455 cleaned, 1,034 authorized, 11,251 blocked on one licensing question.

**6. The pipeline.** Fifteen stages, fourteen quality flags, the leakage gate, the
authorization gate that refuses.

**7. Normalization.** What is unified, and what must never be touched: repeated letters in
Afaan Oromoo are phonemic.

**8. Tokenization.** SentencePiece, 256,206 pieces, 2.27 tokens per word, two failing
requirements, one mitigated.

**9. The model.** NLLB-200 distilled 600M, 12 and 12 layers, $d_{\text{model}}$ 1,024, 16
heads, 616,253,440 parameters.

**10. The architecture diagram.** Encoder, decoder, cross-attention, the forced language
token.

**11. LoRA.** Freeze 616M, train 1,179,648, 0.19%, 72 modules, $B$ starts at zero.

**12. Training.** Registered 339 steps against executed 39. Say the gap out loud.

**13. The library defect.** The accumulation chart, before and after. This is the slide to
spend time on.

**14. How we measure.** chrF++ primary, signatures published, floors measured at 16.39 and
5.67, paired bootstrap with a rule registered in advance.

**15. Baseline.** 29.89 and 22.73, PARTIAL, 40 of 1,012, with margins over floor of +13.51
and +17.06.

**16. The result.** +0.2429 and -0.0652 chrF++. Six intervals, six containing zero. No
improvement detected.

**17. Why that is the expected outcome.** 39 steps, 0.3516 epochs, 1,820 examples, one seed,
40 sentences.

**18. What is next.** Resolve the licensing question, recruit two reviewers, run the mining,
rent a GPU, measure seed variance, finish the evaluation.

## Slides not to make

- No slide claiming a million pairs. One stage is acquired.
- No slide showing the development-set improvement without the test-set reversal beside it.
- No architecture slide with numbers you have not read off the model yourself.
