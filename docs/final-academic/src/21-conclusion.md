# Conclusion

## What was built

FidelQubee is a direct bidirectional Amharic-Afaan Oromoo translation programme with a
complete, measured and reproducible method: a fifteen-stage corpus pipeline with fourteen
quality flags and recorded dispositions; a twenty-requirement linguistic specification for
Fidel and Qubee with property tests that enforce it; a governance model in which training
rights are resolved per source and per purpose and an assertion gate refuses unauthorized
text; a twelve-candidate tokenizer study; a four-architecture model comparison; an evaluation
harness with published signatures, measured floors, paired bootstrap and approximate
randomization; a command-line application and inference library with explicit direction
control and named refusals; and a test suite of 894 test functions with mutation-verified
gates.

## What was measured

The frozen pretrained model translates this pair at chrF++ 29.89 into Afaan Oromoo and 22.73
into Amharic on held-out FLORES-200 devtest, against random-pairing floors of 16.39 and 5.67,
on 40 of 1,012 rows. A LoRA adaptation of 1,179,648 parameters, 0.19% of the model, trained
for 40 optimizer steps on 1,820 directional examples, changed those scores by +0.2429 and
-0.0652 chrF++. All six paired confidence intervals contain zero, with p from 0.448 to 0.826.

**The result is negative and the project reports it as the result it is.**

## What was found along the way

The round's substantive technical contribution is not the model. Transformers 5.26 does not
divide the training loss by the gradient accumulation steps for this model family, because
`model_accepts_loss_kwargs` is set from the presence of `**kwargs` in the model's forward
signature alone. The factor lands on the gradient as well as the log, so the effective
learning rate is multiplied by the accumulation factor. It was found because the project had
measured what the loss should be before training began, fixed in both entry points, and
closed with a gate that was itself proven by mutation after the first version of that gate
was found to be blind.

Three other findings are worth carrying forward. The alignment scorer this project built
cannot detect a flipped negation: held-out AUC 0.487, below chance, which means mined data
cannot be accepted on score alone at any threshold. Two of the three highest-scoring rows in
the public mined corpus for this pair are not in the right language, so margin filtering does
not fix contamination. And beam 2 beats beam 4 in both directions, which is not what a
default configuration would have chosen.

## What the project does not claim

No trained model of this project is fit for use. No score here is a human evaluation. No GPU
training has happened. The web application does not exist. Ninety-six percent of the
benchmark remains unevaluated.

## The honest state of the million-scale programme

One data stage is acquired. One is in execution, with its input corpora on disk and its
mining unrun. One is blocked on a permission question. Four have not started. The pipeline,
the governance, the tokenizer analysis, the training configuration and the evaluation harness
are built to hold at two million pairs and have been exercised at sixteen thousand.

The gap between those two sentences is the project, and it is stated in both directions
throughout this report: the method is real and measured; the data it has been allowed to
train on is 1,034 pairs.

## What comes next, in order

1. **Resolve the permission question** on the 11,251 blocked pairs. It unblocks more training
   data than any technical work available.
2. **Recruit two bilingual reviewers.** Human validation gates both the mined data of
   Chapter 7 and every quality claim in Chapter 16.
3. **Run the pivot mining.** The corpora are acquired; the join, the scoring and the pipeline
   pass are specified.
4. **Rent a GPU and run the registered three-epoch experiment**, then the full 1,012-row
   devtest, which removes the PARTIAL label from every score in this report.
5. **Measure seed variance** before reporting any difference of a point or two.
6. **Build the web application**, after deciding the licensing question that gates its
   publication.

## A closing note on method

The most useful thing this project produced is not a model and not a corpus. It is a set of
measurements that are checkable, including the ones that say the work did not succeed: a
negative result with intervals, a discovery campaign that yielded zero pairs, a vocabulary
that could not be trained, a scorer that is blind to negation, and two test gates that were
catching nothing. Each of those was easier to hide than to report, and each of them is the
reason the next stage of this programme can be planned on evidence rather than on hope.
