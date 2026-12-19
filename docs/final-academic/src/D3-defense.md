# Defense: prepared answers

Each answer is short, factual and leads with the number.

## On the result

**"Your model did not improve anything. Is this a failure?"**
The experiment produced a measurable answer: at 40 optimizer steps on 1,820 directional
examples, no difference is detectable at 40 test sentences per direction. That is the
expected outcome at this scale, and reporting it with its confidence intervals is the result.
The project also found and fixed a real defect in the training library along the way.

**"Why should we believe your baseline?"**
Because it agrees with published work. A zero-shot evaluation of the same model family on
this pair reports BLEU 1.31 to 4.53; we measure 3.19 and 4.42. We also measured what random
output scores, 16.39 and 5.67 chrF++, so the numbers can be read against a floor.

**"A 0.24 improvement is still an improvement."**
No. The 95% interval is [-0.3566, +0.9057] and p is 0.458. At 40 examples the paired
bootstrap cannot resolve anything below about half a point. Reporting 0.24 as an improvement
would be reporting noise.

**"Your development set showed improvement in both directions."**
It did, and on held-out test one of those reversed sign. Both differences are noise. The
registered rule forbade the test set from influencing selection, which is why we did not
claim a direction that does not exist.

## On the data

**"A thousand pairs is not a project."**
1,034 authorized pairs out of 14,455 cleaned records. The gap is not a collection failure; it
is 13,421 records whose training rights are unresolved, 11,251 of them on a single question
about two datasets whose terms are silent on model training. We built the method to hold at a
million pairs and we train on what we are permitted to train on.

**"Then just use the data. Everyone does."**
Then the result is not reportable and the artifact is not distributable. The gate that
refuses is the reason every number in this report has a provenance.

**"Why not scrape more?"**
We ran a discovery campaign over public sources and it yielded zero additional usable pairs.
Public mined data for this pair also contains wrong-language rows at the top of the score
distribution, so volume without verification makes the corpus worse.

## On the scale of the work

**"You present a million-scale programme and trained on 1,820 examples."**
Correct, and the report says so on its first page. One data stage is acquired, one is in
execution with its corpora on disk and its mining unrun, one is blocked on permissions and
four have not started. The pipeline, governance and evaluation are built to hold at two
million pairs and have been exercised at sixteen thousand.

**"Why no GPU?"**
None was available and none was purchased. Every training number here was measured on four
CPU cores. The step counts for each stage are exact; the hour estimates assume a 25 to 40
times faster GPU step, which we have never measured and label as an assumption.

## On method

**"Why chrF++ and not BLEU?"**
Both languages are morphologically rich. BLEU scores a correct stem with a wrong suffix as
entirely wrong. chrF++ degrades gracefully. We report both, with signatures, and note that
sacreBLEU's `CHRF` defaults `word_order` to 0, so a caller who does not set it reports chrF
while calling it chrF++.

**"Why LoRA instead of full fine-tuning?"**
8.6 GB of optimizer state against 16 MB, on a machine with no GPU; and with a thousand pairs,
updating 616 million parameters would overwrite pretrained knowledge rather than add to it.

**"How do you know the base model stayed frozen?"**
144 of 144 adapter tensors received a gradient, 0 base tensors did, and the base weights were
bit-identical after training.

**"How do you know your test set is clean?"**
A pipeline gate checks every split against 4,018 reserved sentences and fails the build. We
verified the gate by inserting a reserved sentence and confirming the failure.

**"Is FLORES-200 in the pretrained model's training data?"**
Almost certainly. It inflates both systems equally, so the paired difference stays
interpretable while the absolute values do not support a claim about unseen data. We say this
beside every FLORES score.

## On the application

**"Where is the web interface?"**
The directory is empty. Three reasons: the adapted model is not measurably better than the
baseline so there is nothing worth deploying, inference is 11 to 23 seconds per sentence on
this hardware, and the base checkpoint is CC-BY-NC-4.0. The design is specified in the report
and the demonstration runs in a terminal.

**"Why does the system refuse long input instead of truncating?"**
Because a silent truncation produces a fluent translation of half a sentence and nothing
downstream can detect it. We refuse above 512 tokens and name the reason.

## On engineering

**"What is the most interesting thing you found?"**
That Transformers 5.26 does not divide the training loss by the gradient accumulation steps
for this model family, so the effective learning rate is multiplied by the accumulation
factor. The logged loss scaled 1, 2.05, 4.29, 8.44 with the accumulation count where a
correct implementation gives 1.0 throughout. We found it because we had measured in advance
what the loss should be.

**"Your tests all pass. Do they test anything?"**
Two of them did not. Both tests for the loss-scaling fix called the helper directly, so
removing the call from the production path left them green. We found that by mutation testing
and replaced them with a test that asserts on the trainer the production path returns. We
report it because a suite that passes is not evidence until you have made it fail.

## The question to be ready for

**"If you had one more month, what would you do?"**
Resolve the licensing question on the 11,251 blocked pairs, because it unlocks more training
data than any technical work available, and recruit the two bilingual reviewers, because
without them neither the mined data nor any quality claim can be validated. Both are
correspondence, not code, and both gate everything else.
