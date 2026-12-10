# Study Guide: the Project in Plain English

This appendix is the short version of the companion study guide, for a reader who wants the
whole project in a few pages before the viva.

## What the project does, in one paragraph

It translates between Amharic and Afaan Oromoo directly, without going through English. It
starts from a large pretrained translation model that already knows 202 languages, and tries
to make it better at this one pair by training a very small number of extra parameters on
Amharic-Oromoo sentence pairs. The method is built to work at a million pairs. The data the
project is legally allowed to train on so far is 1,034 pairs.

## The five ideas you must be able to explain

**1. Direct, not pivot.** Translating Amharic to English to Afaan Oromoo loses information at
the English step, because English does not mark things both of these languages mark, such as
Afaan Oromoo's vowel-length distinctions or Amharic's politeness forms. Errors also compound:
two legs at 0.8 adequacy give 0.64.

**2. Subword tokenization.** Both languages build long words out of parts. Splitting into
word pieces means a rare word is still made of pieces the model has seen. Measured here at
2.27 pieces per Amharic word.

**3. The Transformer, and attention.** The model reads the whole source sentence at once and
learns, for each output position, which source positions matter. That is attention. There is
no assumption that word order matches, which is why it suits a pair whose word order differs.

**4. LoRA.** Instead of changing 616 million parameters, freeze them all and train two small
matrices whose product is added to the frozen weights: 1.18 million parameters, 0.19%. Cheap
enough to train on a laptop; the base model is untouched and provably so.

**5. Measuring honestly.** A score means nothing without knowing what a bad system scores.
Random pairing scores 16.39 chrF++ into Afaan Oromoo and 5.67 into Amharic. Any claim of
improvement needs a confidence interval that excludes zero. This project's six intervals all
contain zero, and it says so.

## The result, stated plainly

The pretrained model, untouched, gets chrF++ 29.89 and 22.73 in the two directions. After
adaptation it gets 30.14 and 22.66. The differences are +0.24 and -0.07, and the statistics
say both are indistinguishable from zero. The adaptation did not help, and the reason is not
mysterious: it trained for 39 steps on 1,820 examples, which is about a third of one pass
over a very small dataset.

## The three things that went wrong, and what they taught

**The language ids were wrong.** The project trained with the ids for North Levantine Arabic
and Odia instead of Amharic and Afaan Oromoo. Nothing crashed. The fix is to read the ids out
of the tokenizer and assert them, rather than write numbers in source.

**The training loss was multiplied by four.** A library bug meant the loss was not divided by
the gradient accumulation steps, which also multiplied the effective learning rate. It was
caught because the project had measured beforehand what the loss should be.

**Two test gates were catching nothing.** They looked healthy and passed. They were found by
deliberately breaking the code they were supposed to protect and seeing them stay green.

## The honest summary

The method is built, measured and reproducible. The data is 1,034 authorized pairs out of
14,455 cleaned records, because most of the corpus has unresolved training rights. There is
no GPU. There are no human reviewers. The web application does not exist. Everything in the
report that is finished says so, and everything that is not says that too.
