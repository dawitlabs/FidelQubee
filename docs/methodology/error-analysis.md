# Error analysis

The error inventory, and the three different kinds of evidence behind its rows.

## Three evidence classes, never merged

| Class | Produced by | What it licenses |
|---|---|---|
| **Mechanically verified** | a program, over strings | a definite claim |
| **Automatically flagged candidate** | a heuristic | a hypothesis to review |
| **Human-confirmed linguistic error** | a bilingual reviewer | a claim about meaning |

The third class is **empty**. The project has no bilingual reviewers, 0 of 360
prepared worksheet rows are complete, and no row of any table in this project
reports a human-confirmed error. That blocker is open and is not worked around.

No output of the model is called correct anywhere. Mechanical cleanliness is not
adequacy: a translation can pass every check below and be wrong in every word.

## The inventory

| Category | Evidence class | How it is detected |
|---|---|---|
| Wrong-language generation | mechanical | share of output letters in the expected script below 0.5 |
| Source copying | mechanical | output equals source after stripping |
| Empty translation | mechanical | output is blank |
| Adjacent-token repetition | mechanical | four or more identical adjacent tokens |
| Phrase cycling | mechanical | an n-gram (n in 2..6) repeated back to back three or more times |
| Numeral alteration | mechanical | digit sequences in output differ from source |
| Truncation | mechanical | source reached `MAX_INPUT_TOKENS` |
| Premature termination | flagged candidate | output much shorter than the reference |
| Named entity alteration | flagged candidate | a capitalized source token absent from output |
| Omission | flagged candidate | large negative length ratio against the reference |
| Addition | flagged candidate | large positive length ratio against the reference |
| Negation change | flagged candidate | negation marker present on one side only |
| Morphological error | needs a human | — |
| Agreement error | needs a human | — |
| Dialect difference | needs a human | — |

The last three have no automatic detector and no entry in any result table. They
are listed so the inventory is honest about its own coverage rather than
appearing complete.

**Dialect differences are not errors.** `gaz_Latn` is West Central Oromo, one of
several varieties. A reviewer marking an output as a different dialect's form is
recording variation, and it is tallied separately from error categories.

## The script-share threshold

Half the output's letters, not all of them. A correct Amharic translation
legitimately carries Latin proper names and acronyms (`WHO`, `Dawit`), and a
correct Afaan Oromoo translation can carry an Amharic quotation. Below half, the
model has answered in the wrong language.

## Why phrase cycling has its own row

Adjacent-token repetition is the easy case and not the one this checkpoint
produces. Asked for `ሰላም ነህ?` at beam 4, it returned:

```
Nagaa kan qabdu si'a ta'u, nagaa kan qabdu si'a ta'u, nagaa kan qabdu si'a
ta'u, nagaa kan qabdu si'a ta
```

Command: see `docs/rounds/ROUND_05_EVIDENCE.md`, forced BOS 256135.

The longest run of identical *adjacent* tokens in that string is 1. A check
looking only at neighbours calls it clean. The five-token phrase repeats three
times, which is what `_worst_cycle` counts, and what a decoder stuck in a loop
actually does.

Two consecutive repeats are allowed: real text has parallelism and lists. Three
or more in one sentence is the decoder looping.

## Blinded bilingual review worksheets

The reviewer protocol, recruitment requirements and inter-annotator agreement
plan live in [human-evaluation.md](human-evaluation.md). What follows is only
what the worksheets a Round 05 run produces actually contain.

Worksheets present source and candidate without revealing which system produced
the candidate, and interleave the `reference` control so a reviewer's
calibration can be checked against sentences whose correct rating is known.

Each row asks for:

- adequacy, 1 to 5
- fluency, 1 to 5
- an error category from the inventory above, or none
- free-text notes

The reviewer never sees the configuration label, the metric score, or whether the
candidate came from the model, the `shuffled_reference` control or the reference
itself.

**None have been completed.** The worksheets are infrastructure; the claim they
would support does not exist yet and is not asserted in the interim.

## Observations from the first real outputs

From `artifacts/round05/smoke-translations.json`, 36 probes against the
unmodified checkpoint. **Everything in this section is a mechanical finding or a
flagged candidate.** Nothing below is a human-confirmed linguistic error,
because there is no reviewer.

### The detector that fired, and why it was the detector's fault

**35 of 36 probes are mechanically clean.** The one that is not:

| | |
|---|---|
| Probe | `long_sentence:15`, `amh_Ethi->gaz_Latn` |
| Source | `በኢትዮጵያ ውስጥ የሚነገሩ ቋንቋዎች ብዛት ከሰማንያ በላይ ሲሆን፣ …` |
| Output | `Itoophiyaatti afaanwwan 80 ol ta'an kan dubbataman yoo ta'u, …` |
| Fired | `numerals_preserved: false` |

The source writes eighty as the word `ከሰማንያ`; the output writes it as the digits
`80`. The digit sequences differ, so the check fired, and **the translation of
that numeral is correct.**

The check is sound as specified and its name was not. It was renamed
`digit_sequence_changed`, and its finding now carries the caveat in its own
`detail` field, because a category called `numeral_alteration` makes a tally of
these read as an error count. `tests/test_error_detectors.py` pins this exact
case so the caveat cannot be dropped later.

This is the general shape of the risk in automatic detection: a check that
measures a proxy will fire on correct output whenever the proxy and the property
come apart, and the tally is where that gets lost.

### Hudhaa is written two ways in the model's own output

Counting apostrophe-like codepoints across every Afaan Oromoo side:

| codepoint | name | occurrences |
|---|---|---|
| U+0027 | APOSTROPHE | **15** |
| U+02BC | MODIFIER LETTER APOSTROPHE | **1** |

The checkpoint is not internally consistent about how it writes the glottal
stop. `ba'eera` and `har'aa` use ASCII; `deebiʼan` uses U+02BC. Both render
similarly and compare unequal.

**This is a mechanical finding with a direct consequence for evaluation.** chrF++
operates on characters, so a hypothesis writing `deebiʼan` against a reference
writing `deebi'an` loses character n-gram credit for a difference no reader would
call an error.

`OromoNormalizer` already handles it, and this was checked rather than assumed:

```python
>>> OromoNormalizer().normalize("deebiʼan").text   # U+02BC
"deebi'an"
>>> OromoNormalizer().normalize("ba’eera").text    # U+2019
"ba'eera"
```

All three forms (U+0027, U+02BC, U+2019) fold to ASCII U+0027, and the doubled
vowel in `deebi` survives, as the project's hard rule on phonemic length
requires.

The consequence that remains open is for *scoring*, not for normalization: the
benchmark references are scored **unmodified**, so whichever convention
FLORES-200 uses is the one a hypothesis has to match.

**That convention was then measured, and it disagrees with the model's.** Over
all 2,009 benchmark rows' `raw_om` side:

| codepoint | name | occurrences in the benchmark | in the model's output |
|---|---|---|---|
| U+2019 | RIGHT SINGLE QUOTATION MARK | **2,113** | 0 |
| U+0027 | APOSTROPHE | 67 | **15** |
| U+2018 | LEFT SINGLE QUOTATION MARK | 19 | 0 |

**1,262 of 2,009 rows (62.8%) contain a hudhaa**, and the benchmark writes it as
U+2019 in 96.1% of its occurrences while the checkpoint writes ASCII U+0027 in 15
of 16 of its own. The two conventions disagree on the majority of the split.

chrF++ compares character n-grams, so every one of those is a mismatched
character inside a word that is otherwise right, and each one also breaks the
n-grams spanning it. That is a downward bias on `amh_Ethi->gaz_Latn` chrF++ with
nothing to do with translation quality.

**Then it was measured, and it is small.** On the 40-sentence scored devtest
subset, unifying apostrophe-like codepoints on both sides moves chrF++ by
**+0.6338** for `amh_Ethi->gaz_Latn` and by **exactly 0.0** for
`gaz_Latn->amh_Ethi`, which has no equivalent codepoint. This is despite the
mismatch touching **33 of 40 hypotheses** and **27 of 40 references**.

The reason the two facts sit together is char_order 6: a sentence contributes
hundreds of character n-grams, and one differing character spoils at most six of
each order that contain it. With roughly two hudhaa per affected sentence the
proportional cost is well under a point.

So the honest statement is **real, widespread and small** -- which is a more
useful result than the worry it replaced, because it is bounded. Half a chrF++
point is not where a 29.6 against a 16.4 floor comes from.

**The model is inconsistent with itself, and the benchmark is not.** Across the
40 hypotheses the checkpoint wrote ASCII **78** times and U+02BC **17** times;
the matching references wrote U+2019 **40** times and ASCII 4. So the benchmark
is 91% consistent on one codepoint and the model mixes two in a roughly 5:1
ratio. An earlier reading of 16 smoke-test outputs suggested the model used
ASCII almost exclusively; over a larger sample it clearly does not, and the
claim "the model writes ASCII" was too strong. Round 04 independently
measured U+2019 occurring 1,214 times across the raw Afaan Oromoo sides of this
project's own training corpus, re-verified in Round 05. So U+2019 is the
convention in the training corpus *and* in the reserved benchmark, while the
checkpoint writes ASCII. Two independent datasets agreeing against the model is
a different situation from one benchmark having an idiosyncrasy, and it means a
Round 06 fine-tune on this corpus would likely move the model's own output
toward U+2019 as a side effect -- which would raise chrF++ for a reason that is
orthographic rather than semantic. That confound has to be separated before any
fine-tuning gain is reported, by scoring the before and after models with
apostrophes unified as well as as-is.

The response is to measure the size of the bias and report both numbers, not to
quietly fix the references:

- **The headline score stays the unmodified one.** Editing a reserved benchmark's
  references to suit a model's habits is how a benchmark stops meaning anything.
- Alongside it, the same hypotheses and references are scored a second time with
  apostrophe-like codepoints unified, and the gap between the two is reported as
  the orthographic component. See `orthographic_sensitivity` in
  `artifacts/round05/baseline-scores.json`.

A reader can then tell how much of a low chrF++ is the model not translating and
how much is one codepoint.

Not asserted: which form is correct. That is an orthographic question for a
reviewer, and the project's position is only that the two must not be scored as
different letters.

### Flagged candidates, stated as hypotheses

Each of these is a suspicion from comparing strings. None is confirmed.

**A tens morpheme appears to be lost in `gaz_Latn->amh_Ethi`.** The source
`saddeetamaa ol` (eighty-plus) was rendered `ከስምንት በላይ` (eight-plus). The same
model, on the mirrored probe in the other direction, produced `80 ol` correctly.
The reason this is listed as a candidate rather than a confirmed error is that
the judgement rests on reading `saddeetamaa` as eighty rather than eight, which
is a claim about Afaan Oromoo morphology; the arithmetic, if that reading holds,
is not in doubt.

**A content word appears to be substituted.** `Har'a gabaan ba'e` was rendered
`በዛሬው ጊዜ ሪፖርት ተደርጓል`, which contains `ሪፖርት` (report). The same session
translated `Gabaasni WHO har'a ba'e` with a correct rendering of *report*, so the
candidate hypothesis is a confusion between `gabaa` and `gabaasa`. Whether that
is what happened needs a speaker.

**Gender agreement differs between the two directions on the same content.**
`Ijoollee sadii qaba` was rendered with `አሏት`, and the mirrored Amharic source
`ሦስት ልጆች አሉት።` was rendered from. The forms differ in which subject gender they
mark. This is the `agreement_error` category, which has no detector and is
reported as **unmeasured, not zero**.

### What the clean rate does not say

35 of 36 mechanically clean means: non-empty, in the target script, not a copy
of the source, no adjacent token repeated four times, no phrase cycling, not
truncated. It does **not** mean 35 correct translations, and the inventory
payload says so in a field rather than in a footnote.

The reason that distinction is load-bearing rather than pedantic is in this
round's own history: the checkpoint's output for `ሰላም ነህ?` at beam 4 is
`Nagaa kan qabdu si'a ta'u,` repeated three times, which has a longest adjacent
repetition run of **1**. A reasonable-looking repetition check would have passed
it. Phrase cycling got its own detector because of that output, and the test
suite pins that exact string.

## Two detectors were built, run, measured and withdrawn

The inventory ran on 40 real `gaz_Latn->amh_Ethi` devtest predictions. Two of the
five flagged-candidate detectors turned out to be invalid for this language pair,
and both were withdrawn to `needs_a_human` rather than reported with a caveat.

### `named_entity_alteration` — fired on 40 of 40

The check asked whether a capitalized source token appears in the output. **Both
directions of this project are cross-script**, so a correct translation
*transliterates* a name rather than copying it: `Dawit` becomes `ዳዊት`. The check
is therefore false for every correct translation, and it fired on **40 of 40**
predictions. A detector with a 100% firing rate carries no information.

Two independent defects, either fatal on its own:

1. The regex `\b[A-Z][a-z]{2,}\b` matched **sentence-initial capitals** as if
   they were proper names, which is most sentences.
2. **Verbatim presence is the wrong test across scripts**, as above.

Acronyms do not rescue it. The checkpoint rendered `WHO` verbatim into Oromo but
expanded it to `የዓለም ጤና ድርጅት` in Amharic, so neither preservation nor expansion
is the expected behaviour and neither can be asserted.

Deciding whether a name was altered requires transliteration judgement, which
requires a reader of both scripts.

### `negation_change` — 12 of 40 flagged, 3 of 3 inspected were false positives

The check compared a short negation-marker list on each side. It flagged 12 of
40. Spot-checking three, **all three were false positives in which the Amharic
output does negate**, using a prefix the list does not contain:

| the model's output | construction | in the marker list |
|---|---|---|
| `እንዳይጨምር` | negative purpose | no |
| `ካልቻልክ` | negative conditional | no |
| `እንዳላስተዋሉ` | negative complement | no |

Amharic negation is prefixal and fuses with tense, mood and subordination, so
the surface forms multiply well beyond any short list. Note that `እንዳላስተዋሉ`
contains `ዳላ`, not the `አላ` in the list — the two look alike and are different
characters, which is the kind of near-miss a marker list invites.

**Extending the list is not the fix.** Whether negation survived a translation is
a judgement about the target sentence, and the list approach will keep producing
confident false positives at an unknown rate. The category is reported as
unmeasured.

`has_negation` is retained and tested, with the three missed forms pinned as test
cases, because deleting it would lose the record of why marker matching cannot
carry this finding.

### What this leaves

| class | categories |
|---|---|
| **mechanical** | `wrong_language`, `source_copy`, `empty_translation`, `adjacent_repetition`, `phrase_cycling`, `digit_sequence_changed`, `truncated_input` |
| **flagged candidate** | `premature_termination`, `omission`, `addition` |
| **needs a human** | `morphological_error`, `agreement_error`, `dialect_difference`, `named_entity_alteration`, `negation_change` |

Five of twelve categories now have no automatic detector. That is a worse-looking
inventory and a more honest one: the alternative was a table in which two columns
counted artifacts of their own detectors, and a reader had no way to tell which
two.

**The general lesson, recorded because it will recur:** a detector's firing rate
is the first thing to look at, not the last. 100% and 0% are both signals that
the detector is measuring itself rather than the data, and neither is visible
from reading the detector's code — only from running it on real output and
reading what it flagged.

## The three surviving flagged detectors did not fire, and that is a result

`premature_termination`, `omission` and `addition` are length-ratio checks:
they fire below 0.5 or above 2.0 times the reference's character length. On the
40 `gaz_Latn->amh_Ethi` predictions, **none fired**, and the reason is
measurable rather than a detector failure:

| | |
|---|---|
| Length ratio, minimum | **0.50** |
| Length ratio, median | **0.95** |
| Length ratio, maximum | **1.42** |
| Outside the 0.5-2.0 band | **0 of 40** |

A median of 0.95 means the model's Amharic output is almost exactly as long as
the reference. That is a real positive signal: the decoder is neither truncating
nor padding, and a system that had collapsed to short generic output or to
runaway repetition would show here first.

It is worth separating this from the withdrawn detectors above. These three
produced no findings because **the data has no findings for them to produce**,
which is verifiable from the ratios. The withdrawn two produced findings that
were artifacts of their own construction. A table showing "0" in both cases
would have hidden that difference entirely, which is why the evidence classes
are reported rather than just the counts.

One boundary note: the minimum ratio is exactly 0.50 and the check is a strict
`< 0.5`, so that example did not fire. It is one character of reference length
away from being flagged, and nothing turns on it either way — recorded so a later
reader who recomputes and gets 1 flag knows why.

## The forward direction's findings, on 40 devtest predictions

`amh_Ethi->gaz_Latn`: **37 of 40 mechanically clean**, with three findings on two
examples.

### One genuine decoder runaway (2.5% of 40)

| | |
|---|---|
| Source | `የቪዲዮ ቀረፃ በጥቂት ሚሊ ሰከንዶች የሚቆይ ጥቃቅን መግለጫዎችን፣ የፊት እንቅስቃሴዎችን ለመተርጎም ወደ አስፈላጊ ግኝቶች መርተዋል።` |
| Output | `Viidiyoo fiidiyoo miiliyoonaan lakkaa'amutti fayyadamuudhaan, miidiyoofi miidiyoo miiliyoonaan lakkaa'amutti fayyadamuudhaan, miidiyoofi miidiyoo miiliyoonaan l…` |
| `phrase_cycling` | **3x** back to back: `miiliyoonaan lakkaa'amutti fayyadamuudhaan, miidiyoofi miidiyoo` |
| `addition` | output is **3.64x** the reference's length |

This is the failure mode the cycle detector was written for, now caught on real
benchmark data rather than on a hand-made probe. It ran to the token limit.

**Two independent detectors caught the same example**, which is the useful part:
`phrase_cycling` (mechanical, on the repeated n-gram) and `addition` (flagged,
on length ratio). Neither was tuned against the other, and a length-ratio check
alone would not have said *why*.

At beam 2 the rate is 1 in 40. That is a measured runaway rate on this subset,
not an estimate for the split.

### The digit check: one real catch, one expected false positive

Both are mechanical findings about digit characters. What they *mean* differs,
and the difference needs a reader.

**A real discrepancy.** Source `ከተነሳ 3 ደቂቃዎች አካባቢ` against output
`Sa'aatii sadii booda`. The digit `3` became the word `sadii`, which is the
rendering the caveat predicts and is not itself an error. **But the unit appears
to have changed as well** — Amharic `ደቂቃ` is a minute and Oromo `sa'aatii` is an
hour — so the output looks like *three hours* where the source says *three
minutes*.

**This is labelled a hypothesis, not a verified error.** The mechanical part
(the digit sequence changed) is verified by a program. The unit reading rests on
my own understanding of two words in languages I do not speak, and it belongs in
the blinded worksheet for a reviewer rather than in a results table. It is
recorded here because it is the single most consequential-looking candidate the
inventory produced, and a number error in a translated instruction is the kind of
thing that matters outside a BLEU score.

**An expected false positive.** Source `በአስራ ሁለት በመክፈል … 3:2` against output
`… 3:2 … 12`. The spelled-out `አስራ ሁለት` (twelve) was rendered as the digit `12`,
so the digit sets differ and the translation of that numeral is right. Exactly
the smoke-test case, now reproduced on benchmark data.

So the check behaved as documented: **2 fired, 1 points at something real, 1 is
the known false-positive pattern, and the finding's own `detail` field says which
is possible.** A category named `numeral_alteration` would have reported "2
numeral errors".
