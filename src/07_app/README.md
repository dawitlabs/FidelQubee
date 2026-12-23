# 07 · App

Use the model: translate Amharic ↔ Afaan Oromoo in the terminal or the browser.

| Script | What it does |
|---|---|
| [fq.py](fq.py) | The command-line tool: translate, chat, benchmark, score, and run `train` and `compare` from stages 04 and 05 |
| [translate_web.py](translate_web.py) | A browser page on this machine only, through the trained LoRA adapter when it is present |

The Makefile wraps both:

```bash
make am T="ሰላም ለሁላችሁ"      # Amharic -> Afaan Oromoo
make om T="Akkam jirtu?"      # Afaan Oromoo -> Amharic
make chat                     # load the model once, then type sentences (/am, /om, /quit)
make web                      # http://127.0.0.1:7860
```

Without `make`, from the repository root:

```bash
python src/07_app/fq.py chat --beams 2
python src/07_app/fq.py amharic "ሰላም ለሁላችሁ"
```

The browser page needs Gradio (`pip install "gradio>=6.33.0"`, or the `app` extra):

```bash
python src/07_app/translate_web.py            # then open http://127.0.0.1:7860
```

## What the page shows

Under each translation, **How it was translated** walks through the four steps each
sentence went through, with the values the model actually used. Each step is a card with a
**How this step works** dropdown that explains it with the same numbers:

| Step | What you see |
|---|---|
| 1 Input | The text as typed |
| 2 Normalize | The text the model was given, which rules changed it and how often, and what is never changed (vowel length and doubled letters in Afaan Oromoo; homophone letters in Amharic) |
| 3 Tokenize | Every token with its id: the source language code, the subwords (▁ marks a word start) and the end token |
| 4 Translate | The generated tokens, starting from `</s>` and the forced target language code, the search used and the time |

Spelling matters at steps 2 and 3: `waa'ee` and `wayee` become different tokens, and
normalization deliberately leaves vowel length and doubling alone, so an informal
spelling can change the translation.

## Faster and closer to the meaning

The page and the `amharic`, `oromo` and `chat` commands translate with six settings
that `benchmark` and `score` never use, so every reported score is still the published
checkpoint's under its registered decoding:

| Setting | What it does |
|---|---|
| One sentence at a time | A line is cut where a sentence certainly ends: at ። or ፡፡ in Amharic, and at `.`, `?` or `!` before a capital letter in Afaan Oromoo, but not after `Dr.`, `Obb.`, `A.L.A.` or a list number. The sentences go through in one batch and are joined again, so the output keeps your lines. |
| No repeated 4-grams | The model never writes the same four tokens twice in one sentence. NLLB sometimes falls into a loop, writing one word until it runs out of room. |
| ፡፡ read as ። | The `punctuated` preparation reads ፡፡ as the full stop it stands for, and ፡ between digits as a time's colon (9፡30 is 9:30). `conservative` turns both into spaces. |
| 8-bit weights | After loading, the decoder and the output projection keep their weights as 8-bit integers. Generating a word on a CPU is spent reading weights from memory, and these are a quarter of the bytes. The encoder, which runs once per sentence, stays 32-bit. |
| Length limit | A translation stops at twice its input's tokens plus 16, instead of always at 200. |
| Warm-up | One short sentence is translated each way before the page opens, so yours is not the first. |

Measured on FLORES-200 dev, chrF++ against the reference, with paired 95% intervals:

| Change | Amharic to Afaan Oromoo | Afaan Oromoo to Amharic |
|---|---|---|
| One sentence at a time, on the 107 and 98 lines that hold more than one | **+2.78** (1.56 to 3.94) | **+1.78** (0.53 to 3.13) |
| No repeated 4-grams, 100 sentences | **+1.06** (0.17 to 2.21) | +0.13 (−0.27 to 0.55) |
| ፡፡ read as ።, the 54 lines with ፡ | +0.89 (−0.76 to 2.32); 36 sentences better, 17 worse | not applicable |
| 8-bit weights alone, 100 sentences | −0.66 (−2.04 to 0.69) | +0.01 (−0.65 to 0.64) |
| **All of them against the page before**, 100 sentences | **31.56 against 31.25** (−0.59 to 1.25) | **21.79 against 21.80** (−0.75 to 0.76) |

On ordinary single sentences the new translator is as accurate as the old one; on lines
with several sentences it is clearly better. The 8-bit weights on their own cost a little,
within noise, and the repetition block more than makes it up. The length limit changed
nothing a reference needs: no FLORES-200 reference, in 4,036 pairs, is longer than 1.98
times its source, and the three of 200 outputs that ran past the limit were loops.

Time per sentence, one sentence at a time as the page translates, median of the same 8 dev
sentences each way with the old and new settings taking turns:

| Settings | Amharic to Afaan Oromoo | Afaan Oromoo to Amharic |
|---|---:|---:|
| Before: 32-bit, 4 threads | 9.6 s | 7.2 s |
| Now: 8-bit, 2 threads (one per core, the default) | 1.7 s | 1.7 s |

One Afaan Oromoo sentence looped before and took 63 s; it now takes 2.9 s. The first
translation after loading took 2.3 s and the next 0.7 s, which is what the warm-up hides.
These were measured on a 2-core, 4-thread i5-7300U laptop that was running other work at
the same time, so expect the same ratios, not the same seconds. `--full-precision` keeps
the 32-bit weights; `make web THREADS=4` sets the thread count.

## Speaking instead of typing

The input pane has two tabs: **⌨️ Type** and **🎤 Speak**. On Speak, record one or two
sentences with the microphone (or upload a recording) and stop: the page shows what it
heard, puts it in the Type box and translates it. Download the recognizer once
(about 3.9 GB):

```bash
make download-speech
```

It is Meta's MMS-1B-all with an `amh` adapter, which writes Ethiopic script, and an
`orm` adapter, which writes Qubee in lower case without punctuation. Recordings shorter
than 0.4 seconds, longer than 30 seconds, or silent are refused with a reason.

Before the recognizer listens, the recording is cleaned for a laptop microphone: sound
above 7.6 kHz is filtered out before it is thinned to 16 kHz, the steady hiss is
measured in the pauses and subtracted, and the silence around the words is cut to a
quarter second. The recognizer may write only the language's own script. It also scores
how sure it is, from 0 to 1:

| Score | What the page does |
|---|---|
| 0.5 or more | Translates what was heard. Clear sentences score about 0.9. |
| 0.3 to 0.5 | Puts the words in the **Type** tab and opens it, to be checked and corrected before pressing Translate. One short word on a laptop microphone often lands here, nearly right. |
| below 0.3 | Shows "not clear" in a pop-up and translates nothing. |

Gradio keeps each recording as a temporary file; the page deletes it five minutes
later, and all of them when it restarts. Read what was heard before trusting the translation:
measured on six sentences spoken by the MMS voices, the three Oromo ones came back
almost exactly, while the two longer Amharic ones lost or merged words.

## Listening to a translation

The **🔊 Listen to the translation** button reads the output aloud with Meta's MMS
voices, offline, one pinned voice per language. Download them once (about 290 MB):

```bash
make download-voices
```

The Amharic voice was trained on Latin letters, so Amharic is romanized with
[uroman](https://github.com/isi-nlp/uroman) first (ሰላም ለሁላችሁ → `salaame lahulaachehu`)
and can sound less natural than the Oromo voice. The Oromo voice is MMS's `orm`, the
closest it offers to the West Central Oromo the model writes. Both voices load in the
background when the page starts; `--no-voice` hides the button. Licences, including the
acknowledgement uroman asks for, are in
[`docs/methodology/ethics-and-licensing.md`](../../docs/methodology/ethics-and-licensing.md).

The model must be downloaded first: `make download-model` (about 2.5 GB, once).
Each command loads it in about 9 seconds and needs about 5 GB of RAM; storing the weights
in 8 bits then takes about 13 seconds more, once per start.
The shared code is in [`src/fidelqubee/inference`](../../src/fidelqubee/inference).

**Previous:** [06 · Export](../06_export).
