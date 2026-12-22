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

Under each translation, **How it was translated** walks through the four steps one line
went through, with the values the model actually used. Each step is a card with a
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
Each command loads it in about 9 seconds and needs about 5 GB of RAM.
The shared code is in [`src/fidelqubee/inference`](../../src/fidelqubee/inference).

**Previous:** [06 · Export](../06_export).
