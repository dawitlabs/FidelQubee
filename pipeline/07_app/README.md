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
python pipeline/07_app/fq.py chat --beams 2
python pipeline/07_app/fq.py amharic "ሰላም ለሁላችሁ"
```

The model must be downloaded first: `make download-model` (about 2.5 GB, once).
Each command loads it in about 9 seconds and needs about 5 GB of RAM.
The shared code is in [`src/fidelqubee/inference`](../../src/fidelqubee/inference).

**Previous:** [06 · Export](../06_export).
