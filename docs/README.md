# Documentation

Start with the [reports](reports): the two finished PDFs. Everything else here is the
material they were written from.

| Folder | What is in it |
|---|---|
| [reports/](reports) | The final project report and the project documentation, as PDFs |
| [final-academic/](final-academic) | The Markdown sources of both PDFs, their diagrams and the build script |
| [rounds/](rounds) | One report and one evidence file per round, 01 to 06 |
| [architecture/](architecture) | How the system fits together: data pipeline, model input, evaluation, inference, checkpoints |
| [methodology/](methodology) | How the work is done: data quality, evaluation and benchmark protocols, ethics and licensing |
| [research/](research) | What was found: dataset registry, baseline and adaptation results, decoding and dialect studies |
| [decisions/](decisions) | Architecture decision records, ADR-001 to ADR-008: what was chosen, and why |
| [charts/](charts) | The figures the round reports use, one folder per round |
| [environment-variables.md](environment-variables.md) | The optional environment variables, and a `.env` template |
| [moved-paths.md](moved-paths.md) | Where each script quoted in an older report lives now |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to work on the project: environment, checks, research integrity rules, commit format |
| [gotchas.md](gotchas.md) | Traps found by running into them, and how to avoid them |
| [releases/](releases) | The manifest of the published corpus release |
| [journal/](journal) | The day-one working journal, kept as written |

The round reports, journal and release manifest are records of what was run at the time,
so they quote script paths from before the scripts moved into
[`src/`](../src). [moved-paths.md](moved-paths.md) maps each old path to its new place.
