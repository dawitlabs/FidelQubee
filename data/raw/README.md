# Raw data

Place authorized downloads here using [the collection stage](../../pipeline/01_collect/acquire_corpora.py). Keep source text local.

## Committed archives

Only these files are tracked. They are unmodified upstream downloads whose
licences permit redistribution. Every other corpus stays local.

| File | Source | Licence | SHA-256 |
|---|---|---|---|
| `tico19/tico19-testset.zip` | [TICO-19](https://tico-19.github.io/), 2020-10-28 | CC0-1.0 for the translations; the English source text keeps the licence and URL named in each row | `0e82fc7ceaa877606c8934f32ead185716c9d2c54b3818f2a7ae655f5e7a08d8` |
| `opus_wikimedia/am-om.txt.zip` | [OPUS wikimedia](https://opus.nlpl.eu/legacy/wikimedia-v20260327.php) v20260327 | CC-BY-SA-4.0 | `5c405562141ff28ae72555f6494a44855866ea5842420de3fe1108b467fdf945` |
| `opus_wikimedia_xml/am-om.xml.gz` | same release, alignments | CC-BY-SA-4.0 | `e9c40ff1da09915f5f31dc7d12beb385ca4e1967306c9fcc295f7eeba01e60da` |
| `opus_wikimedia_xml/am.zip` | same release, Amharic documents | CC-BY-SA-4.0 | `811106eaa97b64b8348da7f62c8985f3b87b77f20e26c8507a3ede0603936628` |
| `opus_wikimedia_xml/om.zip` | same release, Afaan Oromoo documents | CC-BY-SA-4.0 | `ca80fd4f1bd23cfe948e6ea9150e960c79de529317e8ae7b1014614435068be2` |

Attribution for OPUS wikimedia: Wikimedia contributors, via OPUS
(J. Tiedemann, 2012, *Parallel Data, Tools and Interfaces in OPUS*, LREC 2012).
Anything derived from it must stay under CC-BY-SA-4.0.

**Evaluation warning:** part of TICO-19 is in this project's held-out test split.
Do not train on the archive directly; use the splits the corpus build assigns.
