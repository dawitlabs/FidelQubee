#!/usr/bin/env python3
"""Real bidirectional translations across the linguistic features that matter here.

**What this script can and cannot establish.** It records what the checkpoint
actually produced for each probe: the input, the token ids, the forced target
language, the decoded output and the time it took. That is mechanical evidence.
It does **not** establish that any output is a correct translation. Nothing here
is labelled correct, and the English glosses attached to the probes are
author-supplied and **not native-speaker validated** -- they say what the probe
was meant to express, which is a different claim from what it does express.

Mechanical correctness is checked and reported: output in the expected script,
non-empty, not a copy of the source, numerals preserved, no runaway repetition.
Those are properties a program can verify. Translation quality is left to the
blinded bilingual worksheets, and the zero-reviewer blocker stays open.

The probe set covers every feature Phase G names, and each probe carries its
feature so a failure can be attributed rather than noticed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from fidelqubee.inference.artifacts import ArtifactError
from fidelqubee.inference.session import (
    AMH_TO_GAZ,
    CONSERVATIVE,
    GAZ_TO_AMH,
    RAW,
    Direction,
    GenerationSettings,
    Translation,
    TranslationSession,
)

REPETITION_RUN = 4
"""Identical adjacent tokens before output counts as runaway."""

CYCLE_LENGTHS = (2, 3, 4, 5, 6)
"""Phrase lengths checked for repetition.

Adjacent-token repetition is the easy case and not the one this model produces.
Asked for ``ሰላም ነህ?`` at beam 4 the checkpoint returned "Nagaa kan qabdu si'a
ta'u," three complete times plus a truncated fourth, with no two adjacent tokens
equal, so a check that only looked at neighbours would have called that output
clean. :func:`_worst_cycle` scores that output 3, counting complete repeats
only."""

MAX_ACCEPTABLE_CYCLE = 2
"""How many times a phrase may legitimately repeat in one sentence.

Twice happens in real text (parallelism, lists). Three or more times in a single
sentence is the decoder looping."""

MINIMUM_TARGET_SCRIPT_SHARE = 0.5
"""How much of an output's letters must be in the target script.

Half rather than all: a correct Amharic translation legitimately carries Latin
proper names and acronyms, and a correct Afaan Oromoo one can carry an Amharic
quotation. Below half, the model has answered in the wrong language."""

DIGITS = re.compile(r"\d+")


@dataclass(frozen=True, slots=True)
class Probe:
    """One source sentence, what feature it probes, and an unvalidated gloss.

    :param gloss: what the sentence was written to express. Author-supplied,
        **not** native-speaker validated, and never used to judge the output.
    """

    feature: str
    direction: Direction
    text: str
    gloss: str


AMHARIC_PROBES: tuple[Probe, ...] = (
    Probe("greeting", AMH_TO_GAZ, "ሰላም", "hello"),
    Probe("greeting", AMH_TO_GAZ, "ጤና ይስጥልኝ", "greetings / good health to you"),
    Probe("everyday", AMH_TO_GAZ, "ቡና እጠጣለሁ።", "I drink coffee"),
    Probe("everyday", AMH_TO_GAZ, "ዛሬ ወደ ገበያ ሄድኩ።", "today I went to the market"),
    Probe("question", AMH_TO_GAZ, "ስምህ ማን ነው?", "what is your name"),
    Probe("question", AMH_TO_GAZ, "መቼ ትመጣለህ?", "when will you come"),
    Probe("negation", AMH_TO_GAZ, "አልመጣም።", "I will not come"),
    Probe("negation", AMH_TO_GAZ, "ውሃ የለም።", "there is no water"),
    Probe("numerals", AMH_TO_GAZ, "ሦስት ልጆች አሉት።", "he has three children"),
    Probe("numerals", AMH_TO_GAZ, "በ2019 ዓ.ም. ተወለደ።", "he was born in 2019 (Ethiopian calendar)"),
    Probe("proper_name", AMH_TO_GAZ, "አዲስ አበባ የኢትዮጵያ መዲና ናት።", "Addis Ababa is Ethiopia's capital"),
    Probe("proper_name", AMH_TO_GAZ, "ዳዊት መጽሐፍ ያነባል።", "Dawit reads a book"),
    Probe("inflection", AMH_TO_GAZ, "ልጆቹ ወደ ቤታቸው ሄዱ።", "the children went to their house"),
    Probe("inflection", AMH_TO_GAZ, "አስተማሪዋ ተማሪዎቹን አስተማረቻቸው።", "the teacher taught the students"),
    Probe("mixed_script", AMH_TO_GAZ, "የ WHO ሪፖርት ዛሬ ወጣ።", "the WHO report came out today"),
    Probe(
        "long_sentence",
        AMH_TO_GAZ,
        "በኢትዮጵያ ውስጥ የሚነገሩ ቋንቋዎች ብዛት ከሰማንያ በላይ ሲሆን፣ አማርኛና ኦሮምኛ ከሁሉም የበለጠ ተናጋሪ አላቸው።",
        "more than eighty languages are spoken in Ethiopia, and Amharic and Oromo "
        "have the most speakers",
    ),
)

OROMO_PROBES: tuple[Probe, ...] = (
    Probe("greeting", GAZ_TO_AMH, "Nagaa", "peace / hello"),
    Probe("greeting", GAZ_TO_AMH, "Akkam jirta?", "how are you"),
    Probe("everyday", GAZ_TO_AMH, "Ani buna dhuga.", "I drink coffee"),
    Probe("everyday", GAZ_TO_AMH, "Har'a gabaa dhaqe.", "today I went to the market"),
    Probe("question", GAZ_TO_AMH, "Maqaan kee eenyu?", "what is your name"),
    Probe("question", GAZ_TO_AMH, "Yoom dhufta?", "when will you come"),
    Probe("negation", GAZ_TO_AMH, "Ani hin dhufu.", "I will not come"),
    Probe("negation", GAZ_TO_AMH, "Bishaan hin jiru.", "there is no water"),
    Probe("numerals", GAZ_TO_AMH, "Ijoollee sadii qaba.", "he has three children"),
    Probe("numerals", GAZ_TO_AMH, "Bara 2019 keessa dhalate.", "he was born in 2019"),
    Probe(
        "proper_name",
        GAZ_TO_AMH,
        "Finfinnee magaalaa guddoo Itoophiyaa ti.",
        "Finfinnee is Ethiopia's capital",
    ),
    Probe("proper_name", GAZ_TO_AMH, "Dawit kitaaba dubbisa.", "Dawit reads a book"),
    Probe("long_vowel", GAZ_TO_AMH, "Baay'ee gaarii dha.", "it is very good"),
    Probe(
        "long_vowel",
        GAZ_TO_AMH,
        "Hiriyaan koo waggaa saddeet booda deebi'e.",
        "my friend returned after eight years",
    ),
    Probe("gemination", GAZ_TO_AMH, "Jaalalli hinaaffaa hin qabu.", "love has no jealousy"),
    Probe("gemination", GAZ_TO_AMH, "Mannii kiyya guddaa dha.", "my house is big"),
    Probe("hudhaa", GAZ_TO_AMH, "Ja'a malee hin jiru.", "there is none but six"),
    Probe("hudhaa", GAZ_TO_AMH, "Har'a gabaan ba'e.", "today the market opened"),
    Probe("mixed_script", GAZ_TO_AMH, "Gabaasni WHO har'a ba'e.", "the WHO report came out today"),
    Probe(
        "long_sentence",
        GAZ_TO_AMH,
        "Afaanota Itoophiyaa keessatti dubbatamanis saddeetamaa ol yoo ta'an, "
        "Amaariffaa fi Afaan Oromoo hunda caalaa dubbattoota qabu.",
        "more than eighty languages are spoken in Ethiopia, and Amharic and Afaan "
        "Oromoo have the most speakers",
    ),
)

PROBES = AMHARIC_PROBES + OROMO_PROBES


def _script_share(text: str, *, ethiopic: bool) -> float:
    """Fraction of letters in the expected script. 0.0 for text with no letters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    matching = sum(1 for c in letters if ("ETHIOPIC" in unicodedata.name(c, "")) == ethiopic)
    return matching / len(letters)


def _longest_repetition(text: str) -> int:
    """Longest run of identical adjacent tokens."""
    tokens = text.split()
    longest = run = 1 if tokens else 0
    for previous, current in pairwise(tokens):
        run = run + 1 if current == previous else 1
        longest = max(longest, run)
    return longest


def _worst_cycle(text: str) -> tuple[int, str]:
    """The most-repeated phrase and how many times it occurs.

    Counts non-overlapping consecutive repeats of each n-gram length in
    :data:`CYCLE_LENGTHS`, which is what a looping decoder produces: the same
    phrase back to back, not the same phrase scattered through the sentence.
    """
    tokens = text.lower().split()
    worst, phrase = 1, ""
    for size in CYCLE_LENGTHS:
        if len(tokens) < size * 2:
            continue
        for start in range(len(tokens) - size * 2 + 1):
            window = tokens[start : start + size]
            repeats = 1
            cursor = start + size
            while tokens[cursor : cursor + size] == window:
                repeats += 1
                cursor += size
            if repeats > worst:
                worst, phrase = repeats, " ".join(window)
    return worst, phrase


@dataclass(frozen=True, slots=True)
class Mechanics:
    """Properties of an output a program can verify, with nothing judged.

    Every field here is a fact about strings. None of them says the translation
    is right, and a probe passing all of them can still be wrong in every word.
    """

    non_empty: bool
    target_script_share: float
    copied_source: bool
    numerals_preserved: bool
    longest_repetition: int
    worst_cycle: int
    cycled_phrase: str

    @property
    def mechanically_clean(self) -> bool:
        return (
            self.non_empty
            and self.target_script_share >= MINIMUM_TARGET_SCRIPT_SHARE
            and not self.copied_source
            and self.numerals_preserved
            and self.longest_repetition < REPETITION_RUN
            and self.worst_cycle <= MAX_ACCEPTABLE_CYCLE
        )

    def describe(self) -> dict[str, object]:
        return {
            "non_empty": self.non_empty,
            "target_script_share": round(self.target_script_share, 4),
            "copied_source": self.copied_source,
            "numerals_preserved": self.numerals_preserved,
            "longest_repetition_run": self.longest_repetition,
            "worst_phrase_cycle": self.worst_cycle,
            "cycled_phrase": self.cycled_phrase,
            "mechanically_clean": self.mechanically_clean,
            "what_this_does_not_say": (
                "Nothing here is evidence that the translation is correct. These are "
                "string properties; adequacy and fluency need the blinded bilingual "
                "review, which has no reviewers yet."
            ),
        }


def mechanics(probe: Probe, translation: Translation) -> Mechanics:
    output = translation.text
    target_is_ethiopic = probe.direction.target.startswith("amh")
    source_digits = DIGITS.findall(probe.text)
    cycle, phrase = _worst_cycle(output)
    return Mechanics(
        non_empty=bool(output.strip()),
        target_script_share=_script_share(output, ethiopic=target_is_ethiopic),
        copied_source=output.strip() == probe.text.strip(),
        numerals_preserved=DIGITS.findall(output) == source_digits,
        longest_repetition=_longest_repetition(output),
        worst_cycle=cycle,
        cycled_phrase=phrase,
    )


def run_probes(
    session: TranslationSession, probes: Sequence[Probe], *, batch_size: int
) -> list[dict[str, object]]:
    """Translate the probes direction by direction, recording everything."""
    rows: list[dict[str, object]] = []
    for target in (AMH_TO_GAZ, GAZ_TO_AMH):
        selected = [p for p in probes if p.direction is target]
        for start in range(0, len(selected), batch_size):
            batch = selected[start : start + batch_size]
            translations = session.translate(
                [p.text for p in batch],
                target,
                example_ids=[f"{p.feature}:{start + i}" for i, p in enumerate(batch)],
            )
            for probe, translation in zip(batch, translations, strict=True):
                rows.append(
                    {
                        "feature": probe.feature,
                        "gloss_author_supplied_not_validated": probe.gloss,
                        **translation.describe(),
                        "mechanics": mechanics(probe, translation).describe(),
                    }
                )
            print(
                f"  {target.name} {start + len(batch)}/{len(selected)}",
                flush=True,
            )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--raw", action="store_true", help="skip normalization")
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/round05/smoke-translations.json")
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    print("loading the checkpoint")
    try:
        session = TranslationSession.load(
            preparation=RAW if args.raw else CONSERVATIVE,
            settings=GenerationSettings(num_beams=args.beams, max_new_tokens=args.max_new_tokens),
            threads=args.threads,
        )
    except ArtifactError as error:
        print(f"blocked: {error}", file=sys.stderr)
        return 1

    print(f"  cold load {session.timings.cold_load_seconds:.2f}s")
    print(f"  language ids {session.describe()['language_ids']}")
    print("\ntranslating")
    rows = run_probes(session, PROBES, batch_size=args.batch_size)

    clean = sum(1 for row in rows if _clean(row))
    by_feature: dict[str, dict[str, int]] = {}
    for row in rows:
        feature = str(row["feature"])
        tally = by_feature.setdefault(feature, {"probes": 0, "mechanically_clean": 0})
        tally["probes"] += 1
        tally["mechanically_clean"] += int(_clean(row))

    payload: dict[str, object] = {
        "session": session.describe(),
        "probes": len(rows),
        "mechanically_clean": clean,
        "by_feature": by_feature,
        "what_mechanically_clean_means": (
            "Non-empty, at least half the letters in the target script, not a copy "
            "of the source, numerals unchanged, no run of four identical adjacent "
            "tokens, and no phrase repeated back to back more than twice. It is not "
            "a quality judgement and no count here is evidence of translation "
            "adequacy."
        ),
        "translations": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n{clean}/{len(rows)} mechanically clean (not a quality measure)")
    for feature, tally in sorted(by_feature.items()):
        print(f"  {feature:14s} {tally['mechanically_clean']}/{tally['probes']}")
    print(f"\nwritten: {args.out}")
    return 0


def _clean(row: dict[str, object]) -> bool:
    mechanics_record = row["mechanics"]
    assert isinstance(mechanics_record, dict)
    return bool(mechanics_record["mechanically_clean"])


if __name__ == "__main__":
    raise SystemExit(main())
