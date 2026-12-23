"""Sentence splitting before translation: where a line is cut, and where it never is."""

from __future__ import annotations

import pytest

from fidelqubee.inference.sentences import split
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ


def test_one_sentence_is_returned_as_it_is() -> None:
    assert split("  Akkam jirta?  ", GAZ) == ["Akkam jirta?"]
    assert split("ሰላም ነው።", AMHARIC) == ["ሰላም ነው።"]
    assert split("   ", GAZ) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ሰላም ነው። ደህና ነህ?", ["ሰላም ነው።", "ደህና ነህ?"]),
        ("ሰላም ነው።ደህና ነህ", ["ሰላም ነው።", "ደህና ነህ"]),  # ። needs no space after it
        ("ሰላም ነው፡፡ ደህና ነህ", ["ሰላም ነው፡፡", "ደህና ነህ"]),  # ፡፡ typed for ።
        ("አዎ! እሺ", ["አዎ!", "እሺ"]),
        ('እሱ "መጣ።" አለ', ['እሱ "መጣ።"', "አለ"]),  # the closing quote stays
    ],
)
def test_amharic_ends_a_sentence_at_its_own_punctuation(text: str, expected: list[str]) -> None:
    assert split(text, AMHARIC) == expected


@pytest.mark.parametrize(
    "text",
    [
        "በ1990 ዓ.ም. ተመሰረተ",  # a Latin full stop is never a boundary in Amharic
        "የYahoo! ተጠቃሚዎች ብዙ ናቸው።",  # ! after a Latin letter is part of a name
        "3.5 ኪሎ ሜትር",
    ],
)
def test_amharic_is_not_cut_inside_a_sentence(text: str) -> None:
    assert split(text, AMHARIC) == [text]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Akkam jirta? Nagaa dha.", ["Akkam jirta?", "Nagaa dha."]),
        ("Inni dhufe. Ishiin deemte.", ["Inni dhufe.", "Ishiin deemte."]),
        ("Bara 2008. Kana booda", ["Bara 2008.", "Kana booda"]),
        ("Inni dhufe. “Eeyyee” jedhe.", ["Inni dhufe.", "“Eeyyee” jedhe."]),
        ("Galatoomaa! (Fuula 2)", ["Galatoomaa!", "(Fuula 2)"]),
    ],
)
def test_oromo_ends_a_sentence_before_a_capital(text: str, expected: list[str]) -> None:
    assert split(text, GAZ) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Abbaa dhufe.",
        "Obb. Galgaloo fi Ad. Caaltuu",
        "Keessa,Dr. Abbaa",  # no space after the comma
        "Kahne fi Truex Jr. walduraaduubaan",
        "Bara 1990 A.L.A. Kana",  # an initialism
        "Mootummaa W. Abbaa",  # an initial
        "Tarree 1. Jalqaba",  # a list number
        "HK Management Inc... Fulbaana",  # an ellipsis
        "inni dhufe. ishiin deemte.",  # no capital after the stop
        "Gatiin 3.5 dha.",
    ],
)
def test_oromo_is_not_cut_after_an_abbreviation_or_without_a_capital(text: str) -> None:
    assert split(text, GAZ) == [text]


def test_joining_the_sentences_gives_back_the_line() -> None:
    line = 'Inni dhufe.  Ishiin deemte! "Eeyyee."'
    assert " ".join(split(line, GAZ)).split() == line.split()
