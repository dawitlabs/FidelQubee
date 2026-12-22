"""The real MMS voices, when they are downloaded: both languages produce audio."""

from __future__ import annotations

import pytest

from fidelqubee.inference.speech import Speaker, VoiceUnavailableError
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ

pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def speaker() -> Speaker:
    return Speaker()


@pytest.mark.parametrize(
    ("text", "language"), [("ሰላም ለሁላችሁ", AMHARIC), ("Nagaa Isinii Hundaaf", GAZ)]
)
def test_each_voice_reads_a_greeting_aloud(speaker: Speaker, text: str, language: str) -> None:
    try:
        rate, samples = speaker.speak(text, language)
    except VoiceUnavailableError as error:
        pytest.skip(str(error))
    assert rate == 16_000
    assert 0.5 < len(samples) / rate < 10
    assert samples.dtype.name == "int16"
    assert samples.any()


def test_the_same_text_sounds_the_same_every_time(speaker: Speaker) -> None:
    try:
        first = speaker.speak("Akkam jirtu?", GAZ)[1]
    except VoiceUnavailableError as error:
        pytest.skip(str(error))
    assert (speaker.speak("Akkam jirtu?", GAZ)[1] == first).all()


@pytest.mark.parametrize("text", ["...", "123", "\U0001f600"])
def test_text_with_nothing_to_pronounce_is_refused_with_a_reason(
    speaker: Speaker, text: str
) -> None:
    try:
        speaker.speak("Nagaa", GAZ)
    except VoiceUnavailableError as error:
        pytest.skip(str(error))
    with pytest.raises(ValueError, match="cannot pronounce"):
        speaker.speak(text, GAZ)
