"""The real MMS recognizer, when it is downloaded: it hears what the voice says."""

from __future__ import annotations

import pytest

from fidelqubee.inference.recognition import RecognizerUnavailableError, Transcriber
from fidelqubee.inference.speech import Speaker, VoiceUnavailableError
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ

pytest.importorskip("torch")
pytest.importorskip("transformers")


@pytest.mark.parametrize(
    ("text", "language", "heard"),
    [("Nagaa Isinii Hundaaf", GAZ, "nagaa isinii hundaaf"), ("ሰላም ለሁላችሁ", AMHARIC, "ሰላም ለሁላችሁ")],
)
def test_a_spoken_greeting_is_heard_back_in_its_own_script(
    text: str, language: str, heard: str
) -> None:
    """Round trip: the MMS voice says the greeting and the recognizer writes it down."""
    try:
        rate, samples = Speaker().speak(text, language)
        assert Transcriber().transcribe(rate, samples, language) == heard
    except (VoiceUnavailableError, RecognizerUnavailableError) as error:
        pytest.skip(str(error))
