"""Reading a translation aloud: what each voice is given, and what is refused."""

from __future__ import annotations

import numpy as np
import pytest

from fidelqubee.inference.speech import (
    VOICES,
    Speaker,
    Voice,
    VoiceUnavailableError,
    spoken_text,
    to_pcm16,
)
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ


def test_each_language_has_one_voice_pinned_to_an_exact_revision() -> None:
    assert set(VOICES) == {AMHARIC, GAZ}
    for voice in VOICES.values():
        assert voice.repo_id.startswith("facebook/mms-tts-")
        assert len(voice.revision) == 40
        int(voice.revision, 16)


def test_lines_are_joined_and_romanized_only_when_the_voice_needs_it() -> None:
    assert spoken_text(" Akkam jirtu?\n\n Nagaa ", romanize=None) == "Akkam jirtu? Nagaa"
    assert spoken_text("ሰላም\nለሁላችሁ", romanize=lambda text: f"[{text}]") == "[ሰላም ለሁላችሁ]"


@pytest.mark.parametrize("blank", ["", "   \n\t "])
def test_blank_text_is_refused_before_any_voice_loads(blank: str) -> None:
    with pytest.raises(ValueError, match="no text to read aloud"):
        spoken_text(blank, romanize=None)


def test_samples_become_16_bit_and_out_of_range_values_are_clipped() -> None:
    pcm = to_pcm16(np.array([0.0, 0.5, 1.0, -1.0, 3.0, -3.0], dtype=np.float32))
    assert pcm.dtype == np.int16
    assert pcm.tolist() == [0, 16383, 32767, -32767, 32767, -32767]


def test_a_voice_that_is_not_downloaded_is_reported_and_never_fetched() -> None:
    absent = Voice("facebook/mms-tts-not-a-voice", "0" * 40)
    speaker = Speaker(voices={GAZ: absent})
    with pytest.raises(VoiceUnavailableError):
        speaker.speak("Nagaa", GAZ)


def test_a_language_without_a_voice_is_reported() -> None:
    with pytest.raises(VoiceUnavailableError, match="no voice"):
        Speaker(voices={}).speak("Nagaa", GAZ)


def test_warming_never_fails_when_voices_are_missing() -> None:
    Speaker(voices={GAZ: Voice("facebook/mms-tts-not-a-voice", "0" * 40)}).warm()


def test_the_makefile_downloads_the_revisions_the_code_pins() -> None:
    from pathlib import Path  # noqa: PLC0415

    makefile = (Path(__file__).resolve().parents[2] / "Makefile").read_text(encoding="utf-8")
    assert f"VOICE_AMH_REVISION = {VOICES[AMHARIC].revision}" in makefile
    assert f"VOICE_ORM_REVISION = {VOICES[GAZ].revision}" in makefile
