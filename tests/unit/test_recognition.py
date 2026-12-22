"""Speech input: what a recording must be before the recognizer hears it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from fidelqubee.inference.recognition import (
    ADAPTERS,
    RECOGNIZER,
    SAMPLING_RATE,
    RecognizerUnavailableError,
    Transcriber,
    allowed,
    quiet_noise,
    to_model_audio,
    trim_silence,
)
from fidelqubee.tokenization.pretrained import AMHARIC, GAZ


def _tone(seconds: float, rate: int, amplitude: float = 0.5) -> npt.NDArray[np.float32]:
    time = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * 220 * time)).astype(np.float32)


def test_the_recognizer_is_pinned_and_has_an_adapter_per_language() -> None:
    assert RECOGNIZER.repo_id == "facebook/mms-1b-all"
    assert len(RECOGNIZER.revision) == 40
    int(RECOGNIZER.revision, 16)
    assert ADAPTERS == {AMHARIC: "amh", GAZ: "orm"}


def test_a_48_khz_stereo_integer_recording_becomes_16_khz_mono_floats() -> None:
    tone = _tone(1.0, 48_000)
    stereo = np.stack([tone, tone], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    audio = to_model_audio(48_000, pcm)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert len(audio) == SAMPLING_RATE
    assert 0.45 < float(np.abs(audio).max()) < 0.55


def test_sound_too_high_for_16_khz_is_removed_not_folded_back() -> None:
    # A 12 kHz whistle cannot exist at 16 kHz; plain thinning would turn it into
    # a 4 kHz tone the recognizer hears as speech.
    rate = 48_000
    time = np.arange(rate) / rate
    whistle = (0.5 * np.sin(2 * np.pi * 12_000 * time)).astype(np.float32)
    audio = to_model_audio(rate, whistle)
    assert float(np.abs(audio[100:-100]).max()) < 0.02


def test_steady_hiss_is_taken_out_and_the_voice_kept() -> None:
    # One second of hiss, with a tone (the "voice") in the middle half only.
    noise = np.random.default_rng(0).normal(0, 0.05, SAMPLING_RATE).astype(np.float32)
    voice = _tone(1.0, SAMPLING_RATE)
    voice[: SAMPLING_RATE // 4] = 0
    voice[-SAMPLING_RATE // 4 :] = 0
    audio = quiet_noise(noise + voice)
    pause, middle = slice(1000, 3000), slice(6000, 10000)
    assert np.std(audio[pause]) < 0.5 * np.std(noise[pause])
    assert np.std(audio[middle]) > 0.8 * np.std(voice[middle])


def test_the_silence_around_the_words_is_cut_to_a_quarter_second() -> None:
    # Three seconds, with half a second of "voice" starting at 1.0 s.
    audio = np.zeros(3 * SAMPLING_RATE, dtype=np.float32)
    audio[SAMPLING_RATE : SAMPLING_RATE * 3 // 2] = _tone(0.5, SAMPLING_RATE)
    trimmed = trim_silence(audio)
    assert len(trimmed) == SAMPLING_RATE  # 0.25 + 0.5 + 0.25 seconds
    assert np.array_equal(trimmed[SAMPLING_RATE // 4 : -SAMPLING_RATE // 4], audio[16000:24000])


@pytest.mark.parametrize(
    ("piece", "amharic", "oromo"),
    [("ቁ", True, False), ("k", False, True), ("|", True, True), ("<pad>", True, True)],
)
def test_each_language_is_written_only_in_its_own_script(
    piece: str, amharic: bool, oromo: bool
) -> None:
    assert allowed(piece, AMHARIC) is amharic
    assert allowed(piece, GAZ) is oromo


def test_a_clean_16_khz_float_recording_passes_almost_unchanged() -> None:
    tone = _tone(1.0, SAMPLING_RATE)
    assert np.allclose(to_model_audio(SAMPLING_RATE, tone), tone, atol=0.02)


@pytest.mark.parametrize(
    ("seconds", "amplitude", "reason"),
    [(0.1, 0.5, "too short"), (31.0, 0.5, "under 30 seconds"), (1.0, 0.001, "Nothing was heard")],
)
def test_a_recording_too_short_too_long_or_silent_is_refused(
    seconds: float, amplitude: float, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        to_model_audio(SAMPLING_RATE, _tone(seconds, SAMPLING_RATE, amplitude))


def test_a_language_without_an_adapter_is_reported() -> None:
    with pytest.raises(RecognizerUnavailableError):
        Transcriber(adapters={}).transcribe(SAMPLING_RATE, _tone(1.0, SAMPLING_RATE), GAZ)


def test_warming_never_fails_when_the_recognizer_is_missing() -> None:
    from fidelqubee.inference.recognition import Recognizer  # noqa: PLC0415

    Transcriber(recognizer=Recognizer("facebook/not-a-recognizer", "0" * 40)).warm()


def test_the_makefile_downloads_the_revision_the_code_pins() -> None:
    makefile = (Path(__file__).resolve().parents[2] / "Makefile").read_text(encoding="utf-8")
    assert f"SPEECH_REVISION = {RECOGNIZER.revision}" in makefile
