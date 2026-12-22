"""Turn speech into text: Meta's MMS-1B-all recognizer with one adapter per language.

**One model, two adapters.** MMS-1B-all is a single wav2vec 2.0 model with a
small adapter for each of its 1,162 languages. :data:`RECOGNIZER` pins the
repository and the exact revision; :data:`ADAPTERS` names the adapter for each
project language. Amharic uses ``amh`` and writes Ethiopic script; Afaan Oromoo
uses ``orm``, Oromo as a macrolanguage, which writes Qubee.

**Nothing is downloaded while the page runs.** The model and both adapters load
from the local Hugging Face cache only; ``make download-speech`` fetches them
once. A missing file raises :class:`RecognizerUnavailableError` with that
instruction.

**Microphone audio is not what the model expects.** Browsers record at 44.1 or
48 kHz, often in stereo, as 16-bit integers; the model wants 16 kHz mono floats.
:func:`to_model_audio` converts, and refuses a recording that is too short, too
long or silent, with a reason, rather than letting the model invent words for
noise. Sound above 7.6 kHz is filtered out first, or it would fold back as noise,
and the steady hiss of a laptop microphone, measured in the pauses, is taken off.

**Only the language's own script, and only when sure.** The recognizer may write
only Ethiopic for Amharic and only Qubee for Afaan Oromoo (:func:`allowed`), and a
transcript whose letters average below :data:`SURE` probability is refused, so a
missed word is reported rather than translated as nonsense.

Licence: MMS-1B-all is CC-BY-NC-4.0, which permits this non-commercial research
use; see ``docs/methodology/ethics-and-licensing.md``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fidelqubee.tokenization.pretrained import AMHARIC, GAZ

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

    Recording = (
        npt.NDArray[np.int16]
        | npt.NDArray[np.int32]
        | npt.NDArray[np.float32]
        | npt.NDArray[np.float64]
    )
    """What a browser or a WAV file hands over: integer or float samples, mono or stereo."""


@dataclass(frozen=True, slots=True)
class Recognizer:
    """A speech-recognition checkpoint at an exact revision."""

    repo_id: str
    revision: str


RECOGNIZER = Recognizer("facebook/mms-1b-all", "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd")
ADAPTERS: dict[str, str] = {AMHARIC: "amh", GAZ: "orm"}
SAMPLING_RATE = 16_000
SHORTEST_SECONDS = 0.4
LONGEST_SECONDS = 30.0
SILENCE = 0.01
"""Peak amplitude, on a -1..1 scale, below which a recording is treated as silent."""
CUTOFF_HZ = 7_600
FILTER_TAPS = 301
FRAME, HOP = 512, 128
"""Noise removal works on 32 ms slices of 16 kHz audio, each 8 ms after the last."""
NOISE_SHARE = 0.2
NOISE_WEIGHT = 1.5
KEEP_AT_LEAST = 0.05
PAUSES_AT_MOST = 0.5
"""Noise is removed only if the quietest fifth has at most half the energy of the loudest."""
SURE = 0.5
"""Mean probability of the letters written, below which the transcript is only a guess.

Clear speech scores about 0.9; one short word on a laptop microphone about 0.4,
often nearly right; a word the model missed about 0.2."""
GUESS = 0.3
"""Below this the transcript is not even shown: it would be nonsense."""
SPEECH_SHARE = 0.1
"""A 10 ms slice counts as speech if it is at least this loud relative to the loudest."""
MARGIN_SECONDS = 0.25


class RecognizerUnavailableError(RuntimeError):
    """The recognizer or an adapter is not in the local cache, or PyTorch is absent."""


class UnsureError(ValueError):
    """Words were recognized, but not surely enough to translate without a check."""

    def __init__(self, heard: str) -> None:
        super().__init__(f"Not sure this was heard right: {heard}")
        self.heard = heard


def to_model_audio(rate: int, samples: Recording) -> npt.NDArray[np.float32]:
    """A recording as 16 kHz mono floats in -1..1, the form the model was trained on.

    :raises ValueError: for a recording that is too short, too long or silent.
    """
    import numpy as np  # noqa: PLC0415

    full_scale = {np.dtype(np.int16): 32768.0, np.dtype(np.int32): 2147483648.0}
    audio = samples.astype(np.float32) / np.float32(full_scale.get(samples.dtype, 1.0))
    if audio.ndim == 2:  # noqa: PLR2004
        audio = audio.mean(axis=1, dtype=np.float32)
    seconds = len(audio) / rate if rate else 0.0
    if seconds < SHORTEST_SECONDS:
        raise ValueError("The recording is too short. Hold the microphone on for a sentence.")
    if seconds > LONGEST_SECONDS:
        raise ValueError(
            f"The recording is {seconds:.0f} seconds long. Keep it under "
            f"{LONGEST_SECONDS:.0f} seconds: one or two sentences."
        )
    if float(np.abs(audio).max()) < SILENCE:
        raise ValueError("Nothing was heard. Check that the microphone is on and speak closer.")
    if rate > SAMPLING_RATE:
        audio = _low_pass(audio, rate)
    if rate != SAMPLING_RATE:
        length = round(len(audio) * SAMPLING_RATE / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, length), np.arange(len(audio)), audio
        ).astype(np.float32)
    return trim_silence(quiet_noise(audio))


def trim_silence(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Cut the silence before and after the words, keeping a quarter second of each.

    A short word in a long, mostly silent recording is heard less surely; the
    recognizer weighs the whole recording.
    """
    import numpy as np  # noqa: PLC0415

    step = SAMPLING_RATE // 100
    slices = len(audio) // step
    if slices == 0:
        return audio
    loudness = np.sqrt((audio[: slices * step].reshape(slices, step) ** 2).mean(axis=1))
    speech = np.nonzero(loudness >= SPEECH_SHARE * loudness.max())[0]
    margin = round(MARGIN_SECONDS * SAMPLING_RATE)
    start = max(0, int(speech[0]) * step - margin)
    end = min(len(audio), (int(speech[-1]) + 1) * step + margin)
    return audio[start:end]


def quiet_noise(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Subtract the steady background hiss a laptop microphone adds.

    The noise is measured in the quietest fifth of the recording, the pauses
    around the words, and that much is taken off every moment of it (spectral
    subtraction). On a built-in microphone the hiss can be louder than the
    voice, and the recognizer then hears nothing it knows.
    """
    import numpy as np  # noqa: PLC0415

    if len(audio) < FRAME * 2:
        return audio
    window = np.hanning(FRAME).astype(np.float32)
    starts = range(0, len(audio) - FRAME + 1, HOP)
    spectra = np.stack([np.fft.rfft(audio[i : i + FRAME] * window) for i in starts])
    size = np.abs(spectra)
    loudness = (size**2).sum(axis=1)
    quiet = np.quantile(loudness, NOISE_SHARE)
    if quiet > PAUSES_AT_MOST * np.quantile(loudness, 1 - NOISE_SHARE):
        return audio  # no pauses to measure the noise in: it may all be voice
    noise = np.median(size[loudness <= quiet], axis=0)
    kept = np.maximum(size - NOISE_WEIGHT * noise, KEEP_AT_LEAST * size)
    cleaned = np.fft.irfft(spectra * (kept / np.maximum(size, 1e-12)), FRAME, axis=1)
    out = np.zeros(len(audio), dtype=np.float64)
    weight = np.zeros(len(audio), dtype=np.float64)
    for frame, i in zip(cleaned, starts, strict=True):
        out[i : i + FRAME] += frame * window
        weight[i : i + FRAME] += window**2
    covered = weight > np.finfo(np.float32).eps
    result = audio.astype(np.float64)
    result[covered] = out[covered] / weight[covered]
    return result.astype(np.float32)


def _low_pass(audio: npt.NDArray[np.float32], rate: int) -> npt.NDArray[np.float32]:
    """Remove sound above 7.6 kHz, which 16 kHz cannot hold, before downsampling.

    Without this, high sound folds back as noise (aliasing) when 44.1 or 48 kHz
    microphone audio is thinned to 16 kHz, and the recognizer hears nonsense.
    """
    import numpy as np  # noqa: PLC0415

    offsets = np.arange(FILTER_TAPS) - (FILTER_TAPS - 1) / 2
    kernel = np.sinc(2 * CUTOFF_HZ / rate * offsets) * np.hamming(FILTER_TAPS)
    kernel /= kernel.sum()
    return np.convolve(audio, kernel, mode="same").astype(np.float32)


def allowed(piece: str, language: str) -> bool:
    """Whether the recognizer may write ``piece`` in ``language``'s script.

    The Amharic adapter's alphabet also holds the Latin letters, which it writes
    when unsure ("lylyly" for a word it missed); Amharic is written in Ethiopic,
    so those are refused. Afaan Oromoo is written in Qubee, so Ethiopic is refused.
    """
    latin = piece.isascii() and piece.isalpha()
    if language == AMHARIC:
        return not latin
    return piece.isascii() or not piece.isalpha()


@dataclass
class Transcriber:
    """Loads the recognizer the first time it is needed, then switches adapters per language."""

    recognizer: Recognizer = RECOGNIZER
    adapters: dict[str, str] = field(default_factory=lambda: dict(ADAPTERS))
    _model: object | None = field(default=None, repr=False)
    _processor: object | None = field(default=None, repr=False)
    _active: str | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def warm(self) -> None:
        """Load the model now, beside the page, so the first recording is not the slow one."""
        try:
            with self._lock:
                self._load()
        except RecognizerUnavailableError:
            return

    def _load(self) -> tuple[object, object]:
        if self._model is not None and self._processor is not None:
            return self._model, self._processor
        try:
            from transformers import AutoProcessor, Wav2Vec2ForCTC  # noqa: PLC0415
        except ImportError as error:
            raise RecognizerUnavailableError(
                "Speech input needs the training stack (PyTorch and transformers)."
            ) from error
        first = next(iter(self.adapters.values()))
        try:
            processor = AutoProcessor.from_pretrained(
                self.recognizer.repo_id, revision=self.recognizer.revision, local_files_only=True
            )
            model = Wav2Vec2ForCTC.from_pretrained(
                self.recognizer.repo_id,
                revision=self.recognizer.revision,
                local_files_only=True,
                target_lang=first,
                ignore_mismatched_sizes=True,
            ).eval()
        except OSError as error:
            raise RecognizerUnavailableError(
                f"The speech recognizer {self.recognizer.repo_id} is not downloaded. Run "
                "`make download-speech` once, with an internet connection."
            ) from error
        processor.tokenizer.set_target_lang(first)
        self._model, self._processor, self._active = model, processor, first
        return model, processor

    def _use(self, language: str) -> tuple[object, object]:
        code = self.adapters.get(language)
        if code is None:
            raise RecognizerUnavailableError(f"There is no speech recognizer for {language}.")
        model, processor = self._load()
        if self._active != code:
            try:
                model.load_adapter(  # type: ignore[attr-defined]
                    code, revision=self.recognizer.revision, local_files_only=True
                )
            except OSError as error:
                raise RecognizerUnavailableError(
                    f"The {code} adapter is not downloaded. Run `make download-speech`."
                ) from error
            processor.tokenizer.set_target_lang(code)  # type: ignore[attr-defined]
            self._active = code
        return model, processor

    def transcribe(self, rate: int, samples: Recording, language: str) -> str:
        """The words spoken in ``language``, as text in that language's script.

        :raises UnsureError: with the words heard, if they are only a guess.
        :raises ValueError: for a recording that is too short, too long, silent,
            or in which no words were recognized.
        :raises RecognizerUnavailableError: if the model or adapter is missing.
        """
        audio = to_model_audio(rate, samples)
        with self._lock:
            model, processor = self._use(language)
            import torch  # noqa: PLC0415

            inputs = processor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")  # type: ignore[operator]
            vocabulary: dict[str, int] = processor.tokenizer.get_vocab()  # type: ignore[attr-defined]
            refused = [i for piece, i in vocabulary.items() if not allowed(piece, language)]
            with torch.inference_mode():
                logits = model(**inputs).logits[0].clone()  # type: ignore[operator]
                logits[:, refused] = float("-inf")
                best, ids = logits.softmax(dim=-1).max(dim=-1)
            letters = ids != processor.tokenizer.pad_token_id  # type: ignore[attr-defined]
            sure = float(best[letters].mean()) if bool(letters.any()) else 0.0
            text = str(processor.decode(ids)).strip()  # type: ignore[attr-defined]
        if not text:
            raise ValueError("No words were recognized. Speak a little slower and closer.")
        if sure < GUESS:
            raise ValueError(
                "The words were not clear. Speak closer to the microphone, a little "
                "slower, in a quiet place, or type the sentence."
            )
        if sure < SURE:
            raise UnsureError(text)
        return text
