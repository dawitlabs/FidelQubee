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
noise.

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


class RecognizerUnavailableError(RuntimeError):
    """The recognizer or an adapter is not in the local cache, or PyTorch is absent."""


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
    if rate != SAMPLING_RATE:
        length = round(len(audio) * SAMPLING_RATE / rate)
        audio = np.interp(
            np.linspace(0, len(audio) - 1, length), np.arange(len(audio)), audio
        ).astype(np.float32)
    return audio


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

        :raises ValueError: for a recording that is too short, too long, silent,
            or in which no words were recognized.
        :raises RecognizerUnavailableError: if the model or adapter is missing.
        """
        audio = to_model_audio(rate, samples)
        with self._lock:
            model, processor = self._use(language)
            import torch  # noqa: PLC0415

            inputs = processor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")  # type: ignore[operator]
            with torch.inference_mode():
                logits = model(**inputs).logits  # type: ignore[operator]
            ids = torch.argmax(logits, dim=-1)[0]
            text = str(processor.decode(ids)).strip()  # type: ignore[attr-defined]
        if not text:
            raise ValueError("No words were recognized. Speak a little slower and closer.")
        return text
