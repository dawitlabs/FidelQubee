"""Read a translation aloud: Meta's MMS text-to-speech, one pinned voice per language.

**Two voices, both pinned.** :data:`VOICES` names the Hugging Face repository and
the exact revision for Amharic and for Afaan Oromoo, the same way the
translation checkpoint is pinned. The Oromo voice is MMS's ``orm`` (Oromo as a
macrolanguage), which is the closest MMS offers to the ``gaz_Latn`` West Central
Oromo the translator writes.

**Nothing is downloaded while the page runs.** A voice loads from the local
Hugging Face cache only; ``make download-voices`` fetches both once. A missing
voice raises :class:`VoiceUnavailableError` with that instruction, so a page can say
so instead of reaching the network.

**The Amharic voice reads Latin letters.** It was trained on romanized text, so
its tokenizer has no Ethiopic characters and would silently drop every one,
leaving nothing to say. Text for a voice that declares ``is_uroman`` is first
romanized with ``uroman``, the romanizer named on the model card: ሰላም ለሁላችሁ
becomes ``salaame lahulaachehu``. Qubee is already Latin and passes unchanged.

Licences: both voices are CC-BY-NC-4.0, which permits this non-commercial
research use. uroman is MIT-style and asks that publications acknowledge it; see
``docs/methodology/ethics-and-licensing.md``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fidelqubee.tokenization.pretrained import AMHARIC, GAZ

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class Voice:
    """A text-to-speech checkpoint at an exact revision."""

    repo_id: str
    revision: str


VOICES: dict[str, Voice] = {
    AMHARIC: Voice("facebook/mms-tts-amh", "e366aee5e22a72b9a3333e081ddafb234538d9bb"),
    GAZ: Voice("facebook/mms-tts-orm", "487e44363b7b3e1b6eea1deeeeb77fd8eb89e1c8"),
}


class VoiceUnavailableError(RuntimeError):
    """A voice is not in the local cache, or its romanizer is not installed."""


def spoken_text(text: str, *, romanize: Callable[[str], str] | None) -> str:
    """The text a voice is given: lines joined by spaces, romanized if the voice needs it.

    :raises ValueError: for text with nothing to say.
    """
    joined = " ".join(line.strip() for line in text.splitlines() if line.strip())
    if not joined:
        raise ValueError("There is no text to read aloud. Translate something first.")
    return romanize(joined) if romanize else joined


def to_pcm16(waveform: npt.NDArray[np.float32]) -> npt.NDArray[np.int16]:
    """Float samples in [-1, 1] as 16-bit PCM, clipping anything outside."""
    import numpy as np  # noqa: PLC0415

    return (np.clip(waveform, -1.0, 1.0) * 32767).astype(np.int16)


@dataclass
class Speaker:
    """Loads each voice the first time it is asked for, then keeps it."""

    voices: dict[str, Voice] = field(default_factory=lambda: dict(VOICES))
    _loaded: dict[str, tuple[object, object]] = field(default_factory=dict, repr=False)
    _romanizer: Callable[[str], str] | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def warm(self) -> None:
        """Load every voice and the romanizer now, so the first request is not the slow one.

        Meant for a background thread at start-up. A voice that is missing is
        left for :meth:`speak` to report, so warming never fails.
        """
        for language in self.voices:
            try:
                tokenizer, _ = self._load(language)
                if getattr(tokenizer, "is_uroman", False):
                    self._romanize()
            except VoiceUnavailableError:
                continue

    def _load(self, language: str) -> tuple[object, object]:
        with self._lock:
            return self._load_unlocked(language)

    def _load_unlocked(self, language: str) -> tuple[object, object]:
        if language in self._loaded:
            return self._loaded[language]
        voice = self.voices.get(language)
        if voice is None:
            raise VoiceUnavailableError(f"There is no voice for {language}.")
        try:
            from transformers import AutoTokenizer, VitsModel  # noqa: PLC0415
        except ImportError as error:
            raise VoiceUnavailableError(
                "Reading aloud needs the training stack (PyTorch and transformers)."
            ) from error
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                voice.repo_id, revision=voice.revision, local_files_only=True
            )
            model = VitsModel.from_pretrained(
                voice.repo_id, revision=voice.revision, local_files_only=True
            ).eval()
        except OSError as error:
            raise VoiceUnavailableError(
                f"The voice {voice.repo_id} is not downloaded. Run `make download-voices` "
                "once, with an internet connection."
            ) from error
        self._loaded[language] = (tokenizer, model)
        return tokenizer, model

    def _romanize(self) -> Callable[[str], str]:
        with self._lock:
            return self._romanize_unlocked()

    def _romanize_unlocked(self) -> Callable[[str], str]:
        if self._romanizer is None:
            try:
                import uroman  # noqa: PLC0415
            except ImportError as error:
                raise VoiceUnavailableError(
                    "The Amharic voice needs the uroman romanizer: pip install uroman"
                ) from error
            self._romanizer = uroman.Uroman().romanize_string
        return self._romanizer

    def speak(self, text: str, language: str) -> tuple[int, npt.NDArray[np.int16]]:
        """Read ``text`` in ``language``: the sampling rate and 16-bit samples.

        :raises ValueError: for text with nothing to say, or nothing the voice can
            pronounce.
        :raises VoiceUnavailableError: if the voice or its romanizer is missing.
        """
        tokenizer, model = self._load(language)
        import torch  # noqa: PLC0415

        romanize = self._romanize() if getattr(tokenizer, "is_uroman", False) else None
        said = spoken_text(text, romanize=romanize)
        inputs = tokenizer(said, return_tensors="pt")  # type: ignore[operator]
        if inputs["input_ids"].numel() == 0:
            raise ValueError(
                "The voice cannot pronounce any of this text: it has no letters, only "
                "numbers, punctuation or symbols."
            )
        # VITS draws noise for its duration predictor and waveform; a fixed seed
        # makes the same text sound the same every time it is played.
        torch.manual_seed(0)
        with torch.inference_mode():
            waveform = model(**inputs).waveform[0].numpy()  # type: ignore[operator]
        rate = int(model.config.sampling_rate)  # type: ignore[attr-defined]
        return rate, to_pcm16(waveform)
