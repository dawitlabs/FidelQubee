"""Direct Amharic <-> Afaan Oromoo inference: one model, one tokenizer, one session.

**What this module refuses to do.** There is no English pivot, no external
translation service, no language fallback and no sampling in the deterministic
baseline. Exactly two directions exist, named in :data:`DIRECTIONS`, and a
direction is an object rather than a pair of strings a caller assembles, because
a reversed pair of strings is a valid pair of strings.

**The language state problem.** NLLB's tokenizer holds ``src_lang`` and
``tgt_lang`` as mutable attributes, so a session that translates one direction
and then the other is one assignment away from encoding the second batch with
the first batch's source language, silently. :meth:`TranslationSession.translate`
therefore sets the language on every call and then *verifies the encoded tensor*
rather than trusting the assignment: the first input id has to be the source
language's id, or nothing is generated. That check costs one comparison per
batch and is the only thing standing between a direction bug and a plausible
BLEU score.

**Loading happens once.** The model and tokenizer are constructed in
:meth:`TranslationSession.load` and reused for every sentence. Cold load is
measured separately from warm inference because they differ by three orders of
magnitude, and reporting an average over both would describe neither.
"""

from __future__ import annotations

import functools
import math
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from fidelqubee.inference.artifacts import ModelArtifacts, resolve
from fidelqubee.normalization.amharic import AmharicNormalizer
from fidelqubee.normalization.oromo import OromoNormalizer
from fidelqubee.normalization.rules import NormalizationResult, Rule
from fidelqubee.tokenization.pretrained import (
    AMHARIC,
    GAZ,
    load_nllb,
    token_id,
    verify_language_ids,
)

if TYPE_CHECKING:
    # The training stack is needed to *load* and *run* a session, never to
    # describe one. Every name here is an annotation: the two dataclass fields,
    # the tensor parameters of the padding helpers, and the tokenizer passed to
    # the vocabulary check. The three methods that genuinely touch torch or
    # transformers at run time import them where they do, which is what this
    # module already does for peft.
    #
    # Keeping them at module scope put torch behind `import session`, and this
    # module holds the direction, preparation and generation value types that
    # the rest of the tree reads -- so a module-scope import here meant six test
    # modules could not even be collected without the training stack, and
    # `tests/test_r06_chala.py` already treats torch reachable from this
    # module's import side as the defect it is.
    import torch
    from peft import PeftModel
    from transformers import NllbTokenizer
    from transformers.modeling_utils import PreTrainedModel


def _inference_mode[**P, R](method: Callable[P, R]) -> Callable[P, R]:
    """``torch.inference_mode()`` as a decorator that resolves torch when called.

    ``@torch.inference_mode()`` reads the attribute while the class body is being
    executed, which is to say at import, and that is the one torch reference in
    this module that no amount of deferring inside a method would remove. This
    wrapper is the same context manager around the same call, entered on each
    invocation rather than once at decoration.
    """

    @functools.wraps(method)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        import torch  # noqa: PLC0415

        with torch.inference_mode():
            return method(*args, **kwargs)

    return wrapper


def _torch_threads() -> int:
    """The intra-op thread count, read where it is reported.

    Only :meth:`TranslationSession.describe` wants it, and a session that exists
    has already imported torch, so this never pays an import it would not pay.
    """
    import torch  # noqa: PLC0415

    return int(torch.get_num_threads())


LENGTH_RATIO = 2.0
"""The output-length ratio the translator uses: see :attr:`GenerationSettings.length_ratio`.

Measured on FLORES-200 dev and devtest, 4,036 sentence pairs in both directions:
no reference translation is longer than 1.98 times its source in tokens, and the
median is 1.07 (Amharic to Afaan Oromoo) and 0.94 (the other way). Twice the
source plus :data:`LENGTH_MARGIN` therefore never cuts a translation of normal
length."""

LENGTH_MARGIN = 16
"""Tokens added to the ratio limit, so a one-word input may still be answered in a phrase."""

NO_REPEAT_NGRAM = 4
"""The translator never writes the same four tokens twice in one sentence.

NLLB-200 at 600M sometimes falls into a loop, writing one word until the length
limit: 3 of 200 FLORES-200 dev sentences did. Blocking a repeated 4-gram stops
the loop where it starts. Measured on 100 dev sentences each way with the
translator's 8-bit weights, chrF++ rose by 1.06 (95% interval 0.17 to 2.21) from
Amharic to Afaan Oromoo and by 0.13 (-0.27 to 0.55) the other way. Benchmarks
keep 0, the setting every reported score used."""

FULL_PRECISION = "float32"
INT8 = "int8"

WARM_UP: tuple[tuple[str, str], ...] = (("ሰላም ለሁላችሁ", AMHARIC), ("Akkam jirtu?", GAZ))
"""One short sentence per source language, translated once by :meth:`TranslationSession.warm`."""

MAX_INPUT_TOKENS = 512
"""Input length ceiling, in content tokens.

The checkpoint's ``max_position_embeddings`` is 1024 and the tokenizer's
``model_max_length`` is 1024, so this is a project limit and not a model one. It
is deliberately half the model's: no sentence in any benchmark or corpus here
comes close, and a 1024-token input on four CPU cores costs minutes. Truncation
is reported per sentence rather than silently accepted."""


class QuantizationUnavailableError(RuntimeError):
    """This torch cannot store the model's weights as 8-bit integers."""


def quantize_weights(model: PreTrainedModel | PeftModel) -> PreTrainedModel | PeftModel:
    """Store the weights of the layers that run for every token as 8-bit integers, in place.

    **Why it is fast.** Generating one token reads every decoder weight and the
    1024 x 256,206 output projection once, to do very little arithmetic with each,
    so on a CPU the time goes into moving weights from memory. 8-bit weights are a
    quarter of the bytes. Activations are quantized on the fly for each call
    (dynamic quantization), so nothing needs calibrating, and each output row of a
    weight has its own scale (per channel), which is what keeps the output
    projection's 256,206 rows apart.

    **What stays in full precision.** The encoder, and the decoder's
    cross-attention keys and values over its output, run once per sentence
    rather than once per token, so quantizing them buys little time. Measured on
    100 FLORES-200 dev sentences each way, keeping them in 32 bits changed
    chrF++ against the full-precision model by -0.66 (Amharic to Afaan Oromoo)
    and +0.01 (the other way), where quantizing every layer changed it by -0.50
    and -0.48; all four intervals include zero.

    **Why it is never used for a benchmark.** It changes the numbers the model
    computes, slightly, and a reported score has to be of the published
    checkpoint. Chapter 14 of the final report turned it down for that reason
    and named it as the right step for a translator people use, which is this.

    A LoRA adapter's own small matrices keep full precision: PEFT reads their
    ``weight`` tensors directly, and they are a negligible share of the work. The
    layers they adapt are quantized, so switching the adapter off still gives
    the published checkpoint, in 8 bits.

    :raises QuantizationUnavailableError: if this torch has no dynamic
        quantization, which it deprecates in favour of a separate package.
    """
    import torch  # noqa: PLC0415

    try:
        from torch.ao.quantization import (  # noqa: PLC0415
            per_channel_dynamic_qconfig,
            quantize_dynamic,
        )
    except ImportError as error:
        raise QuantizationUnavailableError(
            f"torch {torch.__version__} has no dynamic quantization ({error})"
        ) from error
    if not {"x86", "fbgemm"} & set(torch.backends.quantized.supported_engines):
        raise QuantizationUnavailableError(
            "this CPU has no 8-bit matrix kernels in torch: "
            f"{torch.backends.quantized.supported_engines}"
        )
    layers = {
        name: per_channel_dynamic_qconfig
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and not _is_lora_matrix(name)
        and _runs_per_token(name)
    }
    with warnings.catch_warnings():
        # torch warns that this API is deprecated, once per process. It still
        # works, and the error above is what happens when it stops existing.
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.filterwarnings("ignore", message=r"torch\.quantize_per_", category=UserWarning)
        try:
            # torch leaves quantize_dynamic unannotated.
            quantized = quantize_dynamic(  # type: ignore[no-untyped-call]
                model, layers, dtype=torch.qint8, inplace=True
            )
        except (RuntimeError, NotImplementedError) as error:
            raise QuantizationUnavailableError(f"quantization failed: {error}") from error
    return quantized  # type: ignore[no-any-return]


def _is_lora_matrix(name: str) -> bool:
    return any(part.startswith("lora_") for part in name.split("."))


def _runs_per_token(name: str) -> bool:
    """Whether a linear layer runs once for every generated token.

    The output projection and the decoder do. The encoder does not, and neither
    do the decoder's cross-attention key and value projections, which read the
    encoder's output once and are cached. A PEFT wrapper's ``base_layer`` is
    judged by the layer it wraps.
    """
    parts = name.removesuffix(".base_layer").split(".")
    if parts[-1] == "lm_head":
        return True
    if "decoder" not in parts:
        return False
    return parts[-2:] not in (["encoder_attn", "k_proj"], ["encoder_attn", "v_proj"])


class DirectionError(ValueError):
    """A translation direction this project does not support was requested."""


class LanguageStateError(RuntimeError):
    """An encoded batch does not carry the source language it was asked for."""


@dataclass(frozen=True, slots=True)
class Direction:
    """One of exactly two supported translation directions."""

    source: str
    target: str

    @property
    def name(self) -> str:
        return f"{self.source}->{self.target}"

    @property
    def reversed_name(self) -> str:
        return f"{self.target}->{self.source}"


AMH_TO_GAZ = Direction(AMHARIC, GAZ)
GAZ_TO_AMH = Direction(GAZ, AMHARIC)
DIRECTIONS: tuple[Direction, ...] = (AMH_TO_GAZ, GAZ_TO_AMH)


def direction(name: str) -> Direction:
    """Parse ``"amh_Ethi->gaz_Latn"``.

    :raises DirectionError: for anything else, including the English pairs the
        checkpoint would happily accept. The refusal is the point: this project
        has no English pivot, so a request for one is a bug and not a feature.
    """
    for candidate in DIRECTIONS:
        if name == candidate.name:
            return candidate
    supported = ", ".join(d.name for d in DIRECTIONS)
    raise DirectionError(f"{name!r} is not a supported direction. Supported: {supported}.")


@dataclass(frozen=True, slots=True)
class Preparation:
    """How source text is normalized before encoding, if at all.

    The raw input is always retained on the :class:`Translation`, so
    normalization is an auditable transformation rather than a replacement, and
    a normalized variant can be compared against raw on development data
    without re-reading the corpus.

    :param fold_homophones: Amharic Fidel homophone folding, which is lossy and
        irreversible. Off in every variant used for a reported baseline: NLLB
        was trained on unfolded Amharic, so folding moves the input away from
        the distribution the checkpoint knows. Available because Phase F asks
        for the comparison to be measured rather than asserted.
    :param wordspace_punctuation: read Amharic ፡፡ as the full stop ። and ፡
        between digits as a time's colon, instead of turning both into spaces.
        See :data:`PUNCTUATED`.
    """

    name: str
    normalize: bool
    fold_homophones: bool = False
    wordspace_punctuation: bool = False

    def _amharic(self) -> AmharicNormalizer:
        return AmharicNormalizer(
            fold_homophones=self.fold_homophones,
            wordspace_punctuation=self.wordspace_punctuation,
        )

    def rules(self, language: str) -> tuple[Rule, ...]:
        """The rules this preparation runs on ``language``, in order; none for raw."""
        if not self.normalize:
            return ()
        if language == AMHARIC:
            return self._amharic().rules
        return OromoNormalizer(lowercase=False).rules

    def audit(self, text: str, language: str) -> NormalizationResult:
        """Prepare ``text`` and keep the per-rule record of what changed.

        :meth:`prepare` is this method's ``text``, so a page or report that
        shows the audit shows exactly what the model was given.
        """
        if not self.normalize:
            return NormalizationResult(raw=text, text=text, applied=())
        if language == AMHARIC:
            return self._amharic().normalize(text)
        return OromoNormalizer(lowercase=False).normalize(text)

    def prepare(self, text: str, language: str) -> str:
        return self.audit(text, language).text

    def describe(self) -> dict[str, object]:
        # Named only when on, so the three preparations that existed before it
        # keep the configuration hash their predictions were stored under.
        punctuation = {"reads_wordspace_punctuation": True} if self.wordspace_punctuation else {}
        return {
            "name": self.name,
            "normalizes_input": self.normalize,
            "folds_amharic_homophones": self.fold_homophones,
            "modifies_references": False,
            **punctuation,
        }


RAW = Preparation("raw", normalize=False)
CONSERVATIVE = Preparation("conservative", normalize=True)
FOLDED = Preparation("folded", normalize=True, fold_homophones=True)
PUNCTUATED = Preparation("punctuated", normalize=True, wordspace_punctuation=True)
"""Conservative, and Amharic ፡፡ and 9፡30 read as ። and 9:30: what the translator uses.

FLORES-200 writes ፡፡ for ። on 41 of its 997 Amharic dev lines, and ፡ in times.
:data:`CONSERVATIVE` turns both into spaces, so the sentence loses its end and the
time becomes two numbers. On the 54 dev lines with ፡, translated to Afaan Oromoo
with the translator's settings, this preparation raised chrF++ by 0.89 (95%
interval -0.76 to 2.32) and improved 36 sentences against 17. Benchmarks keep
:data:`CONSERVATIVE`, the preparation every reported score used."""
PREPARATIONS: tuple[Preparation, ...] = (RAW, CONSERVATIVE, FOLDED, PUNCTUATED)


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """Deterministic decoding parameters.

    There is no ``do_sample`` field. Sampling is not a setting this class can
    express, because the primary baseline has to be reproducible and a sampled
    baseline is not; a sampling experiment would be a separate, labelled thing.
    """

    num_beams: int = 4
    max_new_tokens: int = 200
    length_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    early_stopping: bool = True
    length_ratio: float | None = None
    """Stop at ``length_ratio`` times the longest input's tokens, plus
    :data:`LENGTH_MARGIN`, when that is below ``max_new_tokens``.

    ``None`` keeps the fixed limit alone, as every reported benchmark ran. A
    translation that runs past twice its source's length has stopped translating
    and is repeating itself, and a fixed 200-token limit lets a 20-token sentence
    spend ten times its normal time doing that. See :data:`LENGTH_RATIO`."""

    @property
    def strategy(self) -> str:
        return "greedy" if self.num_beams == 1 else f"beam{self.num_beams}"

    def new_token_limit(self, input_tokens: int) -> int:
        """The most tokens a batch whose longest input is ``input_tokens`` may generate."""
        if self.length_ratio is None:
            return self.max_new_tokens
        return min(self.max_new_tokens, math.ceil(self.length_ratio * input_tokens) + LENGTH_MARGIN)

    def to_kwargs(self) -> dict[str, object]:
        return {
            "num_beams": self.num_beams,
            "max_new_tokens": self.max_new_tokens,
            "length_penalty": self.length_penalty,
            "no_repeat_ngram_size": self.no_repeat_ngram_size,
            "early_stopping": self.early_stopping and self.num_beams > 1,
            "do_sample": False,
        }

    def describe(self) -> dict[str, object]:
        # The ratio is named only when set, so every configuration that existed
        # before it keeps the hash its predictions were stored under.
        ratio = {} if self.length_ratio is None else {"length_ratio": self.length_ratio}
        return {"strategy": self.strategy, **self.to_kwargs(), **ratio}


@dataclass(frozen=True, slots=True)
class Translation:
    """One translation and everything needed to reproduce or distrust it.

    :param forced_bos_token_id: the decoder's first forced token, which is the
        target language. Recorded per translation rather than per run: it is the
        single value that decides what language comes out, and a run-level
        record cannot show that it was right for *this* sentence.
    :param truncated: whether the source exceeded :data:`MAX_INPUT_TOKENS`. A
        truncated input produces a translation of part of the sentence, which is
        a different thing from a bad translation and is never merged with one.
    """

    example_id: str
    source: str
    prepared_source: str
    direction_name: str
    text: str
    input_ids: tuple[int, ...]
    generated_ids: tuple[int, ...]
    source_language_id: int
    forced_bos_token_id: int
    truncated: bool
    seconds: float
    new_token_limit: int | None = None
    """The most tokens generation was allowed for this sentence's batch, when known."""

    @property
    def input_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def generated_tokens(self) -> int:
        return len(self.generated_ids)

    @property
    def normalization_changed_input(self) -> bool:
        return self.source != self.prepared_source

    def reached_limit(self, fallback: int) -> bool:
        """Whether generation stopped at its length limit rather than at an end token.

        ``fallback`` is used when the limit was not recorded.
        """
        limit = self.new_token_limit if self.new_token_limit is not None else fallback
        return self.generated_tokens >= limit

    def describe(self) -> dict[str, object]:
        return {
            "example_id": self.example_id,
            "direction": self.direction_name,
            "source": self.source,
            "prepared_source": self.prepared_source,
            "normalization_changed_input": self.normalization_changed_input,
            "output": self.text,
            "input_tokens": self.input_tokens,
            "generated_tokens": self.generated_tokens,
            "source_language_id": self.source_language_id,
            "forced_bos_token_id": self.forced_bos_token_id,
            "truncated": self.truncated,
            "seconds": round(self.seconds, 4),
        }


@dataclass
class SessionTimings:
    """Cold load costs, measured once, kept apart from warm inference."""

    tokenizer_seconds: float = 0.0
    model_seconds: float = 0.0
    quantize_seconds: float = 0.0
    warm_seconds: float = 0.0
    generation_calls: int = 0
    sentences: int = 0
    generation_seconds: float = 0.0

    @property
    def cold_load_seconds(self) -> float:
        return self.tokenizer_seconds + self.model_seconds + self.quantize_seconds

    def describe(self) -> dict[str, object]:
        return {
            "cold_tokenizer_load_seconds": round(self.tokenizer_seconds, 4),
            "cold_model_load_seconds": round(self.model_seconds, 4),
            "cold_quantize_seconds": round(self.quantize_seconds, 4),
            "cold_load_seconds": round(self.cold_load_seconds, 4),
            "warm_up_seconds": round(self.warm_seconds, 4),
            "generation_calls": self.generation_calls,
            "sentences_translated": self.sentences,
            "generation_seconds": round(self.generation_seconds, 4),
            "seconds_per_sentence": (
                round(self.generation_seconds / self.sentences, 4) if self.sentences else None
            ),
        }


@dataclass
class TranslationSession:
    """A loaded model and tokenizer, reused across every sentence.

    Construct with :meth:`load`. The constructor is not the entry point because
    a session is only valid once its language ids have been checked against the
    checkpoint, and a dataclass ``__init__`` cannot refuse.
    """

    model: PreTrainedModel | PeftModel
    tokenizer: NllbTokenizer
    artifacts: ModelArtifacts
    preparation: Preparation
    settings: GenerationSettings
    timings: SessionTimings = field(default_factory=SessionTimings)
    adapter: dict[str, object] | None = None
    """Identity of a loaded LoRA adapter, or ``None`` for the pretrained model.

    Carried on the session rather than kept by the caller because it belongs in
    :func:`fidelqubee.evaluation.runner.configuration_hash`. Without it a
    baseline run and an adapted run over the same benchmark and the same
    generation settings hash identically, and ``--resume`` would read one
    model's predictions into the other's file."""
    weights: str = FULL_PRECISION
    """How the linear layers' weights are stored: :data:`FULL_PRECISION` or :data:`INT8`."""
    quantization_note: str | None = None
    """Why quantization was asked for and not applied, or ``None``."""

    @classmethod
    def load(
        cls,
        *,
        artifacts: ModelArtifacts | None = None,
        tokenizer_dir: Path | None = None,
        preparation: Preparation = CONSERVATIVE,
        settings: GenerationSettings | None = None,
        threads: int | None = None,
        adapter: Path | None = None,
        quantize: bool = False,
    ) -> TranslationSession:
        """Load the checkpoint once and validate its language conditioning.

        :param tokenizer_dir: the pinned tokenizer artifacts. Defaults to the
            repository's, which :func:`load_nllb` verifies against the published
            ids; the checkpoint snapshot's own copy is byte-identical and either
            is acceptable.
        :param threads: intra-op thread count. Left alone when ``None``, so the
            default is torch's rather than a guess of this module's.
        :param adapter: a PEFT adapter directory holding a
            ``fidelqubee-adapter.json`` card. The card's base repository,
            revision and weight digest are checked against the loaded
            checkpoint before the adapter is attached, because PEFT checks
            none of them and an adapter on the wrong base translates badly for
            a reason no artifact would record.
        :param quantize: store the linear layers' weights as 8-bit integers,
            for the translator and never for a benchmark: see :func:`quantize_weights`.
            If this torch cannot, the session keeps full precision and says why
            in :attr:`quantization_note`.
        :raises LanguageIdMismatchError: if the tokenizer's language ids
            disagree with the published checkpoint, which is Round 04's defect
            and is rejected here before any weight is read.
        :raises AdapterError: if the adapter's card names a different base.
        """
        import torch  # noqa: PLC0415
        from transformers import AutoModelForSeq2SeqLM  # noqa: PLC0415

        if threads is not None:
            torch.set_num_threads(threads)
        inventory = artifacts or resolve()
        timings = SessionTimings()

        start = time.perf_counter()
        tokenizer, _ = load_nllb(tokenizer_dir) if tokenizer_dir else load_nllb()
        timings.tokenizer_seconds = time.perf_counter() - start

        verify_language_ids(tokenizer)
        _check_against_model_vocabulary(tokenizer, inventory)

        start = time.perf_counter()
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(inventory.snapshot),
            local_files_only=True,
            dtype=torch.float32,
        )
        identity: dict[str, object] | None = None
        if adapter is not None:
            # Imported here, not at module scope: peft belongs to the training
            # extra, and an evaluation-only install must still load a session.
            from peft import PeftModel  # noqa: PLC0415

            from fidelqubee.training.adapter import AdapterCard, assert_compatible  # noqa: PLC0415

            card = AdapterCard.read(adapter)
            assert_compatible(card, inventory)
            model = PeftModel.from_pretrained(model, str(adapter))
            identity = {
                "directory": str(adapter),
                "run_id": card.run_id,
                "adapter_sha256": card.adapter_sha256,
                "experiment_config_hash": card.experiment_config_hash,
                "training_manifest_hash": card.training_manifest_hash,
                "trainable_parameters": card.trainable_parameters,
            }
        model.eval()
        timings.model_seconds = time.perf_counter() - start

        weights, note = FULL_PRECISION, None
        if quantize:
            start = time.perf_counter()
            try:
                model = quantize_weights(model)
                weights = INT8
            except QuantizationUnavailableError as error:
                note = str(error)
            timings.quantize_seconds = time.perf_counter() - start

        return cls(
            model=model,
            tokenizer=tokenizer,
            artifacts=inventory,
            preparation=preparation,
            settings=settings or GenerationSettings(),
            timings=timings,
            adapter=identity,
            weights=weights,
            quantization_note=note,
        )

    def language_id(self, language: str) -> int:
        return token_id(self.tokenizer, language)

    def count_tokens(self, text: str, language: str) -> int:
        """The untruncated length of ``text`` as prepared for translation from ``language``.

        Every language code is one token, so the count is the same in either
        direction and the tokenizer's language state is left alone.
        """
        return len(self.tokenizer(self.preparation.prepare(text, language))["input_ids"])

    def subwords(self, translation: Translation) -> tuple[str, ...]:
        """The pieces the model read, without the language code and end token."""
        return self.tokens(translation.input_ids)[1:-1]

    def tokens(self, ids: Sequence[int]) -> tuple[str, ...]:
        """Each token id as the vocabulary piece it stands for, special tokens included."""
        return tuple(str(piece) for piece in self.tokenizer.convert_ids_to_tokens(list(ids)))

    @property
    def vocabulary_size(self) -> int:
        """How many pieces the tokenizer knows, language codes and special tokens included."""
        return len(self.tokenizer)

    def warm(self) -> None:
        """Translate one short sentence each way, so a user's first sentence is not the slowest.

        The first generation in a process pays once for things the rest reuse:
        weight pages read back from disk or swap, and the matrix kernels' set-up.
        Its time is kept in :attr:`SessionTimings.warm_seconds`, apart from the
        generation counts, which stay the user's.
        """
        before = replace(self.timings)
        start = time.perf_counter()
        for text, language in WARM_UP:
            self.translate([text], AMH_TO_GAZ if language == AMHARIC else GAZ_TO_AMH)
        self.timings = replace(before, warm_seconds=time.perf_counter() - start)

    def translate_with_base(
        self, texts: Sequence[str], target: Direction
    ) -> tuple[Translation, ...]:
        """Translate with the adapter switched off, which is the published checkpoint.

        The adapter's weights are kept apart from the frozen ones, so this needs
        no second model in memory.

        :raises ValueError: if the session has no adapter to switch off.
        """
        from peft import PeftModel  # noqa: PLC0415

        if not isinstance(self.model, PeftModel):
            raise ValueError("this session already runs the published checkpoint")
        with self.model.disable_adapter():
            return self.translate(texts, target)

    @_inference_mode
    def translate(
        self,
        texts: Sequence[str],
        target: Direction,
        *,
        settings: GenerationSettings | None = None,
        example_ids: Sequence[str] | None = None,
    ) -> tuple[Translation, ...]:
        """Translate a batch in one direction with one generation call.

        :param example_ids: stable identifiers, defaulting to positional ones.
            Supplied by the benchmark runner so a prediction can never be
            matched to a reference by position alone.
        :raises LanguageStateError: if the encoded batch does not begin with the
            requested source language's id.
        :raises ValueError: on an empty batch or an empty sentence, neither of
            which has a translation and both of which generate fluent output if
            allowed through.
        """
        if not texts:
            raise ValueError("nothing to translate: the batch is empty")
        blank = [i for i, text in enumerate(texts) if not text.strip()]
        if blank:
            raise ValueError(
                f"sentences at {blank} are empty or whitespace. An empty source has no "
                "translation, and the model will invent a fluent sentence for it."
            )

        active = settings or self.settings
        ids = (
            tuple(example_ids)
            if example_ids is not None
            else tuple(str(i) for i in range(len(texts)))
        )
        if len(ids) != len(texts):
            raise ValueError(f"{len(ids)} example ids for {len(texts)} sentences")

        prepared = [self.preparation.prepare(text, target.source) for text in texts]
        source_id = self.language_id(target.source)
        forced = self.language_id(target.target)

        self.tokenizer.src_lang = target.source
        self.tokenizer.tgt_lang = target.target
        encoded = self.tokenizer(
            prepared,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )
        _check_source_language(encoded["input_ids"], encoded["attention_mask"], source_id, target)

        longest = int(encoded["attention_mask"].sum(dim=1).max())
        limit = active.new_token_limit(longest)
        start = time.perf_counter()
        # The ignore below is unavoidable: Transformers 5 declares `generate`
        # on GenerationMixin with `self` typed as a Protocol it exports only
        # from a private module, so through PreTrainedModel the attribute
        # resolves via nn.Module.__getattr__ to Tensor | Module. The concrete
        # model class does not satisfy that Protocol either (`device` and
        # `dtype` are read-only there), so no public type both annotates this
        # call and accepts a real model.
        generated = self.model.generate(  # type: ignore[operator]
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            forced_bos_token_id=forced,
            **(active.to_kwargs() | {"max_new_tokens": limit}),
        )
        elapsed = time.perf_counter() - start

        self.timings.generation_calls += 1
        self.timings.sentences += len(texts)
        self.timings.generation_seconds += elapsed

        decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
        share = elapsed / len(texts)
        return tuple(
            Translation(
                example_id=ids[index],
                source=texts[index],
                prepared_source=prepared[index],
                direction_name=target.name,
                text=decoded[index],
                input_ids=tuple(
                    _unpadded(encoded["input_ids"][index], encoded["attention_mask"][index])
                ),
                generated_ids=tuple(
                    _without_padding(generated[index], self.tokenizer.pad_token_id)
                ),
                source_language_id=source_id,
                forced_bos_token_id=forced,
                truncated=int(encoded["attention_mask"][index].sum()) >= MAX_INPUT_TOKENS,
                seconds=share,
                new_token_limit=limit,
            )
            for index in range(len(texts))
        )

    def describe(self) -> dict[str, object]:
        return {
            "model": self.artifacts.describe(),
            "preparation": self.preparation.describe(),
            "generation": self.settings.describe(),
            "timings": self.timings.describe(),
            "adapter": self.adapter,
            "fine_tuned": self.adapter is not None,
            "weights": self.weights,
            "quantization_note": self.quantization_note,
            "max_input_tokens": MAX_INPUT_TOKENS,
            "torch_threads": _torch_threads(),
            "language_ids": {language: self.language_id(language) for language in (AMHARIC, GAZ)},
        }


def _check_against_model_vocabulary(tokenizer: NllbTokenizer, inventory: ModelArtifacts) -> None:
    """Both language ids must be distinct and index a real embedding row.

    The configuration's ``vocab_size`` is 256,206 while the tokenizer reports
    256,204, so the checkpoint carries two padded rows the tokenizer cannot
    name. Checking against the smaller number would be the useful check and
    checking against the larger one is the correct one: an id inside the
    embedding is loadable, and an id inside the tokenizer is nameable. Both hold
    here, and the assertion is written against the embedding because that is
    what indexing would fail on.
    """
    amharic, oromo = token_id(tokenizer, AMHARIC), token_id(tokenizer, GAZ)
    if amharic == oromo:
        raise LanguageStateError(
            f"both project languages resolve to id {amharic}, so the two directions "
            "would be identical"
        )
    for language, value in ((AMHARIC, amharic), (GAZ, oromo)):
        if not 0 <= value < inventory.vocabulary_size:
            raise LanguageStateError(
                f"{language} is id {value}, outside the checkpoint's "
                f"{inventory.vocabulary_size} embedding rows"
            )
        if value == tokenizer.unk_token_id:
            raise LanguageStateError(f"{language} resolves to the unknown token")


def _check_source_language(
    input_ids: torch.Tensor, mask: torch.Tensor, expected: int, target: Direction
) -> None:
    """Verify the encoded tensor, not the attribute that was supposed to set it."""
    first = {int(row[0]) for row in input_ids}
    if first != {expected}:
        raise LanguageStateError(
            f"encoding for {target.name} should begin with {expected} "
            f"({target.source}) on every row, found {sorted(first)}. The tokenizer's "
            "language state did not take effect, so this batch would have been "
            f"translated as though it were {target.reversed_name} or another pair."
        )
    if int(mask.sum()) == 0:
        raise LanguageStateError("every position is masked out; nothing would be read")


def _unpadded(row: torch.Tensor, mask: torch.Tensor) -> list[int]:
    return [int(value) for value, keep in zip(row, mask, strict=True) if int(keep)]


def _without_padding(row: torch.Tensor, pad: int | None) -> list[int]:
    values = [int(value) for value in row]
    if pad is None:
        return values
    while len(values) > 1 and values[-1] == pad:
        values.pop()
    return values
