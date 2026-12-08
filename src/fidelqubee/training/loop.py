"""LoRA adaptation of the pinned NLLB checkpoint, driven by ``Seq2SeqTrainer``.

Three things here are not what a tutorial would write, and each is a measured
reason rather than a preference.

**Adapter placement is classified, not assumed.** ``target_modules=["q_proj",
"v_proj"]`` is a name match over the whole module tree, so it adapts encoder
self-attention, decoder self-attention *and* decoder cross-attention at once.
That is a defensible choice for a translation adapter and a surprising one to
discover afterwards, so :func:`inventory` reads the names off the built model
and reports the counts per role. An unrecognized name raises instead of being
filed under "other".

**Development evaluation is direction-homogeneous and runs in a callback.**
``Seq2SeqTrainer``'s own ``predict_with_generate`` passes one set of generation
arguments for the whole evaluation set, so the target language token would be
forced to a single value across both directions and one of them would be scored
on output in the wrong language. The trainer's built-in evaluation is still used
-- for teacher-forced ``eval_loss``, which is cheap, correct over mixed batches
and the one number that is comparable step to step -- and generation-based
chrF++ comes from :class:`DevelopmentEvaluationCallback`, one ``generate`` call
per direction.

**Checkpoint selection is not ``load_best_model_at_end``.** The rule this round
registered is direction-balanced: a checkpoint counts as better only if neither
direction regresses against the pretrained baseline by more than a stated
tolerance, which is not expressible as a single ``metric_for_best_model``
string. Every epoch's checkpoint is kept, every epoch's per-direction score is
written to a JSON history, and :func:`fidelqubee.training.selection.select`
applies the rule afterwards over that history. The selection is then a function
of recorded numbers that can be re-run without the GPU, instead of a decision
buried inside a training process.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol, cast

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    NllbTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from fidelqubee.evaluation.metrics import score
from fidelqubee.inference.artifacts import ModelArtifacts, resolve
from fidelqubee.tokenization.pretrained import load_nllb, token_id, verify_language_ids
from fidelqubee.training.config import ExperimentConfig
from fidelqubee.training.encoding import (
    LABEL_PAD,
    EncodedExample,
    TranslationDataset,
    by_direction,
    encode,
    frozen_parameter_fingerprint,
)
from fidelqubee.training.examples import DirectionalExample

ROLE_BY_PARENT = {
    "encoder.layers": "encoder_self_attention",
    "decoder.layers.self_attn": "decoder_self_attention",
    "decoder.layers.encoder_attn": "decoder_cross_attention",
}
"""Module-path signatures to attention roles, for ``M2M100ForConditionalGeneration``.

Written as path fragments because the names are version-specific and the whole
point of :func:`inventory` is to read them rather than predict them.
"""


class TrainingError(RuntimeError):
    """A training run cannot proceed, or has produced an unusable state."""


def write_atomically(path: Path, payload: object) -> None:
    """Write JSON through a temporary file and an atomic rename.

    A run killed while rewriting its own metadata otherwise leaves a truncated
    file, and the next resume reads a configuration hash that matches nothing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(path.suffix + ".partial")
    scratch.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    scratch.replace(path)


@dataclass(frozen=True, slots=True)
class AdaptedModule:
    name: str
    role: str
    projection: str
    parameters: int


@dataclass(frozen=True, slots=True)
class ModelInventory:
    """Parameter counts and adapter placement, read off the built model."""

    total_parameters: int
    trainable_parameters: int
    adapter_tensors: int
    adapted: tuple[AdaptedModule, ...]

    @property
    def frozen_parameters(self) -> int:
        return self.total_parameters - self.trainable_parameters

    @property
    def trainable_percent(self) -> float:
        return round(100 * self.trainable_parameters / self.total_parameters, 6)

    def by_role(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for module in self.adapted:
            counts[module.role] = counts.get(module.role, 0) + 1
        return counts

    def describe(self) -> dict[str, object]:
        return {
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "frozen_parameters": self.frozen_parameters,
            "trainable_percent": self.trainable_percent,
            "adapter_tensors": self.adapter_tensors,
            "adapted_modules": len(self.adapted),
            "adapted_modules_by_role": self.by_role(),
            "adapter_parameters": sum(module.parameters for module in self.adapted),
            "measured_with": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
        }


def classify(name: str) -> str:
    """Which attention a LoRA-adapted projection belongs to.

    :raises TrainingError: for a module path this function does not recognize.
        Filing an unknown placement under "other" would let a silent
        architecture change read as a complete inventory.
    """
    if "decoder" in name and "encoder_attn" in name:
        return "decoder_cross_attention"
    if "decoder" in name and "self_attn" in name:
        return "decoder_self_attention"
    if "encoder" in name and "self_attn" in name:
        return "encoder_self_attention"
    raise TrainingError(f"cannot classify adapted module {name!r} into an attention role")


def inventory(model: torch.nn.Module) -> ModelInventory:
    """Count parameters and locate every adapter, by reading the module tree."""
    adapted: list[AdaptedModule] = []
    tensors = 0
    seen: set[str] = set()
    for name, parameter in model.named_parameters():
        if "lora_" not in name or not parameter.requires_grad:
            continue
        tensors += 1
        base = name.split(".lora_")[0]
        if base in seen:
            continue
        seen.add(base)
        adapted.append(
            AdaptedModule(
                name=base,
                role=classify(base),
                projection=base.rsplit(".", 1)[-1],
                parameters=0,
            )
        )
    sizes: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if "lora_" not in name:
            continue
        base = name.split(".lora_")[0]
        sizes[base] = sizes.get(base, 0) + parameter.numel()
    adapted = [AdaptedModule(m.name, m.role, m.projection, sizes.get(m.name, 0)) for m in adapted]
    return ModelInventory(
        total_parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        adapter_tensors=tensors,
        adapted=tuple(sorted(adapted, key=lambda m: m.name)),
    )


def lora_config(config: ExperimentConfig) -> LoraConfig:
    return LoraConfig(
        task_type="SEQ_2_SEQ_LM",
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        # LoraConfig types this as a Literal; the configuration validates the
        # same three values, so the cast asserts what __post_init__ enforced.
        bias=cast("Literal['none', 'all', 'lora_only']", config.lora_bias),
        target_modules=list(config.target_modules),
    )


def load_base(artifacts: ModelArtifacts) -> torch.nn.Module:
    """The pinned checkpoint, from the local snapshot only.

    ``local_files_only`` so a missing or corrupt cache fails here rather than
    silently fetching a different revision over the network mid-experiment.
    """
    if not artifacts.weights_present:
        raise TrainingError(
            f"{artifacts.repo_id}@{artifacts.revision} has no weight file in "
            f"{artifacts.snapshot}; acquire the checkpoint before training"
        )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(artifacts.snapshot), local_files_only=True, dtype=torch.float32
    )
    if not isinstance(model, torch.nn.Module):
        raise TrainingError(f"loaded {type(model).__name__}, not a module")
    return model


def build(
    config: ExperimentConfig, *, artifacts: ModelArtifacts | None = None
) -> tuple[PeftModel, NllbTokenizer, ModelArtifacts, ModelInventory]:
    """Load the checkpoint and tokenizer, verify conditioning, attach LoRA.

    :raises TrainingError: if the resolved checkpoint is not the revision the
        configuration names. A run against a different revision is a different
        experiment and must not inherit this one's identity.
    """
    inventory_of_files = artifacts or resolve()
    if inventory_of_files.revision != config.base_revision:
        raise TrainingError(
            f"configuration pins {config.base_revision} but the resolved snapshot is "
            f"{inventory_of_files.revision}"
        )
    tokenizer, _ = load_nllb()
    verify_language_ids(tokenizer)
    torch.set_num_threads(config.threads)
    transformers.set_seed(config.seed)
    peft_model = get_peft_model(load_base(inventory_of_files), lora_config(config))
    return peft_model, tokenizer, inventory_of_files, inventory(peft_model)


@dataclass(frozen=True, slots=True)
class GradientEvidence:
    """What one real forward, backward and optimizer step actually moved.

    Every field is measured. ``adapter_gradient_norm`` being nonzero and finite
    is the claim; the rest exist because each alone is satisfiable by a broken
    configuration. A frozen base with no gradients is also what a model with no
    adapters looks like, and a changed adapter is also what weight decay
    produces on an untouched parameter.
    """

    loss: float
    loss_is_finite: bool
    adapter_tensors_with_gradient: int
    adapter_tensors_without_gradient: int
    adapter_gradient_norm: float
    smallest_adapter_tensor_peak_gradient: float
    base_tensors_with_gradient: int
    adapter_changed_after_step: bool
    base_fingerprint_unchanged: bool
    seconds: float

    @property
    def demonstrates_adaptation(self) -> bool:
        return (
            self.loss_is_finite
            and self.adapter_tensors_without_gradient == 0
            and self.adapter_gradient_norm > 0.0
            and self.smallest_adapter_tensor_peak_gradient > 0.0
            and self.base_tensors_with_gradient == 0
            and self.adapter_changed_after_step
            and self.base_fingerprint_unchanged
        )

    def describe(self) -> dict[str, object]:
        return {
            "loss": round(self.loss, 6),
            "loss_is_finite": self.loss_is_finite,
            "adapter_tensors_with_gradient": self.adapter_tensors_with_gradient,
            "adapter_tensors_without_gradient": self.adapter_tensors_without_gradient,
            "adapter_gradient_norm": round(self.adapter_gradient_norm, 8),
            "smallest_adapter_tensor_peak_gradient": round(
                self.smallest_adapter_tensor_peak_gradient, 10
            ),
            "base_tensors_with_gradient": self.base_tensors_with_gradient,
            "adapter_changed_after_optimizer_step": self.adapter_changed_after_step,
            "base_parameters_bit_identical_after_step": self.base_fingerprint_unchanged,
            "seconds": round(self.seconds, 3),
            "demonstrates_adaptation": self.demonstrates_adaptation,
        }


def gradient_evidence(
    model: PeftModel, batch: dict[str, torch.Tensor], *, learning_rate: float
) -> GradientEvidence:
    """One real step on the real checkpoint, with before-and-after comparison.

    ``lora_B`` is zero-initialized by design, so at step zero the adapter is an
    identity and ``lora_A``'s gradient is exactly zero. A single step would
    therefore report a zero gradient on half the adapter tensors and look like a
    failure. Two steps are taken: the first moves ``lora_B`` off zero, and the
    measurement is taken on the second, where every adapter tensor should carry
    a finite nonzero gradient.
    """
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise TrainingError("no trainable parameters: nothing to measure")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)

    output = model(**batch)
    output.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    before_base = frozen_parameter_fingerprint(model)
    before_adapter = [p.detach().clone() for p in trainable]

    start = time.perf_counter()
    output = model(**batch)
    loss = float(output.loss.detach())
    output.loss.backward()

    adapter_grads = [p.grad for p in trainable]
    with_gradient = sum(1 for g in adapter_grads if g is not None)
    norm = math.sqrt(sum(float(g.pow(2).sum()) for g in adapter_grads if g is not None))
    # The smallest, across adapter tensors, of each tensor's largest absolute
    # gradient element. Positive means no adapter tensor received an all-zero
    # gradient, which is the claim; a global minimum element would be near zero
    # on any healthy tensor and would say nothing.
    peak = min((float(g.abs().max()) for g in adapter_grads if g is not None), default=0.0)
    base_with_gradient = sum(
        1 for p in model.parameters() if not p.requires_grad and p.grad is not None
    )

    optimizer.step()
    elapsed = time.perf_counter() - start

    changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(before_adapter, trainable, strict=True)
    )
    return GradientEvidence(
        loss=loss,
        loss_is_finite=math.isfinite(loss),
        adapter_tensors_with_gradient=with_gradient,
        adapter_tensors_without_gradient=len(trainable) - with_gradient,
        adapter_gradient_norm=norm,
        smallest_adapter_tensor_peak_gradient=peak,
        base_tensors_with_gradient=base_with_gradient,
        adapter_changed_after_step=changed,
        base_fingerprint_unchanged=frozen_parameter_fingerprint(model) == before_base,
        seconds=elapsed,
    )


@dataclass
class DevelopmentEvaluation:
    """One generation-based development evaluation, both directions."""

    step: int
    epoch: float
    per_direction: dict[str, dict[str, float]]
    sentences: dict[str, int]
    seconds: float
    predictions: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    @property
    def balanced(self) -> float:
        """The lower of the two directions' primary scores.

        The minimum rather than the mean, because a mean lets one direction's
        gain pay for the other's collapse and this project reports the two
        directions separately for exactly that reason.
        """
        return min(
            (scores["chrF++"] for scores in self.per_direction.values()), default=float("nan")
        )

    def describe(self) -> dict[str, object]:
        return {
            "step": self.step,
            "epoch": round(self.epoch, 4),
            "per_direction": self.per_direction,
            "sentences_per_direction": self.sentences,
            "balanced_chrf_plus": round(self.balanced, 4),
            "seconds": round(self.seconds, 2),
        }


def translate_for_development(
    model: PeftModel,
    tokenizer: NllbTokenizer,
    examples: Sequence[DirectionalExample],
    *,
    beams: int,
    max_new_tokens: int,
    max_source_tokens: int,
    batch_size: int = 8,
) -> dict[str, list[tuple[str, str, str]]]:
    """Generate one direction at a time. Returns ``(example_id, hypothesis, reference)``.

    The target language is an argument to ``generate``, so a batch holding both
    directions would force one language onto all of it. Grouping is not an
    optimization here; it is the only correct way to call this.
    """
    was_training = model.training
    model.eval()
    results: dict[str, list[tuple[str, str, str]]] = {}
    try:
        for direction, group in by_direction(examples):
            tokenizer.src_lang = direction.source
            forced = token_id(tokenizer, direction.target)
            rows: list[tuple[str, str, str]] = []
            for start in range(0, len(group), batch_size):
                chunk = group[start : start + batch_size]
                encoded = tokenizer(
                    [item.source for item in chunk],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_source_tokens,
                )
                with torch.inference_mode():
                    # transformers ships py.typed but leaves generate()
                    # unannotated, and untyped_calls_exclude covers the package
                    # only when the call resolves to it; through a PeftModel it
                    # does not.
                    generated = model.generate(  # type: ignore[no-untyped-call]
                        input_ids=encoded["input_ids"],
                        attention_mask=encoded["attention_mask"],
                        forced_bos_token_id=forced,
                        num_beams=beams,
                        max_new_tokens=max_new_tokens,
                        # The checkpoint's generation_config carries
                        # max_length=200; leaving it set alongside
                        # max_new_tokens makes Transformers log a precedence
                        # warning on every call.
                        max_length=None,
                        do_sample=False,
                    )
                decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
                rows.extend(
                    (item.example_id, hypothesis, item.target)
                    for item, hypothesis in zip(chunk, decoded, strict=True)
                )
            results[direction.name] = rows
    finally:
        model.train(was_training)
    return results


class DevelopmentEvaluationCallback(TrainerCallback):
    """Generation-based per-direction chrF++ at every evaluation, plus stopping.

    Early stopping lives here rather than in ``EarlyStoppingCallback`` because
    the quantity it watches is the direction-balanced score defined above, which
    the trainer's ``metric_for_best_model`` cannot express.
    """

    def __init__(
        self,
        tokenizer: NllbTokenizer,
        examples: Sequence[DirectionalExample],
        config: ExperimentConfig,
        *,
        log_dir: Path,
        history_path: Path,
    ) -> None:
        self.tokenizer = tokenizer
        self.examples = tuple(examples)
        self.config = config
        self.history: list[DevelopmentEvaluation] = []
        self.history_path = history_path
        self.failures: list[str] = []
        self._writer = _summary_writer(log_dir)
        self._without_improvement = 0
        self._best = -math.inf

    def on_log(
        self,
        args: TrainingArguments,  # noqa: ARG002 - the callback signature is the library's
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **_: object,
    ) -> None:
        """Stop on a non-finite loss instead of training through it.

        A NaN loss propagates to every adapter weight on the next step, so the
        run is already unrecoverable by the time a curve shows it.
        """
        if not logs:
            return
        for key in ("loss", "eval_loss"):
            value = logs.get(key)
            if value is not None and not math.isfinite(float(value)):
                self.failures.append(f"{key}={value} at step {state.global_step}")
                control.should_training_stop = True

    def on_evaluate(
        self,
        args: TrainingArguments,  # noqa: ARG002 - the callback signature is the library's
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module | None = None,
        **_: object,
    ) -> None:
        if model is None:
            raise TrainingError("evaluation callback received no model")
        if not isinstance(model, PeftModel):
            raise TrainingError(f"expected a PeftModel, got {type(model).__name__}")
        start = time.perf_counter()
        generated = translate_for_development(
            model,
            self.tokenizer,
            self.examples,
            beams=self.config.development_beams,
            max_new_tokens=self.config.development_max_new_tokens,
            max_source_tokens=self.config.max_source_tokens,
        )
        per_direction: dict[str, dict[str, float]] = {}
        sentences: dict[str, int] = {}
        for name, rows in generated.items():
            scores = score(
                [hypothesis for _, hypothesis, _ in rows],
                [reference for _, _, reference in rows],
                direction=name,
                benchmark="round06-development",
                split="development",
            )
            per_direction[name] = {metric.name: round(metric.score, 4) for metric in scores.metrics}
            sentences[name] = len(rows)

        evaluation = DevelopmentEvaluation(
            step=state.global_step,
            epoch=float(state.epoch or 0.0),
            per_direction=per_direction,
            sentences=sentences,
            seconds=time.perf_counter() - start,
        )
        self.history.append(evaluation)
        self._record(evaluation)

        if evaluation.balanced > self._best + 1e-9:
            self._best = evaluation.balanced
            self._without_improvement = 0
        else:
            self._without_improvement += 1
            if self._without_improvement >= self.config.early_stopping_patience:
                control.should_training_stop = True

    def _record(self, evaluation: DevelopmentEvaluation) -> None:
        write_atomically(
            self.history_path,
            {
                "run_id": self.config.run_id,
                "experiment_config_hash": self.config.content_hash(),
                "selection_metric": self.config.selection_metric,
                "evaluations": [item.describe() for item in self.history],
                "failures": self.failures,
            },
        )
        if self._writer is None:
            return
        for name, scores in evaluation.per_direction.items():
            for metric, value in scores.items():
                self._writer.add_scalar(f"development/{metric}/{name}", value, evaluation.step)
        self._writer.add_scalar("development/balanced_chrF++", evaluation.balanced, evaluation.step)
        self._writer.add_scalar("development/seconds", evaluation.seconds, evaluation.step)
        self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


class _ScalarWriter(Protocol):
    """The three methods this module uses of a TensorBoard writer.

    Declared here rather than imported so the module type-checks and runs on a
    machine where tensorboard is not installed.
    """

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


def _summary_writer(log_dir: Path) -> _ScalarWriter | None:
    """A TensorBoard writer, or ``None`` when the package is absent.

    Returned as ``None`` rather than raising so a smoke test on a machine
    without tensorboard still runs; a real experiment asserts its presence in
    :func:`train`, where a missing training log is a failed acceptance criterion
    rather than a missing convenience.
    """
    try:
        from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415
    except ImportError:
        return None
    log_dir.mkdir(parents=True, exist_ok=True)
    writer: _ScalarWriter = SummaryWriter(log_dir=str(log_dir))
    return writer


def optimizer_steps(config: ExperimentConfig, train_examples: int) -> int:
    """How many optimizer steps one run will take, by the trainer's own arithmetic."""
    per_epoch = max(
        1,
        math.ceil(train_examples / (config.per_device_train_batch_size))
        // config.gradient_accumulation_steps
        or 1,
    )
    return max(1, int(per_epoch * config.epochs))


def training_arguments(
    config: ExperimentConfig,
    output_dir: Path,
    *,
    log_dir: Path,
    evaluate: bool,
    train_examples: int,
) -> Seq2SeqTrainingArguments:
    """Trainer arguments derived from the configuration, with nothing hidden.

    ``predict_with_generate`` is deliberately **off**: the trainer's generation
    path forces one target language across the whole evaluation set. Generation
    is done per direction in :class:`DevelopmentEvaluationCallback`, and the
    trainer's own evaluation stays teacher-forced.

    Two fields are computed rather than passed through, because Transformers
    5.26 removed the arguments this project's configuration states:
    ``warmup_ratio`` is gone and only ``warmup_steps`` remains, so the ratio is
    multiplied out against the run's own step count here; and ``logging_dir`` is
    gone, so the TensorBoard directory is set through the
    ``TENSORBOARD_LOGGING_DIR`` environment variable that
    :class:`TensorBoardCallback` documents. ``overwrite_output_dir`` was removed
    too and is simply not passed.
    """
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(log_dir)
    steps = optimizer_steps(config, train_examples)
    return Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        max_grad_norm=config.max_grad_norm,
        warmup_steps=max(0, round(config.warmup_ratio * steps)),
        lr_scheduler_type=config.lr_scheduler_type,
        optim=config.optimizer,
        label_smoothing_factor=config.label_smoothing_factor,
        logging_strategy="steps",
        logging_steps=5,
        eval_strategy=(
            "no" if not evaluate else ("steps" if config.evaluation_interval_steps else "epoch")
        ),
        eval_steps=config.evaluation_interval_steps or None,
        save_strategy="steps" if config.evaluation_interval_steps else "epoch",
        save_steps=config.evaluation_interval_steps or 500,
        save_total_limit=None,
        load_best_model_at_end=False,
        predict_with_generate=False,
        report_to=["tensorboard"],
        seed=config.seed,
        data_seed=config.seed,
        use_cpu=config.use_cpu,
        fp16=config.fp16,
        bf16=config.bf16,
        # Renamed in Transformers 5.26; the old name still works and emits a
        # FutureWarning, which this project's pytest turns into an error.
        activation_checkpointing=config.gradient_checkpointing,
        # Transformers 5.26 replaced the `group_by_length` flag with this
        # choice field; the old flag is not a TrainingArguments field here and
        # passing it raises.
        train_sampling_strategy="group_by_length" if config.group_by_length else "random",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        disable_tqdm=True,
    )


def collator(tokenizer: NllbTokenizer, model: torch.nn.Module) -> DataCollatorForSeq2Seq:
    """Dynamic padding, with labels padded to the ignored id.

    ``label_pad_token_id`` is stated rather than left to the default: the
    default is the tokenizer's pad id in some versions, which trains the model
    to predict padding and still reports a finite, plausible loss.

    **This collator does not emit** ``decoder_input_ids``, and that is correct
    here. It adds them only when the model exposes
    ``prepare_decoder_input_ids_from_labels``, and
    ``M2M100ForConditionalGeneration`` in Transformers 5.26 does not -- measured,
    on the real checkpoint and through the PEFT wrapper, both ``False``. The
    model's own ``forward`` therefore builds them with ``shift_tokens_right``,
    which prepends ``decoder_start_token_id`` (2, the EOS id for NLLB) and
    replaces the ``-100`` positions that shift into range with the pad id. The
    result is ``[eos, target_language, ...]``, which is the sequence generation
    produces from ``forced_bos_token_id``, so training and inference condition
    the decoder identically. Verified in the tests rather than assumed, because
    a version that reinstates the method would route this through a different
    code path.
    """
    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=LABEL_PAD,
        padding=True,
        return_tensors="pt",
    )


CONFIGURATION_RECORD = "configuration.json"
"""Where a run stores the configuration it started under.

Resume is the one place a configuration change is invisible. ``trainer.train``
restores the optimizer, the scheduler and the step counter from the checkpoint
and then runs under whatever arguments it was just given, so a resumed run with
a different learning rate, batch size or epoch budget produces a single adapter
whose provenance is two configurations and whose record names one. Nothing
raises, and the loss curve looks ordinary.
"""


def record_configuration(run_dir: Path, config: ExperimentConfig) -> None:
    """Store the configuration this run is executing, for a later resume."""
    run_dir.mkdir(parents=True, exist_ok=True)
    config.write(run_dir / CONFIGURATION_RECORD)


def assert_resumable(run_dir: Path, config: ExperimentConfig) -> None:
    """Raise unless the configuration matches the one the run started under."""
    recorded_path = run_dir / CONFIGURATION_RECORD
    if not recorded_path.exists():
        raise TrainingError(
            f"--resume was given but {recorded_path} is absent, so the configuration "
            "the checkpoints were produced under cannot be verified. A run started "
            "before this check existed has to be restarted rather than resumed."
        )
    recorded = ExperimentConfig.read(recorded_path)
    if recorded.content_hash() == config.content_hash():
        return
    raise TrainingError(
        "--resume was given under a different configuration: the checkpoints were "
        f"produced under {recorded.content_hash()[:12]} and this run is "
        f"{config.content_hash()[:12]}. Differences: {recorded.differences(config)}. "
        "Resuming would produce one adapter from two configurations and record one."
    )


def scale_loss_for_accumulation(trainer: Seq2SeqTrainer) -> None:
    """Make the Trainer divide the loss by the gradient accumulation steps.

    Measured, not assumed: at a fixed effective batch of 8 the logged training
    loss was 3.7421 at ``gradient_accumulation_steps=1`` and 7.6645 at 2, on the
    same checkpoint, collator and eight real examples. The loss -- and therefore
    the gradient -- carries a factor of the accumulation steps.

    Transformers decides this at ``trainer.py:518`` by asking only whether the
    model's ``forward`` takes ``**kwargs``. ``M2M100ForConditionalGeneration``
    does, so ``model_accepts_loss_kwargs`` becomes ``True``, and
    ``trainer.py:2152`` concludes that the model already normalized the loss by
    ``num_items_in_batch`` over the whole accumulation window and skips the
    division. The measurement says the normalization is per micro-batch, so the
    division is still needed.

    Left alone, the effective learning rate is the registered one multiplied by
    the accumulation steps. The first Round 06 pilot ran at 4e-4 against a
    registered 1e-4 and its training loss rose from 12.09 to 15.45 while the
    schedule decayed; it was stopped at step 30 of 113.

    ``loss_is_scaled_for_ga`` is the override the Trainer documents for exactly
    this case. A test holds the invariance that proves it works, because a
    silent factor on the learning rate is not visible in any artifact a run
    writes.
    """
    trainer.loss_is_scaled_for_ga = False


def build_trainer(
    config: ExperimentConfig,
    model: PeftModel,
    tokenizer: NllbTokenizer,
    *,
    train: Sequence[EncodedExample],
    development: Sequence[EncodedExample],
    development_examples: Sequence[DirectionalExample],
    output_dir: Path,
    log_dir: Path,
    history_path: Path,
) -> tuple[Seq2SeqTrainer, DevelopmentEvaluationCallback]:
    callback = DevelopmentEvaluationCallback(
        tokenizer, development_examples, config, log_dir=log_dir, history_path=history_path
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_arguments(
            config,
            output_dir,
            log_dir=log_dir,
            evaluate=bool(development),
            train_examples=len(train),
        ),
        processing_class=tokenizer,
        train_dataset=TranslationDataset(train),
        eval_dataset=TranslationDataset(development) if development else None,
        data_collator=collator(tokenizer, model),
        callbacks=[callback],
    )
    scale_loss_for_accumulation(trainer)
    return trainer, callback


def encode_for(
    examples: Sequence[DirectionalExample], tokenizer: NllbTokenizer, config: ExperimentConfig
) -> tuple[EncodedExample, ...]:
    return encode(
        examples,
        tokenizer,
        max_source_tokens=config.max_source_tokens,
        max_target_tokens=config.max_target_tokens,
    )
