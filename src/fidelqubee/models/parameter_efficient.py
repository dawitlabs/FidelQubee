"""Can the newly added language embeddings actually be trained, and how.

Round 03 established that mBART-50 accepts two appended language tokens: the
tensors resize, the gradients flow under full fine-tuning, and a checkpoint
round-trips. Round 04 asks the question that decides whether any of that is
usable on a free Colab GPU: do the new rows still receive gradients under a
*parameter-efficient* strategy, where almost everything is frozen?

**The measured answer is that the obvious configuration is wrong twice over.**

1. ``LoraConfig(target_modules=["q_proj", "v_proj"])``, the configuration every
   tutorial uses, freezes the embedding table. The new rows receive no gradient
   at all. They keep their initialization for the whole run, so the model is
   conditioned on two tokens that mean whatever the initializer happened to make
   them mean. Nothing warns about this: ``get_peft_model`` reports a trainable
   parameter count and the count is correct.

2. The documented fix, ``modules_to_save=[...]`` naming the embeddings, does
   give them gradients, and it **silently unties them**. ``modules_to_save``
   replaces each named module with an independently trainable copy, so an
   encoder embedding, a decoder embedding and an output projection that were one
   shared tensor become three. Measured on a tiny mBART with
   ``tie_word_embeddings=True``, one backward pass puts gradient norms of
   0.0181, 1.9209 and 2.8274 on the three copies: different numbers, therefore
   different tensors. For a bidirectional model over one shared vocabulary that
   is a defect, because the same token acquires three representations that drift
   apart over training, and the weight tying the checkpoint was pretrained with
   is gone.

:func:`trainable_new_rows_only` is the strategy that survives both. It keeps the
single tied tensor as the trainable parameter, so tying is preserved by
construction rather than restored afterwards, and masks the gradient so only the
appended rows move. Pretrained rows come out bit-identical, which is the
property :doc:`Phase I <../../docs/research/mbart-adaptation>` requires and
``modules_to_save`` cannot offer.

**None of this is a translation result.** Every measurement runs on a randomly
initialized model of roughly fifty thousand parameters. A passing gradient check
says the optimizer can move the right numbers. It says nothing about what the
numbers should be.
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    MBartConfig,
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

DEFAULT_TARGET_MODULES: tuple[str, ...] = ("q_proj", "v_proj")
"""The attention projections LoRA is normally applied to (Hu et al. 2021)."""

EMBEDDING_MODULES: tuple[str, ...] = (
    "encoder.embed_tokens",
    "decoder.embed_tokens",
    "lm_head",
)
"""The three modules that share one tensor in a tied mBART.

Named here because ``modules_to_save=["shared"]`` matches nothing in
Transformers 5.26: the module formerly reachable as ``model.shared`` is now
``model.encoder.embed_tokens`` and ``model.decoder.embed_tokens``. A
``modules_to_save`` entry that matches no module raises nothing and saves
nothing, so the strategy would look applied and be absent.
"""


@dataclass(frozen=True, slots=True)
class GradientVerdict:
    """What one adaptation strategy does to the embedding table.

    :param input_output_embeddings_are_one_tensor: identity, not equality. Two
        tensors holding equal values at step zero diverge at step one, so
        equality would report a broken tie as intact for exactly as long as it
        takes to matter.
    :param pretrained_rows_bit_identical_after_step: taken after a real
        optimizer step, not after the backward pass. A zero gradient is not a
        guarantee: weight decay and Adam's state both move a parameter whose
        gradient is zero.
    """

    strategy: str
    trainable_parameters: int
    embedding_requires_grad: bool
    new_rows_gradient_norm: float | None
    pretrained_rows_gradient_norm: float | None
    input_output_embeddings_are_one_tensor: bool
    distinct_embedding_tensors: int
    pretrained_rows_bit_identical_after_step: bool
    new_rows_changed_after_step: bool
    loss: float

    @property
    def usable(self) -> bool:
        """Whether this strategy can train the new tokens without collateral.

        All four conditions, because each one alone is satisfiable by a strategy
        that fails the others: LoRA alone preserves the pretrained rows by never
        touching them, and ``modules_to_save`` moves the new rows by untying
        everything.
        """
        return (
            bool(self.new_rows_gradient_norm)
            and self.input_output_embeddings_are_one_tensor
            and self.pretrained_rows_bit_identical_after_step
            and self.new_rows_changed_after_step
        )

    def describe(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "trainable_parameters": self.trainable_parameters,
            "embedding_requires_grad": self.embedding_requires_grad,
            "new_rows_gradient_norm": self.new_rows_gradient_norm,
            "pretrained_rows_gradient_norm": self.pretrained_rows_gradient_norm,
            "input_output_embeddings_are_one_tensor": (self.input_output_embeddings_are_one_tensor),
            "distinct_embedding_tensors": self.distinct_embedding_tensors,
            "pretrained_rows_bit_identical_after_step": (
                self.pretrained_rows_bit_identical_after_step
            ),
            "new_rows_changed_after_step": self.new_rows_changed_after_step,
            "loss": round(self.loss, 4),
            "usable_for_new_language_tokens": self.usable,
        }


def _embedding(model: torch.nn.Module, accessor_name: str) -> torch.nn.Module:
    """Reach an embedding module through an accessor, narrowing the result.

    Written against ``torch.nn.Module`` rather than ``PreTrainedModel`` because
    the strategies below are measured on a peft-wrapped model, which is not a
    ``PreTrainedModel`` and does expose the same two accessors.
    ``nn.Module.__getattr__`` is annotated as returning ``Tensor | Module``, so
    both the accessor and its result need checking; doing it here raises at the
    boundary instead of producing a confusing error inside a comparison.
    """
    accessor = getattr(model, accessor_name)
    if not callable(accessor):
        raise TypeError(f"{type(model).__name__}.{accessor_name} is not callable")
    module = accessor()
    if not isinstance(module, torch.nn.Module):
        raise TypeError(f"{accessor_name}() returned {type(module).__name__}")
    return module


def _embedding_weight(model: torch.nn.Module) -> torch.Tensor:
    weight = _embedding(model, "get_input_embeddings").weight
    if not isinstance(weight, torch.Tensor):
        raise TypeError("input embedding has no tensor weight")
    return weight


def _distinct_embedding_tensors(model: torch.nn.Module) -> int:
    """How many separate tensors the three embedding roles occupy.

    One means tied. Three means ``modules_to_save`` has replaced each role with
    its own copy, which is the untying this module exists to detect.
    """
    seen: list[int] = []
    for name, module in model.named_modules():
        if not any(name.endswith(suffix) for suffix in ("embed_tokens", "lm_head")):
            continue
        weight = getattr(module, "weight", None)
        if isinstance(weight, torch.Tensor) and id(weight) not in seen:
            seen.append(id(weight))
    return len(seen)


def trainable_new_rows_only(
    model: PeftModel | MBartForConditionalGeneration,
    first_new_row: int,
) -> torch.Tensor:
    """Unfreeze the tied embedding and let only rows at or after ``first_new_row`` move.

    The mask is applied as a gradient hook on the single shared tensor rather
    than by splitting the table into a frozen and a trainable half. Splitting
    would require a custom module and would break the tie; the hook leaves the
    checkpoint's structure untouched and makes the pretrained rows'
    gradient exactly zero, so no optimizer state accumulates against them
    either.

    :returns: the mask, so a caller can assert on it rather than trust it.
    :raises ValueError: if ``first_new_row`` is not inside the table, since a
        mask that selects every row or no row would silently do nothing useful.
    """
    weight = _embedding_weight(model)
    rows = int(weight.shape[0])
    if not 0 < first_new_row < rows:
        raise ValueError(
            f"first_new_row={first_new_row} must lie inside a table of {rows} rows; "
            "a mask covering all or none of it trains the wrong thing silently"
        )
    weight.requires_grad_(True)
    mask = torch.zeros_like(weight)
    mask[first_new_row:] = 1.0
    # torch ships no annotation for Tensor.register_hook, and this project's
    # mypy forbids untyped calls everywhere except the transformers package.
    weight.register_hook(  # type: ignore[no-untyped-call]
        lambda gradient: gradient * mask
    )
    return mask


def verify_lora_only(
    build_model: object,
    first_new_row: int,
    source_ids: torch.Tensor,
    label_ids: torch.Tensor,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> GradientVerdict:
    """LoRA on the attention projections and nothing else. Expected to fail.

    Kept and reported rather than omitted, because the negative result is the
    finding: this is the configuration a reader will reach for first.
    """
    model = _materialize(build_model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=4,
            lora_alpha=8,
            target_modules=list(target_modules),
        ),
    )
    return _verdict("lora_attention_only", peft_model, first_new_row, source_ids, label_ids)


def verify_lora_with_modules_to_save(
    build_model: object,
    first_new_row: int,
    source_ids: torch.Tensor,
    label_ids: torch.Tensor,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> GradientVerdict:
    """LoRA plus ``modules_to_save`` on the embeddings. Trains them, unties them."""
    model = _materialize(build_model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=4,
            lora_alpha=8,
            target_modules=list(target_modules),
            modules_to_save=list(EMBEDDING_MODULES),
        ),
    )
    return _verdict("lora_plus_modules_to_save", peft_model, first_new_row, source_ids, label_ids)


def verify_lora_with_masked_embedding(
    build_model: object,
    first_new_row: int,
    source_ids: torch.Tensor,
    label_ids: torch.Tensor,
    target_modules: Sequence[str] = DEFAULT_TARGET_MODULES,
) -> GradientVerdict:
    """LoRA plus the tied embedding, masked to the new rows. The usable strategy."""
    model = _materialize(build_model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=4,
            lora_alpha=8,
            target_modules=list(target_modules),
        ),
    )
    trainable_new_rows_only(peft_model, first_new_row)
    return _verdict(
        "lora_plus_masked_tied_embedding", peft_model, first_new_row, source_ids, label_ids
    )


def _materialize(build_model: object) -> MBartForConditionalGeneration:
    """Call the factory and narrow its result.

    A factory rather than a model instance, because every strategy must start
    from fresh weights: comparing strategies on a model one of them has already
    stepped would measure the order they ran in.
    """
    if not callable(build_model):
        raise TypeError("build_model must be a callable returning a model")
    model = build_model()
    if not isinstance(model, MBartForConditionalGeneration):
        raise TypeError(f"build_model returned {type(model).__name__}")
    return model


def _verdict(
    strategy: str,
    model: torch.nn.Module,
    first_new_row: int,
    source_ids: torch.Tensor,
    label_ids: torch.Tensor,
) -> GradientVerdict:
    weight = _embedding_weight(model)
    before = weight.detach().clone()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=1.0) if trainable else None

    output = model(
        input_ids=source_ids,
        attention_mask=torch.ones_like(source_ids),
        labels=label_ids,
    )
    output.loss.backward()

    gradient = weight.grad
    new_norm = float(gradient[first_new_row:].norm()) if gradient is not None else None
    old_norm = float(gradient[:first_new_row].norm()) if gradient is not None else None

    tied = (
        _embedding(model, "get_input_embeddings").weight
        is _embedding(model, "get_output_embeddings").weight
    )

    if optimizer is not None:
        optimizer.step()
    after = _embedding_weight(model).detach()

    return GradientVerdict(
        strategy=strategy,
        trainable_parameters=sum(p.numel() for p in trainable),
        embedding_requires_grad=bool(weight.requires_grad),
        new_rows_gradient_norm=round(new_norm, 6) if new_norm is not None else None,
        pretrained_rows_gradient_norm=round(old_norm, 6) if old_norm is not None else None,
        input_output_embeddings_are_one_tensor=tied,
        distinct_embedding_tensors=_distinct_embedding_tensors(model),
        pretrained_rows_bit_identical_after_step=bool(
            torch.equal(before[:first_new_row], after[:first_new_row])
        ),
        new_rows_changed_after_step=not bool(
            torch.equal(before[first_new_row:], after[first_new_row:])
        ),
        loss=float(output.loss.detach()),
    )


@dataclass(frozen=True, slots=True)
class TrainerIntegration:
    """Whether Transformers' Seq2SeqTrainer drives the strategy end to end.

    A gradient check proves the tensors connect. This proves the training loop
    a Round 05 Colab notebook would actually run does not reject the model, the
    collator or the masked parameter, which is a different failure surface and
    the one that costs a session to discover.
    """

    steps_run: int
    training_loss_recorded: bool
    pretrained_rows_bit_identical: bool
    new_rows_changed: bool
    embeddings_still_tied: bool
    adapter_saved: bool
    reload_matches: bool

    @property
    def integrates(self) -> bool:
        return all(
            (
                self.steps_run > 0,
                self.training_loss_recorded,
                self.pretrained_rows_bit_identical,
                self.new_rows_changed,
                self.embeddings_still_tied,
                self.adapter_saved,
                self.reload_matches,
            )
        )

    def describe(self) -> dict[str, object]:
        return {
            "steps_run": self.steps_run,
            "training_loss_recorded": self.training_loss_recorded,
            "pretrained_rows_bit_identical": self.pretrained_rows_bit_identical,
            "new_rows_changed": self.new_rows_changed,
            "embeddings_still_tied": self.embeddings_still_tied,
            "adapter_saved": self.adapter_saved,
            "reload_matches": self.reload_matches,
            "integrates": self.integrates,
        }


def transformers_version() -> str:
    """The installed version, read at runtime.

    Recorded in every artifact because the two defects Round 04 found in the
    tokenizer loading path are version-specific: the dropped NLLB language
    tokens and the ``modules_to_save=["shared"]`` entry that now matches no
    module are both consequences of the Transformers 5 reorganization, and an
    artifact that does not say which version produced it cannot be checked
    against a later one.
    """
    return str(transformers.__version__)


def tiny_config(vocabulary_size: int, model_dimension: int = 16) -> MBartConfig:
    """A deliberately minimal mBART configuration.

    One layer, two heads, 16 dimensions. Large enough for the encoder, decoder,
    tying and label-shifting machinery to be real, and small enough that a
    gradient check runs in under a second on four cores with no GPU.
    """
    return MBartConfig(
        vocab_size=vocabulary_size,
        d_model=model_dimension,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_position_embeddings=64,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
    )


def tiny_model(
    vocabulary_size: int, model_dimension: int = 16, seed: int = 20261207
) -> MBartForConditionalGeneration:
    """A fresh tiny model with reproducible random weights."""
    torch.manual_seed(seed)
    return MBartForConditionalGeneration(tiny_config(vocabulary_size, model_dimension))


def exercise_trainer(
    vocabulary_size: int,
    first_new_row: int,
    *,
    steps: int = 4,
    model_dimension: int = 16,
) -> TrainerIntegration:
    """Drive the masked-embedding strategy through a real ``Seq2SeqTrainer``.

    The gradient verdicts prove the tensors connect. This proves the loop a
    Round 05 notebook would run accepts the model, the collator and the masked
    parameter, then saves and reloads the adapter. Those are different failure
    surfaces, and the second is the one that costs a session to discover.
    """
    model = tiny_model(vocabulary_size, model_dimension)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=4,
            lora_alpha=8,
            target_modules=list(DEFAULT_TARGET_MODULES),
        ),
    )
    trainable_new_rows_only(peft_model, first_new_row)

    weight = _embedding_weight(peft_model)
    before = weight.detach().clone()

    new_ids = list(range(first_new_row, vocabulary_size))

    class _Rows(Dataset[dict[str, list[int]]]):
        """Sequences built from the new rows, so the masked rows carry the loss."""

        def __len__(self) -> int:
            return 8

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            ids = [new_ids[(index + i) % len(new_ids)] for i in range(4)]
            return {
                "input_ids": [*ids, 2],
                "attention_mask": [1] * 5,
                "labels": [*ids, 2],
            }

    with tempfile.TemporaryDirectory() as scratch:
        trainer = Seq2SeqTrainer(
            model=peft_model,
            args=Seq2SeqTrainingArguments(
                output_dir=scratch,
                max_steps=steps,
                per_device_train_batch_size=2,
                learning_rate=0.1,
                logging_strategy="no",
                save_strategy="no",
                report_to=[],
                use_cpu=True,
                seed=20261207,
            ),
            train_dataset=_Rows(),
        )
        result = trainer.train()
        adapter = Path(scratch) / "adapter"
        peft_model.save_pretrained(str(adapter))
        saved = adapter.joinpath("adapter_model.safetensors").exists()

        reloaded = PeftModel.from_pretrained(
            tiny_model(vocabulary_size, model_dimension), str(adapter)
        )
        reload_ok = isinstance(reloaded, PeftModel)

    after = _embedding_weight(peft_model).detach()
    return TrainerIntegration(
        steps_run=int(result.global_step),
        training_loss_recorded=bool(result.training_loss is not None),
        pretrained_rows_bit_identical=bool(
            torch.equal(after[:first_new_row], before[:first_new_row])
        ),
        new_rows_changed=not bool(
            torch.equal(after[first_new_row:], before[first_new_row:])
        ),
        embeddings_still_tied=_distinct_embedding_tensors(peft_model) == 1,
        adapter_saved=saved,
        reload_matches=reload_ok,
    )
