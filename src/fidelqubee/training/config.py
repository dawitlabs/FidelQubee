"""The frozen description of one training experiment.

Every value a run's outcome depends on lives here and nowhere else, so a
configuration file plus the pinned checkpoint plus the manifest hashes is the
whole input to a run. Anything a script would otherwise decide at runtime -- the
decoding used for development evaluation, the development fraction, the seed --
is a field, because a parameter that lives in a script's default is a parameter
nobody recorded.

:meth:`ExperimentConfig.content_hash` covers every field. It is written into the
run's metadata before the first step and checked on resume, so a run cannot be
restarted under a changed configuration and reported as one experiment.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from fidelqubee.inference.artifacts import REPO_ID, REVISION

SELECTION_METRIC = "chrF++"
"""Fixed in advance. :doc:`../../docs/methodology/evaluation-protocol` chose it
before any score existed, and Round 06 does not revisit it after seeing one."""


class ConfigError(ValueError):
    """A configuration that cannot describe a valid experiment."""


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """One experiment. Immutable; :meth:`variant` derives a controlled sibling.

    :param run_id: names the artifact directory. Must be filesystem-safe and
        unique, because a reused id would append one run's TensorBoard events to
        another's.
    :param direction_balance: ``"both"`` is the only value this round runs.
        Present as a field so a single-direction ablation is a configuration
        change rather than a code change.
    :param development_fraction: of *pairs*, not of examples. Both directions of
        a held-out pair are held out together.
    :param group_by_length: batch examples of similar length together. On this
        corpus and at batch size 8 it cuts padded tokens per example from 176.1
        to 102.0, measured over the actual training set -- a 42% reduction in
        work for an identical gradient, because padded positions carry label
        -100 and contribute nothing to the loss. It costs randomness in batch
        composition, which is why it is a recorded field and not a default
        buried in a script.
    :param selection_rule: how the two directions' development scores are
        combined. ``"min_improvement"`` requires both directions to improve,
        which is the rule that stops one direction's gain from hiding the
        other's regression.
    """

    run_id: str
    base_model: str = REPO_ID
    base_revision: str = REVISION
    seed: int = 20_061_208

    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    lora_bias: str = "none"

    learning_rate: float = 1e-4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    epochs: float = 3.0
    max_epochs: float = 5.0
    warmup_ratio: float = 0.06
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    label_smoothing_factor: float = 0.0
    optimizer: str = "adamw_torch"
    lr_scheduler_type: str = "linear"

    max_source_tokens: int = 256
    max_target_tokens: int = 256
    preparation: str = "conservative"
    direction_balance: str = "both"
    development_fraction: float = 0.12

    development_sentences_per_direction: int = 32
    development_beams: int = 1
    development_max_new_tokens: int = 128
    evaluation_interval_steps: int = 0
    """Optimizer steps between a checkpoint and a development evaluation, or 0
    for once per epoch.

    A one-epoch run with per-epoch saving produces exactly one checkpoint, and
    a selection rule offered one candidate demonstrates nothing. Saving on a
    step interval gives the rule several real candidates inside a single epoch,
    and gives the resume test a mid-run checkpoint to resume from."""
    early_stopping_patience: int = 2
    selection_metric: str = SELECTION_METRIC
    selection_rule: str = "min_improvement"

    group_by_length: bool = True
    threads: int = 2
    use_cpu: bool = True
    fp16: bool = False
    bf16: bool = False
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if not self.run_id or any(character in self.run_id for character in "/\\ "):
            raise ConfigError(f"run_id {self.run_id!r} must be a non-empty path-safe name")
        if self.lora_rank < 1 or self.lora_alpha < 1:
            raise ConfigError("lora_rank and lora_alpha must be positive")
        if not self.target_modules:
            raise ConfigError("target_modules is empty: nothing would be trained")
        if self.learning_rate <= 0:
            raise ConfigError("learning_rate must be positive")
        if self.epochs <= 0 or self.epochs > self.max_epochs:
            raise ConfigError(
                f"epochs={self.epochs} must be positive and within the registered budget "
                f"max_epochs={self.max_epochs}"
            )
        if self.direction_balance not in {"both", "amh_Ethi->gaz_Latn", "gaz_Latn->amh_Ethi"}:
            raise ConfigError(f"unknown direction_balance {self.direction_balance!r}")
        if self.selection_rule not in {"min_improvement", "mean"}:
            raise ConfigError(f"unknown selection_rule {self.selection_rule!r}")
        if (self.fp16 or self.bf16) and self.use_cpu:
            raise ConfigError("mixed precision is requested with use_cpu; one of them is wrong")

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def variant(self, run_id: str, **changes: object) -> ExperimentConfig:
        """A sibling configuration differing in the named fields only.

        Used for controlled comparison: the returned configuration's hash
        differs, and the fields that changed are recoverable by diffing the two
        descriptions rather than by trusting a label.
        """
        return replace(self, run_id=run_id, **changes)  # type: ignore[arg-type]

    def differences(self, other: ExperimentConfig) -> dict[str, list[object]]:
        mine, theirs = asdict(self), asdict(other)
        return {key: [mine[key], theirs[key]] for key in mine if mine[key] != theirs[key]}

    def describe(self) -> dict[str, object]:
        payload = asdict(self)
        payload["target_modules"] = list(self.target_modules)
        payload["effective_batch_size"] = self.effective_batch_size
        return payload

    def content_hash(self) -> str:
        payload = asdict(self)
        payload["target_modules"] = list(self.target_modules)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.describe()
        payload["content_hash"] = self.content_hash()
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> ExperimentConfig:
        """Load a configuration and verify its recorded hash.

        :raises ConfigError: if the file's ``content_hash`` does not match the
            fields it sits beside. An edited configuration file that keeps its
            old hash is the one way a run's identity can silently drift.
        """
        payload = json.loads(path.read_text(encoding="utf-8"))
        recorded = payload.pop("content_hash", None)
        payload.pop("effective_batch_size", None)
        known = set(asdict(cls(run_id="probe")))
        unknown = sorted(set(payload) - known)
        if unknown:
            raise ConfigError(f"{path}: unknown configuration fields {unknown}")
        if "target_modules" in payload:
            payload["target_modules"] = tuple(payload["target_modules"])
        config = cls(**payload)
        if recorded is not None and recorded != config.content_hash():
            raise ConfigError(
                f"{path}: recorded content_hash {recorded} does not match the fields it "
                f"describes ({config.content_hash()}); the file was edited by hand"
            )
        return config


def optimizer_steps(config: ExperimentConfig, train_examples: int) -> int:
    """How many optimizer steps one run will take, by the trainer's own arithmetic.

    The epoch product is rounded **up**, because the Trainer computes
    ``max_steps = ceil(num_train_epochs * updates_per_epoch)`` and this function
    claims to predict it. Truncating instead is short by one step for every
    fractional epoch budget, and Round 06's pilot is exactly that case: 113
    updates per epoch at 0.35 epochs is 39.55, so the Trainer ran **40** steps,
    wrote ``checkpoint-40`` and recorded 0.3516 epochs (160 of 455 micro-batches)
    while this projection said 39. The number is the base for ``warmup_steps``,
    so a projection that disagrees with the run moves the schedule as well as
    the report; it also reached the round report, where 39 was printed for a run
    whose own checkpoint names said 40.

    It lives here rather than in :mod:`fidelqubee.training.loop`, which consumes
    it, because it is arithmetic over a configuration and needs nothing from
    torch. Behind ``loop``'s imports the gate over it could only be skipped on
    the environment ``make install`` produces, and a gate that skips is the
    thing ``docs/gotchas.md`` warns about wearing a green tick.
    """
    per_epoch = max(
        1,
        math.ceil(train_examples / (config.per_device_train_batch_size))
        // config.gradient_accumulation_steps
        or 1,
    )
    return max(1, math.ceil(per_epoch * config.epochs))
