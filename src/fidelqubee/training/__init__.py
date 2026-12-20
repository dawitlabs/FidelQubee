"""LoRA adaptation of the pinned NLLB checkpoint, and the gates around it.

:mod:`~fidelqubee.training.loop` drives ``Seq2SeqTrainer`` and carries the fix for
the gradient-accumulation defect ``docs/gotchas.md`` records.
:mod:`~fidelqubee.training.config` is the frozen description of one experiment, and
:mod:`~fidelqubee.training.selection` the checkpoint selection rule, fixed before
the experiment ran. :mod:`~fidelqubee.training.authorization` stands between the
authorized manifest and the trainer, and
:mod:`~fidelqubee.training.adapter` performs the base-model compatibility check PEFT
does not.

:mod:`~fidelqubee.training.checkpoints`, :mod:`~fidelqubee.training.errors`,
:mod:`~fidelqubee.training.config` and :mod:`~fidelqubee.training.examples` import
without torch, so the gates over them run on the environment ``make install``
produces. :mod:`~fidelqubee.training.encoding` and
:mod:`~fidelqubee.training.dataset` split along the same line.
"""
