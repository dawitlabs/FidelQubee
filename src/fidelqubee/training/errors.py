"""The training package's error type, importable without the training stack.

:class:`TrainingError` is raised by :mod:`fidelqubee.training.loop`, which
imports torch, transformers and peft at module scope, and by
:mod:`fidelqubee.training.checkpoints`, which imports none of them. It lives
here so the second does not have to reach through the first: a gate over a
refusal that can only be imported with the training stack installed is one the
environment ``make install`` produces cannot enter, which is the trap
``docs/gotchas.md`` records under "A gate whose refusal lives in a script is a
gate no test can enter".

``loop`` re-exports the name, so ``loop.TrainingError`` keeps resolving and the
exception identity is unchanged: a caller catching it from either module catches
the same class.
"""

from __future__ import annotations


class TrainingError(RuntimeError):
    """A training run cannot proceed, or has produced an unusable state."""
