"""Shared fixtures, and the four modules that cannot be collected without torch.

The adversarial fixtures used to prove each gate goes red live beside the tests
that drive them; this module provides only the record factory and the sentences
the language tests share.
"""

from __future__ import annotations

import importlib.util

import pytest

from fidelqubee.collection.schema import AMHARIC, OROMO, Provenance
from tests.factories import DEFAULT_PROVENANCE, MakeRecord, build_record

NEEDS_TRAINING_STACK = (
    "test_inference_session.py",
    "test_language_conditioning.py",
    "test_training.py",
    "unit/test_mbart_adaptation.py",
)
"""Modules that import torch, transformers or peft at module scope.

These four genuinely exercise the training stack -- they build models, attach
adapters and compare losses -- so there is nothing in them to recover by moving
an import, the way there was for the modules that only read a direction or a
preparation. Every other test module in this tree is collectable without the
stack, and the gates in these four still run in full under `make check` on a
machine that has it. They are named here, one by one and never by a pattern, so
that a module which stops needing torch has to be taken off this list by hand
rather than drifting out of CI unnoticed.
"""

collect_ignore = [] if importlib.util.find_spec("torch") is not None else list(NEEDS_TRAINING_STACK)


@pytest.fixture
def provenance() -> Provenance:
    return DEFAULT_PROVENANCE


@pytest.fixture
def make_record() -> MakeRecord:
    return build_record


@pytest.fixture
def languages() -> tuple[str, str]:
    return AMHARIC, OROMO
