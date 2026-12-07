"""Shared fixtures.

The adversarial fixtures used to prove each gate goes red live beside the tests
that drive them; this module provides only the record factory and the sentences
the language tests share.
"""

from __future__ import annotations

import pytest

from fidelqubee.collection.schema import AMHARIC, OROMO, Provenance
from tests.factories import DEFAULT_PROVENANCE, MakeRecord, build_record


@pytest.fixture
def provenance() -> Provenance:
    return DEFAULT_PROVENANCE


@pytest.fixture
def make_record() -> MakeRecord:
    return build_record


@pytest.fixture
def languages() -> tuple[str, str]:
    return AMHARIC, OROMO
