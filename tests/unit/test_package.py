"""Import smoke tests: the package and its public surface load on a clean CPU env."""

from __future__ import annotations

import importlib

import pytest

import fidelqubee
import fidelqubee.normalization as norm

IMPLEMENTED = [
    "fidelqubee",
    "fidelqubee.normalization",
    "fidelqubee.corpus",
    "fidelqubee.models",
    "fidelqubee.tokenization",
    "fidelqubee.inference",
    "fidelqubee.evaluation",
    "fidelqubee.training",
]
PLANNED: list[str] = []
"""Packages that exist as namespaces and must expose nothing yet.

``fidelqubee.training`` left this list in Round 06, when the adaptation path was
built. The list is empty and the guard is kept parameterised rather than
deleted, so the next planned package restores it by being added here.
"""


@pytest.mark.parametrize("module", IMPLEMENTED + PLANNED)
def test_every_subpackage_imports_without_heavy_dependencies(module: str) -> None:
    importlib.import_module(module)


def test_version_is_exposed() -> None:
    assert fidelqubee.__version__ == "0.1.0"


def test_public_normalization_surface() -> None:
    assert set(norm.__all__) <= set(dir(norm))


@pytest.mark.parametrize("module", PLANNED)
def test_planned_subpackages_expose_no_api_yet(module: str) -> None:
    """Guards against stubs that look implemented.

    ``fidelqubee.collection`` left this list in Round 02 when it was actually
    implemented, ``fidelqubee.models`` left it in Round 03 when the mBART-50
    adaptation checks were built, ``fidelqubee.tokenization`` left it in Round 04
    and ``fidelqubee.inference`` and ``fidelqubee.evaluation`` in Round 05. Only
    ``fidelqubee.training`` is left, and it stays here until the round that
    actually fine-tunes.

    Both of Round 05's packages stay in the import test above: their ``__init__``
    modules deliberately import nothing, so each package is importable without
    torch or sacrebleu and only its submodules pull those in.
    """
    mod = importlib.import_module(module)
    public = [n for n in vars(mod) if not n.startswith("_")]
    assert public == [], f"{module} unexpectedly exposes {public}"
