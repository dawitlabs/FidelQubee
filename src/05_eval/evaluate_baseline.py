"""Evaluate baseline translations using scripts/run_baseline.py."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "scripts/run_baseline.py"), run_name="__main__")
