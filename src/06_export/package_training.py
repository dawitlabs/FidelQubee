"""Prepare a remote training package after checking redistribution rights using scripts/export_remote_package.py."""

from pathlib import Path
from runpy import run_path

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_path(str(root / "scripts/export_remote_package.py"), run_name="__main__")
