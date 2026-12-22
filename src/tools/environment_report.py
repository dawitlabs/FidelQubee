"""Print a measured report of this machine's capabilities.

Everything here is read from the running system. Nothing is estimated, and GPU
memory requirements for training are deliberately out of scope: those are
estimates and belong in docs/methodology/, not in a measurement script.

Usage:
    uv run python src/tools/environment_report.py
    uv run python src/tools/environment_report.py --json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

TOOLS = ("git", "uv", "make", "gh", "curl", "nvidia-smi", "nvcc", "rocm-smi", "docker")


@dataclass(frozen=True)
class EnvironmentReport:
    os_name: str
    kernel: str
    architecture: str
    cpu_model: str
    cpu_logical: int
    ram_total_gib: float
    ram_available_gib: float
    swap_total_gib: float
    disk_total_gib: float
    disk_free_gib: float
    python_version: str
    python_executable: str
    unicode_version: str
    torch: str
    cuda_available: str
    gpu_devices: tuple[str, ...]
    tools: dict[str, str]


def _read_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _os_name() -> str:
    for line in _read_text("/etc/os-release").splitlines():
        if line.startswith("PRETTY_NAME="):
            return line.split("=", 1)[1].strip().strip('"')
    return platform.system()


def _cpu_model() -> str:
    for line in _read_text("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _meminfo_gib(key: str) -> float:
    match = re.search(rf"^{key}:\s+(\d+) kB$", _read_text("/proc/meminfo"), re.MULTILINE)
    return round(int(match.group(1)) / (1024**2), 2) if match else 0.0


def _gpu_devices() -> tuple[str, ...]:
    """List GPUs without assuming any vendor tool exists."""
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if out.returncode == 0 and out.stdout.strip():
                return tuple(line.strip() for line in out.stdout.strip().splitlines())
        except (OSError, subprocess.SubprocessError):
            pass
    render_nodes = sorted(Path("/dev/dri").glob("renderD*")) if Path("/dev/dri").is_dir() else []
    if render_nodes:
        return (f"no CUDA device; {len(render_nodes)} DRM render node(s) present",)
    return ()


def _tool_versions() -> dict[str, str]:
    found: dict[str, str] = {}
    for tool in TOOLS:
        path = shutil.which(tool)
        if path is None:
            found[tool] = "not installed"
            continue
        try:
            out = subprocess.run(
                [tool, "--version"], capture_output=True, text=True, timeout=30, check=False
            )
            first = (out.stdout or out.stderr).strip().splitlines()
            found[tool] = first[0] if first else "installed (no version output)"
        except (OSError, subprocess.SubprocessError):
            found[tool] = "installed (version query failed)"
    return found


def _torch_status() -> tuple[str, str, tuple[str, ...]]:
    """Report PyTorch only if it is installed; the base install deliberately omits it."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return "not installed (expected: install the 'train' extra)", "n/a", ()
    cuda = "yes" if torch.cuda.is_available() else "no"
    devices = tuple(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count()))
    return torch.__version__, cuda, devices


def collect() -> EnvironmentReport:
    usage = shutil.disk_usage(Path.cwd())
    torch_version, cuda_available, torch_devices = _torch_status()
    return EnvironmentReport(
        os_name=_os_name(),
        kernel=platform.release(),
        architecture=platform.machine(),
        cpu_model=_cpu_model(),
        cpu_logical=os.cpu_count() or 0,
        ram_total_gib=_meminfo_gib("MemTotal"),
        ram_available_gib=_meminfo_gib("MemAvailable"),
        swap_total_gib=_meminfo_gib("SwapTotal"),
        disk_total_gib=round(usage.total / (1024**3), 2),
        disk_free_gib=round(usage.free / (1024**3), 2),
        python_version=platform.python_version(),
        python_executable=sys.executable,
        unicode_version=unicodedata.unidata_version,
        torch=torch_version,
        cuda_available=cuda_available,
        gpu_devices=torch_devices or _gpu_devices(),
        tools=_tool_versions(),
    )


def render(report: EnvironmentReport) -> str:
    lines = [
        "FidelQubee measured environment report",
        "=" * 48,
        f"OS                 {report.os_name}",
        f"Kernel             {report.kernel}",
        f"Architecture       {report.architecture}",
        f"CPU                {report.cpu_model}",
        f"CPU logical cores  {report.cpu_logical}",
        f"RAM total          {report.ram_total_gib} GiB",
        f"RAM available      {report.ram_available_gib} GiB",
        f"Swap total         {report.swap_total_gib} GiB",
        f"Disk total (cwd)   {report.disk_total_gib} GiB",
        f"Disk free (cwd)    {report.disk_free_gib} GiB",
        f"Python             {report.python_version}",
        f"Interpreter        {report.python_executable}",
        f"Unicode database   {report.unicode_version}",
        f"PyTorch            {report.torch}",
        f"CUDA available     {report.cuda_available}",
        f"GPU devices        {', '.join(report.gpu_devices) or 'none detected'}",
        "",
        "Tools",
    ]
    lines.extend(f"  {name:<12} {version}" for name, version in report.tools.items())
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = parser.parse_args()
    report = collect()
    print(json.dumps(asdict(report), indent=2) if args.json else render(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
