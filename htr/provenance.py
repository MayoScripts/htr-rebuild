"""What produced a file: command line, git commit, device and library versions.

Written into config.json, checkpoints and score JSONs, so a number can be traced to its code.
"""

from __future__ import annotations

import platform
import shlex
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def git_state(repo: Path = REPO) -> dict:
    """{"commit", "dirty"}: dirty counts untracked files too. "unknown"/None without git, or
    when repo only sits inside another project's repository."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            check=True,
            encoding="utf-8",
            timeout=30,
        ).stdout.strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).samefile(repo):
            return {
                "commit": git("rev-parse", "--short", "HEAD"),
                "dirty": bool(git("status", "-s")),
            }
    except (OSError, subprocess.SubprocessError):
        pass
    return {"commit": "unknown", "dirty": None}


def provenance(module: str, argv: list[str], device=None) -> dict:
    """device: a torch.device, to record the hardware and the torch/CUDA versions as well."""
    info = {
        "command": f"python -m {module} {shlex.join(argv)}",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **git_state(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }
    if device is not None:
        import torch  # only the callers that pass a device need it

        info["device"] = str(device)
        info["device_name"] = (
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor()
        )
        info["torch"] = str(torch.__version__)  # a str subclass, which safe loading refuses
        info["cuda"] = torch.version.cuda if device.type == "cuda" else None
    return info


def describe(info: dict) -> str:
    """One log line."""
    dirty = {True: " (dirty)", False: "", None: ""}[info["dirty"]]
    parts = [info["command"], f"commit {info['commit']}{dirty}"]
    if "device" in info:
        parts.append(f"{info['device']} {info['device_name']}".strip())
        parts.append(f"torch {info['torch']}" + (f", CUDA {info['cuda']}" if info["cuda"] else ""))
    return " | ".join(parts)
