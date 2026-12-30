"""Run metadata recorded in manifests: git commit and peak memory."""

import subprocess
from pathlib import Path

import psutil


def git_commit() -> str | None:
    """The checked-out commit, or ``None`` outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


class PeakMemory:
    """Track peak resident memory by sampling (works on Linux, macOS and Windows)."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self.peak = 0
        self.sample()

    def sample(self) -> None:
        self.peak = max(self.peak, self._process.memory_info().rss)

    @property
    def peak_mb(self) -> float:
        return round(self.peak / 2**20, 1)
