"""A training project whose launcher runs a small real program instead of training.

Real processes on purpose: what these tests guard is what the operating system
does to a program whose output nobody reads, and a double cannot show that.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from app.gui.training_launcher import LAUNCHER_NAME

LINES = 600

# Waits for ``go`` so a test can take the reader away first, then prints far
# more than a pipe holds.
_CHILD = f"""
import os, pathlib, sys, time
here = pathlib.Path(__file__).parent
(here / "pid").write_text(str(os.getpid()))
deadline = time.monotonic() + 30
while not (here / "go").exists() and time.monotonic() < deadline:
    time.sleep(0.02)
try:
    for number in range({LINES}):
        print(f"epoch {{number:05d}} " + "x" * 78, flush=True)
    outcome = "finished"
except BaseException as exc:
    outcome = f"died: {{type(exc).__name__}}"
(here / "ended.part").write_text(outcome)
(here / "ended.part").replace(here / "ended")
"""


class FakeTraining:
    """One training project folder and the program its launcher runs."""

    def __init__(self, root: Path, child: str = _CHILD) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        (root / "child.py").write_text(child, encoding="utf-8")
        launcher = root / LAUNCHER_NAME
        if sys.platform == "win32":
            launcher.write_text(
                f'@"{sys.executable}" "%~dp0child.py" %*\n@exit /b %ERRORLEVEL%\n', encoding="utf-8"
            )
        else:
            launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root}/child.py" "$@"\n', encoding="utf-8")
            launcher.chmod(0o755)

    def release(self) -> None:
        (self.root / "go").touch()

    def outcome(self, timeout: float = 10.0) -> str:
        """How the program ended, or that it is stuck."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                return (self.root / "ended").read_text()
            except (FileNotFoundError, PermissionError):  # Windows, while it is being renamed
                time.sleep(0.05)
        return "still running"

    def stop(self) -> None:
        try:
            pid = int((self.root / "pid").read_text())
        except (FileNotFoundError, ValueError):
            return
        if self.outcome(timeout=0.2) != "still running":
            return
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
        else:
            os.kill(pid, 9)


def printed_lines(log: Path) -> int:
    """How many of the program's own lines reached ``log``."""
    if not log.is_file():
        return 0
    return sum(line.startswith("epoch ") for line in log.read_text(encoding="utf-8").splitlines())
