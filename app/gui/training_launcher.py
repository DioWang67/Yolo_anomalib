"""Start the retraining worker without putting a window in front of the line.

The operator-facing complaint this exists to fix is small and concrete: every
way of starting a retrain went through ``QProcess.startDetached("cmd.exe", …)``,
so a console window appeared over the inspection screen and the work then ran
somewhere the GUI could not see. Detaching also meant a failure to start showed
up as nothing happening.

Two things follow from that, and they are why this is a module rather than two
lines at each call site:

* **No console.** ``CREATE_NO_WINDOW`` is a ``CreateProcess`` flag, and PyQt5
  exposes no way to pass it -- ``QProcess.setCreateProcessArgumentsModifier``
  is absent from these bindings -- so the launch goes through
  :mod:`subprocess` instead of ``QProcess``.
* **Output goes to a file, not through this program.** Nobody has to read it,
  so training outlives the page that started it, and this program too. A pipe
  used to stop it at the next line once that page was closed or rebuilt.

What is *not* here is any decision about which interpreter runs the training.
That belongs to the training project's own launcher, which resolves
``PICTURE_TOOL_PYTHON``, then a local virtualenv, then the conda environments,
and runs its runtime doctor first. Re-deriving that here would give the two
projects two answers to the same question.
"""

from __future__ import annotations

import logging
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from PyQt5.QtCore import QCoreApplication, QObject, QThread, QTimer, pyqtSignal

logger = logging.getLogger(__name__)

#: The training project's operator launcher, relative to its root.
LAUNCHER_NAME = "open_operator_training.bat"

#: Windows-only; zero elsewhere, where the flag has no meaning and passing a
#: non-zero value would be an error rather than a no-op.
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

#: What a training job prints, in the job's own folder.
WORKER_LOG_NAME = "worker.log"


class TrainingLaunchError(RuntimeError):
    """The retraining worker could not be started."""


@dataclass(frozen=True)
class LaunchedWorker:
    """A started program, and the file that receives its output."""

    process: subprocess.Popen[bytes]
    log_path: Path


def _open_log(path: Path) -> BinaryIO:
    """Open ``path`` for one more run, or report why its output is lost; it runs regardless."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        log = path.open("ab", buffering=0)
        # A run that crashed may have stopped in the middle of a line.
        lead, step = ("\n", "續跑") if log.tell() else ("", "開始")
        log.write(f"{lead}[{datetime.now():%Y-%m-%d %H:%M:%S}] {step}\n".encode())
    except OSError as exc:
        logger.warning("The training output is not kept, %s cannot be written: %s", path, exc)
        return open(os.devnull, "ab")
    return log


def _start_logged(command: Sequence[str], *, cwd: Path, log_path: Path) -> LaunchedWorker:
    """Start ``command`` windowless, with its output going straight to a file."""
    with _open_log(log_path) as log:  # the program gets a handle of its own
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
    return LaunchedWorker(process, log_path)


def launch_retraining_worker(
    *,
    training_root: str | Path,
    handoff_path: str | Path,
) -> LaunchedWorker:
    """Start the retraining worker for ``handoff_path``, windowless.

    ``--background`` is what makes the worker headless rather than a second
    application: in that mode the training entry point applies its
    below-normal resource policy and never shows its window.

    Raises:
        TrainingLaunchError: If the launcher or the job data is missing, or
            the process could not be started.
    """
    root = Path(training_root).expanduser().resolve()
    launcher = root / LAUNCHER_NAME
    if not launcher.is_file():
        raise TrainingLaunchError(f"Retraining launcher not found: {launcher}")
    handoff = Path(handoff_path).expanduser().resolve()
    if not handoff.is_file():
        raise TrainingLaunchError(f"Retraining job data not found: {handoff}")

    try:
        worker = _start_logged(
            [str(launcher), str(handoff), "--background"],
            cwd=root,
            log_path=handoff.with_name(WORKER_LOG_NAME),
        )
    except OSError as exc:
        raise TrainingLaunchError(f"Failed to start retraining: {exc}") from exc

    logger.info("Retraining worker started (pid %s) for %s", worker.process.pid, handoff)
    return worker


def launch_training_workbench(*, training_root: str | Path, log_dir: str | Path | None = None) -> LaunchedWorker:
    """Open the training project's own full editing GUI, windowed.

    This is the annotation/config/color-baseline tool, not the headless
    retraining worker: it calls the launcher with ``--open``, which shows the
    window with no job pre-selected. The launcher's own console is still
    suppressed -- the operator asked for the training tool's window, not an
    extra console box behind it -- so this goes through the same
    ``CREATE_NO_WINDOW`` path.

    ``--open`` matters, not just ``--resume-latest`` with the console hidden:
    resuming requires an actual resumable job, and the first shape this bug
    took was a silent no-op once the latest job had already been deployed --
    the launcher exited almost instantly, and its own failure ``pause``
    returned immediately too, because a windowless child has no console for
    a person to press a key in. That silence is also why the output is
    captured here rather than discarded: a future failure this launcher
    cannot anticipate should show up in the station's logs, not disappear
    the same way.

    Raises:
        TrainingLaunchError: If the launcher is missing or the process could
            not be started.
    """
    root = Path(training_root).expanduser().resolve()
    launcher = root / LAUNCHER_NAME
    if not launcher.is_file():
        raise TrainingLaunchError(f"Training launcher not found: {launcher}")
    if log_dir is None:
        from core.station_data import load_station_data_paths

        log_dir = load_station_data_paths().logs

    log_path = Path(log_dir) / f"training_tool_{datetime.now():%Y%m%d_%H%M%S}.log"
    try:
        worker = _start_logged([str(launcher), "--open"], cwd=root, log_path=log_path)
    except OSError as exc:
        raise TrainingLaunchError(f"Failed to start training tool: {exc}") from exc

    logger.info("Training workbench opened (pid %s), output in %s", worker.process.pid, worker.log_path)
    return worker


def launch_labelimg(
    *,
    training_root: str | Path,
    request_path: str | Path,
) -> subprocess.Popen[str]:
    """Open LabelImg on a new-model job's images, through the training launcher.

    LabelImg is vendored in the training project and runs on its Python, so
    the launcher's ``--label`` resolves the environment exactly as it does for
    training. The request file names the folders and the ordered classes
    (``picture_tool.annotate``). The returned process ends when LabelImg
    closes, which is how the 新模型 page knows to re-count the labels.

    Raises:
        TrainingLaunchError: If the launcher or request is missing, or the
            process could not be started.
    """
    root = Path(training_root).expanduser().resolve()
    launcher = root / LAUNCHER_NAME
    if not launcher.is_file():
        raise TrainingLaunchError(f"Training launcher not found: {launcher}")
    request = Path(request_path).expanduser().resolve()
    if not request.is_file():
        raise TrainingLaunchError(f"Annotation request not found: {request}")
    try:
        process = subprocess.Popen(
            [str(launcher), "--label", str(request)],
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=CREATE_NO_WINDOW,
        )
    except OSError as exc:
        raise TrainingLaunchError(f"Failed to start LabelImg: {exc}") from exc

    logger.info("LabelImg started (pid %s) for %s", process.pid, request)
    return process


class WorkerLogWatcher(QObject):
    """Report when a started program ends.

    A timer, not a thread that waits: a page may forget this at any time, and
    the program must not notice.
    """

    finished_with_code = pyqtSignal(int)

    def __init__(self, worker: LaunchedWorker, *, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker = worker
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self.poll)
        self._timer.start()

    def poll(self) -> None:
        code = self._worker.process.poll()
        if code is None:
            return
        self._timer.stop()
        self._note_exit(code)
        self.finished_with_code.emit(code)
        self.deleteLater()

    def _note_exit(self, code: int) -> None:
        """Keep the code: after a native crash it is the only trace."""
        logger.info("The training program exited with code %s", code)
        try:
            with self._worker.log_path.open("ab") as log:
                log.write(f"\n[worker exited with code {code}]\n".encode())
        except OSError as exc:
            logger.warning("The exit code is not in the output file: %s", exc)


def watch_worker(worker: LaunchedWorker) -> WorkerLogWatcher:
    """Watch ``worker`` for as long as this program runs, whatever page is shown."""
    return WorkerLogWatcher(worker, parent=QCoreApplication.instance())


class WorkerOutputReader(QThread):
    """Stream a child process's merged output without blocking the GUI.

    Kept beside the launcher because the two are only correct together: the
    launcher asks for a pipe, and a pipe nobody drains will eventually block
    the child once its buffer fills -- turning "runs quietly in the
    background" into "stops halfway through, for no visible reason".
    """

    line_ready = pyqtSignal(str)
    finished_with_code = pyqtSignal(int)

    def __init__(self, process: subprocess.Popen[str]) -> None:
        super().__init__()
        self._process = process

    def run(self) -> None:  # pragma: no cover - exercised through the GUI
        stream = self._process.stdout
        if stream is not None:
            for line in stream:
                if self.isInterruptionRequested():
                    break
                text = line.rstrip()
                if text:
                    self.line_ready.emit(text)
        self.finished_with_code.emit(self._process.wait())
