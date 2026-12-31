"""Open the training tool, and know whether its window is there yet.

It takes about nine seconds to come up: the environment check and the imports
each take about four. The button used to show nothing meanwhile, so people
pressed it again, and every press opened another tool.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Callable

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from app.gui.training_launcher import LaunchedWorker, TrainingLaunchError, WorkerLogWatcher

logger = logging.getLogger(__name__)

IDLE, OPENING, OPEN = "idle", "opening", "open"

#: Printed by the training tool (``picture_tool.gui.app``) once its window is up.
_WINDOW_READY = re.compile(r"^WINDOW_READY (\d+)\n", re.MULTILINE)
#: The launcher's lines that say what went wrong.
_REASON = re.compile(r"ERROR|Error|Missing/failed")


def bring_to_front(window: int) -> None:
    """Show another process's window, also when it was minimized."""
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    user32, handle = ctypes.windll.user32, wintypes.HWND(window)
    if user32.IsIconic(handle):
        user32.ShowWindow(handle, 9)  # SW_RESTORE
    user32.SetForegroundWindow(handle)


class TrainingWorkbench(QObject):
    """One training tool at a time, with a state the button can show."""

    state_changed = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        launch: Callable[[], LaunchedWorker],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.launch = launch
        self.state = IDLE
        #: Training tools up to 0.9.0 never report their window. Longer than a
        #: slow start, so that a slow computer is not taken for an old version.
        self.timeout_ms = 60_000
        #: The tool started last; an earlier one no longer counts.
        self._worker: LaunchedWorker | None = None
        self._window = 0
        self._looking = QTimer(self)
        self._looking.setInterval(500)
        self._looking.timeout.connect(self.look_for_window)
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(lambda: self._set_state(IDLE))

    def open(self) -> None:
        """Start the tool, or show the one that is already open."""
        if self.state == OPEN:
            bring_to_front(self._window)
        if self.state != IDLE:
            return
        try:
            worker = self._worker = self.launch()
        except TrainingLaunchError as exc:
            self.failed.emit(str(exc))
            return
        watcher = WorkerLogWatcher(worker, parent=self)
        watcher.finished_with_code.connect(lambda code: self._on_closed(worker, code))
        self._set_state(OPENING)
        self._timeout.start(self.timeout_ms)
        self._looking.start()

    def _printed(self) -> str:
        """What the tool has printed so far; the last line may be half there."""
        try:
            return self._worker.log_path.read_text(encoding="utf-8", errors="replace") if self._worker else ""
        except OSError as exc:
            logger.debug("The training tool's output cannot be read: %s", exc)
            return ""

    def look_for_window(self) -> None:
        ready = _WINDOW_READY.search(self._printed())
        if ready:
            self._looking.stop()
            self._window = int(ready[1])
            self._set_state(OPEN)

    def _on_closed(self, worker: LaunchedWorker, code: int) -> None:
        if worker is not self._worker:
            return
        self._looking.stop()
        came_up = self.state == OPEN
        self._set_state(IDLE)
        if code and not came_up:
            output = self._printed().split("\n")
            reasons = [line for line in output if _REASON.search(line)]
            self.failed.emit("\n".join((reasons or output)[-6:]).strip())

    def _set_state(self, state: str) -> None:
        self._timeout.stop()
        self.state = state
        self.state_changed.emit(state)
