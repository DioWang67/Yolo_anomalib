"""Open the training tool, and know whether its window is there yet.

It takes about nine seconds to come up: the environment check and the imports
each take about four. The button used to show nothing meanwhile, so people
pressed it again, and every press opened another tool.
"""

from __future__ import annotations

import logging
import re
import subprocess
import sys
from collections.abc import Callable

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from app.gui.training_launcher import TrainingLaunchError, WorkerOutputReader

logger = logging.getLogger(__name__)

IDLE, OPENING, OPEN = "idle", "opening", "open"

#: Printed by the training tool (``picture_tool.gui.app``) once its window is up.
_WINDOW_READY = re.compile(r"WINDOW_READY (\d+)")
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
        launch: Callable[[], subprocess.Popen[str]],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.launch = launch
        self.state = IDLE
        #: Training tools up to 0.9.0 never report their window. Longer than a
        #: slow start, so that a slow computer is not taken for an old version.
        self.timeout_ms = 60_000
        #: Kept until the end: a QThread must not be collected while it runs.
        self.readers: list[WorkerOutputReader] = []
        self._window = 0
        self._output: list[str] = []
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
            process = self.launch()
        except TrainingLaunchError as exc:
            self.failed.emit(str(exc))
            return
        self._output = []
        reader = WorkerOutputReader(process)
        reader.line_ready.connect(lambda line: self._on_line(reader, line))
        reader.finished_with_code.connect(lambda code: self._on_closed(reader, code))
        self.readers.append(reader)
        self._set_state(OPENING)
        self._timeout.start(self.timeout_ms)
        reader.start()

    def _on_line(self, reader: WorkerOutputReader, line: str) -> None:
        logger.info("[training-workbench] %s", line)
        if reader is not self.readers[-1]:
            return
        self._output.append(line)
        ready = _WINDOW_READY.fullmatch(line)
        if ready:
            self._window = int(ready[1])
            self._set_state(OPEN)

    def _on_closed(self, reader: WorkerOutputReader, code: int) -> None:
        if reader is not self.readers[-1]:
            return
        came_up = self.state == OPEN
        self._set_state(IDLE)
        if code and not came_up:
            reasons = [line for line in self._output if _REASON.search(line)]
            self.failed.emit("\n".join((reasons or self._output)[-6:]))

    def _set_state(self, state: str) -> None:
        self._timeout.stop()
        self.state = state
        self.state_changed.emit(state)
