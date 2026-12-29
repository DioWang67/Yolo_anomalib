"""The training tool takes about nine seconds to open; the button says so.

Without that, a press looked ignored: on 2026-12-29 three presses within 27
seconds opened three training tools.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QMessageBox

import app.gui.training_workbench as workbench_module
from app.gui.main_window import DetectionSystemGUI
from app.gui.panels.control_panel import ControlPanel
from app.gui.training_launcher import TrainingLaunchError
from app.gui.training_workbench import IDLE, OPEN, OPENING, TrainingWorkbench

pytestmark = pytest.mark.gui

# Repeats each line it is given; "exit N" ends it, as closing the window would.
_CHILD = """
import sys
for line in sys.stdin:
    if line.startswith("exit"):
        raise SystemExit(int(line.split()[1]))
    print(line, end="", flush=True)
"""


class _Tool:
    """Stands in for the launcher with real processes and real pipes."""

    def __init__(self) -> None:
        self.started: list[subprocess.Popen[str]] = []

    def __call__(self) -> subprocess.Popen[str]:
        process = subprocess.Popen(
            [sys.executable, "-c", _CHILD],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
        )
        self.started.append(process)
        return process

    def say(self, line: str, index: int = -1) -> None:
        stream = self.started[index].stdin
        assert stream is not None
        stream.write(line + "\n")
        stream.flush()


@pytest.fixture
def tool():
    tool = _Tool()
    yield tool
    for process in tool.started:
        process.kill()
        process.wait()


@pytest.fixture
def workbench(tool, qtbot, monkeypatch):
    raised: list[int] = []
    monkeypatch.setattr(workbench_module, "bring_to_front", raised.append)
    bench = TrainingWorkbench(tool)
    bench.raised = raised
    bench.failures = []
    bench.failed.connect(bench.failures.append)
    yield bench
    for process in tool.started:
        process.kill()
    for reader in bench.readers:
        assert reader.wait(5000)


def test_the_button_is_busy_until_the_window_is_really_there(workbench, tool, qtbot):
    workbench.open()
    assert workbench.state == OPENING

    tool.say("[ picture-tool doctor ]")
    qtbot.wait(100)
    assert workbench.state == OPENING

    tool.say("WINDOW_READY 4242")
    qtbot.waitUntil(lambda: workbench.state == OPEN)


def test_pressing_again_never_opens_a_second_tool(workbench, tool, qtbot):
    workbench.open()
    workbench.open()
    tool.say("WINDOW_READY 4242")
    qtbot.waitUntil(lambda: workbench.state == OPEN)
    workbench.open()

    assert len(tool.started) == 1
    assert workbench.raised == [4242]


def test_the_tool_can_be_opened_again_after_it_was_closed(workbench, tool, qtbot):
    workbench.open()
    tool.say("WINDOW_READY 4242")
    qtbot.waitUntil(lambda: workbench.state == OPEN)
    tool.say("exit 0")
    qtbot.waitUntil(lambda: workbench.state == IDLE)
    workbench.open()

    assert len(tool.started) == 2
    assert workbench.failures == []


def test_a_tool_that_does_not_come_up_says_why(workbench, tool, qtbot):
    workbench.open()
    tool.say("torch       : OK")
    tool.say("Missing/failed components: ['torch version']")
    tool.say("ERROR: Training runtime environment check failed.")
    tool.say("exit 1")
    qtbot.waitUntil(lambda: workbench.state == IDLE)

    assert workbench.failures == [
        "Missing/failed components: ['torch version']\n"
        "ERROR: Training runtime environment check failed."
    ]


def test_a_launcher_that_cannot_start_says_why(qtbot):
    def refuse():
        raise TrainingLaunchError("Training launcher not found: X")

    bench = TrainingWorkbench(refuse)
    with qtbot.waitSignal(bench.failed) as failure:
        bench.open()

    assert failure.args == ["Training launcher not found: X"]
    assert bench.state == IDLE


def test_a_training_tool_without_the_notice_does_not_block_the_button(
    tool, qtbot, workbench
):
    """0.9.0 and earlier never report the window."""
    workbench.timeout_ms = 50
    workbench.open()
    qtbot.waitUntil(lambda: workbench.state == IDLE)

    # A slow computer only looks like an old version: the window still counts.
    tool.say("WINDOW_READY 4242")
    qtbot.waitUntil(lambda: workbench.state == OPEN)
    assert workbench.failures == []


def test_an_earlier_tool_does_not_change_the_state_of_the_current_one(
    tool, qtbot, workbench
):
    workbench.timeout_ms = 50
    workbench.open()
    qtbot.waitUntil(lambda: workbench.state == IDLE)
    workbench.timeout_ms = 60_000
    workbench.open()
    tool.say("exit 1", index=0)
    qtbot.waitUntil(lambda: workbench.readers[0].isFinished())
    qtbot.wait(50)

    assert workbench.state == OPENING
    assert workbench.failures == []


def test_the_button_follows_the_state_through_language_and_lock(qtbot, tmp_path):
    settings = QSettings(str(tmp_path / "panel.ini"), QSettings.IniFormat)
    panel = ControlPanel(settings=settings)
    qtbot.addWidget(panel)
    button = panel.training_workbench_btn
    panel.set_language("zh_TW")
    assert button.text() == "訓練工具"

    panel.set_training_workbench_state(OPENING)
    assert button.text() == "開啟中…約 10 秒"
    panel.engineering_panel.setEnabled(True)
    assert not button.isEnabled()
    panel.set_language("en")
    assert button.text() == "Opening… about 10 s"
    panel.set_language("zh_TW")

    panel.set_training_workbench_state(OPEN)
    assert button.text() == "訓練工具（已開啟）"
    assert button.isEnabled()
    panel.set_training_workbench_state(IDLE)
    assert button.text() == "訓練工具"


def test_the_window_shows_the_state_and_the_reason(qtbot, tool, monkeypatch):
    # Qt crashes when a message box is really shown on Windows' offscreen platform.
    shown: list[QMessageBox] = []
    monkeypatch.setattr(QMessageBox, "show", lambda box: shown.append(box))
    window = DetectionSystemGUI()
    qtbot.addWidget(window)
    window.training_workbench.launch = tool
    monkeypatch.setattr(window.control_panel, "_verify_pin", lambda: True)
    window.control_panel.engineering_toggle_btn.click()
    button = window.control_panel.training_workbench_btn

    button.click()
    assert not button.isEnabledTo(window.control_panel.engineering_panel)
    tool.say("ERROR: Python was not found.")
    tool.say("exit 1")

    qtbot.waitUntil(lambda: bool(shown))
    box = shown[0]
    assert "Python was not found" in box.text()
    assert not box.isModal(), "inspection must stay usable"
    assert button.isEnabledTo(window.control_panel.engineering_panel)
