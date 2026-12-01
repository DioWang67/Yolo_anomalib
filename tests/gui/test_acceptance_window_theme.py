"""The model-acceptance window speaks the same visual language as the line."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

from PyQt5.QtGui import QPixmap  # noqa: E402

import app.acceptance.main as acceptance_main  # noqa: E402
from app.acceptance.window import ScaledImageLabel  # noqa: E402
from app.gui import theme  # noqa: E402


def _corner(widget) -> str:
    return widget.grab().toImage().pixelColor(5, 5).name().upper()


def test_an_empty_image_pane_paints_the_dark_backdrop(qtbot) -> None:
    """Regression: with a StyledPanel frame Qt left a text-only pane white."""
    pane = ScaledImageLabel("尚未執行推論")
    qtbot.addWidget(pane)
    pane.resize(320, 240)
    pane.show()

    pane.set_source(None, empty_text="標註圖預覽已釋出")

    assert _corner(pane) == theme.IMAGE_BACKDROP.upper()


def test_an_image_pane_with_a_picture_keeps_the_backdrop_around_it(qtbot) -> None:
    pane = ScaledImageLabel("尚未選擇圖片")
    qtbot.addWidget(pane)
    pane.resize(400, 200)
    pane.show()
    picture = QPixmap(100, 100)
    picture.fill()

    pane.set_source(picture)

    assert _corner(pane) == theme.IMAGE_BACKDROP.upper()


def test_standalone_launch_installs_the_cis_theme(monkeypatch) -> None:
    calls: list[object] = []

    class _App:
        def setApplicationName(self, _name) -> None:  # noqa: N802 - Qt API name
            pass

        def exec_(self) -> int:
            return 0

    fake_app = _App()

    class _QApplication:
        @staticmethod
        def instance():
            return fake_app

    class _Window:
        def __init__(self, **_kwargs) -> None:
            pass

        def show(self) -> None:
            pass

    monkeypatch.setattr(acceptance_main, "QApplication", _QApplication)
    monkeypatch.setattr(acceptance_main, "ModelAcceptanceWindow", _Window)
    monkeypatch.setattr(acceptance_main, "apply_application_theme", calls.append)

    assert acceptance_main.main() == 0
    assert calls == [fake_app]
