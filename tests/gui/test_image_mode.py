"""Verifying with photos on the station screen, with no camera connected.

It used to take the engineering console (PIN), a one-file non-native dialog,
locking the console again on the way back and a separate start press, for
every single photo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

import cv2  # noqa: E402
from PyQt5.QtCore import QMimeData, QPoint, Qt, QUrl  # noqa: E402
from PyQt5.QtGui import QDropEvent  # noqa: E402

import app.gui.main_window as main_window_module  # noqa: E402
from app.gui.main_window import DetectionSystemGUI  # noqa: E402


@pytest.fixture
def gui(qtbot):
    window = DetectionSystemGUI()
    qtbot.addWidget(window)
    yield window
    window.close()


@pytest.fixture
def station(gui, monkeypatch):
    areas = {"Cable1": ["A"]}
    gui._catalog.products = lambda: list(areas)
    gui._catalog.areas = lambda product: areas.get(product, [])
    gui._catalog.inference_types = lambda product, area: ["yolo"]
    gui._catalog.config_exists = lambda *scope: True
    gui._update_model_combos()
    gui._select_scope("Cable1", "A", "yolo", reason="test")
    monkeypatch.setattr(gui.controller, "has_system", lambda: True)
    gui.inspected = []

    def run(frame, product, area, inference_type, generation):
        gui.inspected.append(Path(gui.selected_image_path).name)
        gui._single_shot_running = False

    monkeypatch.setattr(gui, "_run_single_shot", run)
    monkeypatch.setattr(gui, "_apply_model_light_brightness", lambda *a: None)
    gui.use_camera_chk.blockSignals(True)
    gui.use_camera_chk.setChecked(False)
    gui.use_camera_chk.blockSignals(False)
    gui.update_start_enabled()
    return gui


def _photos(tmp_path: Path, *names: str) -> list[Path]:
    paths = []
    for name in names:
        path = tmp_path / name
        cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
        paths.append(path)
    return paths


def _press_start(gui, qtbot):
    gui._reset_ui_state()
    gui.update_start_enabled()
    gui.start_btn.click()
    qtbot.waitUntil(lambda: gui._single_shot_thread is None or not gui._single_shot_thread.is_alive(), timeout=3000)


def test_without_a_camera_the_start_button_picks_images_and_inspects_the_first(station, tmp_path, monkeypatch, qtbot):
    photos = _photos(tmp_path, "1.png", "2.png", "3.png")
    monkeypatch.setattr(
        main_window_module.QFileDialog, "getOpenFileNames", staticmethod(lambda *a, **k: ([str(p) for p in photos], ""))
    )

    assert station.start_btn.text() == "選擇圖片並檢測"
    assert station.image_source_bar.isVisibleTo(station)
    # No camera, no exposure: the line-start chip would only mislead here.
    assert station.station_top_bar.line_start_chip.isHidden()
    _press_start(station, qtbot)

    assert station.inspected == ["1.png"]
    assert station.start_btn.text() == "檢測下一張（2 / 3）"
    assert "1 / 3" in station.image_source_bar.source_label.text()


def test_each_further_press_inspects_the_next_photo(station, tmp_path, qtbot):
    station._image_queue = main_window_module.ImageQueue.of(_photos(tmp_path, "1.png", "2.png"))

    _press_start(station, qtbot)
    _press_start(station, qtbot)

    assert station.inspected == ["1.png", "2.png"]
    assert station.start_btn.text() == "選擇其他圖片…"


def test_the_arrows_inspect_the_photo_they_land_on(station, tmp_path, qtbot):
    station._image_queue = main_window_module.ImageQueue.of(_photos(tmp_path, "1.png", "2.png"))
    _press_start(station, qtbot)
    station._reset_ui_state()
    station.update_start_enabled()

    station.image_source_bar.next_button.click()
    qtbot.waitUntil(lambda: len(station.inspected) == 2, timeout=3000)
    station._reset_ui_state()
    station.update_start_enabled()
    station.image_source_bar.previous_button.click()
    qtbot.waitUntil(lambda: len(station.inspected) == 3, timeout=3000)

    assert station.inspected == ["1.png", "2.png", "1.png"]


def _drop(gui, *paths: Path) -> None:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    event = QDropEvent(QPoint(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    gui.dropEvent(event)


def test_a_dropped_folder_is_inspected_from_its_first_photo(station, tmp_path, qtbot):
    folder = tmp_path / "batch"
    folder.mkdir()
    _photos(folder, "b.png", "a.png")

    _drop(station, folder)
    qtbot.waitUntil(lambda: station.inspected == ["a.png"], timeout=3000)

    assert len(station._image_queue.paths) == 2


def test_dropping_nothing_inspectable_says_so(station, tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("x", encoding="utf-8")

    _drop(station, note)

    assert station.inspected == []
    assert "沒有可檢測的圖片" in station.statusBar().currentMessage()


def test_camera_mode_hides_the_strip_and_keeps_the_plain_button(station):
    station.use_camera_chk.blockSignals(True)
    station.use_camera_chk.setChecked(True)
    station.use_camera_chk.blockSignals(False)

    station.update_start_enabled()

    assert not station.image_source_bar.isVisibleTo(station)
    assert station.start_btn.text() == "開始檢測"
