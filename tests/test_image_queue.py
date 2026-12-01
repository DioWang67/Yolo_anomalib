"""Inspecting saved images one after another: what the next press does."""

from __future__ import annotations

from pathlib import Path

from app.gui.image_queue import ImageQueue, expand_dropped, source_text, start_button_text


def _files(tmp_path: Path, *names: str) -> list[Path]:
    paths = []
    for name in names:
        path = tmp_path / name
        path.write_bytes(b"x")
        paths.append(path)
    return paths


def test_only_images_are_queued_once_each_in_the_order_picked(tmp_path):
    a, b, note = _files(tmp_path, "b.jpg", "a.PNG", "note.txt")

    queue = ImageQueue.of([a, b, note, a])

    assert queue.paths == (a, b)


def test_each_press_inspects_the_next_image_until_none_are_left(tmp_path):
    queue = ImageQueue.of(_files(tmp_path, "1.jpg", "2.jpg"))
    seen = []
    for _ in range(3):
        queue, path = queue.next_to_inspect()
        if path is None:
            break
        seen.append(path.name)
        queue = queue.mark_inspected()

    assert seen == ["1.jpg", "2.jpg"]
    assert queue.next_to_inspect()[1] is None


def test_stepping_back_inspects_that_image_again(tmp_path):
    queue = ImageQueue.of(_files(tmp_path, "1.jpg", "2.jpg")).mark_inspected()
    queue, _ = queue.next_to_inspect()
    queue = queue.mark_inspected()

    queue = queue.step(-1)

    assert queue.current.name == "1.jpg"
    assert queue.next_to_inspect()[1].name == "1.jpg"
    assert queue.step(-5).index == 0 and queue.step(9).index == 1


def test_a_dropped_folder_brings_its_images_in_name_order(tmp_path):
    folder = tmp_path / "shots"
    folder.mkdir()
    _files(folder, "b.jpg", "A.jpg", "readme.md")
    (single,) = _files(tmp_path, "z.bmp")

    found = expand_dropped([folder, single, tmp_path / "missing.jpg"])

    assert [p.name for p in found] == ["A.jpg", "b.jpg", "z.bmp"]


def test_the_button_says_what_the_next_press_does(tmp_path):
    empty = ImageQueue()
    queue = ImageQueue.of(_files(tmp_path, "1.jpg", "2.jpg", "3.jpg"))

    assert start_button_text(empty, "zh") == "選擇圖片並檢測"
    assert start_button_text(queue, "zh") == "開始檢測"
    assert start_button_text(queue.mark_inspected(), "zh") == "檢測下一張（2 / 3）"
    assert start_button_text(queue.step(2).mark_inspected(), "zh") == "選擇其他圖片…"
    assert source_text(queue.step(1), "zh") == "圖片 2 / 3：2.jpg"
    assert "拖進視窗" in source_text(empty, "zh")
