"""Every expected part needs a standard box before its position can be judged."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_yolo_inference_model import DummyConfig, FakeYOLO

import core.yolo_inference_model as yolo_backend
from core.pipeline.finalize import finalize_status
from core.position_validator import (
    describe_missing_standard_boxes,
    find_missing_standard_boxes,
)

BOX = {"x1": 0, "y1": 0, "x2": 10, "y2": 10}


@pytest.mark.parametrize(
    ("items", "boxes", "missing"),
    [
        (["J6", "J7"], {"J6": BOX, "J7": BOX}, {}),
        (["J6", "J7"], {"J7": BOX}, {"J6": (1, 0)}),
        (["J6", "J7"], {}, {"J6": (1, 0), "J7": (1, 0)}),
        (["J6"], None, {"J6": (1, 0)}),
        (["W"] * 9, {f"W#{i}": BOX for i in range(9)}, {}),
        (["W"] * 9, {f"W#{i}": BOX for i in range(8)}, {"W": (9, 8)}),
        (["W"] * 9, {"W": BOX}, {"W": (9, 1)}),
        # Detections are matched by exact name, so these boxes are never used.
        (["J6"], {"j6": BOX}, {"J6": (1, 0)}),
        (["J6"], {"J6 ": BOX}, {"J6": (1, 0)}),
        # A box without a centre cannot be compared with anything.
        (["W", "W"], {"W#0": BOX, "W#1": {}}, {"W": (2, 1)}),
        (["W", "W"], {"W#0": BOX, "W#1": {"x1": 0, "y1": 0, "x2": 9}}, {"W": (2, 1)}),
        (["W", "W"], {"W#0": BOX, "W#1": {**BOX, "cx": None, "cy": 5}}, {"W": (2, 1)}),
        (["W"], {"W#0": None}, {"W": (1, 0)}),
        # The part names are cleaned like the count check does.
        (["J6 ", "", " "], {"J6": BOX}, {}),
        # A part may itself be named like an indexed box.
        (["LED#1"], {"LED#1": BOX}, {}),
        # Boxes nothing asks for are harmless.
        (["J6"], {"J6#0": BOX, "J6#1": BOX, "X": BOX}, {}),
        ([], {}, {}),
        (None, {}, {}),
    ],
)
def test_the_parts_without_enough_standard_boxes_are_found(items, boxes, missing):
    assert find_missing_standard_boxes(items, boxes) == missing


def test_parts_are_reported_in_the_order_they_are_expected():
    missing = find_missing_standard_boxes(["J7", "C22", "J6"], {"C22": BOX})

    assert list(missing) == ["J7", "J6"]


def test_the_description_gives_counts_only_for_repeated_parts():
    text = describe_missing_standard_boxes({"J6": (1, 0), "White": (9, 8)})

    assert text == "J6、White（需要 9，只有 8）"


@pytest.fixture
def inspect(monkeypatch):
    """Run ``infer`` with the real position check on parts at the given centres."""

    def run(items: list[str], boxes: dict, parts: list[tuple[str, int]]) -> dict:
        detections = [{"class": name, "confidence": 0.9, "bbox": [x - 5, 0, x + 5, 10]} for name, x in parts]
        detector = SimpleNamespace(process_detections=lambda _pred, _processed, image, _items: (image, detections, []))
        monkeypatch.setattr(yolo_backend, "YOLO", FakeYOLO)
        monkeypatch.setattr(yolo_backend, "YOLODetector", lambda *_: detector)
        config = DummyConfig()
        config.fail_on_unexpected = False
        config.set_items("P", "A", items)
        config.position_config = {
            "P": {
                "A": {
                    "enabled": True,
                    "tolerance": 5,
                    "tolerance_unit": "pixel",
                    "alignment": {"enabled": False},
                    "expected_boxes": boxes,
                }
            }
        }
        model = yolo_backend.YOLOInferenceModel(config=config)
        model.logger = MagicMock()
        assert model.initialize("P", "A")
        result = model.infer(np.zeros((60, 80, 3), np.uint8), product="P", area="A")
        ctx = SimpleNamespace(status=result["status"], result=result, color_result=None)
        finalize_status(ctx)
        return {**result, "status": ctx.status}

    return run


def _at(x: int) -> dict[str, int]:
    return {"x1": x - 5, "y1": 0, "x2": x + 5, "y2": 10}


def _marks(result: dict) -> list[str]:
    return [det["position_status"] for det in result["detections"]]


def test_complete_boxes_judge_repeated_parts(inspect):
    boxes = {"W#0": _at(10), "W#1": _at(40)}

    assert inspect(["W", "W"], boxes, [("W", 40), ("W", 10)])["status"] == "PASS"
    assert inspect(["W", "W"], boxes, [("W", 60), ("W", 10)])["status"] == "DETECTION_FAIL"


@pytest.mark.parametrize(
    "boxes",
    [
        {"W#0": _at(10)},
        {"W#0": _at(10), "W#1": {}},
        # One plain box: both parts are compared with it, so one looks shifted.
        {"W": _at(10)},
    ],
)
def test_a_repeated_part_with_too_few_boxes_is_not_judged_at_all(inspect, boxes):
    """Which copy lacks its box is unknown, so none is called right or shifted."""
    boxes = {**boxes, "J7": _at(70)}
    result = inspect(["W", "W", "J7"], boxes, [("W", 10), ("W", 40), ("J7", 70)])

    assert result["status"] == "DETECTION_FAIL"
    assert result["error"] == "位置檢測缺少標準框：W（需要 2，只有 1），無法判定。請補齊設定。"
    assert _marks(result) == ["UNKNOWN", "UNKNOWN", "CORRECT"]


def test_a_shifted_part_is_still_named_next_to_an_unjudged_one(inspect):
    result = inspect(["J6", "J7"], {"J7": _at(70)}, [("J6", 10), ("J7", 40)])

    assert result["status"] == "DETECTION_FAIL"
    assert _marks(result) == ["UNKNOWN", "WRONG"]


def test_spaces_in_a_part_name_do_not_fail_a_judged_board(inspect):
    assert inspect(["J6 "], {"J6": _at(10)}, [("J6", 10)])["status"] == "PASS"
