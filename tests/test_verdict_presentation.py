"""What the operator's verdict column says, tested on plain results."""

from __future__ import annotations

import logging

import pytest

from app.gui.verdict_presentation import (
    build_verdict_rows,
    idle_hint,
    verdict_headline,
    verdict_next_action,
    verdict_subtitle,
)
from core.config import DetectionConfig
from core.pipeline.context import DetectionContext
from core.pipeline.steps import PositionCheckStep
from core.types import DetectionItem, DetectionResult

EXPECTED = ["Red", "Green", "Orange", "Yellow", "Black", "Black"]
SWAPPED = ["Orange", "Green", "Red", "Yellow", "Black", "Black"]


def _wire(label: str, index: int, **metadata: object) -> DetectionItem:
    return DetectionItem(
        label=label,
        confidence=0.9,
        bbox_xyxy=(0, 0, 1, 1),
        metadata={"source_index": index, **metadata},
    )


def _color_items(labels: list[str], *, failing: int | None = None) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    for index, label in enumerate(labels):
        ok = index != failing
        items.append(
            {
                "index": index,
                "class_name": label,
                "best_color": label if ok else "Blue",
                "is_ok": ok,
                "diff": 0.1 if ok else 0.8,
                "threshold": 0.3,
            }
        )
    return items


def _rows_by_check(result: DetectionResult, language: str = "zh") -> dict[str, object]:
    return {row.check: row for row in build_verdict_rows(result, language)}


@pytest.mark.parametrize(
    ("status", "tone", "title"),
    (
        ("PASS", "ok", "OK"),
        ("FAIL", "ng", "NG"),
        ("DETECTION_FAIL", "ng", "NG"),
        ("ERROR", "warn", "系統異常"),
        ("INFERENCE_ERROR", "warn", "系統異常"),
        ("RUNNING...", "info", "檢測中"),
        ("AUTO", "info", "自動觸發"),
        ("", "neutral", "等待放置"),
        ("READY", "neutral", "等待放置"),
        ("custom", "neutral", "CUSTOM"),
    ),
)
def test_headline_maps_every_status_onto_the_line_vocabulary(status: str, tone: str, title: str) -> None:
    headline = verdict_headline(status, "zh")
    assert (headline.tone, headline.title) == (tone, title)


def test_idle_hints_name_the_next_physical_step() -> None:
    assert idle_hint("READY", "zh") == "請放置工件後開始檢測"
    assert "勿移動" in idle_hint("RUNNING...", "zh")
    assert "自動觸發" in idle_hint("AUTO", "zh")
    assert "工程" in idle_hint("ERROR", "zh")


def test_swapped_wires_are_named_by_position_and_expected_colour() -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        items=[_wire(label, index) for index, label in enumerate(SWAPPED)],
        sequence_check={"is_ok": False, "reason": "order_mismatch", "expected": EXPECTED, "observed": SWAPPED},
    )

    row = _rows_by_check(result)["sequence"]

    assert not row.ok
    assert row.text == "位置 1、3 不符（應為 Red、Orange）"


def test_sequence_length_mismatch_states_both_counts() -> None:
    result = DetectionResult(
        status="FAIL",
        sequence_check={"is_ok": False, "reason": "length_mismatch", "expected": EXPECTED, "observed": EXPECTED[:5]},
    )

    assert _rows_by_check(result, "en")["sequence"].text == "Expected 6, found 5"


def test_passing_board_lists_each_check_as_ok() -> None:
    items = [_wire(label, index) for index, label in enumerate(EXPECTED)]
    result = DetectionResult(
        status="PASS",
        items=items,
        sequence_check={"is_ok": True, "expected": EXPECTED, "observed": EXPECTED},
        color_check={"is_ok": True, "items": _color_items(EXPECTED)},
    )

    rows = build_verdict_rows(result, "zh")

    assert [row.check for row in rows] == ["sequence", "color", "count"]
    assert all(row.ok for row in rows)
    assert rows[0].text == "6 條順序正確"
    assert rows[1].text == "6 項符合基準"
    assert rows[2].text == "偵測 6 件，無缺件"
    assert verdict_next_action(result, "zh") == ""


def test_colour_failure_uses_the_shared_mismatch_wording() -> None:
    items = [_wire(label, index) for index, label in enumerate(EXPECTED)]
    result = DetectionResult(
        status="DETECTION_FAIL",
        items=items,
        color_check={"is_ok": False, "items": _color_items(EXPECTED, failing=2)},
    )

    row = _rows_by_check(result)["color"]

    assert not row.ok
    assert "Orange" in row.text
    assert "Blue" in row.text


def test_colour_item_for_a_removed_duplicate_is_not_counted() -> None:
    # Only items 0 and 1 survived the duplicate filter; colour item 2 belongs
    # to a box the operator cannot see, so it must not inflate the count.
    result = DetectionResult(
        status="PASS",
        items=[_wire("Red", 0), _wire("Green", 1)],
        color_check={"is_ok": True, "items": _color_items(["Red", "Green", "Green"])},
    )

    assert _rows_by_check(result)["color"].text == "2 項符合基準"


def test_missing_and_unexpected_parts_share_the_count_row() -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        items=[_wire("A", 0)],
        missing_items=["B", "C", "D", "E"],
        unexpected_items=["Z"],
    )

    row = _rows_by_check(result)["count"]

    assert not row.ok
    assert row.text == "缺件：B、C、D…；未預期：Z"


def test_position_failure_carries_the_fixture_hint() -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        items=[
            _wire("A", 0, position_status="WRONG", position_error=8.0, position_offset={"dx": 8.0, "dy": 4.0}),
            _wire("B", 1, position_status="WRONG", position_error=8.5, position_offset={"dx": 8.5, "dy": 4.2}),
        ],
    )

    row = _rows_by_check(result)["position"]

    assert not row.ok
    assert row.text.startswith("位置偏移：A、B")
    assert "avg dx" in row.text


def test_alignment_is_listed_only_when_it_fails() -> None:
    passing = DetectionResult(status="PASS", metadata={"alignment_quality": {"enabled": True, "is_ok": True}})
    failing = DetectionResult(
        status="DETECTION_FAIL",
        metadata={"alignment_quality": {"enabled": True, "is_ok": False, "issues": ["alignment_dx_out_of_range"]}},
    )

    assert "alignment" not in _rows_by_check(passing)
    assert _rows_by_check(failing)["alignment"].text == "水平偏移超出範圍"


def test_anomaly_model_shows_its_score_instead_of_a_count() -> None:
    result = DetectionResult(status="FAIL", anomaly_score=0.81234, inference_type="anomalib")

    row = _rows_by_check(result)["anomaly"]

    assert row.text == "異常分數 0.812"
    assert not row.ok


def test_backend_error_is_a_single_system_row() -> None:
    result = DetectionResult(status="INFERENCE_ERROR", error="ORT unavailable", missing_items=["A"])

    rows = build_verdict_rows(result, "zh")

    assert len(rows) == 1
    assert (rows[0].check, rows[0].ok, rows[0].text) == ("system", False, "ORT unavailable")


def test_an_ng_is_never_shown_with_only_passing_rows() -> None:
    # The pipeline said FAIL but no individual check explains why: the column
    # must still show a red row rather than a list of ticks under an NG lamp.
    result = DetectionResult(
        status="FAIL",
        error="inspection rule failed",
        items=[_wire("A", 0)],
    )

    rows = build_verdict_rows(result, "zh")

    assert any(not row.ok for row in rows)
    assert rows[-1].check == "reason"
    assert rows[-1].text == "inspection rule failed"


def test_subtitle_is_the_headline_and_the_action_follows_the_rows() -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        sequence_check={"is_ok": False, "reason": "order_mismatch", "expected": EXPECTED, "observed": SWAPPED},
    )

    assert verdict_subtitle(result, "zh") == "排列順序異常"
    assert verdict_next_action(result, "zh")
    assert verdict_subtitle(result, "en") == "Sequence"
    assert verdict_next_action(result, "en")


def test_a_missing_standard_box_is_not_shown_as_a_shifted_part():
    """The setting is incomplete, so nobody should be sent to check the board."""
    box = {"x1": 40, "y1": 40, "x2": 60, "y2": 60}
    config = DetectionConfig(weights="unused.onnx")
    config.expected_items = {"P": {"A": ["J6", "J7"]}}
    config.position_config = {"P": {"A": {"enabled": True, "tolerance": 5, "expected_boxes": {"J7": box}}}}
    ctx = DetectionContext(
        product="P",
        area="A",
        inference_type="yolo",
        frame=None,
        processed_image=None,
        result={
            "detections": [
                {"class": "J6", "cx": 200, "cy": 200},
                {"class": "J7", "cx": 50, "cy": 50},
            ]
        },
        status="PASS",
        config=config,
    )
    PositionCheckStep(logging.getLogger(__name__), "P", "A").run(ctx)
    result = DetectionResult(
        status=ctx.status,
        error=ctx.result["error"],
        items=[_wire(d["class"], i, **d) for i, d in enumerate(ctx.result["detections"])],
    )

    failing = [row for row in build_verdict_rows(result, "zh") if not row.ok]

    assert [row.text for row in failing] == ["位置檢測缺少標準框：J6，無法判定。請補齊設定。"]
    assert verdict_next_action(result, "zh") == "請通知工程人員檢查設定"
