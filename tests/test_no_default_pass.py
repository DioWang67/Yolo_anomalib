"""A check that produced no usable result must never come out as PASS."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_anomalib_inference_model_functional import DummyBaseConfig, DummyLogger
from test_yolo_inference_model import (
    DummyConfig,
    FakeDetector,
    FakeValidator,
    FakeYOLO,
)

import core.anomalib_inference_model as anomalib_backend
import core.anomalib_lightning_inference as lightning
import core.yolo_inference_model as yolo_backend
from core.exceptions import ModelInferenceError
from core.fusion_inference import FusionInferenceRunner
from core.pipeline.finalize import finalize_status
from core.result_adapter import normalize_result

FRAME = np.zeros((60, 80, 3), dtype=np.uint8)


@pytest.mark.parametrize("raw", [{}, {"status": None}, {"status": ""}, {"status": "OK?"}])
def test_a_missing_or_unknown_verdict_is_an_error(raw):
    result = normalize_result(raw, "yolo", FRAME)

    assert result["status"] == "INFERENCE_ERROR"
    assert "判定" in result["error"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PASS", "PASS"),
        (" pass ", "PASS"),
        ("FAIL", "FAIL"),
        ("DETECTION_FAIL", "DETECTION_FAIL"),
        ("ERROR", "ERROR"),
        ("INFERENCE_ERROR", "INFERENCE_ERROR"),
    ],
)
def test_known_verdicts_are_kept(raw, expected):
    result = normalize_result({"status": raw, "error": "why"}, "yolo", FRAME)

    assert (result["status"], result["error"]) == (expected, "why")


_BAD_SCORES = [None, "abc", float("nan"), float("inf")]


@pytest.mark.parametrize("payload", [{}, *({"anomaly_score": s} for s in _BAD_SCORES)])
def test_the_anomaly_backend_refuses_an_unusable_score(monkeypatch, payload):
    model = anomalib_backend.AnomalibInferenceModel(config=DummyBaseConfig())
    model.logger = DummyLogger()
    model.is_initialized = True
    monkeypatch.setattr(
        anomalib_backend, "lightning_inference", lambda *_a, **_k: dict(payload, x=1)
    )

    with pytest.raises(ModelInferenceError, match="異常分數"):
        model.infer(FRAME, product="P", area="A")


@pytest.mark.parametrize("pred", [{}, *({"pred_scores": s} for s in _BAD_SCORES)])
def test_the_anomaly_runtime_reports_an_unusable_score(pred):
    result = lightning._process_prediction(pred, "missing.png", "P", "A")

    assert "異常分數" in result["error"]
    assert "is_anomaly" not in result


def _fusion(*, yolo: dict, anomalib: dict | None = None) -> dict:
    engines = {
        name: SimpleNamespace(infer=lambda *_a, _r=result, **_k: dict(_r))
        for name, result in (("yolo", yolo), ("anomalib", anomalib))
        if result is not None
    }
    return FusionInferenceRunner(
        SimpleNamespace(get_cached_engine=lambda _p, _a, name: engines.get(name)),
        SimpleNamespace(timeout=5),
        None,
    ).run(FRAME, "P", "A", MagicMock())


def test_fusion_without_its_anomaly_model_is_an_error():
    result = _fusion(yolo={"status": "PASS", "detections": []})

    assert result["status"] == "INFERENCE_ERROR"
    assert "Anomalib model not loaded" in result["error"]


def _final_status(result: dict) -> str:
    ctx = SimpleNamespace(status=result["status"], result=result, color_result=None)
    finalize_status(ctx)
    return ctx.status


@pytest.fixture
def yolo_result(monkeypatch):
    """Infer one clean board with the given position settings."""
    monkeypatch.setattr(yolo_backend, "YOLO", FakeYOLO)
    monkeypatch.setattr(yolo_backend, "YOLODetector", FakeDetector)
    monkeypatch.setattr(yolo_backend, "PositionValidator", FakeValidator)

    def infer(position_config: dict) -> dict:
        config = DummyConfig()
        config.set_items("P", "A", ["bolt"])
        config.position_config = position_config
        config.fail_on_unexpected = False
        model = yolo_backend.YOLOInferenceModel(config=config)
        model.logger = MagicMock()
        assert model.initialize("P", "A")
        return model.infer(FRAME, product="P", area="A")

    return infer


@pytest.mark.parametrize("position", [{}, {"P": {"A": {"enabled": False}}}])
def test_a_switched_off_position_check_still_passes(yolo_result, position):
    assert _final_status(yolo_result(position)) == "PASS"


def test_unreadable_position_settings_fail_the_board(yolo_result):
    result = yolo_result({"P": ["not a mapping"]})

    assert _final_status(result) == "DETECTION_FAIL"
    assert "位置檢測的設定讀不到" in result["error"]


def test_unreadable_position_settings_survive_fusion(yolo_result):
    result = _fusion(
        yolo=yolo_result({"P": ["not a mapping"]}),
        anomalib={"status": "PASS", "is_anomaly": False, "anomaly_score": 0.1},
    )

    assert _final_status(result) == "DETECTION_FAIL"
    assert "位置檢測的設定讀不到" in result["error"]


_BOX = {"x1": 0, "y1": 0, "x2": 20, "y2": 20}


def _position(boxes: dict, *, enabled: bool = True) -> dict:
    return {"P": {"A": {"enabled": enabled, "expected_boxes": boxes}}}


@pytest.mark.parametrize("boxes", [{}, {"nut": _BOX}, {"Bolt": _BOX}])
def test_a_part_without_a_standard_box_fails_the_board(yolo_result, boxes):
    result = yolo_result(_position(boxes))

    assert _final_status(result) == "DETECTION_FAIL"
    assert result["error"] == "位置檢測缺少標準框：bolt，無法判定。請補齊設定。"
    assert result["position_check"]["missing_boxes"] == {
        "bolt": {"required": 1, "configured": 0}
    }


def test_a_complete_set_of_standard_boxes_still_passes(yolo_result):
    result = yolo_result(_position({"bolt": _BOX}))

    assert _final_status(result) == "PASS"
    assert "position_check" not in result
    assert "error" not in result


def test_standard_boxes_do_not_matter_while_the_check_is_off(yolo_result):
    result = yolo_result(_position({}, enabled=False))

    assert _final_status(result) == "PASS"
    assert "position_check" not in result


def test_a_missing_standard_box_survives_fusion(yolo_result):
    result = _fusion(
        yolo=yolo_result(_position({})),
        anomalib={"status": "PASS", "is_anomaly": False, "anomaly_score": 0.1},
    )

    assert _final_status(result) == "DETECTION_FAIL"
    assert "缺少標準框：bolt" in result["error"]
