"""Every model-config field either reaches the runtime or says why it does not (GAP-07)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from core.config import DetectionConfig
from core.config_schema import ModelConfigSchema
from core.logging_config import DetectionLogger
from core.model_config_fields import (
    GLOBAL_ONLY_FIELDS,
    RUNTIME_MERGED_FIELDS,
    UNSUPPORTED_FIELDS,
    merge_model_layer,
)
from core.services.model_manager import ModelManager


def _schema_fields() -> set[str]:
    fields = getattr(ModelConfigSchema, "model_fields", None) or ModelConfigSchema.__fields__
    return set(fields)


def test_every_schema_field_is_classified() -> None:
    merged = set(RUNTIME_MERGED_FIELDS)
    global_only = set(GLOBAL_ONLY_FIELDS)
    unsupported = set(UNSUPPORTED_FIELDS)

    assert _schema_fields() <= merged | global_only | unsupported
    assert not merged & global_only
    assert not merged & unsupported
    assert not global_only & unsupported


def _manager(tmp_path: Path) -> ModelManager:
    return ModelManager(
        DetectionLogger(),
        engine_factory=lambda config: None,  # never called: no switch()
        results_root=tmp_path / "Result",
    )


def _samples(tmp_path: Path) -> dict[str, tuple[object, object]]:
    """``field -> (value written in the model config, value the runtime must hold)``."""
    weights = tmp_path / "model_weights.onnx"
    color_model = tmp_path / "color_stats.json"
    return {
        # scalars
        "device": ("cuda:0", "cuda:0"),
        "conf_thres": (0.61, 0.61),
        "iou_thres": (0.33, 0.33),
        "enable_yolo": (False, False),
        "enable_anomalib": (True, True),
        "enable_color_check": (True, True),
        "color_fail_closed": (False, False),
        "enable_custom_backends": (True, True),
        # optional mappings and values
        "exposure_time": ("777.0", "777.0"),
        "gain": ("3.0", "3.0"),
        "light_brightness": (42, 42),
        "calibration": ({"target_luma": 50.0}, {"target_luma": 50.0}),
        "expected_items": ({"P": {"A": ["x"]}}, {"P": {"A": ["x"]}}),
        "position_config": ({"P": {"A": {"enabled": True}}}, {"P": {"A": {"enabled": True}}}),
        "anomalib_config": ({"k": 1}, {"k": 1}),
        "color_threshold_overrides": ({"Red": 0.3}, {"Red": 0.3}),
        "color_rules_overrides": ({"Red": {"s_p90_max": 1.0}}, {"Red": {"s_p90_max": 1.0}}),
        "color_decision_tuning": ({"margin": 0.1}, {"margin": 0.1}),
        "color_roi_policy": ({"shrink": 0.2}, {"shrink": 0.2}),
        "color_baseline_algorithm_enforcement": ("strict", "strict"),
        "backends": ({"b": {"x": 1}}, {"b": {"x": 1}}),
        "pipeline": (["color_check"], ["color_check"]),
        "defect_coverage": ({"covered": ["missing_component"]}, {"covered": ["missing_component"]}),
        # operational
        "buffer_limit": (5, 5),
        "storage_queue_maxsize": (4, 4),
        "image_queue_maxsize": (3, 3),
        "image_queue_max_mb": (64, 64),
        "image_write_timeout_seconds": (12.5, 12.5),
        "min_free_disk_mb": (512, 512),
        "flush_interval": (2.0, 2.0),
        # storage and verdict (GAP-07)
        "fail_on_unexpected": (False, False),
        "save_original": (False, False),
        "save_processed": (False, False),
        "save_annotated": (False, False),
        "save_crops": (False, False),
        "save_fail_only": (True, True),
        "jpeg_quality": (80, 80),
        "png_compression": (6, 6),
        "max_crops_per_frame": (7, 7),
        # special handling
        "imgsz": ([1280, 960], (1280, 960)),
        "output_dir": ("outputs", str((tmp_path / "Result" / "outputs").resolve())),
        "weights": (str(weights), str(weights)),
        "color_model_path": (str(color_model), str(color_model)),
        "color_checker_type": ("stats", "stats"),
        "color_score_threshold": (0.7, 0.7),
        "steps": ({"count_check": {"strict": True}}, {"count_check": {"strict": True}}),
    }


@pytest.mark.parametrize("field_name", sorted(RUNTIME_MERGED_FIELDS))
def test_every_merged_field_reaches_the_runtime_config(field_name: str, tmp_path: Path) -> None:
    samples = _samples(tmp_path)
    assert field_name in samples, f"add a sample for {field_name}: a merged field needs a test"
    written, expected = samples[field_name]
    base = DetectionConfig(weights="base.onnx")
    assert getattr(base, field_name) != expected, "sample must differ from the default"
    merged = copy.deepcopy(base)

    _manager(tmp_path)._apply_model_config(merged, {field_name: written}, "P/A/yolo", model_cfg_dir=tmp_path)

    assert getattr(merged, field_name) == expected


def test_led_save_settings_now_apply(tmp_path: Path) -> None:
    led = {
        "save_fail_only": True,
        "save_crops": False,
        "save_processed": False,
        "jpeg_quality": 90,
        "png_compression": 3,
        "max_crops_per_frame": 0,
    }
    merged = DetectionConfig(weights="base.onnx")

    _manager(tmp_path)._apply_model_config(merged, dict(led), "LED/A/yolo", model_cfg_dir=tmp_path)

    for field_name, value in led.items():
        assert getattr(merged, field_name) == value, field_name
    assert merged.max_crops_per_frame == 0


def test_timeout_in_a_model_config_is_not_merged(tmp_path: Path) -> None:
    merged = DetectionConfig(weights="base.onnx", timeout=2)

    _manager(tmp_path)._apply_model_config(merged, {"timeout": 9}, "P/A/yolo", model_cfg_dir=tmp_path)

    assert merged.timeout == 2


def test_merge_model_layer_follows_the_runtime_fields() -> None:
    base = {"save_fail_only": False, "timeout": 2, "conf_thres": 0.25, "steps": {"a": {"x": 1}}}
    model = {"save_fail_only": True, "timeout": 9, "width": 5, "conf_thres": None, "steps": {"b": {}}}
    base_before = copy.deepcopy(base)
    model_before = copy.deepcopy(model)

    result = merge_model_layer(base, model)

    assert result["save_fail_only"] is True
    assert result["timeout"] == 2
    assert "width" not in result
    assert result["conf_thres"] == 0.25
    assert result["steps"] == {"a": {"x": 1}, "b": {}}
    assert base == base_before
    assert model == model_before
