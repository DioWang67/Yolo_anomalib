"""Every shipped YOLO product must fail a board that carries an extra part."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pytest
import yaml

from core.config import DetectionConfig
from core.pipeline.context import DetectionContext
from core.pipeline.finalize import finalize_status
from core.pipeline.registry import PipelineEnv, build_pipeline, default_pipeline
from core.pipeline.steps import SaveResultsStep
from core.services.model_config_editor import update_model_config

MODELS = Path(__file__).resolve().parents[1] / "models"
CONFIGS = sorted(MODELS.glob("*/*/yolo/config.yaml"))
LED_CONFIGS = [path for path in CONFIGS if path.parts[-4] == "LED"]


def _area(path: Path) -> tuple[str, str]:
    return path.parts[-4], path.parts[-3]


def _name(path: Path) -> str:
    return "/".join(_area(path))


def _judge(path: Path, product: str, area: str, boxes: int) -> DetectionContext:
    """Run the configured verdict steps on ``boxes`` parts of the right colour."""
    config = DetectionConfig(weights="unused.onnx")
    for key, value in yaml.safe_load(path.read_text(encoding="utf-8")).items():
        if hasattr(config, key):
            setattr(config, key, value)
    expected = config.get_items_by_area(product, area)
    missing = expected[boxes:]
    ctx = DetectionContext(
        product=product,
        area=area,
        inference_type="yolo",
        frame=None,
        processed_image=None,
        result={
            "detections": [{"class": expected[0], "bbox": [i, 0, i + 1, 1]} for i in range(boxes)],
            "missing_items": missing,
        },
        status="FAIL" if missing else "PASS",
        config=config,
    )
    env = PipelineEnv(
        color_service=None,
        result_sink=None,
        logger=logging.getLogger(__name__),
        product=product,
        area=area,
        config=config,
    )
    names = config.pipeline or default_pipeline(env)
    for step in build_pipeline([name for name in names if name != "color_check"], env, config.steps or {}):
        if not isinstance(step, SaveResultsStep):
            step.run(ctx)
    ctx.color_result = {"is_ok": True, "items": []}
    finalize_status(ctx, fail_on_unexpected=config.fail_on_unexpected)
    return ctx


def test_the_shipped_products_are_found():
    assert {_name(path) for path in CONFIGS} >= {
        "Cable1/A",
        "LED/A",
        "LED/B",
        "LED/C",
        "LED/D",
        "PCBA1/A",
        "PCBA1/B",
    }


@pytest.mark.parametrize("path", CONFIGS, ids=_name)
def test_every_product_counts_its_parts_strictly(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))

    assert "count_check" in (config.get("pipeline") or [])
    assert config["steps"]["count_check"]["strict"] is True
    assert config["steps"]["count_check"].get("enabled", True) is True


@pytest.mark.parametrize("path", LED_CONFIGS, ids=_name)
def test_an_led_area_still_checks_colour_first(path):
    pipeline = yaml.safe_load(path.read_text(encoding="utf-8")).get("pipeline")

    assert pipeline == ["color_check", "count_check", "save_results"]


@pytest.mark.parametrize("path", LED_CONFIGS, ids=_name)
@pytest.mark.parametrize(
    ("boxes", "status", "missing", "extra"),
    [(9, "PASS", 0, 0), (8, "DETECTION_FAIL", 1, 0), (10, "DETECTION_FAIL", 0, 1)],
)
def test_an_led_area_passes_only_with_nine(path, boxes, status, missing, extra):
    ctx = _judge(path, *_area(path), boxes)

    assert ctx.status == status
    assert len(ctx.result["missing_items"]) == missing
    assert len(ctx.result.get("over_items", [])) == extra


@pytest.mark.parametrize("path", LED_CONFIGS, ids=_name)
def test_the_strict_count_switch_on_the_parameters_page_works(path, tmp_path):
    product, area = _area(path)
    copy = tmp_path / "config.yaml"
    shutil.copy2(path, copy)
    verdicts = []

    for strict in (False, True):
        update_model_config(copy, {"count_check_strict": strict}, product=product, area=area)
        verdicts.append(_judge(copy, product, area, 10).status)

    assert verdicts == ["PASS", "DETECTION_FAIL"]
