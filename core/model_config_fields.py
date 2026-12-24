"""Which model-config fields the runtime merges, and which it deliberately does not.

``ModelManager._apply_model_config`` merges a model's ``config.yaml`` onto the
global config. Before 2.5.0 ten schema fields were accepted, written by the
engineering dialog, and then silently dropped here (GAP-07): the LED stations'
"save FAIL only" never took effect. This module is the single list both the
runtime and ``tools/production_readiness_check.py`` read, and
``tests/test_model_config_fields.py`` fails when a schema field is in none of
the groups below.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

#: Copied onto the runtime config when present and not ``None``.
RUNTIME_SCALAR_FIELDS: tuple[str, ...] = (
    "device",
    "conf_thres",
    "iou_thres",
    "enable_yolo",
    "enable_anomalib",
    "enable_color_check",
    "color_fail_closed",
    "enable_custom_backends",
)

#: Copied when present and not ``None``; values are often mappings.
RUNTIME_OPTIONAL_FIELDS: tuple[str, ...] = (
    "exposure_time",
    "gain",
    "light_brightness",
    "calibration",
    "expected_items",
    "position_config",
    "anomalib_config",
    "color_threshold_overrides",
    "color_rules_overrides",
    "color_decision_tuning",
    "color_roi_policy",
    "color_baseline_algorithm_enforcement",
    "backends",
    "pipeline",
    "defect_coverage",
)

#: Bounded queue and storage limits; schema validation owns their ranges.
RUNTIME_OPERATIONAL_FIELDS: tuple[str, ...] = (
    "buffer_limit",
    "storage_queue_maxsize",
    "image_queue_maxsize",
    "image_queue_max_mb",
    "image_write_timeout_seconds",
    "min_free_disk_mb",
    "flush_interval",
)

#: What to save and whether unexpected parts fail a board (GAP-07).
RUNTIME_STORAGE_AND_VERDICT_FIELDS: tuple[str, ...] = (
    "fail_on_unexpected",
    "save_original",
    "save_processed",
    "save_annotated",
    "save_crops",
    "save_fail_only",
    "jpeg_quality",
    "png_compression",
    "max_crops_per_frame",
)

#: Merged with field-specific handling in ``_apply_model_config``.
RUNTIME_SPECIAL_FIELDS: tuple[str, ...] = (
    "imgsz",
    "output_dir",
    "weights",
    "color_model_path",
    "color_checker_type",
    "color_score_threshold",
    "steps",
)

RUNTIME_MERGED_FIELDS: frozenset[str] = frozenset(
    (
        *RUNTIME_SCALAR_FIELDS,
        *RUNTIME_OPTIONAL_FIELDS,
        *RUNTIME_OPERATIONAL_FIELDS,
        *RUNTIME_STORAGE_AND_VERDICT_FIELDS,
        *RUNTIME_SPECIAL_FIELDS,
    )
)

_GLOBAL_ONLY_REASON = "只讀全域 config.yaml；寫在模型設定裡不會生效"

#: Station-wide settings: the runtime reads them from the global config only.
GLOBAL_ONLY_FIELDS: Mapping[str, str] = {
    name: _GLOBAL_ONLY_REASON
    for name in (
        "width",
        "height",
        "MV_CC_GetImageBuffer_nMsec",
        "machine_id",
        "station_id",
        "work_order",
        "camera_id",
        "disable_internal_cache",
        "max_cache_size",
    )
}

#: Accepted by the schema but not used by the YOLO path at all.
UNSUPPORTED_FIELDS: Mapping[str, str] = {
    "timeout": "只有融合模式（已停用）讀取；YOLO 路徑不使用（GAP-08）",
}


def merge_model_layer(base: Mapping[str, Any], model: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a model config onto a global config the way the runtime does.

    Only :data:`RUNTIME_MERGED_FIELDS` with a non-``None`` value override the
    base; ``steps`` merge per step with the model's step winning. Neither input
    is modified.
    """
    merged = copy.deepcopy(dict(base))
    for name, value in model.items():
        if name not in RUNTIME_MERGED_FIELDS or value is None:
            continue
        if name == "steps":
            steps = dict(merged.get("steps") or {})
            steps.update(copy.deepcopy(dict(value)))
            merged["steps"] = steps
            continue
        merged[name] = copy.deepcopy(value)
    return merged
