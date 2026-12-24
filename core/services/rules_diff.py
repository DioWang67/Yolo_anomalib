"""Which inspection rules differ between two model configs.

Used twice: to name what an engineering-parameter release candidate changes,
and to warn when a retrain candidate would put rules on the line other than
the ones it runs now (a retrain hands over the rules of the moment it was
submitted; anything changed after that would otherwise be reverted silently).

Station-local and station-owned colour fields never count: every release
snapshot gets them back from the live ``config.yaml`` at runtime
(``restore_station_local_fields``), so a difference there changes nothing.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Any

from core.services.model_version_registry import (
    STATION_LOCAL_FIELDS,
    STATION_OWNED_COLOR_FIELDS,
)

#: What a retrain legitimately changes: Yolo11_auto_train's ``MODEL_OWNED_FIELDS``
#: plus its ``DEPLOYMENT_OWNED_FIELDS`` (``color_model_path``). Keep in step with
#: ``Yolo11_auto_train/src/picture_tool/tasks/deploy.py``.
RETRAIN_OWNED_FIELDS = frozenset(
    {
        "weights",
        "model_version",
        "imgsz",
        "current_product",
        "current_area",
        "position_config",
        "color_model_path",
    }
)

_ALWAYS_IGNORED = frozenset(STATION_LOCAL_FIELDS) | STATION_OWNED_COLOR_FIELDS
#: How deep each nested field is compared: ``steps.<step>`` and
#: ``position_config.<product>.<area>.<key>``.
_NESTED_DEPTH = {"steps": 1, "position_config": 3}
_MISSING = object()


def changed_rule_fields(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    ignore: Collection[str] = (),
) -> tuple[str, ...]:
    """Dotted paths of the rules that differ, sorted.

    A key that is absent counts the same as ``None`` (the runtime merges
    neither); otherwise one side having a key and the other not is a change.
    """
    skipped = _ALWAYS_IGNORED | frozenset(ignore)
    changes: list[str] = []
    for key in sorted(set(before) | set(after), key=str):
        if key in skipped:
            continue
        changes.extend(
            _nested_changes(
                str(key),
                before.get(key, _MISSING),
                after.get(key, _MISSING),
                _NESTED_DEPTH.get(str(key), 0),
            )
        )
    return tuple(sorted(changes))


def retrain_rules_drift(
    production: Mapping[str, Any],
    candidate: Mapping[str, Any],
    *,
    product: str,
    area: str,
) -> tuple[str, ...]:
    """Rules a retrain candidate would change on the line, sorted.

    The retrain owns its model fields and its gate-bound position contract, so
    those are not drift -- except whether position checking is switched on:
    the training side keeps that flag from the live ``config.yaml``, which an
    engineering-parameter release does not touch.
    """
    fields = set(changed_rule_fields(production, candidate, ignore=RETRAIN_OWNED_FIELDS))
    if _position_enabled(production, product, area) != _position_enabled(candidate, product, area):
        fields.add(f"position_config.{product}.{area}.enabled")
    return tuple(sorted(fields))


def _nested_changes(prefix: str, before: Any, after: Any, depth: int) -> list[str]:
    if depth > 0 and isinstance(before, Mapping) and isinstance(after, Mapping):
        changes: list[str] = []
        for key in sorted(set(before) | set(after), key=str):
            changes.extend(
                _nested_changes(
                    f"{prefix}.{key}",
                    before.get(key, _MISSING),
                    after.get(key, _MISSING),
                    depth - 1,
                )
            )
        return changes
    return [prefix] if _canonical(before) != _canonical(after) else []


def _canonical(value: Any) -> str:
    if value is _MISSING:
        value = None
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _position_enabled(config: Mapping[str, Any], product: str, area: str) -> bool:
    position = config.get("position_config")
    product_cfg = position.get(product) if isinstance(position, Mapping) else None
    area_cfg = product_cfg.get(area) if isinstance(product_cfg, Mapping) else None
    return bool(area_cfg.get("enabled", False)) if isinstance(area_cfg, Mapping) else False
