"""A station whose line runs an inspection release, for the acceptance tests.

Built with the real release store: the point under test is that the acceptance
app follows whatever that store says the line runs.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from core.services.inspection_release_builder import build_draft_release
from core.services.inspection_release_models import (
    ActivationMode,
    ComponentBinding,
    InspectionRelease,
)
from core.services.inspection_release_store import InspectionReleaseStore, sha256_file
from core.services.model_version_registry import ModelVersionRecord
from tools.color_calibration_service import COLOR_CONFIG_SCHEMA_VERSION, ColorCalibrationScope
from tools.color_configuration_revisions import ColorConfigurationRevisionStore

COLOR_ON = "enable_color_check: true\n"
NOW = datetime(2026, 12, 30, 12, 0, tzinfo=timezone.utc)
LINE_REVISIONS = {"b" * 24: "black-v1.0.3"}


def deploy_model(
    root: Path, version: str, *, settings: str = COLOR_ON, model_type: str = "yolo"
) -> tuple[Path, Path]:
    """Put a model in the model folder the way a deploy does; returns weight and snapshot."""
    station = root / "models" / "Cable1" / "A" / model_type
    weight = station / "weights" / f"Cable1_A_v{version}_20261230.onnx"
    snapshot = station / "versions" / f"{weight.name}.config.yaml"
    for path in (weight, snapshot):
        path.parent.mkdir(parents=True, exist_ok=True)
    weight.write_bytes(f"weights {version}".encode())
    text = f"enable_yolo: true\nweights: {weight.as_posix()}\n{settings}"
    snapshot.write_text(text + "calibration: pinned\n", encoding="utf-8")
    (station / "config.yaml").write_text(text + "calibration: live\n", encoding="utf-8")
    return weight, snapshot


def model_record(weight: Path, snapshot: Path, version: str, *, current: bool) -> ModelVersionRecord:
    return ModelVersionRecord(
        product="Cable1",
        area="A",
        model_type="yolo",
        version=version,
        weight_path=weight,
        is_current=current,
        trained_at=NOW,
        deployed_at=NOW,
        activated_at=NOW if current else None,
        training_time_inferred=False,
        config_snapshot_path=snapshot,
        file_size=weight.stat().st_size,
        weight_sha256=sha256_file(weight),
    )


def activate_release(
    root: Path,
    version: str,
    *,
    display_version: str,
    with_color: bool = True,
    with_baseline: bool = True,
    settings: str = COLOR_ON,
    model_type: str = "yolo",
) -> InspectionRelease:
    """Deploy ``version`` and make a release of it the one the line runs."""
    weight, snapshot = deploy_model(root, version, settings=settings, model_type=model_type)
    release = build_draft_release(
        replace(model_record(weight, snapshot, version, current=True), model_type=model_type),
        display_version=display_version,
        operator="engineer",
        reason="acceptance test",
    )
    if with_color:
        color = _color_component(root, display_version)
        if not with_baseline:  # A release may pin only a revision of the model folder's baseline.
            color = replace(color, artifact_path="", artifact_sha256="")
        release = replace(release, components=(*release.components, color))
    store = InspectionReleaseStore(root / ".inspection_releases")
    committed = store.commit(release)
    pointer = store.active_pointer(committed.scope)
    store.activate(
        committed,
        mode=ActivationMode.RISK_ACCEPTED,
        operator="engineer",
        reason="acceptance test",
        expected_release_id=str(pointer["release_id"]) if pointer else None,
    )
    return committed


def activate_color_revision(root: Path) -> str:
    """Calibrate one colour of the station's own baseline; returns the active revision id."""
    scope = ColorCalibrationScope(
        product="Cable1", area="A", model_type="yolo", checker_type="stats", threshold_key="black"
    )
    store = ColorConfigurationRevisionStore(root=root / ".color_revisions")
    revision = store.commit_configuration(
        "calibration-black",
        scope,
        operator="engineer",
        reason="acceptance test",
        proposal_sha256="proposal",
        preview_sha256="preview",
        proposed_config={
            "schema_version": COLOR_CONFIG_SCHEMA_VERSION,
            "scope": {
                "product": scope.product,
                "area": scope.area,
                "model_type": scope.model_type,
                "checker_type": scope.checker_type,
                "threshold_key": scope.threshold_key,
                "scope_hash": scope.scope_hash,
            },
            "threshold_key": scope.threshold_key,
            "checker_type": scope.checker_type,
            "public_threshold": 5.0,
            "config_value": 5.0,
        },
        metrics={},
        parent_revision_id="",
        parent_config_sha256="base-config",
    )
    store.activate(
        revision, operator="engineer", reason="acceptance test", expected_current_sha256="base-config"
    )
    return revision.revision_id


def _color_component(root: Path, name: str) -> ComponentBinding:
    package = root / ".color_profiles" / f"line-{name}"
    package.mkdir(parents=True)
    baseline = package / "color_model.json"
    baseline.write_text(json.dumps({"summary": {}, "made_for": name}), encoding="utf-8")
    details = package / "details.json"
    details.write_text("{}", encoding="utf-8")
    return ComponentBinding(
        component_id="stats-color",
        kind="stats_color",
        role="color_check",
        version="stats-1color-line",
        artifact_path=str(baseline.resolve()),
        artifact_sha256=sha256_file(baseline),
        config_path=str(details.resolve()),
        config_sha256=sha256_file(details),
        revision_overrides=tuple(LINE_REVISIONS.items()),
        metadata=(("colors", "black"),),
    )
