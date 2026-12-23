"""Test helpers: an active Cable1/A inspection release with a chosen config snapshot."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import yaml

from core.services.inspection_release_builder import build_draft_release
from core.services.inspection_release_models import ActivationMode, ComponentBinding
from core.services.inspection_release_store import InspectionReleaseStore
from core.services.model_version_registry import ModelVersionRecord
from core.station_data import inspection_releases_dir

NOW = datetime(2026, 12, 23, tzinfo=timezone.utc)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_live_config(models_dir: Path, config: dict, *, product: str = "Cable1", area: str = "A") -> Path:
    path = models_dir / product / area / "yolo" / "config.yaml"
    write_yaml(path, config)
    return path


def activate_cable1_release(root: Path, station_data: Path, snapshot_rules: dict) -> Path:
    """Activate a Cable1/A release whose YOLO config snapshot is ``snapshot_rules``.

    Returns the snapshot path (inside ``root/snapshots``).
    """
    snapshots = root / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    weight = snapshots / "Cable1_A_v1.0.6.onnx"
    weight.write_bytes(b"weights-1.0.6")
    snapshot = snapshots / "Cable1_A_v1.0.6.onnx.config.yaml"
    write_yaml(snapshot, snapshot_rules)
    record = ModelVersionRecord(
        product="Cable1",
        area="A",
        model_type="yolo",
        version="1.0.6",
        weight_path=weight,
        is_current=False,
        trained_at=NOW,
        deployed_at=NOW,
        activated_at=None,
        training_time_inferred=False,
        weight_sha256=_sha(weight),
        config_snapshot_path=snapshot,
        file_size=weight.stat().st_size,
    )
    store = InspectionReleaseStore(inspection_releases_dir(station_data))
    colour = root / "colour_profile.json"
    colour.write_text('{"profile": "stats-5color"}', encoding="utf-8")
    colour_component = ComponentBinding(
        component_id="stats-color",
        kind="stats_color",
        role="color_check",
        version="stats-5color",
        config_path=str(colour.resolve()),
        config_sha256=_sha(colour),
    )
    draft = build_draft_release(record, display_version="inspection-v1.0.10", operator="eng", reason="baseline")
    release = store.commit(replace(draft, components=(*draft.components, colour_component)))
    store.activate(release, mode=ActivationMode.RISK_ACCEPTED, operator="eng", reason="baseline", expected_release_id=None)
    return snapshot
