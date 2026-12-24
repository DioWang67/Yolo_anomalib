"""The inspection rules a product/area actually runs on the line.

A retrain replaces the detector and nothing else, so Yolo11_auto_train builds
the deployed config on top of these rules instead of its pipeline presets.
With an active inspection release the line runs the release's pinned config
snapshot with the station-local fields put back from the live ``config.yaml``
(the same composition ``ModelManager`` does); without one it runs the live
``config.yaml``. Only this repo knows which release is active, so it resolves
the rules and hands them over, fingerprinted, inside the operator handoff.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.services.inspection_release_models import InspectionRelease
from core.services.inspection_release_store import InspectionReleaseStore
from core.services.model_version_registry import restore_station_local_fields
from core.station_data import inspection_releases_dir

LIVE_CONFIG_SOURCE = "live_config"


def rules_sha256(config: Mapping[str, Any]) -> str:
    """Fingerprint a rules config the way Yolo11_auto_train verifies it.

    Canonical JSON (sorted keys, no whitespace, UTF-8) so both repos agree
    regardless of YAML formatting or key order.
    """
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProductionRules:
    """The rules config the line runs, where it came from, and its fingerprint."""

    config: dict[str, Any]
    source: str
    sha256: str

    def to_handoff(self) -> dict[str, Any]:
        return {"source": self.source, "sha256": self.sha256, "config": self.config}


@dataclass(frozen=True)
class LineConfig:
    """The model config a product/area runs on the line, before schema normalisation.

    ``release`` and ``snapshot_path`` are set when an active inspection release
    pins the config; ``live_path`` is the station's own ``config.yaml`` either
    way, and may not exist when a release stands alone.
    """

    config: dict[str, Any]
    live_path: Path
    release: InspectionRelease | None
    snapshot_path: Path | None


def resolve_line_config(
    *,
    models_dir: Path,
    station_data_dir: Path,
    product: str,
    area: str,
    inference_type: str = "yolo",
) -> LineConfig | None:
    """Resolve what the line runs for ``product``/``area``; ``None`` for a product never deployed.

    With an active release: its pinned snapshot with the station-local fields
    put back from the live ``config.yaml`` (as ``ModelManager`` composes it).
    Without one: the live ``config.yaml``.

    Raises:
        InspectionReleaseError: the active release fails its own verification.
            Falling back to ``config.yaml`` would show or hand over rules the
            line is not running.
        ValueError: a config is not valid YAML or not a mapping.
    """
    live_path = Path(models_dir) / product / area / inference_type / "config.yaml"
    live = _load_mapping(live_path) if live_path.is_file() else None
    release = _active_release(Path(station_data_dir), product, area, inference_type)
    if release is None:
        if live is None:
            return None
        return LineConfig(config=live, live_path=live_path, release=None, snapshot_path=None)
    snapshot_path = Path(release.model_config_overrides()[inference_type]).resolve()
    snapshot = _load_mapping(snapshot_path)
    config = restore_station_local_fields(snapshot, live) if live is not None else snapshot
    return LineConfig(config=config, live_path=live_path, release=release, snapshot_path=snapshot_path)


def resolve_production_rules(
    *,
    models_dir: Path,
    station_data_dir: Path,
    product: str,
    area: str,
) -> ProductionRules | None:
    """Resolve the YOLO rules for ``product``/``area``; ``None`` for a product never deployed.

    Raises:
        InspectionReleaseError: the active release fails its own verification.
            Falling back to ``config.yaml`` would hand a retrain rules the line
            is not running.
        ValueError: a config is not valid YAML, not a mapping, or holds a value
            JSON cannot carry (for example an unquoted date).
    """
    line = resolve_line_config(
        models_dir=models_dir, station_data_dir=station_data_dir, product=product, area=area
    )
    if line is None:
        return None
    if line.release is None:
        return _rules(line.config, LIVE_CONFIG_SOURCE)
    return _rules(line.config, f"release:{line.release.display_version}/{line.release.release_id}")


def _active_release(
    station_data_dir: Path, product: str, area: str, inference_type: str
) -> InspectionRelease | None:
    releases_root = inspection_releases_dir(station_data_dir)
    if not releases_root.is_dir():
        return None
    return InspectionReleaseStore(releases_root).resolve_active(product, area, inference_type)


def _load_mapping(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Model config is not valid YAML: {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Model config is not a mapping: {path}")
    return data


def _rules(config: dict[str, Any], source: str) -> ProductionRules:
    # Hand over exactly what JSON can carry: the training side fingerprints the
    # config it reads back from handoff.json, where an integer key is a string.
    try:
        plain = json.loads(json.dumps(config, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Model config holds a value the handoff cannot carry: {exc}") from exc
    return ProductionRules(config=plain, source=source, sha256=rules_sha256(plain))
