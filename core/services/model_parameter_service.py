"""Read and save the engineering page's inspection parameters where they take effect.

Without an active inspection release the line runs the live ``config.yaml``,
so an edit is written there and the next inspection uses it.

With one, the line runs the release's pinned snapshot plus the station-local
fields of the live ``config.yaml``. Then:

* saving and output settings are station-local: written to the live file,
  they take effect at once;
* every other rule becomes a DRAFT release (``parameter_release_candidate``)
  that reaches the line only through acceptance and activation;
* the model, colour model, colour checker and input size belong to the
  release's components and cannot be edited here.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.services.inspection_release_models import InspectionRelease, InspectionReleaseError
from core.services.inspection_release_store import InspectionReleaseStore
from core.services.model_config_editor import ModelConfigEditError, update_model_config
from core.services.parameter_release_candidate import (
    ParameterCandidateResult,
    create_parameter_candidate,
)
from core.services.production_rules import resolve_line_config
from core.station_data import inspection_releases_dir

#: Dialog fields that are station-local, so they take effect without a release.
STATION_EDITABLE_FIELDS: tuple[str, ...] = (
    "output_dir",
    "save_original",
    "save_processed",
    "save_annotated",
    "save_crops",
    "save_fail_only",
)
#: Dialog fields bound to a release's model or colour component.
RELEASE_LOCKED_FIELDS: tuple[str, ...] = (
    "weights",
    "color_model_path",
    "color_checker_type",
    "imgsz",
)
READ_ONLY_MESSAGE = "這個檢測類型有生效中的發版，參數請用發版工具修改。"
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParameterView:
    """What the engineering page shows for one product/area/type."""

    values: dict[str, Any]
    live_config_path: Path
    release: InspectionRelease | None
    snapshot_path: Path | None
    editable: bool

    @property
    def release_mode(self) -> bool:
        return self.release is not None


@dataclass(frozen=True)
class ParameterSaveResult:
    #: Backup of the live ``config.yaml``; ``None`` when it was not written.
    backup_path: Path | None
    #: The release candidate outcome; ``None`` when no rule was edited.
    candidate: ParameterCandidateResult | None
    #: Why the station-local fields were not saved although the candidate was
    #: built; empty when they were saved or not edited.
    station_error: str = ""


def load_parameter_view(
    *,
    models_dir: Path,
    station_data_dir: Path,
    product: str,
    area: str,
    inference_type: str,
) -> ParameterView:
    """Resolve the values the line runs, and whether this page may edit them.

    Raises:
        InspectionReleaseError: the active release fails verification; the
            page must not fall back to showing the live file.
        ModelConfigEditError: there is no config for this product/area/type,
            or it is not a valid mapping.
    """
    try:
        line = resolve_line_config(
            models_dir=Path(models_dir),
            station_data_dir=Path(station_data_dir),
            product=product,
            area=area,
            inference_type=inference_type,
        )
    except InspectionReleaseError:
        raise
    except ValueError as exc:  # the live config or snapshot is not a valid mapping
        raise ModelConfigEditError(str(exc)) from exc
    if line is None:
        missing = Path(models_dir) / product / area / inference_type / "config.yaml"
        raise ModelConfigEditError(f"找不到模型設定：{missing}")
    return ParameterView(
        values=line.config,
        live_config_path=line.live_path,
        release=line.release,
        snapshot_path=line.snapshot_path,
        editable=line.release is None or inference_type.lower() == "yolo",
    )


def save_parameter_changes(
    *,
    view: ParameterView,
    edited: Mapping[str, Any],
    models_dir: Path,
    station_data_dir: Path,
    product: str,
    area: str,
) -> ParameterSaveResult:
    """Save ``edited`` (only the fields the user changed) where it takes effect.

    With a release, the DRAFT is created first: if that fails nothing has
    been written, and the station-local fields are saved only afterwards.

    Raises:
        ModelConfigEditError: read-only view, a release-bound field, or an
            invalid value.
        InspectionReleaseError: the release or its candidate cannot be built.
    """
    if not view.editable:
        raise ModelConfigEditError(READ_ONLY_MESSAGE)
    if not edited:
        return ParameterSaveResult(backup_path=None, candidate=None)
    if not view.release_mode:
        saved = update_model_config(view.live_config_path, dict(edited), product=product, area=area)
        return ParameterSaveResult(backup_path=saved.backup_path, candidate=None)

    locked = sorted(set(edited) & set(RELEASE_LOCKED_FIELDS))
    if locked:
        raise ModelConfigEditError(f"這些欄位跟著發版，不能在這裡改：{'、'.join(locked)}")
    station_changes = {key: value for key, value in edited.items() if key in STATION_EDITABLE_FIELDS}
    rule_changes = {key: value for key, value in edited.items() if key not in STATION_EDITABLE_FIELDS}

    candidate = None
    if rule_changes:
        candidate = create_parameter_candidate(
            store=InspectionReleaseStore(inspection_releases_dir(Path(station_data_dir))),
            models_dir=Path(models_dir),
            product=product,
            area=area,
            rules_changes=rule_changes,
        )
    backup_path = None
    if station_changes:
        try:
            saved = update_model_config(view.live_config_path, station_changes, product=product, area=area)
        except (ModelConfigEditError, OSError) as exc:
            if candidate is None:
                raise
            # The candidate is committed and must not be lost from the report:
            # say both what was done and what was not.
            _LOGGER.warning("Station fields not saved after candidate was built: %s", exc)
            return ParameterSaveResult(backup_path=None, candidate=candidate, station_error=str(exc))
        backup_path = saved.backup_path
    return ParameterSaveResult(backup_path=backup_path, candidate=candidate)
