"""Engineering-page rule edits become a DRAFT release, not a silent live edit."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from _release_helpers import activate_cable1_release, write_yaml

from core.services.inspection_release_models import InspectionReleaseError, ReleaseStatus
from core.services.inspection_release_store import InspectionReleaseStore
from core.services.parameter_release_candidate import (
    ParameterCandidateError,
    ParameterCandidateOutcome,
    create_parameter_candidate,
)
from core.station_data import inspection_releases_dir

SNAPSHOT = {
    "weights": "snapshots/Cable1_A_v1.0.6.onnx",
    "conf_thres": 0.4,
    "enable_color_check": True,
    "pipeline": ["color_check", "cross_class_duplicate_filter", "count_check", "save_results"],
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "suppress"}},
}


@pytest.fixture
def line(tmp_path: Path):
    station_data = tmp_path / "station_data"
    snapshot = activate_cable1_release(tmp_path, station_data, SNAPSHOT)
    store = InspectionReleaseStore(inspection_releases_dir(station_data))
    return store, tmp_path / "models", snapshot


def _create(store, models: Path, changes: dict):
    return create_parameter_candidate(
        store=store, models_dir=models, product="Cable1", area="A", rules_changes=changes
    )


def _params_dir(models: Path) -> Path:
    return models / "Cable1" / "A" / "yolo" / "versions" / "params"


def _active(store) -> str:
    return store.resolve_active("Cable1", "A", "yolo").display_version


def test_rule_change_creates_a_draft_that_differs_only_in_the_yolo_config(line) -> None:
    store, models, snapshot = line
    active = store.resolve_active("Cable1", "A", "yolo")
    snapshot_bytes = snapshot.read_bytes()

    result = _create(store, models, {"duplicate_filter_mode": "report_only"})

    assert result.outcome is ParameterCandidateOutcome.CREATED
    release = result.release
    assert release is not None
    assert release.status is ReleaseStatus.DRAFT
    assert release.display_version == "inspection-v1.0.11"
    assert result.changed_fields == ("steps.cross_class_duplicate_filter",)
    assert release.component_for_role("color_check") == active.component_for_role("color_check")
    new_yolo = release.component_for_role("primary_detector")
    assert new_yolo.artifact_sha256 == active.component_for_role("primary_detector").artifact_sha256
    new_snapshot = Path(new_yolo.config_path)
    assert new_snapshot.parent == _params_dir(models).resolve()
    written = yaml.safe_load(new_snapshot.read_text(encoding="utf-8"))
    assert written["steps"]["cross_class_duplicate_filter"]["mode"] == "report_only"
    assert snapshot.read_bytes() == snapshot_bytes
    assert _active(store) == "inspection-v1.0.10"


def test_unchanged_values_create_nothing(line) -> None:
    store, models, _ = line
    before = len(store.list_releases(product="Cable1", area="A"))

    result = _create(store, models, {"conf_thres": 0.4})

    assert result.outcome is ParameterCandidateOutcome.NO_CHANGE
    assert result.release is None
    assert len(store.list_releases(product="Cable1", area="A")) == before
    assert not _params_dir(models).exists()


def test_same_edit_twice_reuses_the_draft(line) -> None:
    store, models, _ = line

    first = _create(store, models, {"conf_thres": 0.5})
    second = _create(store, models, {"conf_thres": 0.5})

    assert first.outcome is ParameterCandidateOutcome.CREATED
    assert second.outcome is ParameterCandidateOutcome.EXISTING
    assert second.release.release_id == first.release.release_id
    assert len(list(_params_dir(models).iterdir())) == 1


def test_tampered_base_snapshot_is_refused(line) -> None:
    store, models, snapshot = line
    write_yaml(snapshot, {**SNAPSHOT, "conf_thres": 0.9})

    with pytest.raises(InspectionReleaseError):
        _create(store, models, {"conf_thres": 0.5})


def test_snapshot_whose_weights_are_not_the_release_model_is_refused(tmp_path: Path) -> None:
    station_data = tmp_path / "station_data"
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "other.onnx").write_bytes(b"other-weights")
    activate_cable1_release(
        tmp_path, station_data, {**SNAPSHOT, "weights": "snapshots/other.onnx"}
    )
    store = InspectionReleaseStore(inspection_releases_dir(station_data))
    models = tmp_path / "models"
    before = len(store.list_releases(product="Cable1", area="A"))

    with pytest.raises(ParameterCandidateError):
        _create(store, models, {"conf_thres": 0.5})

    assert len(store.list_releases(product="Cable1", area="A")) == before
    assert not _params_dir(models).exists() or not any(_params_dir(models).iterdir())


def test_no_active_release_is_an_error(tmp_path: Path) -> None:
    store = InspectionReleaseStore(inspection_releases_dir(tmp_path / "station_data"))

    with pytest.raises(ParameterCandidateError):
        _create(store, tmp_path / "models", {"conf_thres": 0.5})
