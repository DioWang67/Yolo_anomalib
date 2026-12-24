"""The engineering parameter page reads what the line runs and saves where it takes effect."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from _release_helpers import activate_cable1_release, write_live_config, write_yaml

from core.services import model_parameter_service
from core.services.inspection_release_models import InspectionReleaseError
from core.services.inspection_release_store import InspectionReleaseStore
from core.services.model_config_editor import ModelConfigEditError
from core.services.model_parameter_service import (
    STATION_EDITABLE_FIELDS,
    load_parameter_view,
    save_parameter_changes,
)
from core.services.model_version_registry import STATION_LOCAL_FIELDS
from core.services.parameter_release_candidate import ParameterCandidateOutcome
from core.services.production_rules import LineConfig, resolve_line_config
from core.station_data import inspection_releases_dir

PIPELINE = ["color_check", "cross_class_duplicate_filter", "count_check", "save_results"]
SNAPSHOT = {
    "weights": "snapshots/Cable1_A_v1.0.6.onnx",
    "conf_thres": 0.4,
    "enable_color_check": True,
    "pipeline": PIPELINE,
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "suppress"}},
    "exposure_time": 1000,
    "save_fail_only": False,
}
LIVE = {
    "weights": "snapshots/Cable1_A_v1.0.6.onnx",
    "conf_thres": 0.4,
    "enable_color_check": True,
    "pipeline": PIPELINE,
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "report_only"}},
    "exposure_time": 2222,
    "save_fail_only": False,
}


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "root": tmp_path,
        "models": tmp_path / "models",
        "station_data": tmp_path / "station_data",
    }


@pytest.fixture
def released(paths: dict[str, Path]) -> dict[str, Path]:
    paths["snapshot"] = activate_cable1_release(paths["root"], paths["station_data"], SNAPSHOT)
    paths["live"] = write_live_config(paths["models"], LIVE)
    return paths


def _view(paths: dict[str, Path], inference_type: str = "yolo"):
    return load_parameter_view(
        models_dir=paths["models"],
        station_data_dir=paths["station_data"],
        product="Cable1",
        area="A",
        inference_type=inference_type,
    )


def _save(paths: dict[str, Path], view, edited: dict):
    return save_parameter_changes(
        view=view,
        edited=edited,
        models_dir=paths["models"],
        station_data_dir=paths["station_data"],
        product="Cable1",
        area="A",
    )


def _live(paths: dict[str, Path]) -> dict:
    return yaml.safe_load(paths["live"].read_text(encoding="utf-8"))


def _store(paths: dict[str, Path]) -> InspectionReleaseStore:
    return InspectionReleaseStore(inspection_releases_dir(paths["station_data"]))


def _release_count(paths: dict[str, Path]) -> int:
    return len(_store(paths).list_releases(product="Cable1", area="A"))


def test_station_editable_fields_are_station_local() -> None:
    assert set(STATION_EDITABLE_FIELDS) <= STATION_LOCAL_FIELDS


def test_view_without_release_is_the_live_config(paths: dict[str, Path]) -> None:
    paths["live"] = write_live_config(paths["models"], LIVE)

    view = _view(paths)

    assert view.release is None
    assert view.release_mode is False
    assert view.values == LIVE
    assert view.editable is True


def test_view_with_release_shows_what_the_line_runs(released: dict[str, Path]) -> None:
    view = _view(released)

    assert view.release_mode is True
    assert view.release.display_version == "inspection-v1.0.10"
    assert view.values["steps"]["cross_class_duplicate_filter"]["mode"] == "suppress"
    assert view.values["exposure_time"] == 2222
    assert view.live_config_path == released["live"]


def test_tampered_release_refuses_to_open_view(released: dict[str, Path]) -> None:
    write_yaml(released["snapshot"], {**SNAPSHOT, "conf_thres": 0.9})

    with pytest.raises(InspectionReleaseError):
        _view(released)


def test_missing_config_is_an_edit_error(paths: dict[str, Path]) -> None:
    with pytest.raises(ModelConfigEditError):
        _view(paths)


def test_save_without_release_writes_live_config(paths: dict[str, Path]) -> None:
    paths["live"] = write_live_config(paths["models"], LIVE)

    result = _save(paths, _view(paths), {"conf_thres": 0.5, "save_fail_only": True})

    live = _live(paths)
    assert live["conf_thres"] == 0.5
    assert live["save_fail_only"] is True
    assert result.candidate is None
    assert result.backup_path is not None and result.backup_path.exists()


def test_nothing_edited_writes_nothing(released: dict[str, Path]) -> None:
    before = released["live"].read_bytes()

    result = _save(released, _view(released), {})

    assert result.backup_path is None
    assert result.candidate is None
    assert released["live"].read_bytes() == before
    assert _release_count(released) == 1


def test_mixed_edit_creates_draft_and_saves_station_fields(released: dict[str, Path]) -> None:
    result = _save(released, _view(released), {"conf_thres": 0.5, "save_fail_only": True})

    live = _live(released)
    assert live["conf_thres"] == 0.4
    assert live["save_fail_only"] is True
    assert result.backup_path is not None
    candidate = result.candidate
    assert candidate is not None
    assert candidate.outcome is ParameterCandidateOutcome.CREATED
    assert candidate.changed_fields == ("conf_thres",)
    assert _store(released).resolve_active("Cable1", "A", "yolo").display_version == "inspection-v1.0.10"
    draft_snapshot = yaml.safe_load(
        Path(candidate.release.component_for_role("primary_detector").config_path).read_text(encoding="utf-8")
    )
    assert draft_snapshot["conf_thres"] == 0.5
    assert draft_snapshot["save_fail_only"] == SNAPSHOT["save_fail_only"]


def test_station_only_edit_creates_no_draft(released: dict[str, Path]) -> None:
    result = _save(released, _view(released), {"save_fail_only": True})

    assert result.candidate is None
    assert _live(released)["save_fail_only"] is True
    assert _release_count(released) == 1


def test_station_field_saved_under_release_is_what_the_line_runs(released: dict[str, Path]) -> None:
    _save(released, _view(released), {"save_fail_only": True})

    line = resolve_line_config(
        models_dir=released["models"],
        station_data_dir=released["station_data"],
        product="Cable1",
        area="A",
    )

    assert line is not None and line.release is not None
    assert line.config["save_fail_only"] is True


def test_release_locked_field_is_refused(released: dict[str, Path]) -> None:
    before = released["live"].read_bytes()

    with pytest.raises(ModelConfigEditError):
        _save(released, _view(released), {"weights": "x.onnx"})

    assert released["live"].read_bytes() == before
    assert _release_count(released) == 1


def test_anomalib_scope_with_release_is_read_only(
    released: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    yolo_line = resolve_line_config(
        models_dir=released["models"],
        station_data_dir=released["station_data"],
        product="Cable1",
        area="A",
    )
    monkeypatch.setattr(
        model_parameter_service,
        "resolve_line_config",
        lambda **_kwargs: LineConfig(
            config={"enable_anomalib": True},
            live_path=released["models"] / "Cable1" / "A" / "anomalib" / "config.yaml",
            release=yolo_line.release,
            snapshot_path=yolo_line.snapshot_path,
        ),
    )

    view = _view(released, inference_type="anomalib")

    assert view.editable is False
    with pytest.raises(ModelConfigEditError):
        _save(released, view, {"enable_anomalib": False})


def test_draft_failure_leaves_the_live_config_untouched(released: dict[str, Path]) -> None:
    view = _view(released)
    write_yaml(released["snapshot"], {**SNAPSHOT, "conf_thres": 0.9})
    before = released["live"].read_bytes()

    with pytest.raises(InspectionReleaseError):
        _save(released, view, {"conf_thres": 0.5, "save_fail_only": True})

    assert released["live"].read_bytes() == before


def test_station_write_failure_after_the_draft_is_reported(released: dict[str, Path]) -> None:
    (released["live"].parent / ".deploy.lock").mkdir()
    before = released["live"].read_bytes()

    result = _save(released, _view(released), {"conf_thres": 0.5, "save_fail_only": True})

    assert result.candidate is not None
    assert result.candidate.outcome is ParameterCandidateOutcome.CREATED
    assert result.backup_path is None
    assert "deployment is in progress" in result.station_error
    assert released["live"].read_bytes() == before


def test_station_write_failure_without_a_draft_still_raises(released: dict[str, Path]) -> None:
    (released["live"].parent / ".deploy.lock").mkdir()

    with pytest.raises(ModelConfigEditError):
        _save(released, _view(released), {"save_fail_only": True})
