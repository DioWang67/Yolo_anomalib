"""The rules a retrain must keep are the ones the line actually runs."""

from __future__ import annotations

from pathlib import Path

import pytest
from _release_helpers import activate_cable1_release, write_live_config, write_yaml

from core.services.inspection_release_store import InspectionReleaseError
from core.services.production_rules import resolve_line_config, resolve_production_rules, rules_sha256

# Shared with Yolo11_auto_train's tests/test_station_rules.py: both repos must
# fingerprint a rules config identically or every retrain is refused.
SHARED_VECTOR = {"b": 1, "a": [True, None, 0.4], "c": "中文", "nested": {"z": "x", "y": [1, 2]}}
SHARED_VECTOR_SHA256 = "aaa0b6dcc7677b719f57b98e90fa258d4ad02b31d06dcad79be2c5df9c3a980c"

SNAPSHOT_RULES = {
    "conf_thres": 0.4,
    "exposure_time": 1000,
    "pipeline": ["color_check", "cross_class_duplicate_filter", "count_check", "save_results"],
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "suppress"}},
}
LIVE_CONFIG = {
    "conf_thres": 0.4,
    "exposure_time": 2222,
    "pipeline": ["color_check", "cross_class_duplicate_filter", "count_check", "save_results"],
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "report_only"}},
}


def test_rules_sha256_matches_the_shared_vector() -> None:
    assert rules_sha256(SHARED_VECTOR) == SHARED_VECTOR_SHA256


def test_active_release_rules_are_the_snapshot_with_station_fields(tmp_path: Path) -> None:
    station_data = tmp_path / "station_data"
    activate_cable1_release(tmp_path, station_data, SNAPSHOT_RULES)
    models = tmp_path / "models"
    write_live_config(models, LIVE_CONFIG)

    rules = resolve_production_rules(models_dir=models, station_data_dir=station_data, product="Cable1", area="A")

    assert rules is not None
    assert rules.config["steps"]["cross_class_duplicate_filter"]["mode"] == "suppress"
    assert rules.config["exposure_time"] == 2222
    assert rules.source.startswith("release:inspection-v1.0.10/")
    assert rules.sha256 == rules_sha256(rules.config)
    assert rules.to_handoff() == {"source": rules.source, "sha256": rules.sha256, "config": rules.config}


def test_without_release_rules_are_the_live_config(tmp_path: Path) -> None:
    models = tmp_path / "models"
    write_live_config(models, LIVE_CONFIG)

    rules = resolve_production_rules(
        models_dir=models, station_data_dir=tmp_path / "station_data", product="Cable1", area="A"
    )

    assert rules is not None
    assert rules.source == "live_config"
    assert rules.config == LIVE_CONFIG


def test_new_product_has_no_rules(tmp_path: Path) -> None:
    assert (
        resolve_production_rules(
            models_dir=tmp_path / "models", station_data_dir=tmp_path / "station_data", product="New", area="A"
        )
        is None
    )


def test_release_without_live_config_uses_the_snapshot(tmp_path: Path) -> None:
    station_data = tmp_path / "station_data"
    activate_cable1_release(tmp_path, station_data, SNAPSHOT_RULES)

    rules = resolve_production_rules(
        models_dir=tmp_path / "models", station_data_dir=station_data, product="Cable1", area="A"
    )

    assert rules is not None
    assert rules.config == SNAPSHOT_RULES


def test_corrupted_release_fails_instead_of_falling_back(tmp_path: Path) -> None:
    station_data = tmp_path / "station_data"
    snapshot = activate_cable1_release(tmp_path, station_data, SNAPSHOT_RULES)
    models = tmp_path / "models"
    write_live_config(models, LIVE_CONFIG)
    write_yaml(snapshot, {**SNAPSHOT_RULES, "conf_thres": 0.9})

    with pytest.raises(InspectionReleaseError):
        resolve_production_rules(models_dir=models, station_data_dir=station_data, product="Cable1", area="A")


def test_malformed_live_config_raises_value_error(tmp_path: Path) -> None:
    models = tmp_path / "models"
    path = write_live_config(models, LIVE_CONFIG)
    path.write_text("steps: [unclosed\n", encoding="utf-8")

    with pytest.raises(ValueError):
        resolve_production_rules(models_dir=models, station_data_dir=tmp_path / "station_data", product="Cable1", area="A")


def test_a_value_json_cannot_hold_raises_value_error(tmp_path: Path) -> None:
    models = tmp_path / "models"
    path = write_live_config(models, LIVE_CONFIG)
    path.write_text("conf_thres: 0.4\nreviewed_on: 2026-12-23\n", encoding="utf-8")

    with pytest.raises(ValueError):
        resolve_production_rules(models_dir=models, station_data_dir=tmp_path / "station_data", product="Cable1", area="A")


def test_int_keys_are_normalised_before_the_fingerprint(tmp_path: Path) -> None:
    import json

    models = tmp_path / "models"
    write_live_config(models, {"conf_thres": 0.4, "class_map": {0: "Black", 10: "Red", 2: "Green"}})

    rules = resolve_production_rules(models_dir=models, station_data_dir=tmp_path / "station_data", product="Cable1", area="A")

    assert rules is not None
    assert rules.config["class_map"] == {"0": "Black", "10": "Red", "2": "Green"}
    # What the training side recomputes after reading the handoff JSON.
    assert rules.sha256 == rules_sha256(json.loads(json.dumps(rules.to_handoff()))["config"])


def test_line_config_reports_release_and_snapshot(tmp_path: Path) -> None:
    station_data = tmp_path / "station_data"
    snapshot = activate_cable1_release(tmp_path, station_data, SNAPSHOT_RULES)
    models = tmp_path / "models"
    live_path = write_live_config(models, LIVE_CONFIG)

    line = resolve_line_config(models_dir=models, station_data_dir=station_data, product="Cable1", area="A")

    assert line is not None
    assert line.release is not None
    assert line.release.display_version == "inspection-v1.0.10"
    assert line.snapshot_path == snapshot.resolve()
    assert line.live_path == live_path
    assert line.config["steps"]["cross_class_duplicate_filter"]["mode"] == "suppress"
    assert line.config["exposure_time"] == 2222


def test_line_config_without_release_is_the_live_config(tmp_path: Path) -> None:
    models = tmp_path / "models"
    write_live_config(models, LIVE_CONFIG)

    line = resolve_line_config(
        models_dir=models, station_data_dir=tmp_path / "station_data", product="Cable1", area="A"
    )

    assert line is not None
    assert line.release is None
    assert line.snapshot_path is None
    assert line.config == LIVE_CONFIG


def test_line_config_reads_the_requested_inference_type(tmp_path: Path) -> None:
    models = tmp_path / "models"
    anomalib = models / "Cable1" / "A" / "anomalib" / "config.yaml"
    write_yaml(anomalib, {"enable_anomalib": True})

    line = resolve_line_config(
        models_dir=models,
        station_data_dir=tmp_path / "station_data",
        product="Cable1",
        area="A",
        inference_type="anomalib",
    )

    assert line is not None
    assert line.live_path == anomalib
    assert line.config == {"enable_anomalib": True}
