"""Reading a deployed model's ordered class names, for starting a product over."""

from __future__ import annotations

import pytest
import yaml

from core.services.model_class_names import parse_class_names, station_class_names


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("{0: 'Black', 1: 'Green', 2: 'Orange'}", ("Black", "Green", "Orange")),
        ("{2: 'C', 0: 'A', 1: 'B'}", ("A", "B", "C")),
        ("['J5-1', 'J5-2']", ("J5-1", "J5-2")),
        ("", ()),
        ("not python", ()),
        ("{'a': 'x'}", ()),
    ],
)
def test_ultralytics_metadata_is_read_in_id_order(raw, expected):
    assert parse_class_names(raw) == expected


def test_a_station_without_config_or_weights_asks_instead_of_guessing(tmp_path):
    models = tmp_path / "models"
    assert station_class_names(models_dir=models, project_root=tmp_path, product="X", area="A") == ()

    station = models / "X" / "A" / "yolo"
    station.mkdir(parents=True)
    (station / "config.yaml").write_text(yaml.safe_dump({"weights": "models/X/A/yolo/missing.onnx"}), encoding="utf-8")
    assert station_class_names(models_dir=models, project_root=tmp_path, product="X", area="A") == ()


def test_weights_that_are_not_onnx_are_not_loaded(tmp_path):
    station = tmp_path / "models" / "X" / "A" / "yolo"
    station.mkdir(parents=True)
    (station / "best.pt").write_bytes(b"torch")
    (station / "config.yaml").write_text(yaml.safe_dump({"weights": "best.pt"}), encoding="utf-8")

    assert station_class_names(models_dir=tmp_path / "models", project_root=tmp_path, product="X", area="A") == ()
