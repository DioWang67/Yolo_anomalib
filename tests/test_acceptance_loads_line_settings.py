"""The acceptance app must load the settings the line loads, field by field.

Equal verdicts do not show this: on Cable1/A all 250 acceptance images were judged
alike while the two loaded different colour settings. So the comparison is made on
the merged config each side really builds, not on results.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml
from _line_release_helpers import activate_release

import app.acceptance.window as acceptance_window
import core.detection_system as detection_system
from core.detection_system import DetectionSystem
from core.services.acceptance_artifacts import build_acceptance_artifact_bundle
from core.services.acceptance_matrix import (
    AcceptanceMatrixRequest,
    LineCombination,
    resolve_line_combination,
    run_acceptance_matrix,
)
from core.services.model_acceptance import AcceptanceInferenceService, AcceptanceRepository
from core.services.model_manager import ModelManager

# What the model was validated with on another day, and what the station holds now.
SNAPSHOT = (
    "enable_color_check: {color}\n"
    "color_checker_type: stats\n"
    "color_model_path: {embedded}\n"
    "expected_items: {{Cable1: {{A: [LED]}}}}\n"
    "conf_thres: 0.4\n"
    "exposure_time: '95085'\n"
    "color_decision_tuning: {{orange_red_tie_margin: 0.4}}\n"
)
STATION = {
    "conf_thres": 0.9,  # A rule: the release decides, not the model folder.
    "exposure_time": "21453",
    "color_roi_policy": {"inset_x_ratio": 0.2, "inset_y_ratio": 0.0, "min_size": 8},
}


@pytest.fixture
def station(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Return a function that activates a release and gives back the line's combination."""
    monkeypatch.setattr(
        ModelManager,
        "_create_engine",
        lambda _self, _config: SimpleNamespace(initialize=lambda: True, shutdown=lambda: None),
    )
    # The real one keeps a log file open for the rest of the test session.
    monkeypatch.setattr(
        detection_system, "DetectionLogger", lambda **_options: SimpleNamespace(logger=logging.getLogger("test"))
    )
    (tmp_path / "config.yaml").write_text("weights: unused.onnx\ndevice: cpu\n", encoding="utf-8")

    embedded = tmp_path / "color_stats.json"
    embedded.write_text('{"summary": {}}', encoding="utf-8")

    def activate(*, color: str) -> LineCombination:
        settings = SNAPSHOT.format(color=color, embedded=embedded.as_posix())
        activate_release(tmp_path, "1.0.6", display_version="inspection-v1.0.10", settings=settings)
        live = tmp_path / "models" / "Cable1" / "A" / "yolo" / "config.yaml"
        payload = yaml.safe_load(live.read_text(encoding="utf-8")) | STATION
        del payload["color_decision_tuning"]
        live.write_text(yaml.safe_dump(payload), encoding="utf-8")
        line = resolve_line_combination(
            tmp_path / ".inspection_releases",
            product="Cable1",
            area="A",
            inference_type="yolo",
            project_root=tmp_path,
        )
        assert line is not None
        return line

    return activate


def _loaded(system: DetectionSystem) -> dict[str, object]:
    system.load_model_configs("Cable1", "A", "yolo")
    settings = asdict(system.config)
    settings["weights"] = Path(settings["weights"]).resolve()
    # The baseline is bound by checksum in the artifact bundle and tested there.
    del settings["color_model_path"]
    return settings


def _line_settings(root: Path) -> dict[str, object]:
    system = DetectionSystem(
        str(root / "config.yaml"),
        initialize_camera=False,
        models_root=root / "models",
        color_revisions_root=root / ".color_revisions",
        inspection_releases_root=root / ".inspection_releases",
    )
    try:
        return _loaded(system)
    finally:
        system.shutdown()


def _differences(runs: list[dict[str, object]], line: dict[str, object]) -> dict[str, tuple]:
    """Fields the acceptance run loaded differently, as ``(acceptance, line)``."""
    (acceptance,) = runs
    assert acceptance.keys() == line.keys()
    return {name: (acceptance[name], line[name]) for name in line if acceptance[name] != line[name]}


@pytest.fixture
def acceptance_settings(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Collect what each acceptance run loads, then end the run without inference."""
    loaded: list[dict[str, object]] = []

    def infer(self: AcceptanceInferenceService, *_args: object, **_kwargs: object) -> None:
        loaded.append(_loaded(self._system))
        raise ValueError("settings captured")

    monkeypatch.setattr(AcceptanceInferenceService, "infer", infer)
    return loaded


def _repository(root: Path) -> AcceptanceRepository:
    repository = AcceptanceRepository(root / "acceptance")
    image = root / "board.png"
    assert cv2.imwrite(str(image), np.zeros((16, 16, 3), dtype=np.uint8))
    (record,) = repository.import_images((image,), product="Cable1", area="A")
    repository.confirm(record.sample_id, verdict="OK", reviewed_by="reviewer")
    return repository


@pytest.mark.parametrize("color", ["true", "false"])
def test_window_run_loads_what_the_line_loads(
    station, acceptance_settings, tmp_path: Path, color: str
) -> None:
    line = station(color=color)
    repository = _repository(tmp_path)
    bundle = build_acceptance_artifact_bundle(
        product="Cable1",
        area="A",
        inference_type="yolo",
        version=line.model.identity.version,
        global_config_path=tmp_path / "config.yaml",
        model_config_path=line.model.config_path,
        models_root=tmp_path / "models",
        model_weight_path=line.model.weight_path,
        color_model_path=line.color.color_model_path,
        color_model_is_override=line.color.color_model_path is not None,
        color_revision_overrides=line.color.override_mapping(),
    )

    worker = acceptance_window.InferenceBatchWorker(
        project_root=tmp_path,
        models_root=tmp_path / "models",
        repository=repository,
        records=repository.records(),
        inference_type="yolo",
        artifact_bundle=bundle,
    )
    worker.run()

    assert worker.failed_message == "settings captured"
    assert _differences(acceptance_settings, _line_settings(tmp_path)) == {}
    assert acceptance_settings[0]["conf_thres"] == 0.4


@pytest.mark.parametrize("color", ["true", "false"])
def test_combination_test_loads_what_the_line_loads(
    station, acceptance_settings, tmp_path: Path, color: str
) -> None:
    line = station(color=color)
    repository = _repository(tmp_path)

    run_acceptance_matrix(
        AcceptanceMatrixRequest(
            project_root=tmp_path,
            global_config_path=tmp_path / "config.yaml",
            color_revisions_root=tmp_path / ".color_revisions",
            dataset_root=repository.root,
            manifest_path=repository.manifest_path,
            output_root=tmp_path / "reports",
            product="Cable1",
            area="A",
            inference_type="yolo",
            model_variants=(line.model,),
            color_variants=(line.color,),
        )
    )

    assert _differences(acceptance_settings, _line_settings(tmp_path)) == {}
