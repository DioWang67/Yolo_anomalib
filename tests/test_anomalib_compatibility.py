"""The station refuses Anomalib packages it cannot vouch for.

Packages come from Yolo11_auto_train (train/anomalib_compat.py). These tests
cover the stamp checks that run before a checkpoint is loaded, and pin the
probe image to reference values computed from the training project's
implementation: the two repositories never import each other, so a drift in
either copy of the formula would make every good model look incompatible.
"""

import hashlib

import numpy as np
import pytest

from core import anomalib_lightning_inference as runtime

# The probe block exactly as the training project writes it for image_size=256.
PROBE_256 = {
    "kind": "sincos_v2",
    "base": 0.45,
    "amplitude": 0.05,
    "row_frequency": 0.11,
    "column_frequency": 0.07,
    "channel_phase": 0.7,
    "detail_amplitude": 0.04,
    "detail_frequency": 1.3,
    "size": 391,
    "raw_pred_score": -0.0469,
    "abs_tolerance": 1e-4,
    "rel_tolerance": 1e-3,
}


def test_probe_matches_the_training_projects_reference_values():
    image = runtime._probe_image(PROBE_256).astype(np.float64)

    assert image.shape == (3, 391, 391)
    assert image.mean() == pytest.approx(0.449995586, abs=1e-8)
    assert image.std() == pytest.approx(0.031929384, abs=1e-8)
    for index, expected in {
        (0, 0, 0): 0.449999988,
        (1, 17, 200): 0.450729549,
        (2, 390, 390): 0.476070642,
        (0, 123, 45): 0.420663834,
        (2, 77, 301): 0.446561217,
    }.items():
        assert image[index] == pytest.approx(expected, abs=1e-6)


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "model.ckpt"
    path.write_bytes(b"stamped checkpoint bytes")
    return path


def _stamp(checkpoint, **overrides):
    stamp = {
        "artifact_schema": 2,
        "runtime": {"anomalib": "2.7.0", "torch": "2.13.0"},
        "class_path": "anomalib.models.EfficientAd",
        "image_size": 256,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "probe": dict(PROBE_256),
    }
    stamp.update(overrides)
    return stamp


@pytest.fixture(autouse=True)
def _installed_anomalib(monkeypatch):
    monkeypatch.setattr(runtime.metadata, "version", lambda name: "2.7.0")


def test_a_matching_stamp_is_accepted(checkpoint):
    runtime._check_stamp(_stamp(checkpoint), "anomalib.models.EfficientAd", str(checkpoint))


@pytest.mark.parametrize(
    ("stamp_for", "message"),
    [
        (lambda ckpt: None, "No compatibility stamp"),
        (lambda ckpt: _stamp(ckpt, artifact_schema=1), "artifact_schema"),
        (lambda ckpt: _stamp(ckpt, class_path="anomalib.models.Padim"), "Stamp is for"),
        (lambda ckpt: _stamp(ckpt, runtime={"anomalib": "1.2.0"}), "trained with anomalib 1.2.0"),
        (lambda ckpt: _stamp(ckpt, runtime={"anomalib": "2.6.2"}), "trained with anomalib 2.6.2"),
        (lambda ckpt: _stamp(ckpt, checkpoint_sha256="0" * 64), "is not the stamped file"),
    ],
    ids=["missing", "schema", "class", "anomalib-1x", "anomalib-minor", "sha256"],
)
def test_an_untrustworthy_stamp_is_refused(checkpoint, stamp_for, message):
    with pytest.raises(runtime.AnomalibModelIncompatible, match=message):
        runtime._check_stamp(stamp_for(checkpoint), "anomalib.models.EfficientAd", str(checkpoint))


def test_a_patch_release_of_anomalib_is_still_compatible(checkpoint, monkeypatch):
    monkeypatch.setattr(runtime.metadata, "version", lambda name: "2.7.3")
    runtime._check_stamp(_stamp(checkpoint), "anomalib.models.EfficientAd", str(checkpoint))


# ---- GAP-19: the stamp must record the picture the station feeds the model ----

from core.anomalib_station_input import (  # noqa: E402
    AnomalibInputMismatch,
    station_input_transform,
)

STATION_640 = station_input_transform((640, 640))


@pytest.fixture
def init_runtime(monkeypatch, tmp_path):
    """initialize() with the load and probe stubbed; those are covered above."""
    monkeypatch.setattr(runtime, "_models", {})
    monkeypatch.setattr(runtime, "_is_initialized", {})
    monkeypatch.setattr(runtime, "_thresholds", {})
    monkeypatch.setattr(runtime, "_check_stamp", lambda stamp, class_path, ckpt: None)
    loads = []
    monkeypatch.setattr(
        runtime, "_load_model", lambda class_path, ckpt: loads.append(ckpt) or object()
    )
    monkeypatch.setattr(runtime, "_check_probe", lambda model, stamp: 0.0)
    ckpt = tmp_path / "model.ckpt"
    ckpt.write_bytes(b"weights")

    def config(input_transform):
        stamp = {"runtime": {"anomalib": "2.7.0"}}
        if input_transform is not None:
            stamp["input_transform"] = input_transform
        return {
            "output": str(tmp_path / "out"),
            "model": {"class_path": "anomalib.models.Padim"},
            "compatibility": stamp,
            "models": {"P": {"A": {"ckpt_path": str(ckpt)}}},
        }

    return config, loads


def test_initialize_accepts_a_model_trained_on_the_station_input(init_runtime):
    config, _ = init_runtime
    runtime.initialize(config(dict(STATION_640)), "P", "A", station_input=STATION_640)
    assert runtime._is_initialized[("P", "A")] is True


def test_initialize_refuses_a_model_without_input_transform_and_keeps_it_out(init_runtime):
    config, loads = init_runtime
    with pytest.raises(AnomalibInputMismatch, match="no input_transform"):
        runtime.initialize(config(None), "P", "A", station_input=STATION_640)
    # Refused after the load and probe ran, so --check-anomalib still proves the
    # bundle can load and score it; but it is never cached for inspection.
    assert loads, "the load and probe should run before the input check"
    assert ("P", "A") not in runtime._models
    assert not runtime._is_initialized.get(("P", "A"))


def test_initialize_refuses_a_model_trained_on_another_size(init_runtime):
    config, _ = init_runtime
    with pytest.raises(AnomalibInputMismatch, match="size"):
        runtime.initialize(
            config(station_input_transform((256, 256))), "P", "A", station_input=STATION_640
        )


def test_a_cached_model_is_checked_again_when_the_station_input_changes(init_runtime):
    config, loads = init_runtime
    cfg = config(dict(STATION_640))
    runtime.initialize(cfg, "P", "A", station_input=STATION_640)
    runtime.initialize(cfg, "P", "A", station_input=STATION_640)  # cached: no reload
    assert len(loads) == 1
    with pytest.raises(AnomalibInputMismatch, match="size"):
        runtime.initialize(cfg, "P", "A", station_input=station_input_transform((320, 320)))


def test_initialize_has_no_default_station_input(init_runtime):
    # No silent default: every caller must say what it feeds the model.
    config, _ = init_runtime
    with pytest.raises(TypeError):
        runtime.initialize(config(dict(STATION_640)), "P", "A")


def test_initialize_product_models_checks_every_area(init_runtime):
    config, _ = init_runtime
    cfg = config(None)
    cfg["models"]["P"]["B"] = dict(cfg["models"]["P"]["A"])
    with pytest.raises(AnomalibInputMismatch):
        runtime.initialize_product_models(cfg, "P", station_input=STATION_640)
    cfg_ok = config(dict(STATION_640))
    runtime.initialize_product_models(cfg_ok, "P", station_input=STATION_640)
    assert runtime._is_initialized[("P", "A")] is True


# ---- Offline stations: a pretrained backbone must not be fetched at load time ----


class _RecordingModel:
    """Stands in for an Anomalib model class; records how it was loaded."""

    calls: list = []

    def __init__(self, pre_trained: bool = True):
        pass

    @classmethod
    def load_from_checkpoint(cls, path, **kwargs):
        cls.calls.append(kwargs)
        return cls()

    def eval(self):
        return self


class _RecordingModelWithoutBackboneFlag(_RecordingModel):
    calls: list = []

    def __init__(self, model_size: str = "small"):
        pass


@pytest.fixture
def fake_models(monkeypatch):
    import types

    module = types.SimpleNamespace(
        WithBackbone=_RecordingModel, WithoutBackbone=_RecordingModelWithoutBackboneFlag
    )
    monkeypatch.setattr(runtime, "import_module", lambda name: module)
    _RecordingModel.calls = []
    _RecordingModelWithoutBackboneFlag.calls = []


def test_a_model_with_a_backbone_is_loaded_without_fetching_pretrained_weights(fake_models):
    # Padim and Patchcore take pre_trained. The checkpoint already holds the
    # backbone's weights; pre_trained=True would download them first, which an
    # offline station cannot do (LocalEntryNotFoundError, 2026-12-03).
    runtime._load_model("fake.WithBackbone", "model.ckpt")
    assert _RecordingModel.calls == [{"weights_only": True, "pre_trained": False}]


def test_a_model_without_the_flag_is_loaded_as_before(fake_models):
    # EfficientAd takes no pre_trained argument; passing one would fail.
    runtime._load_model("fake.WithoutBackbone", "model.ckpt")
    assert _RecordingModelWithoutBackboneFlag.calls == [{"weights_only": True}]
