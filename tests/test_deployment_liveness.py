from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from core.services.deployment_liveness import (
    DeploymentLiveness,
    DeploymentLivenessReader,
    ModelIdentity,
    UnknownCause,
    assess_deployment_liveness,
)
from core.services.inspection_release_models import (
    ComponentBinding,
    InspectionReleaseError,
)

SHA_LIVE = "9be0e3a82407519b061e5591e9a3bb55250bf5a35dd5219c165842c2e7341f94"
SHA_NEW = "1" * 64


def _write_manifest(models_root: Path, product: str = "Cable1", area: str = "A", **fields: object) -> Path:
    """Write the manifest fields ``tasks/deploy.py`` actually writes."""
    payload: dict[str, object] = {
        "schema_version": 1,
        "deployed_version": "1.0.7",
        "deployed_file": "Cable1_A_v1.0.7_20261125.onnx",
        "weight_sha256": SHA_NEW,
        "config_snapshot": "versions/Cable1_A_v1.0.7_20261125.onnx.config.yaml",
    }
    payload.update(fields)
    path = models_root / product / area / "yolo" / "deployment_manifest.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _release(weight_sha256: str = SHA_LIVE, version: str = "1.0.6", *, with_yolo: bool = True):
    """An active release carrying a real ``ComponentBinding``, as the store returns it."""
    components = []
    if with_yolo:
        components.append(
            ComponentBinding(
                component_id="yolo-model",
                kind="yolo",
                role="primary_detector",
                version=version,
                artifact_path="weights/Cable1_A_v1.0.6_20260727.onnx",
                artifact_sha256=weight_sha256,
                config_path="versions/Cable1_A_v1.0.6_20260727.onnx.config.yaml",
                config_sha256="3" * 64,
            )
        )
    return SimpleNamespace(display_version="inspection-v1.0.10", components=tuple(components))


class _Resolver:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[tuple[str, str, str]] = []

    def resolve(self, product: str, area: str, inference_type: str):
        self.calls.append((product, area, inference_type))
        if self.error is not None:
            raise self.error
        return self.result


def test_no_active_release_means_the_next_inspection_loads_the_deploy() -> None:
    deployed = ModelIdentity("1.0.7", SHA_NEW)

    report = assess_deployment_liveness(deployed, None)

    assert report.liveness is DeploymentLiveness.NO_ACTIVE_RELEASE
    assert report.deployed == deployed


def test_release_pinning_the_deployed_weights_is_live() -> None:
    report = assess_deployment_liveness(
        ModelIdentity("1.0.6", SHA_LIVE),
        ModelIdentity("1.0.6", SHA_LIVE),
        release_display_version="inspection-v1.0.10",
    )

    assert report.liveness is DeploymentLiveness.LIVE


def test_release_pinning_other_weights_awaits_a_release_even_with_the_same_label() -> None:
    # A reused version label must not pass for the model the line runs.
    report = assess_deployment_liveness(
        ModelIdentity("1.0.6", SHA_NEW),
        ModelIdentity("1.0.6", SHA_LIVE),
    )

    assert report.liveness is DeploymentLiveness.AWAITING_RELEASE


def test_reader_reports_a_retrain_the_active_release_still_masks(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    resolver = _Resolver(_release())

    report = DeploymentLivenessReader(tmp_path, resolver).read("Cable1", "A")

    assert report.liveness is DeploymentLiveness.AWAITING_RELEASE
    assert report.deployed == ModelIdentity("1.0.7", SHA_NEW)
    assert report.pinned == ModelIdentity("1.0.6", SHA_LIVE)
    assert report.release_display_version == "inspection-v1.0.10"
    assert resolver.calls == [("Cable1", "A", "yolo")]


def test_reader_matches_hashes_case_insensitively(tmp_path: Path) -> None:
    _write_manifest(tmp_path, deployed_version="1.0.6", weight_sha256=SHA_LIVE.upper())

    report = DeploymentLivenessReader(tmp_path, _Resolver(_release())).read("Cable1", "A")

    assert report.liveness is DeploymentLiveness.LIVE


def test_reader_without_active_release(tmp_path: Path) -> None:
    _write_manifest(tmp_path)

    report = DeploymentLivenessReader(tmp_path, _Resolver(None)).read("Cable1", "A")

    assert report.liveness is DeploymentLiveness.NO_ACTIVE_RELEASE


@pytest.mark.parametrize(
    ("manifest_fields", "raw_text"),
    [
        ({"weight_sha256": "not-a-hash"}, None),
        ({"deployed_version": ""}, None),
        (None, "- just\n- a list\n"),
        (None, "key: [unclosed\n"),
    ],
)
def test_reader_never_guesses_from_a_broken_manifest(
    tmp_path: Path, manifest_fields: dict[str, object] | None, raw_text: str | None
) -> None:
    path = _write_manifest(tmp_path, **(manifest_fields or {}))
    if raw_text is not None:
        path.write_text(raw_text, encoding="utf-8")

    report = DeploymentLivenessReader(tmp_path, _Resolver(_release())).read("Cable1", "A")

    assert report.liveness is DeploymentLiveness.UNKNOWN
    assert report.unknown_cause is UnknownCause.MANIFEST_UNREADABLE


def test_reader_without_manifest_is_not_deployed(tmp_path: Path) -> None:
    resolver = _Resolver(_release())

    report = DeploymentLivenessReader(tmp_path, resolver).read("Cable1", "A")

    assert report.unknown_cause is UnknownCause.NOT_DEPLOYED
    assert resolver.calls == []


def test_release_that_fails_verification_is_unknown(tmp_path: Path) -> None:
    _write_manifest(tmp_path)
    resolver = _Resolver(error=InspectionReleaseError("artifact checksum changed"))

    report = DeploymentLivenessReader(tmp_path, resolver).read("Cable1", "A")

    assert report.liveness is DeploymentLiveness.UNKNOWN
    assert report.unknown_cause is UnknownCause.RELEASE_UNREADABLE


def test_release_without_yolo_component_is_unknown(tmp_path: Path) -> None:
    _write_manifest(tmp_path)

    report = DeploymentLivenessReader(tmp_path, _Resolver(_release(with_yolo=False))).read("Cable1", "A")

    assert report.unknown_cause is UnknownCause.RELEASE_WITHOUT_YOLO


@pytest.mark.parametrize(("product", "area"), [("..", "A"), ("Cable1", "../A"), ("a\\b", "A"), ("", "A")])
def test_reader_refuses_targets_that_leave_the_models_root(tmp_path: Path, product: str, area: str) -> None:
    resolver = _Resolver(_release())

    report = DeploymentLivenessReader(tmp_path / "models", resolver).read(product, area)

    assert report.unknown_cause is UnknownCause.INVALID_TARGET
    assert resolver.calls == []


def test_a_repeated_failure_is_logged_once_per_change(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    resolver = _Resolver(error=InspectionReleaseError("artifact checksum changed"))
    _write_manifest(tmp_path)
    reader = DeploymentLivenessReader(tmp_path, resolver)

    with caplog.at_level(logging.WARNING, logger="core.services.deployment_liveness"):
        reader.read("Cable1", "A")
        reader.read("Cable1", "A")
        resolver.error = None
        resolver.result = _release()
        reader.read("Cable1", "A")
        resolver.error = InspectionReleaseError("artifact checksum changed")
        reader.read("Cable1", "A")

    assert len(caplog.records) == 2


def test_for_station_reads_a_station_with_no_releases(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    _write_manifest(models_root)
    station_root = tmp_path / "station_data"
    station_root.mkdir()

    report = DeploymentLivenessReader.for_station(models_root, station_root).read("Cable1", "A")

    assert report.liveness is DeploymentLiveness.NO_ACTIVE_RELEASE
