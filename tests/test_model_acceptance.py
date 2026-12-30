from __future__ import annotations

import hashlib
import json
import threading
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from core.detection_system import DetectionSystem
from core.services.acceptance_artifacts import (
    AcceptanceArtifactBundle,
    build_acceptance_artifact_bundle,
)
from core.services.acceptance_gate import (
    AcceptanceGatePolicy,
    run_candidate_acceptance,
)
from core.services.model_acceptance import (
    AcceptanceDataError,
    AcceptanceInferenceOutcome,
    AcceptanceInferenceService,
    AcceptanceRecord,
    AcceptanceRepository,
    ModelIdentity,
    calculate_acceptance_metrics,
    color_evidence,
    load_model_identity,
    machine_reason_codes,
)
from core.types import DetectionItem, DetectionResult


def _write_image(path: Path, value: int = 127) -> None:
    image = np.full((24, 32, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def _candidate_bundle(
    tmp_path: Path,
    *,
    models_root: Path,
    color_revision_contract: dict[str, object] | None = None,
) -> AcceptanceArtifactBundle:
    station_root = models_root / "Cable1" / "A" / "yolo"
    station_root.mkdir(parents=True, exist_ok=True)
    weight = station_root / "candidate.onnx"
    config = station_root / "config.yaml"
    global_config = tmp_path / "config.yaml"
    weight.write_bytes(b"candidate-weight")
    config.write_text(f"weights: {weight.as_posix()}\n", encoding="utf-8")
    global_config.write_text("device: cpu\n", encoding="utf-8")
    return build_acceptance_artifact_bundle(
        product="Cable1",
        area="A",
        inference_type="yolo",
        version="candidate",
        global_config_path=global_config,
        model_config_path=config,
        models_root=models_root,
        model_weight_path=weight,
        color_revision_contract=color_revision_contract,
    )


def test_repository_imports_once_and_persists_confirmation(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    _write_image(source)
    repository = AcceptanceRepository(tmp_path / "acceptance")

    first = repository.import_images([source], product="Cable1", area="A")
    duplicate = repository.import_images([source], product="Cable1", area="A")
    confirmed = repository.confirm(
        first[0].sample_id,
        verdict="NG",
        reasons=("POSITION_SHIFT", "MISSING"),
        reviewed_by="operator-1",
        defect_class="Black",
        notes="confirmed on fixture",
    )

    assert duplicate[0].sample_id == first[0].sample_id
    assert len(repository.records()) == 1
    assert repository.image_file(confirmed).is_file()
    assert confirmed.expected_verdict == "NG"
    assert confirmed.expected_reasons == "MISSING|POSITION_SHIFT"
    assert confirmed.review_status == "confirmed"


def test_repository_rejects_ng_without_reason_and_ok_clears_reason(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    _write_image(source)
    repository = AcceptanceRepository(tmp_path / "acceptance")
    record = repository.import_images([source], product="Cable1", area="A")[0]

    with pytest.raises(AcceptanceDataError, match="reason"):
        repository.confirm(
            record.sample_id,
            verdict="NG",
            reviewed_by="operator-1",
        )

    confirmed = repository.confirm(
        record.sample_id,
        verdict="OK",
        reasons=("MISSING",),
        reviewed_by="operator-1",
        defect_class="ignored",
    )
    assert confirmed.expected_reasons == ""
    assert confirmed.defect_class == ""


def test_repository_rejects_image_path_traversal(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    _write_image(source)
    repository = AcceptanceRepository(tmp_path / "acceptance")
    record = repository.import_images(
        (source,),
        product="Cable1",
        area="A",
    )[0]

    with pytest.raises(AcceptanceDataError, match="escapes"):
        repository.image_file(replace(record, image_path="../source.png"))


def test_metrics_exclude_pending_and_error_from_confusion_denominators() -> None:
    def record(sample_id: str, truth: str, prediction: str) -> AcceptanceRecord:
        return AcceptanceRecord(
            sample_id=sample_id,
            image_path=f"images/{sample_id}.png",
            image_sha256=sample_id,
            product="Cable1",
            area="A",
            expected_verdict=truth,
            review_status="confirmed",
            machine_status=prediction,
        )

    records = (
        record("tp", "NG", "NG"),
        record("fp", "OK", "NG"),
        record("fn", "NG", "OK"),
        record("tn", "OK", "OK"),
        record("error", "NG", "ERROR"),
        AcceptanceRecord(
            sample_id="pending",
            image_path="images/pending.png",
            image_sha256="pending",
            product="Cable1",
            area="A",
        ),
    )

    metrics = calculate_acceptance_metrics(records)

    assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == (1, 1, 1, 1)
    assert metrics.errors == 1
    assert metrics.confirmed == 5
    assert metrics.pending == 1
    assert metrics.true_yield == pytest.approx(0.4)
    assert metrics.machine_yield == pytest.approx(0.5)
    assert metrics.escape_rate == pytest.approx(0.5)
    assert metrics.overkill_rate == pytest.approx(0.5)


def test_metrics_report_confirmed_record_without_binary_truth_as_malformed() -> None:
    """A corrupt row must be counted, not raised from and not silently dropped.

    This helper runs on the display and reporting path, so raising here would
    make one hand-edited row prevent a whole manifest from being read. Dropping
    it would be worse: the metrics would report a clean sheet for a manifest
    that is not clean. It is excluded from every denominator and surfaced as its
    own count, and rejection stays with the two decision points -- the gate and
    a formal snapshot.
    """
    malformed = AcceptanceRecord(
        sample_id="invalid-truth",
        image_path="images/invalid.png",
        image_sha256="a" * 64,
        product="Cable1",
        area="A",
        expected_verdict="",
        review_status="confirmed",
        machine_status="OK",
    )
    usable = replace(
        malformed,
        sample_id="tn",
        expected_verdict="OK",
    )

    metrics = calculate_acceptance_metrics((malformed, usable))

    assert metrics.malformed == 1
    assert metrics.confirmed == 1
    assert metrics.pending == 0
    assert (metrics.tp, metrics.fp, metrics.fn, metrics.tn) == (0, 0, 0, 1)
    assert metrics.true_yield == pytest.approx(1.0)


@pytest.mark.parametrize(
    "policy_kwargs",
    (
        {
            "min_confirmed": 0,
            "max_false_positives": 0,
            "max_false_negatives": 0,
        },
        {
            "min_confirmed": 1,
            "max_false_positives": -1,
            "max_false_negatives": 0,
        },
        {
            "min_confirmed": 1,
            "max_false_positives": 0,
            "max_false_negatives": -1,
        },
    ),
)
def test_gate_policy_rejects_unsafe_numeric_limits(
    policy_kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValueError):
        AcceptanceGatePolicy(**policy_kwargs)


def test_machine_reason_codes_normalize_pipeline_evidence() -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        missing_items=["Black"],
        unexpected_items=["Red"],
        items=[
            DetectionItem(
                label="Green",
                confidence=0.9,
                bbox_xyxy=(1, 2, 3, 4),
                metadata={"position_status": "WRONG"},
            )
        ],
        color_check={"is_ok": False},
        sequence_check={"is_ok": False},
    )

    assert machine_reason_codes(result) == (
        "COLOR_MISMATCH",
        "MISSING",
        "POSITION_SHIFT",
        "SEQUENCE_MISMATCH",
        "UNEXPECTED_COMPONENT",
    )


def test_color_evidence_keeps_per_item_diff_and_threshold() -> None:
    result = DetectionResult(
        status="DETECTION_FAIL",
        color_check={
            "is_ok": False,
            "items": [
                {
                    "index": 2,
                    "class_name": "Red",
                    "best_color": "Orange",
                    "diff": 0.42,
                    "threshold": 0.30,
                    "is_ok": False,
                }
            ],
        },
    )

    status, items = color_evidence(result)

    assert status == "FAIL"
    assert items == (
        {
            "index": 2,
            "detector_class": "Red",
            "predicted_color": "Orange",
            "diff": 0.42,
            "threshold": 0.30,
            "is_ok": False,
        },
    )


def test_snapshot_compare_and_zip_backup_preserve_human_truth(
    tmp_path: Path,
) -> None:
    source_ok = tmp_path / "ok.png"
    source_ng = tmp_path / "ng.png"
    _write_image(source_ok, 80)
    _write_image(source_ng, 180)
    repository = AcceptanceRepository(tmp_path / "acceptance")
    ok_record, ng_record = repository.import_images([source_ok, source_ng], product="Cable1", area="A")
    repository.confirm(
        ok_record.sample_id,
        verdict="OK",
        reviewed_by="operator-1",
    )
    repository.confirm(
        ng_record.sample_id,
        verdict="NG",
        reasons=("MISSING",),
        reviewed_by="operator-1",
    )
    repository.save_inference(
        AcceptanceInferenceOutcome(
            sample_id=ok_record.sample_id,
            machine_status="NG",
            machine_reasons=("COLOR_MISMATCH",),
            model_version="1.0.6",
            model_sha256="old",
            inference_at="2026-07-30T10:00:00+08:00",
            latency_ms=10.0,
            error="",
            color_check_status="FAIL",
            color_details_json="[]",
        )
    )
    repository.save_inference(
        AcceptanceInferenceOutcome(
            sample_id=ng_record.sample_id,
            machine_status="NG",
            machine_reasons=("MISSING",),
            model_version="1.0.6",
            model_sha256="old",
            inference_at="2026-07-30T10:00:00+08:00",
            latency_ms=10.0,
            error="",
        )
    )
    snapshot = repository.create_snapshot(label="baseline-v1.0.6")

    repository.save_inference(
        AcceptanceInferenceOutcome(
            sample_id=ok_record.sample_id,
            machine_status="OK",
            machine_reasons=(),
            model_version="1.0.7",
            model_sha256="new",
            inference_at="2026-07-31T10:00:00+08:00",
            latency_ms=9.0,
            error="",
            color_check_status="PASS",
            color_details_json=json.dumps(
                [
                    {
                        "index": 0,
                        "detector_class": "Red",
                        "predicted_color": "Red",
                        "diff": 0.1,
                        "threshold": 0.3,
                        "is_ok": True,
                    }
                ]
            ),
        )
    )
    comparison = repository.compare_with_snapshot(snapshot)
    backup = repository.export_backup_zip(tmp_path / "backup.zip")

    assert comparison.improved == 1
    assert comparison.regressed == 0
    assert comparison.baseline_false_positives == 1
    assert comparison.current_false_positives == 0
    assert repository.records()[0].expected_verdict == "OK"
    assert repository.records()[0].reviewed_by == "operator-1"
    assert snapshot.manifest_path.is_file()
    with zipfile.ZipFile(backup) as archive:
        names = set(archive.namelist())
    assert "ground_truth.csv" in names
    assert any(name.startswith("images/") for name in names)
    assert any(name.startswith("snapshots/") for name in names)


def test_load_model_identity_uses_deployment_manifest(tmp_path: Path) -> None:
    model_dir = tmp_path / "Cable1" / "A" / "yolo"
    model_dir.mkdir(parents=True)
    (model_dir / "config.yaml").write_text("conf_thres: 0.4\n", encoding="utf-8")
    (model_dir / "deployment_manifest.yaml").write_text(
        "deployed_version: 1.2.3\nweight_sha256: AABBCC\ncolor_model_sha256: DDEEFF\n",
        encoding="utf-8",
    )

    identity = load_model_identity(tmp_path, "Cable1", "A", "yolo")

    assert identity.version == "1.2.3"
    assert identity.sha256 == "aabbcc"
    assert len(identity.runtime_config_sha256) == 64
    assert identity.color_model_sha256 == "ddeeff"


def test_inference_service_calls_production_core_without_persistence(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "sample.png"
    _write_image(image_path)
    fake_system = Mock()
    fake_system.detect.return_value = DetectionResult(
        status="PASS",
        latency=0.012,
        color_check={"is_ok": True, "items": []},
        result_frame=np.zeros((24, 32, 3), dtype=np.uint8),
    )
    system_factory = Mock(return_value=fake_system)

    service = AcceptanceInferenceService(
        project_root=tmp_path,
        system_factory=system_factory,
    )
    record = AcceptanceRecord(
        sample_id="sample",
        image_path="images/sample.png",
        image_sha256="abc",
        product="Cable1",
        area="A",
    )

    outcome = service.infer(record, image_path, inference_type="yolo")
    service.close()

    assert outcome.machine_status == "OK"
    assert outcome.color_check_status == "PASS"
    assert system_factory.call_args.kwargs["initialize_camera"] is False
    fake_system.detect.assert_called_once()
    assert fake_system.detect.call_args.kwargs["persist"] is False
    fake_system.shutdown.assert_called_once()


def test_inference_service_stages_color_baseline_override_without_mutation(
    tmp_path: Path,
) -> None:
    config = tmp_path / "model.config.yaml"
    config.write_text(
        "weights: candidate.onnx\n"
        "enable_color_check: true\n"
        "color_checker_type: stats\n"
        "color_model_path: original.json\n",
        encoding="utf-8",
    )
    weight = tmp_path / "candidate.onnx"
    weight.write_bytes(b"candidate-weight")
    baseline = tmp_path / "candidate.json"
    baseline.write_text(
        '{"summary":{"Black":{"count":30}}}',
        encoding="utf-8",
    )
    fake_system = Mock()
    system_factory = Mock(return_value=fake_system)

    service = AcceptanceInferenceService(
        project_root=tmp_path,
        system_factory=system_factory,
        model_identity=ModelIdentity(
            "1.0.6",
            hashlib.sha256(weight.read_bytes()).hexdigest(),
        ),
        model_config_overrides={
            ("Cable1", "A", "yolo"): config,
        },
        model_weight_path_override=weight,
        color_model_path_override=baseline,
    )
    staged = Path(system_factory.call_args.kwargs["model_config_overrides"][("Cable1", "A", "yolo")])

    assert staged != config
    assert str(weight.resolve()) in staged.read_text(encoding="utf-8")
    assert str(baseline.resolve()) in staged.read_text(encoding="utf-8")
    assert "original.json" in config.read_text(encoding="utf-8")
    assert service._model_identity is not None
    assert service._model_identity.color_model_sha256 == hashlib.sha256(baseline.read_bytes()).hexdigest()
    service.close()
    assert not staged.exists()


def _pinned_and_station_config(tmp_path: Path, station_text: str) -> tuple[Path, Path, Path]:
    """A model whose snapshot was taken under another colour sampling than the station's."""
    station = tmp_path / "models" / "Cable1" / "A" / "yolo"
    (station / "versions").mkdir(parents=True)
    weight = station / "candidate.onnx"
    weight.write_bytes(b"candidate-weight")
    live = station / "config.yaml"
    live.write_text(f"weights: {weight.as_posix()}\n{station_text}", encoding="utf-8")
    pinned = station / "versions" / "candidate.config.yaml"
    pinned.write_text(f"weights: {weight.as_posix()}\nconf_thres: 0.4\n", encoding="utf-8")
    return weight, live, pinned


def _config_given_to_the_line_system(
    tmp_path: Path, weight: Path, config: Path, **options: object
) -> Path:
    system_factory = Mock(return_value=Mock())
    AcceptanceInferenceService(
        project_root=tmp_path,
        models_root=tmp_path / "models",
        system_factory=system_factory,
        model_config_overrides={("Cable1", "A", "yolo"): config},
        model_weight_path_override=weight,
        **options,
    )
    return Path(system_factory.call_args.kwargs["model_config_overrides"][("Cable1", "A", "yolo")])


def test_inference_service_keeps_a_pinned_config_as_it_is_unless_asked(tmp_path: Path) -> None:
    """The retrain gate and the baseline rebuild hand over the exact config to test."""
    weight, _live, pinned = _pinned_and_station_config(tmp_path, "color_roi_policy: {min_size: 8}\n")

    assert _config_given_to_the_line_system(tmp_path, weight, pinned) == pinned


def test_inference_service_uses_the_station_config_itself_without_a_copy(tmp_path: Path) -> None:
    """A product without a release runs config.yaml; nothing is there to restore."""
    weight, live, _pinned = _pinned_and_station_config(tmp_path, "color_roi_policy: {min_size: 8}\n")

    used = _config_given_to_the_line_system(tmp_path, weight, live, restore_station_fields=True)

    assert used == live


def test_inference_service_refuses_when_the_station_config_is_unreadable(tmp_path: Path) -> None:
    weight, _live, pinned = _pinned_and_station_config(tmp_path, "color_roi_policy: {min_size: 8\n")

    with pytest.raises(AcceptanceDataError, match="工位的模型設定無法讀取"):
        _config_given_to_the_line_system(tmp_path, weight, pinned, restore_station_fields=True)


def test_detection_system_forwards_non_persistent_mode() -> None:
    system = object.__new__(DetectionSystem)
    system._pipeline = SimpleNamespace(running=False)
    system._inference_lock = threading.RLock()
    system._detect_locked = Mock(return_value=DetectionResult(status="PASS", product="Cable1", area="A"))

    result = system.detect(
        "Cable1",
        "A",
        "yolo",
        frame=np.zeros((4, 4, 3), dtype=np.uint8),
        persist=False,
    )

    assert result.status == "PASS"
    assert system._detect_locked.call_args.kwargs["persist"] is False


def test_headless_gate_uses_snapshot_without_mutating_human_truth(
    tmp_path: Path,
) -> None:
    dataset_root = tmp_path / "acceptance"
    source_ok = tmp_path / "ok.png"
    source_ng = tmp_path / "ng.png"
    _write_image(source_ok, 60)
    _write_image(source_ng, 180)
    repository = AcceptanceRepository(dataset_root)
    ok_record, ng_record = repository.import_images(
        [source_ok, source_ng],
        product="Cable1",
        area="A",
    )
    repository.confirm(
        ok_record.sample_id,
        verdict="OK",
        reviewed_by="operator-1",
    )
    repository.confirm(
        ng_record.sample_id,
        verdict="NG",
        reasons=("MISSING",),
        reviewed_by="operator-1",
    )
    for record, status in ((ok_record, "OK"), (ng_record, "NG")):
        repository.save_inference(
            AcceptanceInferenceOutcome(
                sample_id=record.sample_id,
                machine_status=status,
                machine_reasons=(() if status == "OK" else ("MISSING",)),
                model_version="1.0.6",
                model_sha256="baseline",
                inference_at="2026-07-30T10:00:00+08:00",
                latency_ms=1.0,
                error="",
            )
        )
    snapshot = repository.create_snapshot(label="frozen")
    truth_before = hashlib.sha256(repository.manifest_path.read_bytes()).hexdigest()
    models_root = tmp_path / "candidate_models"
    artifact_bundle = _candidate_bundle(tmp_path, models_root=models_root)
    service_kwargs: dict[str, object] = {}

    class FakeService:
        def __init__(self, **kwargs) -> None:
            service_kwargs.update(kwargs)
            self.kwargs = kwargs
            self.closed = False

        def infer(self, record, image_path, *, inference_type):
            return AcceptanceInferenceOutcome(
                sample_id=record.sample_id,
                machine_status=record.expected_verdict,
                machine_reasons=(() if record.expected_verdict == "OK" else ("MISSING",)),
                model_version=artifact_bundle.version,
                model_sha256=artifact_bundle.model_weight.sha256,
                runtime_config_sha256=artifact_bundle.model_config.sha256,
                color_model_sha256="",
                inference_at="2026-07-31T10:00:00+08:00",
                latency_ms=2.0,
                error="",
            )

        def close(self) -> None:
            self.closed = True

    report_path = tmp_path / "run" / "model_acceptance_gate.json"
    result = run_candidate_acceptance(
        project_root=tmp_path,
        models_root=models_root,
        global_config_path=tmp_path / "config.yaml",
        color_revisions_root=tmp_path / ".color_revisions",
        dataset_root=dataset_root,
        snapshot_manifest_path=snapshot.manifest_path,
        report_path=report_path,
        product="Cable1",
        area="A",
        inference_type="yolo",
        artifact_bundle=artifact_bundle,
        policy=AcceptanceGatePolicy(
            min_confirmed=2,
            max_false_positives=0,
            max_false_negatives=0,
        ),
        line_release={"release_id": "release-1"},
        service_factory=FakeService,
    )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    truth_after = hashlib.sha256(repository.manifest_path.read_bytes()).hexdigest()
    assert result.passed is True
    assert report["metrics"]["accuracy"] == 1.0
    assert report["comparison"]["regressed"] == 0
    assert service_kwargs["model_weight_path_override"] == artifact_bundle.model_weight.path
    assert service_kwargs["model_config_overrides"] == {
        ("Cable1", "A", "yolo"): artifact_bundle.model_config.path
    }
    assert report["artifact_bundle"]["bundle_sha256"] == artifact_bundle.bundle_sha256
    assert report["line_release"] == {"release_id": "release-1"}
    assert truth_after == truth_before

    class CleanupFailingService(FakeService):
        def close(self) -> None:
            raise RuntimeError("shutdown failed")

    cleanup_result = run_candidate_acceptance(
        project_root=tmp_path,
        models_root=models_root,
        global_config_path=tmp_path / "config.yaml",
        color_revisions_root=tmp_path / ".color_revisions",
        dataset_root=dataset_root,
        snapshot_manifest_path=snapshot.manifest_path,
        report_path=tmp_path / "run" / "cleanup-failure.json",
        product="Cable1",
        area="A",
        inference_type="yolo",
        artifact_bundle=artifact_bundle,
        policy=AcceptanceGatePolicy(
            min_confirmed=2,
            max_false_positives=0,
            max_false_negatives=0,
        ),
        service_factory=CleanupFailingService,
    )

    assert cleanup_result.passed is False
    assert any("cleanup failed" in failure for failure in cleanup_result.failures)


def test_headless_gate_blocks_a_sample_regression(tmp_path: Path) -> None:
    source = tmp_path / "ok.png"
    _write_image(source)
    repository = AcceptanceRepository(tmp_path / "acceptance")
    record = repository.import_images(
        [source],
        product="Cable1",
        area="A",
    )[0]
    repository.confirm(
        record.sample_id,
        verdict="OK",
        reviewed_by="operator-1",
    )
    repository.save_inference(
        AcceptanceInferenceOutcome(
            sample_id=record.sample_id,
            machine_status="OK",
            machine_reasons=(),
            model_version="1.0.6",
            model_sha256="baseline",
            inference_at="2026-07-30T10:00:00+08:00",
            latency_ms=1.0,
            error="",
        )
    )
    snapshot = repository.create_snapshot(label="frozen")
    color_revision_contract = {
        "schema_version": 1,
        "identity_sha256": "contract-sha",
    }
    models_root = tmp_path / "models"
    artifact_bundle = _candidate_bundle(
        tmp_path,
        models_root=models_root,
        color_revision_contract=color_revision_contract,
    )

    class RegressingService:
        def __init__(self, **kwargs) -> None:
            pass

        def infer(self, record, image_path, *, inference_type):
            return AcceptanceInferenceOutcome(
                sample_id=record.sample_id,
                machine_status="NG",
                machine_reasons=("COLOR_MISMATCH",),
                model_version=artifact_bundle.version,
                model_sha256=artifact_bundle.model_weight.sha256,
                runtime_config_sha256=artifact_bundle.model_config.sha256,
                inference_at="2026-07-31T10:00:00+08:00",
                latency_ms=1.0,
                error="",
            )

        def close(self) -> None:
            pass

    def reject_changed_color_revisions() -> tuple[str, ...]:
        raise RuntimeError("active pointer changed during inference")

    result = run_candidate_acceptance(
        project_root=tmp_path,
        models_root=models_root,
        global_config_path=tmp_path / "config.yaml",
        color_revisions_root=None,
        dataset_root=repository.root,
        snapshot_manifest_path=snapshot.manifest_path,
        report_path=tmp_path / "report.json",
        product="Cable1",
        area="A",
        inference_type="yolo",
        artifact_bundle=artifact_bundle,
        policy=AcceptanceGatePolicy(
            min_confirmed=1,
            max_false_positives=0,
            max_false_negatives=0,
            max_regressions=0,
        ),
        color_revision_contract=color_revision_contract,
        color_revision_contract_validator=reject_changed_color_revisions,
        service_factory=RegressingService,
    )

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert result.passed is False
    assert any("false positives" in failure for failure in result.failures)
    assert any("regressed samples" in failure for failure in result.failures)
    assert any(
        "active pointer changed during inference" in failure
        for failure in result.failures
    )
    assert report["color_revisions"] == color_revision_contract
