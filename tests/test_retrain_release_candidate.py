"""A deployed retrain becomes exactly one draft release, swapping only YOLO."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.services.inspection_release_builder import build_draft_release
from core.services.inspection_release_models import (
    ActivationMode,
    ComponentBinding,
    ReleaseStatus,
)
from core.services.inspection_release_store import InspectionReleaseStore
from core.services.model_version_registry import ModelVersionRecord
from core.services.retrain_release_candidate import (
    AUTO_CANDIDATE_SOURCE,
    CandidateOutcome,
    ensure_retrain_candidate,
    next_release_display_version,
    yolo_weight_sha256,
)

NOW = datetime(2026, 11, 30, tzinfo=timezone.utc)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model(root: Path, version: str, *, record_hash: bool = True) -> ModelVersionRecord:
    weight = root / f"Cable1_A_v{version}.onnx"
    weight.write_bytes(f"weights-{version}".encode())
    config = root / f"Cable1_A_v{version}.onnx.config.yaml"
    config.write_text(f"weights: {weight.as_posix()}\n", encoding="utf-8")
    return ModelVersionRecord(
        product="Cable1",
        area="A",
        model_type="yolo",
        version=version,
        weight_path=weight,
        is_current=False,
        trained_at=NOW,
        deployed_at=NOW,
        activated_at=None,
        training_time_inferred=False,
        weight_sha256=_sha(weight) if record_hash else "",
        config_snapshot_path=config,
        file_size=weight.stat().st_size,
    )


class _Registry:
    def __init__(self, records: list[ModelVersionRecord]) -> None:
        self.records = records

    def list_versions(self, *, product: str, area: str, model_type: str) -> list[ModelVersionRecord]:
        return [r for r in self.records if (r.product, r.area, r.model_type) == (product, area, model_type)]


@pytest.fixture
def station(tmp_path: Path):
    models = tmp_path / "models"
    models.mkdir()
    store = InspectionReleaseStore(tmp_path / "station_data" / ".inspection_releases")
    colour = tmp_path / "colour_profile.json"
    colour.write_text('{"profile": "stats-5color"}', encoding="utf-8")
    colour_component = ComponentBinding(
        component_id="stats-color",
        kind="stats_color",
        role="color_check",
        version="stats-5color",
        config_path=str(colour.resolve()),
        config_sha256=_sha(colour),
    )
    old = _model(models, "1.0.6")
    active = build_draft_release(old, display_version="inspection-v1.0.10", operator="eng", reason="baseline")
    active = store.commit(replace(active, components=(*active.components, colour_component)))
    store.activate(
        active,
        mode=ActivationMode.RISK_ACCEPTED,
        operator="eng",
        reason="baseline",
        expected_release_id=None,
    )
    new = _model(models, "1.0.7")
    return store, old, new, active, colour_component


def test_version_numbering_takes_the_highest_patch() -> None:
    class _R:
        def __init__(self, version: str) -> None:
            self.display_version = version

    releases = [_R("inspection-v1.0.10"), _R("inspection-v1.0.2"), _R("custom"), _R("inspection-v1.0.x")]

    assert next_release_display_version(releases) == "inspection-v1.0.11"
    assert next_release_display_version([]) == "inspection-v1.0.1"


def test_deployed_weights_become_a_draft_that_swaps_only_yolo(station) -> None:
    store, old, new, active, colour_component = station

    result = ensure_retrain_candidate(
        store=store,
        registry=_Registry([old, new]),
        product="Cable1",
        area="A",
        deployed_weight_sha256=new.weight_sha256.upper(),
        batch_label="Cable1_A_v0.0.3",
    )

    assert result.outcome is CandidateOutcome.CREATED
    candidate = result.release
    assert candidate.status is ReleaseStatus.DRAFT
    assert candidate.display_version == "inspection-v1.0.11"
    assert yolo_weight_sha256(candidate) == new.weight_sha256
    assert colour_component in candidate.components
    yolo = next(c for c in candidate.components if c.kind == "yolo")
    assert dict(yolo.metadata)["source"] == AUTO_CANDIDATE_SOURCE
    assert dict(yolo.metadata)["retrain_batch"] == "Cable1_A_v0.0.3"
    assert "inspection-v1.0.10" in candidate.reason
    assert result.active_release.release_id == active.release_id
    # It is stored, and it did not touch what the line runs.
    assert store.load(candidate.scope, candidate.release_id) == candidate
    assert store.active_pointer(candidate.scope)["release_id"] == active.release_id


def test_asking_twice_reuses_the_first_draft(station) -> None:
    store, old, new, _active, _colour = station
    kwargs = {
        "store": store,
        "registry": _Registry([old, new]),
        "product": "Cable1",
        "area": "A",
        "deployed_weight_sha256": new.weight_sha256,
    }

    first = ensure_retrain_candidate(**kwargs)
    second = ensure_retrain_candidate(**kwargs)

    assert first.outcome is CandidateOutcome.CREATED
    assert second.outcome is CandidateOutcome.EXISTING
    assert second.release.release_id == first.release.release_id
    assert len(store.list_releases(product="Cable1", area="A")) == 2


def test_nothing_to_do_when_the_line_already_runs_the_weights(station) -> None:
    store, old, new, _active, _colour = station

    result = ensure_retrain_candidate(
        store=store,
        registry=_Registry([old, new]),
        product="Cable1",
        area="A",
        deployed_weight_sha256=old.weight_sha256,
    )

    assert result.outcome is CandidateOutcome.NOT_NEEDED
    assert result.release is None


def test_nothing_to_do_without_an_active_release(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    new = _model(models, "1.0.7")

    result = ensure_retrain_candidate(
        store=InspectionReleaseStore(tmp_path / "releases"),
        registry=_Registry([new]),
        product="Cable1",
        area="A",
        deployed_weight_sha256=new.weight_sha256,
    )

    assert result.outcome is CandidateOutcome.NOT_NEEDED


def test_missing_model_file_is_reported_not_guessed(station) -> None:
    store, old, new, _active, _colour = station
    new.weight_path.unlink()

    result = ensure_retrain_candidate(
        store=store,
        registry=_Registry([old, new]),
        product="Cable1",
        area="A",
        deployed_weight_sha256=new.weight_sha256,
    )

    assert result.outcome is CandidateOutcome.UNAVAILABLE
    assert "找不到" in result.reason
    assert len(store.list_releases(product="Cable1", area="A")) == 1


def test_a_record_without_a_hash_is_matched_by_hashing_its_file(station, tmp_path: Path) -> None:
    store, old, _new, _active, _colour = station
    unhashed = _model(tmp_path / "models", "1.0.8", record_hash=False)

    result = ensure_retrain_candidate(
        store=store,
        registry=_Registry([old, unhashed]),
        product="Cable1",
        area="A",
        deployed_weight_sha256=_sha(unhashed.weight_path),
    )

    assert result.outcome is CandidateOutcome.CREATED
    assert next(c for c in result.release.components if c.kind == "yolo").version == "1.0.8"


def test_empty_manifest_hash_is_unavailable(station) -> None:
    store, old, new, _active, _colour = station

    result = ensure_retrain_candidate(
        store=store,
        registry=_Registry([old, new]),
        product="Cable1",
        area="A",
        deployed_weight_sha256="",
    )

    assert result.outcome is CandidateOutcome.UNAVAILABLE


# --- 2.5.0: a candidate says which rules it would change on the line --------

def _write_snapshot(record: ModelVersionRecord, rules: dict) -> None:
    import yaml

    record.config_snapshot_path.write_text(
        yaml.safe_dump({"weights": record.weight_path.as_posix(), **rules}, sort_keys=False),
        encoding="utf-8",
    )


def _ensure(store, old, new, production_rules):
    return ensure_retrain_candidate(
        store=store,
        registry=_Registry([old, new]),
        product="Cable1",
        area="A",
        deployed_weight_sha256=new.weight_sha256,
        batch_label="Cable1_A_v0.0.3",
        production_rules=production_rules,
    )


def test_candidate_lists_rules_that_differ_from_the_line(station) -> None:
    store, old, new, _active, _colour = station
    _write_snapshot(new, {"conf_thres": 0.4, "position_config": {"Cable1": {"A": {"enabled": True}}}})
    production = {
        "weights": "models/Cable1/A/yolo/weights/Cable1_A_v1.0.6.onnx",
        "conf_thres": 0.45,
        "position_config": {"Cable1": {"A": {"enabled": False}}},
    }

    result = _ensure(store, old, new, production)

    assert result.outcome is CandidateOutcome.CREATED
    assert result.rules_drift == ("conf_thres", "position_config.Cable1.A.enabled")
    assert "⚠" in result.release.reason
    assert "conf_thres" in result.release.reason


def test_candidate_matching_the_line_has_no_warning(station) -> None:
    store, old, new, _active, _colour = station
    _write_snapshot(new, {"conf_thres": 0.4})

    result = _ensure(store, old, new, {"weights": "other.onnx", "conf_thres": 0.4})

    assert result.outcome is CandidateOutcome.CREATED
    assert result.rules_drift == ()
    assert "⚠" not in result.release.reason


def test_existing_candidate_reports_drift_again(station) -> None:
    store, old, new, _active, _colour = station
    _write_snapshot(new, {"conf_thres": 0.4})
    production = {"conf_thres": 0.45}

    first = _ensure(store, old, new, production)
    second = _ensure(store, old, new, production)

    assert second.outcome is CandidateOutcome.EXISTING
    assert second.release.release_id == first.release.release_id
    assert second.rules_drift == ("conf_thres",)
