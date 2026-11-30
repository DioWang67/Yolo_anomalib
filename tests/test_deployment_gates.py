"""Deploy gates are read from the manifest, and gaps are reported as gaps."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.services.deployment_gates import read_deployment_manifest, summarize_deployment_gates


def _gates(manifest: dict) -> dict:
    return {gate.key: gate for gate in summarize_deployment_gates(manifest)}


def test_a_full_manifest_yields_six_gates_in_pipeline_order() -> None:
    manifest = {
        "evaluation_gate_passed": True,
        "evaluation_metrics": {"precision": 0.97, "recall": 0.95, "map50": 0.93, "map50_95": 0.71, "extra": 1},
        "position_gate_required": True,
        "position_gate_passed": True,
        "position_metrics": {"ng_recall": 1.0, "ok_false_reject_rate": 0.01},
        "position_baseline_metrics": {"ng_recall": 0.98, "ok_false_reject_rate": 0.02},
        "training_weight_sha256": "a" * 64,
        "runtime_pair_verified": True,
        "runtime_pair_verification": {"max_abs_error": 0.0004},
        "model_acceptance_gate_passed": True,
        "model_acceptance_metrics": {"fn": 0, "fp": 9},
        "model_acceptance_baseline_metrics": {"fn": 0, "fp": 12},
        "color_model_sha256": "b" * 64,
        "color_model_file": "C:/models/Cable1/A/yolo/color/stats.json",
    }

    gates = summarize_deployment_gates(manifest)

    assert [gate.key for gate in gates] == [
        "evaluation",
        "position",
        "runtime_provenance",
        "runtime_match",
        "acceptance",
        "color_model",
    ]
    by_key = _gates(manifest)
    assert all(gate.passed is True for gate in gates)
    assert by_key["evaluation"].candidate == (
        ("precision", 0.97),
        ("recall", 0.95),
        ("map50", 0.93),
        ("map50_95", 0.71),
    )
    # The current model's evaluation metrics are never copied into the manifest.
    assert by_key["evaluation"].current == ()
    assert by_key["acceptance"].current == (("fn", 0.0), ("fp", 12.0))
    assert by_key["acceptance"].candidate == (("fn", 0.0), ("fp", 9.0))
    assert by_key["runtime_match"].candidate == (("max_abs_error", 0.0004),)
    assert by_key["color_model"].detail == "stats.json"


def test_unrecorded_and_not_required_gates_are_not_shown_as_passed() -> None:
    by_key = _gates({"position_gate_required": False, "position_gate_passed": True, "evaluation_gate_passed": "yes"})

    assert by_key["position"].passed is None
    assert by_key["position"].detail == "not_required"
    assert by_key["evaluation"].passed is None
    assert by_key["acceptance"].passed is None
    # A manifest that never mentions the position gate did not record it.
    assert _gates({})["position"].detail == ""
    assert by_key["color_model"].passed is None


def test_non_numeric_and_non_finite_metrics_are_dropped() -> None:
    by_key = _gates({"model_acceptance_metrics": {"fn": True, "fp": float("nan")}, "evaluation_metrics": "bad"})

    assert by_key["acceptance"].candidate == ()
    assert by_key["evaluation"].candidate == ()


def test_manifest_reader_distinguishes_missing_from_corrupt(tmp_path: Path) -> None:
    assert read_deployment_manifest(tmp_path, "Cable1", "A") is None

    path = tmp_path / "Cable1" / "A" / "yolo" / "deployment_manifest.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("- not\n- a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_deployment_manifest(tmp_path, "Cable1", "A")

    path.write_text("deployed_version: 1.0.7\n", encoding="utf-8")
    assert read_deployment_manifest(tmp_path, "Cable1", "A") == {"deployed_version": "1.0.7"}
