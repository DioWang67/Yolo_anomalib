"""The deployment gate judges a retrained model with the colour the line runs.

The release store is the real one. Only the inference over the snapshot is
replaced, by a function that keeps what the gate would have run.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from _line_release_helpers import (
    LINE_REVISIONS,
    activate_color_revision,
    activate_release,
)

import app.acceptance.headless as headless
from app.acceptance.color_revision_contract import main as verify_report_main
from core.services.color_revision_contract import capture_candidate_color_revision_contract
from core.services.inspection_release_store import sha256_file

COLOR_OFF = "enable_color_check: false\n"
LINE_VERSION = "inspection-v1.0.10"


@pytest.fixture
def gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run the gate for a retrained model; ``ran`` is empty when it never got to inference."""
    ran: dict[str, object] = {}

    def run_candidate_acceptance(**kwargs):
        ran.update(kwargs)
        return SimpleNamespace(passed=True, report_path=tmp_path / "report.json", failures=())

    monkeypatch.setattr(headless, "run_candidate_acceptance", run_candidate_acceptance)
    (tmp_path / "config.yaml").write_text("weights: unused.onnx\n", encoding="utf-8")
    folder_color = tmp_path / "color_stats.json"
    folder_color.write_text('{"made_for": "model folder"}', encoding="utf-8")
    weight = tmp_path / "candidate.onnx"
    weight.write_bytes(b"retrained")

    def run(*, checks_color: bool = True, follow_line: bool = True) -> int:
        ran.clear()
        config = tmp_path / "candidate.yaml"
        config.write_text(
            f"weights: {weight.as_posix()}\n"
            f"enable_color_check: {str(checks_color).lower()}\n"
            "color_checker_type: stats\n"
            f"color_model_path: {folder_color.as_posix()}\n",
            encoding="utf-8",
        )
        options = {
            "--project-root": tmp_path,
            "--models-root": tmp_path / "candidate_models",
            "--global-config": tmp_path / "config.yaml",
            "--color-revisions-root": tmp_path / ".color_revisions",
            "--dataset-root": tmp_path / "dataset",
            "--snapshot-manifest": tmp_path / "snapshot.csv",
            "--report": tmp_path / "report.json",
            "--product": "Cable1",
            "--area": "A",
            "--candidate-weight": weight,
            "--candidate-config": config,
            "--color-model": folder_color,
            "--min-confirmed": 1,
            "--max-false-positives": 0,
            "--max-false-negatives": 0,
        }
        if follow_line:
            options["--inspection-releases-root"] = tmp_path / ".inspection_releases"
        return headless.main([str(part) for option in options.items() for part in option])

    return SimpleNamespace(run=run, ran=ran, folder_color=folder_color)


def _line_baseline(root: Path) -> Path:
    return root / ".color_profiles" / f"line-{LINE_VERSION}" / "color_model.json"


def test_gate_uses_the_baseline_the_line_runs(gate, tmp_path: Path, capsys) -> None:
    release = activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)

    assert gate.run() == 0

    bundle = gate.ran["artifact_bundle"]
    line_sha256 = sha256_file(_line_baseline(tmp_path))
    assert bundle.color_model.sha256 == line_sha256
    assert bundle.color_model.sha256 != sha256_file(gate.folder_color)
    assert bundle.color_model_mode == "override"
    assert gate.ran["line_release"] == {
        "releases_root": str(tmp_path / ".inspection_releases"),
        "release_id": release.release_id,
        "version": LINE_VERSION,
        "color": f"{LINE_VERSION} / stats-1color-line",
        "color_model_sha256": line_sha256,
    }
    assert f"[acceptance] 顏色基準：{LINE_VERSION} / stats-1color-line" in capsys.readouterr().out


def test_gate_uses_the_revisions_the_release_pins(gate, tmp_path: Path) -> None:
    """The line ignores a revision activated after its release was built."""
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)
    later = activate_color_revision(tmp_path)

    assert gate.run() == 0

    pinned = dict(gate.ran["artifact_bundle"].color_revision_overrides)
    assert pinned == LINE_REVISIONS
    assert later not in pinned.values()


@pytest.mark.parametrize("checks_color", (True, False))
def test_gate_is_unchanged_for_a_product_without_a_release(gate, tmp_path: Path, checks_color: bool) -> None:
    revision = activate_color_revision(tmp_path)

    assert gate.run(checks_color=checks_color, follow_line=False) == 0
    before = gate.ran["artifact_bundle"]
    assert gate.ran["line_release"] is None

    assert gate.run(checks_color=checks_color) == 0
    assert gate.ran["artifact_bundle"] == before
    assert before.color_model.sha256 == sha256_file(gate.folder_color)
    assert list(dict(before.color_revision_overrides).values()) == [revision]
    assert gate.ran["line_release"]["release_id"] == ""
    assert gate.ran["line_release"]["color_model_sha256"] is None


def test_gate_skips_colour_when_the_line_does(gate, tmp_path: Path) -> None:
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION, settings=COLOR_OFF)
    activate_color_revision(tmp_path)

    assert gate.run(checks_color=False) == 0

    bundle = gate.ran["artifact_bundle"]
    assert bundle.color_model is None
    assert bundle.color_model_mode == "disabled"
    assert bundle.color_revision_overrides == ()
    assert gate.ran["line_release"]["color_model_sha256"] == ""


def test_gate_follows_a_release_that_leaves_colour_to_the_model_folder(gate, tmp_path: Path) -> None:
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION, with_color=False)
    activate_color_revision(tmp_path)

    assert gate.run() == 0

    bundle = gate.ran["artifact_bundle"]
    assert bundle.color_model.sha256 == sha256_file(gate.folder_color)
    assert bundle.color_revision_overrides == ()
    assert gate.ran["line_release"]["color_model_sha256"] is None


def test_gate_keeps_the_revisions_of_a_release_without_its_own_baseline(gate, tmp_path: Path) -> None:
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION, with_baseline=False)
    activate_color_revision(tmp_path)

    assert gate.run() == 0

    bundle = gate.ran["artifact_bundle"]
    assert bundle.color_model.sha256 == sha256_file(gate.folder_color)
    assert dict(bundle.color_revision_overrides) == LINE_REVISIONS


@pytest.mark.parametrize("damaged", ("baseline", "release.json"))
def test_gate_stops_on_a_release_it_cannot_verify(gate, tmp_path: Path, capsys, damaged: str) -> None:
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)
    path = _line_baseline(tmp_path)
    if damaged == "release.json":
        (path,) = (tmp_path / ".inspection_releases" / "releases").glob("*/*/release.json")
    path.write_text("{}", encoding="utf-8")

    assert gate.run() == 2

    assert not gate.ran
    assert "[acceptance] BLOCKED" in capsys.readouterr().err


@pytest.mark.parametrize("line_checks", (True, False))
def test_gate_stops_when_the_line_switched_colour_after_submission(
    gate, tmp_path: Path, capsys, line_checks: bool
) -> None:
    """The job carries the rules of its submission; the release is today's."""
    settings = f"enable_color_check: {str(line_checks).lower()}\n"
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION, settings=settings)

    assert gate.run(checks_color=not line_checks) == 2

    assert not gate.ran
    assert "重新送出" in capsys.readouterr().err


@pytest.fixture
def verify(tmp_path: Path):
    """Write a report judged with ``line_release`` and run the check deployment repeats."""

    def run(line_release: object) -> int:
        config = tmp_path / "candidate.yaml"
        config.write_text("weights: candidate.onnx\nenable_color_check: false\n", encoding="utf-8")
        report = {
            "target": {"product": "Cable1", "area": "A", "inference_type": "yolo"},
            "color_revisions": capture_candidate_color_revision_contract(
                revisions_root=tmp_path / ".color_revisions",
                candidate_config_path=config,
                color_model_present=False,
                product="Cable1",
                area="A",
                inference_type="yolo",
            ),
        }
        if line_release != "absent":
            report["line_release"] = line_release
        path = tmp_path / "report.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        return verify_report_main(["--revisions-root", str(tmp_path / ".color_revisions"), "--report", str(path)])

    return run


def _judged_with(root: Path, release_id: str) -> dict[str, str]:
    return {"releases_root": str(root / ".inspection_releases"), "release_id": release_id, "version": LINE_VERSION}


def test_deploy_check_accepts_the_release_the_gate_used(verify, tmp_path: Path) -> None:
    release = activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)
    assert verify(_judged_with(tmp_path, release.release_id)) == 0


def test_deploy_check_stops_when_the_line_changed_release(verify, tmp_path: Path, capsys) -> None:
    release = activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)
    activate_release(tmp_path, "1.0.7", display_version="inspection-v1.0.11")

    assert verify(_judged_with(tmp_path, release.release_id)) == 2
    error = capsys.readouterr().err
    assert LINE_VERSION in error
    assert "inspection-v1.0.11" in error


def test_deploy_check_stops_when_a_first_release_appeared(verify, tmp_path: Path) -> None:
    assert verify(_judged_with(tmp_path, "")) == 0
    activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)
    assert verify(_judged_with(tmp_path, "")) == 2


def test_deploy_check_stops_on_a_damaged_release(verify, tmp_path: Path) -> None:
    release = activate_release(tmp_path, "1.0.6", display_version=LINE_VERSION)
    _line_baseline(tmp_path).write_text("{}", encoding="utf-8")
    assert verify(_judged_with(tmp_path, release.release_id)) == 2


def test_deploy_check_reads_reports_without_a_line_release(verify) -> None:
    assert verify("absent") == 0
    assert verify(None) == 0


@pytest.mark.parametrize("malformed", ([], {}, {"releases_root": ""}, {"release_id": ""}))
def test_deploy_check_stops_on_a_malformed_line_release(verify, malformed: object) -> None:
    assert verify(malformed) == 2
