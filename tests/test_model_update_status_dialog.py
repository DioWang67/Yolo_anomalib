from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

import pytest
from PyQt5.QtWidgets import QDialog, QMessageBox

from app.gui.model_update_status_dialog import (
    ModelUpdateStatusDialog,
    load_model_update_jobs,
    workflow_step_index,
)
from core.services.deployment_liveness import (
    DeploymentLiveness,
    DeploymentLivenessReport,
    ModelIdentity,
    UnknownCause,
)
from tools.retraining_workspaces import create_retraining_workspace


class _StubProcess:
    """Stand-in for the worker handle the launcher returns."""

    pid = 9876
    stdout = None

    def wait(self) -> int:
        return 0


class _StubOutputReader:
    """Swallow the pipe-draining thread; these tests assert the launch only."""

    def __init__(self, process) -> None:
        self.process = process

    class _Signal:
        def connect(self, _slot) -> None:
            return None

    line_ready = _Signal()
    finished_with_code = _Signal()

    def start(self) -> None:
        return None

    def isRunning(self) -> bool:
        return False

    def requestInterruption(self) -> None:
        return None


def _record_launch(sink: list[tuple[Path, Path]]):
    """Return a ``launch_retraining_worker`` double that records its target."""

    def _launch(*, training_root, handoff_path):
        sink.append((Path(training_root), Path(handoff_path)))
        return _StubProcess()

    return _launch


def _write_job(
    data_root: Path,
    job_id: str,
    *,
    state: str,
    product: str = "Cable1",
    area: str = "A",
    batch_version: str = "",
    training_options: dict[str, int | str] | None = None,
    status_values: dict[str, object] | None = None,
) -> None:
    job_dir = data_root / ".operator_handoff" / "jobs" / job_id
    job_dir.mkdir(parents=True)
    (job_dir / "handoff.json").write_text(
        json.dumps(
            {
                "job_id": job_id,
                "batch_version": batch_version,
                "created_at": "2026-07-15T10:00:00+08:00",
                "targets": [{"product": product, "area": area}],
                "training_options": training_options or {},
            }
        ),
        encoding="utf-8",
    )
    status = {
        "job_id": job_id,
        "state": state,
        "updated_at": "2026-07-15T10:05:00+08:00",
        "progress": 35,
        "ready_count": 20,
        "pending_count": 0,
        "message": "模型訓練中",
    }
    status.update(status_values or {})
    (job_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")


def test_load_model_update_jobs_keeps_corrupt_status_visible(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-good",
        state="training",
        training_options={
            "epochs": 80,
            "augmentations_per_image": 7,
            "batch": 4,
            "imgsz": 960,
            "position_training_mode": "calibrate_validate",
            "position_activation": "enable_after_gate",
        },
    )
    bad_dir = data_root / ".operator_handoff" / "jobs" / "job-bad"
    bad_dir.mkdir(parents=True)
    (bad_dir / "handoff.json").write_text(json.dumps({"job_id": "job-bad", "targets": []}), encoding="utf-8")
    (bad_dir / "status.json").write_text("not-json", encoding="utf-8")

    jobs = load_model_update_jobs(data_root)

    assert {job.job_id for job in jobs} == {"job-good", "job-bad"}
    good_job = next(job for job in jobs if job.job_id == "job-good")
    assert good_job.state == "training"
    assert (
        good_job.epochs,
        good_job.augmentations_per_image,
        good_job.batch,
        good_job.imgsz,
    ) == (80, 7, 4, 960)
    assert good_job.position_training_mode == "calibrate_validate"
    assert good_job.position_activation == "enable_after_gate"
    assert next(job for job in jobs if job.job_id == "job-bad").state == "invalid"


def test_draft_retraining_folder_is_not_shown_as_failed_training_job(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    create_retraining_workspace(
        data_root,
        product="Cable1",
        area="A",
        batch_version="Cable1_A_v0.0.1",
    )

    assert load_model_update_jobs(data_root) == []


def test_status_dialog_filters_by_state(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-training",
        state="training",
        batch_version="Cable1_A_v0.0.1",
    )
    _write_job(data_root, "job-done", state="deployed")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    dialog.state_filter.setCurrentIndex(dialog.state_filter.findData("training"))

    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 1).text() == "Cable1_A_v0.0.1"
    assert dialog.table.item(0, 10).text() == "job-training"
    assert "補訓批次：Cable1_A_v0.0.1" in dialog.details_label.text()


def test_operator_workflow_uses_the_same_five_step_contract() -> None:
    assert workflow_step_index("waiting_annotation") == 1
    assert workflow_step_index("training") == 2
    assert workflow_step_index("evaluating") == 3
    assert workflow_step_index("deploying") == 4
    assert workflow_step_index("deployed") == 4


def test_failed_job_keeps_the_step_of_its_last_task() -> None:
    assert workflow_step_index("failed", "yolo_evaluation") == 3
    assert workflow_step_index("failed", "deploy") == 4


def test_waiting_job_exposes_resume_when_previous_window_is_gone(
    tmp_path: Path,
    qtbot,
) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-waiting",
        state="waiting_annotation",
        status_values={"pending_count": 1},
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.resume_button.isEnabled() is True
    assert dialog.resume_button.text() == "開啟／繼續補標"


def test_embedded_progress_keeps_annotation_action_visible(
    tmp_path: Path,
    qtbot,
) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-waiting",
        state="waiting_annotation",
        status_values={"pending_count": 1},
    )
    dialog = ModelUpdateStatusDialog(
        data_root=data_root,
        language="zh_TW",
        embedded=True,
    )
    qtbot.addWidget(dialog)
    dialog.resize(1100, 500)
    dialog.show()

    assert dialog.minimumHeight() < 520
    assert dialog.resume_button.isVisibleTo(dialog)


def test_completed_job_cannot_be_resumed(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-done", state="deployed")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.resume_button.isEnabled() is False


def test_failed_job_can_be_retried_after_correction(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-failed", state="failed")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.resume_button.isEnabled() is True
    assert dialog.resume_button.text() == "修正後重新嘗試"


def test_cancelled_job_can_resume_from_checkpoint(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-cancelled",
        state="cancelled",
        status_values={"current_task": "yolo_train", "message": "模型更新已停止"},
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.resume_button.isEnabled() is True
    assert dialog.resume_button.text() == "從中斷處繼續補訓"


def test_data_shortage_offers_collecting_more_instead_of_a_dead_end(
    tmp_path: Path, qtbot
) -> None:
    """A shortage cannot be resumed, so the button must point somewhere real."""
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-thin",
        state="waiting_feedback",
        status_values={"message": "補標資料已安全保存，但目前樣本數不足"},
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.resume_button.isEnabled() is True
    assert dialog.resume_button.text() == "回到複核畫面繼續收集"
    assert "繼續累積案例" in dialog.resume_button.toolTip()
    # The record stays clearable so the operator can tidy the list afterwards.
    assert dialog.clear_record_button.isEnabled() is True


def test_collect_more_button_closes_the_progress_view(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-thin", state="waiting_feedback")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)
    finished: list[int] = []
    dialog.finished.connect(finished.append)

    dialog.resume_button.click()

    assert finished == [QDialog.Accepted]


def test_dead_training_process_is_projected_as_retryable_failure(
    tmp_path: Path, qtbot, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-interrupted", state="training")
    status_path = (
        data_root
        / ".operator_handoff"
        / "jobs"
        / "job-interrupted"
        / "status.json"
    )
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(
        {
            "training_process_id": 4321,
            "training_process_host": "test-host",
            "current_task": "yolo_train",
        }
    )
    status_path.write_text(json.dumps(status), encoding="utf-8")
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.is_process_active",
        lambda _pid, _host: False,
    )

    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.jobs[0].state == "failed"
    assert dialog.jobs[0].message == "補訓程序已中斷，可從此工作重新嘗試"
    assert dialog.resume_button.isEnabled() is True


def test_retry_starts_retraining_in_background(tmp_path: Path, qtbot, monkeypatch) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-failed", state="failed")
    launcher = tmp_path / "open_operator_training.bat"
    launcher.write_text("@echo off\n", encoding="utf-8")
    launches = []

    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.launch_retraining_worker",
        _record_launch(launches),
    )
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.WorkerOutputReader",
        _StubOutputReader,
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    dialog._resume_selected_job()

    job = dialog.jobs[0]
    assert launches == [(tmp_path, job.handoff_path)]
    assert "背景" in dialog.details_label.text()


def test_waiting_annotation_hides_orchestrator_and_opens_annotation_tool(
    tmp_path: Path,
    qtbot,
    monkeypatch,
) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-waiting",
        state="waiting_annotation",
        status_values={"pending_count": 1},
    )
    launcher = tmp_path / "open_operator_training.bat"
    launcher.write_text("@echo off\n", encoding="utf-8")
    launches = []

    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.launch_retraining_worker",
        _record_launch(launches),
    )
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.WorkerOutputReader",
        _StubOutputReader,
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    dialog._resume_selected_job()

    job = dialog.jobs[0]
    assert launches == [(tmp_path, job.handoff_path)]
    assert "Ctrl+S" in dialog.details_label.text()


def test_confirmation_feedback_waits_without_counting_as_active(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-feedback", state="waiting_feedback")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.table.item(0, 0).text() == "累積改善案例"
    assert "進行中 0 筆" in dialog.summary_label.text()
    assert "累積案例 1 筆" in dialog.summary_label.text()


def test_completed_job_record_can_be_cleared_without_deleting_job_data(
    tmp_path: Path, qtbot, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-done", state="deployed")
    job_dir = data_root / ".operator_handoff" / "jobs" / "job-done"
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.QMessageBox.question",
        lambda *_args, **_kwargs: QMessageBox.Yes,
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.clear_record_button.isEnabled() is True
    dialog._clear_selected_record()

    assert dialog.table.rowCount() == 0
    assert job_dir.is_dir()


def test_active_job_record_cannot_be_cleared(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-training", state="training")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.clear_record_button.isEnabled() is False


def test_expired_heartbeat_is_visible_but_not_retryable(
    tmp_path: Path, qtbot, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-unresponsive",
        state="training",
        status_values={
            "training_process_id": 4321,
            "training_process_host": "test-host",
            "heartbeat_at": "2026-07-22T00:00:00+00:00",
            "heartbeat_timeout_seconds": 45,
            "current_task": "yolo_train",
        },
    )
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.is_process_active",
        lambda _pid, _host: True,
    )

    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.jobs[0].state == "unresponsive"
    assert dialog.resume_button.isEnabled() is False
    assert dialog.cancel_button.isEnabled() is True
    assert workflow_step_index("unresponsive", "yolo_train") == 2


def test_safe_stop_button_writes_control_request_without_changing_status(
    tmp_path: Path, qtbot, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-training", state="training")
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.QMessageBox.question",
        lambda *_args, **_kwargs: QMessageBox.Yes,
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    dialog._cancel_selected_job()

    job_dir = data_root / ".operator_handoff" / "jobs" / "job-training"
    control = json.loads((job_dir / "control.json").read_text(encoding="utf-8"))
    status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    assert control["action"] == "cancel"
    assert control["job_id"] == "job-training"
    assert status["state"] == "training"
    assert dialog.cancel_button.isEnabled() is False


def test_auto_refresh_preserves_selected_job(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-1", state="training")
    _write_job(data_root, "job-2", state="training")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)
    dialog.table.selectRow(1)
    selected_job_id = dialog._selected_job().job_id

    dialog.refresh_jobs()

    assert dialog._selected_job().job_id == selected_job_id


def test_large_job_history_refresh_stays_bounded(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    for index in range(500):
        _write_job(data_root, f"job-{index:04d}", state="deployed")

    load_started = time.perf_counter()
    jobs = load_model_update_jobs(data_root)
    load_seconds = time.perf_counter() - load_started

    ui_started = time.perf_counter()
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)
    for _iteration in range(3):
        dialog.refresh_jobs()
    ui_seconds = time.perf_counter() - ui_started

    assert len(jobs) == 500
    assert dialog.table.rowCount() == 100
    assert dialog.load_more_button.isHidden() is False
    dialog.load_more_button.click()
    assert dialog.table.rowCount() == 200
    assert load_seconds < 5.0
    assert ui_seconds < 10.0


def test_background_history_refresh_does_not_block_dialog_creation(
    tmp_path: Path, qtbot, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-background", state="training")
    from app.gui import model_update_status_dialog as status_module

    original_load = status_module.load_model_update_jobs

    def slow_load(root):
        time.sleep(0.4)
        return original_load(root)

    monkeypatch.setattr(status_module, "load_model_update_jobs", slow_load)
    started = time.perf_counter()
    dialog = ModelUpdateStatusDialog(
        data_root=data_root,
        language="zh_TW",
        background_refresh=True,
    )
    qtbot.addWidget(dialog)
    creation_seconds = time.perf_counter() - started

    assert creation_seconds < 0.2
    assert dialog.jobs == []
    qtbot.waitUntil(lambda: len(dialog.jobs) == 1, timeout=3000)


class _LivenessReader:
    """Return one fixed report and record which targets were asked about."""

    def __init__(self, report: DeploymentLivenessReport) -> None:
        self.report = report
        self.calls: list[tuple[str, str]] = []

    def read(self, product: str, area: str) -> DeploymentLivenessReport:
        self.calls.append((product, area))
        return self.report


_AWAITING = DeploymentLivenessReport(
    DeploymentLiveness.AWAITING_RELEASE,
    deployed=ModelIdentity("1.0.7", "1" * 64),
    pinned=ModelIdentity("1.0.6", "2" * 64),
    release_display_version="inspection-v1.0.10",
)


def _select_job(dialog: ModelUpdateStatusDialog, job_id: str) -> None:
    for row in range(dialog.table.rowCount()):
        if dialog.table.item(row, 10).text() == job_id:
            dialog.table.selectRow(row)
            return
    raise AssertionError(f"job {job_id} is not listed")


def test_deployed_job_masked_by_active_release_says_not_live(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-done", state="deployed", status_values={"progress": 100})
    reader = _LivenessReader(_AWAITING)
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW", liveness_reader=reader)
    qtbot.addWidget(dialog)

    assert dialog.workflow_state_label.text() == "已部署，尚未上線"
    assert dialog.table.item(0, 0).text() == "已部署，尚未上線"
    assert not dialog.liveness_label.isHidden()
    notice = dialog.liveness_label.text()
    assert "產線仍使用發版 inspection-v1.0.10（yolo v1.0.6）" in notice
    assert "v1.0.7" in notice
    assert "工程控制台 → 版本與上線" in notice
    assert reader.calls[-1] == ("Cable1", "A")


def test_live_deploy_is_confirmed_in_english(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-done", state="deployed")
    live = DeploymentLivenessReport(
        DeploymentLiveness.LIVE,
        deployed=ModelIdentity("1.0.7", "1" * 64),
        pinned=ModelIdentity("1.0.7", "1" * 64),
        release_display_version="inspection-v1.0.11",
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="en", liveness_reader=_LivenessReader(live))
    qtbot.addWidget(dialog)

    assert dialog.workflow_state_label.text() == "Deployed and live"
    assert dialog.liveness_label.text() == "The line is running yolo v1.0.7 (release inspection-v1.0.11)."


def test_unknown_liveness_keeps_the_deployed_label_and_explains(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-done", state="deployed")
    unknown = DeploymentLivenessReport(
        DeploymentLiveness.UNKNOWN, unknown_cause=UnknownCause.RELEASE_UNREADABLE
    )
    dialog = ModelUpdateStatusDialog(
        data_root=data_root, language="zh_TW", liveness_reader=_LivenessReader(unknown)
    )
    qtbot.addWidget(dialog)

    assert dialog.workflow_state_label.text() == "部署完成"
    assert "無法確認" in dialog.liveness_label.text()
    assert "啟用中的發版無法通過驗證" in dialog.liveness_label.text()


def test_only_the_newest_deploy_for_a_target_speaks_for_the_line(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-old", state="deployed", status_values={"updated_at": "2026-07-15T10:05:00+08:00"})
    _write_job(data_root, "job-new", state="deployed", status_values={"updated_at": "2026-11-25T11:03:00+08:00"})
    reader = _LivenessReader(_AWAITING)
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW", liveness_reader=reader)
    qtbot.addWidget(dialog)

    table_states = {
        dialog.table.item(row, 10).text(): dialog.table.item(row, 0).text()
        for row in range(dialog.table.rowCount())
    }
    assert table_states == {"job-old": "部署完成", "job-new": "已部署，尚未上線"}

    _select_job(dialog, "job-old")
    assert dialog.liveness_label.isHidden()
    assert dialog.workflow_state_label.text() == "部署完成"

    _select_job(dialog, "job-new")
    assert not dialog.liveness_label.isHidden()
    assert dialog.workflow_state_label.text() == "已部署，尚未上線"


def test_jobs_still_running_are_not_checked_for_liveness(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-training", state="training")
    reader = _LivenessReader(_AWAITING)
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW", liveness_reader=reader)
    qtbot.addWidget(dialog)

    assert dialog.liveness_label.isHidden()
    assert reader.calls == []


def test_without_a_reader_the_view_does_not_guess(tmp_path: Path, qtbot) -> None:
    data_root = tmp_path / "data"
    _write_job(data_root, "job-done", state="deployed")
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)

    assert dialog.workflow_state_label.text() == "部署完成"
    assert dialog.liveness_label.isHidden()


def test_recorded_deploy_weights_are_read_from_status(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-done",
        state="deployed",
        status_values={"deployed_version": "1.0.7", "deployed_weight_sha256": "A" * 64},
    )
    _write_job(data_root, "job-bad", state="deployed", status_values={"deployed_weight_sha256": "nope"})

    jobs = {job.job_id: job for job in load_model_update_jobs(data_root)}

    assert (jobs["job-done"].deployed_version, jobs["job-done"].deployed_weight_sha256) == ("1.0.7", "a" * 64)
    assert jobs["job-bad"].deployed_weight_sha256 == ""


def test_a_job_whose_weights_were_replaced_on_the_station_is_history(tmp_path: Path, qtbot) -> None:
    """Its own record beats the "newest job" guess: the station holds other weights."""
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-done",
        state="deployed",
        status_values={"deployed_version": "1.0.6", "deployed_weight_sha256": "9" * 64},
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW", liveness_reader=_LivenessReader(_AWAITING))
    qtbot.addWidget(dialog)

    assert dialog.liveness_label.isHidden()
    assert dialog.workflow_state_label.text() == "部署完成"


def test_an_older_job_that_still_owns_the_station_weights_speaks_for_the_line(tmp_path: Path, qtbot) -> None:
    """A newer deploy without weights on disk does not hide the one that is."""
    data_root = tmp_path / "data"
    _write_job(
        data_root,
        "job-owner",
        state="deployed",
        status_values={
            "updated_at": "2026-07-15T10:05:00+08:00",
            "deployed_version": "1.0.7",
            "deployed_weight_sha256": "1" * 64,
        },
    )
    _write_job(
        data_root,
        "job-later",
        state="deployed",
        status_values={
            "updated_at": "2026-11-25T11:03:00+08:00",
            "deployed_version": "1.0.8",
            "deployed_weight_sha256": "3" * 64,
        },
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW", liveness_reader=_LivenessReader(_AWAITING))
    qtbot.addWidget(dialog)

    table_states = {
        dialog.table.item(row, 10).text(): dialog.table.item(row, 0).text()
        for row in range(dialog.table.rowCount())
    }
    assert table_states == {"job-owner": "已部署，尚未上線", "job-later": "部署完成"}


def _worker_reports(data_root: Path, job_id: str, *, minute: int, **values) -> None:
    """The training side rewrites the job's status."""
    status = data_root / ".operator_handoff" / "jobs" / job_id / "status.json"
    payload = json.loads(status.read_text(encoding="utf-8"))
    payload.update({"updated_at": f"2026-07-15T10:{minute:02d}:00+08:00", **values})
    status.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture()
def paused_job(tmp_path, qtbot, monkeypatch):
    """The progress page on a job paused with two images left to label."""
    data_root = tmp_path / "data"
    _write_job(data_root, "job-paused", state="cancelled", status_values={"pending_count": 2})
    launches = []
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.launch_retraining_worker",
        _record_launch(launches),
    )
    monkeypatch.setattr(
        "app.gui.model_update_status_dialog.WorkerOutputReader", _StubOutputReader
    )
    dialog = ModelUpdateStatusDialog(data_root=data_root, language="zh_TW")
    qtbot.addWidget(dialog)
    return dialog, data_root, launches


def test_a_job_paused_again_can_be_resumed_again_from_the_same_page(paused_job) -> None:
    """The page stays open for hours, and labelling may take several sittings."""
    dialog, data_root, launches = paused_job
    dialog.resume_button.click()
    dialog.refresh_jobs()
    assert dialog.resume_button.isEnabled() is False, "the worker is still starting"

    _worker_reports(data_root, "job-paused", minute=20, state="cancelled")
    dialog.refresh_jobs()

    assert dialog.resume_button.isEnabled() is True
    dialog.resume_button.click()
    assert len(launches) == 2


def test_a_resumed_job_can_be_stopped_again_from_the_same_page(paused_job) -> None:
    dialog, data_root, _launches = paused_job
    dialog._cancel_requested_job_ids.add("job-paused")
    dialog.resume_button.click()

    _worker_reports(
        data_root,
        "job-paused",
        minute=20,
        state="waiting_annotation",
        training_process_id=os.getpid(),
        training_process_host=socket.gethostname(),
    )
    dialog.refresh_jobs()

    assert dialog.cancel_button.isEnabled() is True
    assert dialog.cancel_button.text() == "安全停止補訓"
