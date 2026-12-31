"""Leaving a page must not stop the training that was started from it.

The pages used to read the training output. Opening the progress page again,
switching the language or closing the window took the reader away, and training
stopped at its next line (2026-12-31).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.gui.main_window  # noqa: F401 - onnxruntime before Qt, as the program loads them
from _fake_training import LINES, FakeTraining, printed_lines
from app.gui.model_update_status_dialog import ModelUpdateStatusDialog
from app.gui.new_model_page import NewModelPage, NewModelSources
from app.gui.review_cases_dialog import ReviewCasesDialog
from app.gui.training_workspace_page import TrainingWorkspacePage

pytestmark = pytest.mark.gui


@pytest.fixture()
def training(tmp_path: Path):
    fake = FakeTraining(tmp_path / "training")
    yield fake
    fake.stop()


@pytest.fixture()
def job_dir(training: FakeTraining) -> Path:
    """A failed job, which the progress page offers to run again."""
    folder = training.root / "data" / ".operator_handoff" / "jobs" / "job-1"
    folder.mkdir(parents=True)
    created = "2026-12-31T09:00:00+08:00"
    (folder / "handoff.json").write_text(
        json.dumps({"job_id": "job-1", "created_at": created, "targets": [{"product": "Cable1", "area": "A"}]}),
        encoding="utf-8",
    )
    (folder / "status.json").write_text(
        json.dumps({"job_id": "job-1", "state": "failed", "updated_at": created, "pending_count": 0}),
        encoding="utf-8",
    )
    return folder


def _assert_kept_to_the_end(training: FakeTraining, job_dir: Path, qtbot) -> None:
    """All of it, and how it ended, although the page that started it is gone."""
    log = job_dir / "worker.log"
    assert training.outcome() == "finished"
    qtbot.waitUntil(lambda: "[worker exited with code 0]" in log.read_text(encoding="utf-8"), timeout=5000)
    assert printed_lines(log) == LINES


def _resume(view: ModelUpdateStatusDialog, training: FakeTraining, qtbot) -> None:
    qtbot.waitUntil(lambda: bool(view.jobs) and view.resume_button.isEnabled(), timeout=5000)
    view.resume_button.click()
    qtbot.waitUntil((training.root / "pid").exists, timeout=10_000)


@pytest.mark.parametrize(
    "leave",
    [
        pytest.param(lambda page: page.show_for_target("Cable1", "A"), id="opened-again"),
        pytest.param(lambda page: page.set_language("en"), id="other-language"),
    ],
)
def test_training_finishes_when_the_progress_page_is_rebuilt(training, job_dir, qtbot, leave) -> None:
    page = TrainingWorkspacePage(data_root=training.root / "data", language="zh_TW")
    qtbot.addWidget(page)
    page.show_for_target("Cable1", "A")
    _resume(page._status_view, training, qtbot)

    leave(page)
    training.release()

    _assert_kept_to_the_end(training, job_dir, qtbot)


def test_training_finishes_when_the_progress_window_is_closed(training, job_dir, qtbot) -> None:
    dialog = ModelUpdateStatusDialog(data_root=training.root / "data", language="zh_TW")
    qtbot.addWidget(dialog)
    _resume(dialog, training, qtbot)

    dialog.accept()
    training.release()

    _assert_kept_to_the_end(training, job_dir, qtbot)


def _submit_from_review(training, job_dir, tmp_path, qtbot):
    dialog = ReviewCasesDialog(
        result_root=tmp_path / "Result", manifest_path=tmp_path / "review.csv",
        training_data_dir=training.root / "data", language="zh_TW", embedded=True,
    )
    qtbot.addWidget(dialog)
    assert dialog._start_training_center(job_dir / "handoff.json", job_dir / "status.json") is True
    status = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "queued"
    assert status["training_process_id"] > 0
    return dialog


def _start_new_model(training, job_dir, tmp_path, qtbot):
    page = NewModelPage(language="zh")
    page.set_sources(NewModelSources.for_station(
        training_root=training.root, training_data=training.root / "data", models_dir=tmp_path / "models",
        station_data=tmp_path / "station", project_root=tmp_path, list_scopes=lambda: [],
        is_inspection_running=lambda: False, is_authorized=lambda: True,
    ))
    qtbot.addWidget(page)
    page._start_worker(job_dir / "handoff.json")
    return page


@pytest.mark.parametrize("start", [_submit_from_review, _start_new_model])
def test_every_way_of_starting_keeps_the_output_with_the_job(training, job_dir, tmp_path, qtbot, start) -> None:
    training.release()
    widget = start(training, job_dir, tmp_path, qtbot)

    _assert_kept_to_the_end(training, job_dir, qtbot)
    del widget
