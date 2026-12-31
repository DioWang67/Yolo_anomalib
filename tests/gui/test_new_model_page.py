"""The 新模型 page: product and classes, images, labelling, training, result."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

import app.gui.new_model_page as page_module  # noqa: E402
from app.gui.model_update_status_dialog import load_model_update_jobs  # noqa: E402
from _fake_training import FakeTraining  # noqa: E402
from app.gui.new_model_page import NewModelPage, NewModelSources  # noqa: E402
from app.gui.training_launcher import LaunchedWorker, launch_retraining_worker  # noqa: E402
from core.services.new_model_job import MIN_LABELLED_IMAGES, station_calibration  # noqa: E402
from core.services.station_capture import (  # noqa: E402
    BrightnessTarget,
    CaptureResult,
    ExposureAdjustment,
)

CABLE1_CLASSES = ("Black", "Green", "Orange", "Red", "Yellow")


class FakeProcess:
    stdout = None  # nothing to drain: the test reports the close itself

    def poll(self):
        return None  # still running


@pytest.fixture
def sources(tmp_path):
    for name in ("data", "models", "station_data", "inference"):
        (tmp_path / name).mkdir()
    launched = {"labelimg": [], "training": []}
    built = NewModelSources(
        training_data=tmp_path / "data",
        models_dir=tmp_path / "models",
        station_data=tmp_path / "station_data",
        project_root=tmp_path / "inference",
        list_scopes=lambda: [("Cable1", "A"), ("LED", "B")],
        class_names_for=lambda product, area: CABLE1_CLASSES if product == "Cable1" else (),
        launch_labelimg=lambda request: launched["labelimg"].append(request) or FakeProcess(),
        launch_training=lambda handoff: launched["training"].append(handoff) or LaunchedWorker(FakeProcess(), Path(handoff).with_name("worker.log")),
    )
    built.launched = launched
    return built


@pytest.fixture
def page(qtbot, sources):
    widget = NewModelPage(language="zh")
    qtbot.addWidget(widget)
    widget.set_sources(sources)
    return widget


def _pictures(tmp_path: Path, count: int) -> list[Path]:
    folder = tmp_path / "picked"
    folder.mkdir(exist_ok=True)
    paths = []
    for index in range(count):
        path = folder / f"shot_{index}.jpg"
        path.write_bytes(f"pixels-{index}".encode())
        paths.append(path)
    return paths


def _label_everything(page, line="0 0.5 0.5 0.2 0.2"):
    job = page._job
    for image in job.images():
        (job.label_dir / f"{image.stem}.txt").write_text(line + "\n", encoding="utf-8")


# -- step 1 ------------------------------------------------------------------------


def test_an_existing_product_brings_its_classes_in_their_order(page):
    assert page.existing_radio.isChecked()
    assert page.classes_edit.text() == ", ".join(CABLE1_CLASSES)
    assert not page.classes_edit.isEnabled(), "order is the class ID; it is not editable"
    assert "Black、Green" in page.classes_note.text()


def test_an_existing_product_with_unreadable_classes_asks_for_them(page):
    page.scope_combo.setCurrentIndex(1)  # LED · B: no classes readable

    assert page.classes_edit.isEnabled()
    assert "讀不到" in page.classes_note.text()


def test_a_new_product_is_typed_in(page):
    page.new_radio.setChecked(True)

    assert page.product_edit.isEnabled() and page.area_edit.isEnabled()
    assert page.classes_edit.isEnabled()
    assert not page.scope_combo.isEnabled()


# -- step 2 ---------------------------------------------------------------------------


def test_picking_images_starts_the_job_and_locks_its_identity(page, tmp_path):
    page.new_radio.setChecked(True)
    page.product_edit.setText("Widget")
    page.classes_edit.setText("Red, Blue")

    page.add_picked_images(_pictures(tmp_path, 3))

    job = page._job
    assert (job.product, job.area, job.class_names) == ("Widget", "A", ("Red", "Blue"))
    assert job.existing_product is False
    assert "3" in page.images_label.text()
    assert not page.new_radio.isEnabled() and not page.product_edit.isEnabled()
    assert page.pick_button.text() == "加入更多圖片…"
    assert page.discard_button.isVisibleTo(page)


def test_a_bad_product_name_is_explained_not_raised(page, tmp_path):
    page.new_radio.setChecked(True)
    page.product_edit.setText("a/b")
    page.classes_edit.setText("Red")

    page.add_picked_images(_pictures(tmp_path, 1))

    assert page._job is None
    assert "產品名稱" in page.feedback_label.text()


def test_nothing_is_written_without_engineering_access(page, sources, tmp_path):
    sources.is_authorized = lambda: False

    page.add_picked_images(_pictures(tmp_path, 1))

    assert page._job is None
    assert not (sources.training_data / "new_models").exists()


def test_a_draft_is_picked_up_again_after_reopening(page, sources, tmp_path, qtbot):
    page.add_picked_images(_pictures(tmp_path, 2))
    job_id = page._job.job_id

    again = NewModelPage(language="zh")
    qtbot.addWidget(again)
    again.set_sources(sources)

    assert again._job.job_id == job_id
    assert again._job.existing_product is True


def test_a_reopened_draft_shows_its_own_product_and_how_to_change_it(page, sources, tmp_path, qtbot):
    """On 2026-12-18 a reopened new-product draft left step 1 showing the
    defaults (現有產品 · Cable1 · A), all greyed out, with the real product only
    in a grey caption; the engineer could not tell why nothing could be edited."""
    page.new_radio.setChecked(True)
    page.product_edit.setText("test1")
    page.classes_edit.setText("Red, Blue")
    page.add_picked_images(_pictures(tmp_path, 1))

    again = NewModelPage(language="zh")
    qtbot.addWidget(again)
    again.set_sources(sources)

    assert again.new_radio.isChecked()
    assert again.product_edit.text() == "test1" and again.area_edit.text() == "A"
    assert again.classes_edit.text() == "Red, Blue"
    assert not again.product_edit.isEnabled()
    assert "test1" in again.classes_note.text() and "放棄這個工作" in again.classes_note.text()


def test_step_two_says_images_should_come_from_different_boards(page, tmp_path):
    """Picked images can be many frames of one board just as camera photos can;
    the split cannot tell, so the page says it before any image is added."""
    assert "不同的板子" in page.images_hint.text()
    assert "分數會比上線後實際的好" in page.images_hint.text()
    assert page.images_hint.isVisibleTo(page)

    page.add_picked_images(_pictures(tmp_path, 2))  # the draft is now locked

    assert page.images_hint.isVisibleTo(page)

    page.set_language("en")

    assert "different boards" in page.images_hint.text()


# -- step 2 with the station camera (用相機拍) -------------------------------------------


def _adjustment(target=46.0, exposure=20910.0):
    return ExposureAdjustment(
        success=True,
        reason="within_tolerance",
        target=BrightnessTarget(target, 1.0),
        exposure_time=exposure,
        gain=23.0,
        final_luma=target,
        iterations=4,
    )


def _with_camera(sources, photos, *, ready=True, error=None, adjustment=None):
    requests = []

    def open_camera_capture(request, parent):
        requests.append(request)
        if error is not None:
            raise error
        return CaptureResult(photos=tuple(photos), adjustment=adjustment or (_adjustment() if photos else None))

    sources.open_camera_capture = open_camera_capture
    sources.camera_ready = lambda: ready
    return requests


def test_without_a_station_camera_there_is_no_camera_button(page):
    assert not page.capture_button.isVisibleTo(page)


def test_camera_photos_start_the_job_and_record_their_brightness(page, sources, tmp_path):
    requests = _with_camera(sources, _pictures(tmp_path, 3))
    page.new_radio.setChecked(True)
    page.product_edit.setText("Widget")
    page.classes_edit.setText("Red, Blue")
    page.refresh()

    assert page.capture_button.isVisibleTo(page) and page.capture_button.isEnabled()
    page.capture_button.click()

    assert [(r.product, r.area, r.existing_product, r.recorded) for r in requests] == [("Widget", "A", False, None)]
    assert len(page._job.images()) == 3
    assert station_calibration(page._job) == {
        "target_luma": 46.0, "tolerance": 1.0, "exposure_time": 20910.0, "gain": 23.0
    }
    assert "已加入 3 張相機照片" in page.feedback_label.text()
    assert "目標亮度 46" in page.feedback_label.text()


def test_more_camera_photos_keep_the_drafts_brightness(page, sources, tmp_path):
    first = _with_camera(sources, _pictures(tmp_path, 1))
    page._capture_images()  # existing product: Cable1 · A
    extra = tmp_path / "extra.jpg"
    extra.write_bytes(b"another board")
    later = _with_camera(sources, [extra], adjustment=_adjustment(exposure=21980.0))

    page._capture_images()

    assert first[0].recorded is None
    assert (later[0].product, later[0].existing_product) == ("Cable1", True)
    assert later[0].recorded["target_luma"] == 46.0, "the second session is held to the first one's target"
    assert len(page._job.images()) == 2
    assert station_calibration(page._job)["exposure_time"] == 21980.0


def test_a_bad_product_name_is_refused_before_the_camera_opens(page, sources, tmp_path):
    requests = _with_camera(sources, _pictures(tmp_path, 1))
    page.new_radio.setChecked(True)
    page.product_edit.setText("a/b")
    page.classes_edit.setText("Red")

    page._capture_images()

    assert requests == [], "no photo should be taken for a job that would be refused"
    assert "產品名稱" in page.feedback_label.text()


def test_missing_classes_are_refused_before_the_camera_opens(page, sources, tmp_path):
    requests = _with_camera(sources, _pictures(tmp_path, 1))
    page.new_radio.setChecked(True)
    page.product_edit.setText("Widget")
    page.classes_edit.setText("")

    page._capture_images()

    assert requests == []
    assert "類別" in page.feedback_label.text()


def test_no_camera_is_explained(page, sources, tmp_path):
    requests = _with_camera(sources, _pictures(tmp_path, 1), ready=False)

    page._capture_images()

    assert requests == []
    assert "相機未連線" in page.feedback_label.text()


def test_a_camera_that_cannot_capture_is_explained(page, sources):
    from core.services.station_capture import StationCaptureError

    _with_camera(sources, [], error=StationCaptureError("相機拒絕曝光設定 51170 µs"))

    page._capture_images()

    assert page._job is None
    assert "51170" in page.feedback_label.text()


def test_closing_the_camera_without_photos_changes_nothing(page, sources):
    _with_camera(sources, [])

    page._capture_images()

    assert page._job is None
    assert page.feedback_label.isHidden()


def test_no_camera_photos_without_engineering_access(page, sources, tmp_path):
    requests = _with_camera(sources, _pictures(tmp_path, 1))
    sources.is_authorized = lambda: False

    page._capture_images()

    assert requests == []


# -- step 3 ------------------------------------------------------------------------------


def test_labelling_opens_labelimg_on_the_job_and_recounts_when_it_closes(page, sources, tmp_path):
    page.add_picked_images(_pictures(tmp_path, 3))

    page.label_button.click()

    (request,) = sources.launched["labelimg"]
    assert json.loads(Path(request).read_text(encoding="utf-8"))["classes"] == list(CABLE1_CLASSES)
    assert not page.label_button.isEnabled()
    assert "標註中" in page.label_progress_label.text()

    _label_everything(page)
    page._on_labelimg_closed(0)

    assert page.label_button.isEnabled()
    assert page.label_progress_label.text().startswith("已標註 3 / 3 張")


def test_label_problems_are_listed_and_block_training(page, tmp_path):
    page.add_picked_images(_pictures(tmp_path, MIN_LABELLED_IMAGES))
    _label_everything(page, "7 0.5 0.5 0.2 0.2")

    page._recount()
    page._render()

    assert page.problems_label.isVisibleTo(page)
    assert "類別編號 7" in page.problems_label.text()
    assert not page.train_button.isEnabled()


def test_labelimg_ending_badly_says_so(page, tmp_path):
    page.add_picked_images(_pictures(tmp_path, 1))
    page.label_button.click()
    page._on_labelimg_line("ERROR: LabelImg is not available in this environment.")

    page._on_labelimg_closed(3)

    assert "LabelImg is not available" in page.feedback_label.text()


# -- step 4 --------------------------------------------------------------------------------


def test_training_waits_for_enough_labelled_images(page, tmp_path):
    page.add_picked_images(_pictures(tmp_path, MIN_LABELLED_IMAGES - 1))
    _label_everything(page)
    page._recount()
    page._render()

    assert not page.train_button.isEnabled()
    assert str(MIN_LABELLED_IMAGES) in page.minimum_label.text()


def test_training_submits_the_job_and_starts_the_worker(page, sources, tmp_path, monkeypatch):
    monkeypatch.setattr(NewModelPage, "_confirm", lambda self, *a: True)
    page.add_picked_images(_pictures(tmp_path, MIN_LABELLED_IMAGES))
    _label_everything(page)
    page._recount()
    page._render()
    page.epochs_spin.setValue(150)

    page.train_button.click()

    (handoff,) = sources.launched["training"]
    payload = json.loads(Path(handoff).read_text(encoding="utf-8"))
    assert payload["job_kind"] == "new_model"
    assert payload["training_options"]["epochs"] == 150
    assert page._job is None, "a submitted job is no longer a draft"
    assert "Cable1 · A" in page.status_label.text() and "排隊中" in page.status_label.text()


def test_a_cancelled_confirmation_submits_nothing(page, sources, tmp_path, monkeypatch):
    monkeypatch.setattr(NewModelPage, "_confirm", lambda self, *a: False)
    page.add_picked_images(_pictures(tmp_path, MIN_LABELLED_IMAGES))
    _label_everything(page)
    page._recount()
    page._render()

    page.train_button.click()

    assert sources.launched["training"] == []
    assert not page._job.submitted


def _submit(page, tmp_path, monkeypatch, *, new_product: bool):
    monkeypatch.setattr(NewModelPage, "_confirm", lambda self, *a: True)
    if new_product:
        page.new_radio.setChecked(True)
        page.product_edit.setText("Widget")
        page.classes_edit.setText("Red, Blue")
    page.add_picked_images(_pictures(tmp_path, MIN_LABELLED_IMAGES))
    job = page._job
    _label_everything(page)
    page._recount()
    page._render()
    page.train_button.click()
    return job


def _finish(page, job, **status):
    payload = json.loads(job.status_path.read_text(encoding="utf-8"))
    payload.update(status)
    job.status_path.write_text(json.dumps(payload), encoding="utf-8")
    page._refresh_submitted()


def test_an_existing_products_new_model_goes_on_to_acceptance(page, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=False)
    spy = Mock()
    page.retraining_requested.connect(spy)

    _finish(page, job, state="deployed", progress=100)

    assert "模型補訓" in page.status_label.text()
    assert page.go_retraining_button.isVisibleTo(page)
    assert not page.reload_button.isVisibleTo(page)
    page.go_retraining_button.click()
    spy.assert_called_once()


def test_a_new_product_is_live_after_a_model_reload(page, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)

    _finish(page, job, state="deployed", progress=100)

    assert "重新載入模型" in page.status_label.text()
    assert page.reload_button.isVisibleTo(page)
    spy = Mock()
    page.models_reload_requested.connect(spy)

    page.reload_button.click()

    spy.assert_called_once()
    assert not page.reload_button.isVisibleTo(page), "done once; the card says so"
    assert "已重新載入" in page.status_label.text()


def _submit_camera_job(page, sources, tmp_path, monkeypatch):
    """A new product whose photos include camera ones, submitted, with the
    config deployment leaves (no camera keys)."""
    monkeypatch.setattr(NewModelPage, "_confirm", lambda self, *a: True)
    page.new_radio.setChecked(True)
    page.product_edit.setText("Widget")
    page.classes_edit.setText("Red, Blue")
    camera_photo = tmp_path / "camera.jpg"
    camera_photo.write_bytes(b"camera board")
    _with_camera(sources, [camera_photo])
    page._capture_images()
    page.add_picked_images(_pictures(tmp_path, MIN_LABELLED_IMAGES))
    job = page._job
    _label_everything(page)
    page._recount()
    page._render()
    page.train_button.click()
    config = sources.models_dir / "Widget" / "A" / "yolo" / "config.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("weights: model.onnx\n", encoding="utf-8")
    return job, config


def test_a_deployed_new_product_is_given_its_photos_brightness(page, sources, tmp_path, monkeypatch):
    job, config = _submit_camera_job(page, sources, tmp_path, monkeypatch)

    _finish(page, job, state="deployed", progress=100)

    written = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert written["calibration"] == {"target_luma": 46.0, "tolerance": 1.0}
    assert float(written["exposure_time"]) == 20910.0
    assert "目標亮度 46" in page.status_label.text()
    assert "第一次開線" in page.status_label.text()


def test_the_brightness_waits_for_an_engineering_session(page, sources, tmp_path, monkeypatch):
    job, config = _submit_camera_job(page, sources, tmp_path, monkeypatch)
    sources.is_authorized = lambda: False

    _finish(page, job, state="deployed", progress=100)
    assert "calibration" not in config.read_text(encoding="utf-8")

    sources.is_authorized = lambda: True
    page.refresh()
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["calibration"]["target_luma"] == 46.0


def test_a_failed_job_shows_why(page, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)

    _finish(page, job, state="failed", error="gate failed: recall 0.71 < 0.90")

    assert "recall 0.71" in page.status_label.text()


# -- approval before deployment -------------------------------------------------------------

CANDIDATE_SHA = "0123456789abcdef" * 4


def _awaiting_approval(page, job, tmp_path, *, report: bool = True):
    report_path = tmp_path / "report" / "report.md"
    if report:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# YOLO Report: train\n\n## 部署判斷\n\n- 結果：**可以部署**\n", encoding="utf-8")
    candidate = {
        "weights": str(tmp_path / "runs" / "train" / "weights" / "best.pt"),
        "weights_sha256": CANDIDATE_SHA,
        "report": str(report_path) if report else "",
        "evaluation": {
            "passed": True,
            "metrics": {"precision": 0.97, "recall": 0.95, "map50": 0.98, "map50_95": 0.71},
            "thresholds": {"precision": 0.8, "recall": 0.9},
            "per_class": {"Red": {"precision": 1.0, "recall": 0.92}, "Blue": {"precision": 0.95, "recall": 1.0}},
            "split": "test",
            "conf": 0.4,
        },
    }
    _finish(page, job, state="awaiting_approval", progress=90, message="評估通過，等待同意部署", candidate=candidate)


def test_a_passed_evaluation_waits_for_approval_and_says_why(page, sources, tmp_path, monkeypatch):
    """Nothing deploys until an engineer approves (Yolo11_auto_train 0.7.0)."""
    job = _submit(page, tmp_path, monkeypatch, new_product=True)

    _awaiting_approval(page, job, tmp_path)

    text = page.status_label.text()
    assert "等待同意部署" in text and "可以部署" in text
    assert "recall 0.950（門檻 ≥ 0.900）" in text
    assert "最弱的類別：Red" in text
    assert "0123456789ab" in text
    assert page.approve_button.isVisibleTo(page) and page.decline_button.isVisibleTo(page)
    assert page.report_button.isVisibleTo(page)
    assert not page.retry_button.isVisibleTo(page)
    assert not page._status_timer.isActive(), "nothing runs until the engineer decides"
    assert not page.job_progress.isVisibleTo(page) and "%" not in text.splitlines()[0]


def test_approving_records_the_weights_and_starts_the_deploy(page, sources, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _awaiting_approval(page, job, tmp_path)

    page.approve_button.click()

    control = json.loads((job.status_path.parent / "control.json").read_text(encoding="utf-8"))
    assert control["action"] == "approve_deploy"
    assert control["approved_weight_sha256"] == CANDIDATE_SHA
    assert sources.launched["training"] == [job.handoff_path, job.handoff_path]
    # Until the worker writes, the job is starting its deploy, not still awaiting.
    assert page._submitted.state == "deploying"
    assert "正在啟動部署" in page.status_label.text()
    assert not page.approve_button.isVisibleTo(page)


def test_declining_starts_nothing_and_reads_as_not_deployed(page, sources, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _awaiting_approval(page, job, tmp_path)

    page.decline_button.click()

    control = json.loads((job.status_path.parent / "control.json").read_text(encoding="utf-8"))
    assert control["action"] == "decline_deploy"
    assert sources.launched["training"] == [job.handoff_path], "only the original training run"
    assert page._submitted.state == "declined"
    assert "已選擇不部署" in page.status_label.text()
    assert not page.approve_button.isVisibleTo(page)


def test_approval_needs_engineering_access(page, sources, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _awaiting_approval(page, job, tmp_path)
    sources.is_authorized = lambda: False

    page.approve_button.click()

    assert not (job.status_path.parent / "control.json").exists()
    assert sources.launched["training"] == [job.handoff_path]
    assert "工程權限" in page.feedback_label.text()


def test_the_full_report_opens_from_the_card(page, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _awaiting_approval(page, job, tmp_path)
    opened = []
    monkeypatch.setattr(
        "app.gui.report_viewer_dialog.ReportViewerDialog.exec_",
        lambda dialog: opened.append(dialog.browser.toPlainText()) or 0,
    )

    page.report_button.click()

    assert opened and "可以部署" in opened[0]


def test_without_a_report_the_button_is_not_offered(page, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)

    _awaiting_approval(page, job, tmp_path, report=False)

    assert not page.report_button.isVisibleTo(page)
    assert page.approve_button.isVisibleTo(page)


# -- shared progress views -------------------------------------------------------------------


def test_new_model_jobs_appear_in_the_shared_progress_list(page, sources, tmp_path, monkeypatch):
    """模型補訓 and 模型更新進度 read this list; a new-model job must be in it."""
    job = _submit(page, tmp_path, monkeypatch, new_product=False)

    jobs = load_model_update_jobs(sources.training_data)

    assert [(item.job_id, item.job_kind) for item in jobs] == [(job.job_id, "new_model")]


def test_the_page_reads_in_english(page):
    page.set_language("en")

    assert page.train_button.text() == "Start training"
    assert page.step_titles[0].text() == "1. Product and classes"


# -- what the sandbox walkthrough found ------------------------------------------------------


def test_a_worker_that_died_mid_training_reads_as_failed_and_can_resume(page, sources, tmp_path, monkeypatch):
    """Regression: read raw, a crashed worker left the page on 訓練中 forever."""
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _finish(page, job, state="training", progress=40, training_process_id=999_999,
            training_process_host="this-host", heartbeat_at="2026-12-01T03:11:18+00:00")
    monkeypatch.setattr("app.gui.model_update_status_dialog.is_process_active", lambda pid, host: False)

    page._refresh_submitted()

    assert page._submitted.state == "failed"
    assert page.retry_button.isVisibleTo(page)
    assert "worker.log" in page.status_label.text()
    page.retry_button.click()
    assert sources.launched["training"] == [job.handoff_path, job.handoff_path]
    # The new worker has not written yet: the page must not flip straight back to failed.
    assert page._submitted.state == "queued"
    assert "重新啟動" in page.status_label.text()
    assert not page.retry_button.isVisibleTo(page)


def test_only_one_new_model_trains_at_a_time(page, tmp_path, monkeypatch):
    _submit(page, tmp_path, monkeypatch, new_product=True)

    assert not page.pick_button.isEnabled()
    assert "訓練中" in page.images_label.text() or "完成後" in page.images_label.text()


def test_the_form_is_cleared_after_submitting(page, tmp_path, monkeypatch):
    _submit(page, tmp_path, monkeypatch, new_product=True)

    assert page.existing_radio.isChecked()
    assert page.product_edit.text() == ""


def test_the_training_workers_output_is_kept_beside_the_job(page, sources, tmp_path, monkeypatch, qtbot):
    """A native crash leaves no traceback; the worker's own output is the record."""

    training = FakeTraining(tmp_path / "training", "print('Epoch 1/20')\nprint('segfault?')\nraise SystemExit(5)\n")
    sources.launch_training = lambda handoff: launch_retraining_worker(training_root=training.root, handoff_path=handoff)
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    log = job.job_dir / "worker.log"

    qtbot.waitUntil(lambda: log.is_file() and "exited with code" in log.read_text(encoding="utf-8"), timeout=5000)
    assert "Epoch 1/20" in log.read_text(encoding="utf-8")


def test_starting_labelling_again_clears_the_previous_error(page, tmp_path):
    page.add_picked_images(_pictures(tmp_path, 1))
    page.label_button.click()
    page._on_labelimg_line("ModuleNotFoundError: No module named 'lxml'")
    page._on_labelimg_closed(1)
    assert page.feedback_label.isVisibleTo(page)

    page.label_button.click()

    assert not page.feedback_label.isVisibleTo(page)


def test_confirmations_use_the_pages_language(page, monkeypatch):
    seen = {}

    def fake_exec(box):
        seen["buttons"] = [button.text() for button in box.buttons()]
        return 0

    monkeypatch.setattr(page_module.QMessageBox, "exec_", fake_exec)
    page._confirm("t", "x", "開始訓練")

    assert sorted(seen["buttons"]) == sorted(["開始訓練", "取消"])


def test_the_remaining_time_is_estimated_from_this_runs_pace(page, tmp_path, monkeypatch):
    """A CPU-only station takes minutes per epoch; say how long, measured."""
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _finish(page, job, state="training", progress=45, message="模型訓練中：Epoch 3/20")
    first = page._submitted
    page._epoch_marks[job.job_id] = (3, 1000.0)

    _finish(page, job, state="training", progress=50, message="模型訓練中：Epoch 5/20")
    text = page._remaining_text(page._submitted, now=1000.0 + 2 * 270)

    assert first is not None
    # 270 s per epoch, epochs 5..20 still to run: 16 x 270 s = 72 min.
    assert text == "，預估還要約 72 分鐘"


def test_no_estimate_before_two_epochs_are_seen(page, tmp_path, monkeypatch):
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    _finish(page, job, state="training", progress=45, message="模型訓練中：Epoch 3/20")

    assert page._remaining_text(page._submitted) == ""


def _deployed_new_product(page, sources, tmp_path, monkeypatch):
    """A new product made from picked images only (no camera), submitted, with the config deployment leaves."""
    job = _submit(page, tmp_path, monkeypatch, new_product=True)
    config = sources.models_dir / "Widget" / "A" / "yolo" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text("weights: model.onnx\n", encoding="utf-8")
    return job, config


def test_a_deployed_new_product_gets_position_disabled(page, sources, tmp_path, monkeypatch):
    job, config = _deployed_new_product(page, sources, tmp_path, monkeypatch)

    _finish(page, job, state="deployed", progress=100)

    assert yaml.safe_load(config.read_text(encoding="utf-8"))["position_config"] == {"Widget": {"A": {"enabled": False}}}


def test_position_write_waits_for_an_engineering_session(page, sources, tmp_path, monkeypatch):
    job, config = _deployed_new_product(page, sources, tmp_path, monkeypatch)
    sources.is_authorized = lambda: False

    _finish(page, job, state="deployed", progress=100)
    assert "position_config" not in config.read_text(encoding="utf-8")

    sources.is_authorized = lambda: True
    page.refresh()
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["position_config"]["Widget"]["A"]["enabled"] is False
