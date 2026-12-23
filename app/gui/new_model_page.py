"""新模型: train a fresh model from images picked on disk, in the station app.

Until now this lived only in the training project's own window. The page walks
one job through four cards, top to bottom:

1. 產品與類別 --- an existing product (its classes are read from the deployed
   model, order locked) or a new one (product, area and classes typed in);
2. 圖片 --- picked from disk or taken with the station camera (用相機拍,
   :mod:`app.gui.camera_capture_dialog`), copied into the job by content hash;
3. 標註 --- LabelImg, opened through the training launcher; labels are
   re-counted when it closes;
4. 訓練 --- submitted as a ``new_model`` operator job, followed until it
   deploys. An existing product then goes through 模型補訓's accept-and-go-live
   steps like any retrain; a new product is live once models are reloaded.

All file work is in :mod:`core.services.new_model_job`; everything the page
touches comes through :class:`NewModelSources`, so tests drive it without a
station or a training project.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.deploy_approval_view import approval_summary_lines, candidate_report, candidate_sha
from app.gui.i18n import normalize_language
from app.gui.panels.top_bar import scope_display_text
from core.services.model_config_editor import ModelConfigEditError
from core.services.new_model_job import (
    DEFAULT_EPOCHS,
    IMAGE_SUFFIXES,
    MIN_LABELLED_IMAGES,
    LabelProgress,
    NewModelJob,
    NewModelJobError,
    add_images,
    apply_new_product_position_disabled,
    apply_station_calibration,
    create_new_model_job,
    discard_draft,
    label_progress,
    load_draft_jobs,
    new_models_root,
    normalize_class_names,
    read_job,
    record_station_calibration,
    station_calibration,
    submit_new_model_job,
    validate_segment,
    write_annotation_request,
)
from core.services.station_capture import (
    CaptureRequest,
    CaptureResult,
    ExposureAdjustment,
    StationCaptureError,
)
from tools.operator_job_control import AWAITING_APPROVAL, OperatorJobControlError, request_deploy_decision

logger = logging.getLogger(__name__)

#: How often a submitted job's status file is re-read while the page is shown.
_STATUS_POLL_MS = 3000
#: States after which the training side will not write again. "declined" is
#: an engineer's 不部署 on a candidate (derived from control.json).
_FINISHED_STATES = frozenset({"deployed", "failed", "cancelled", "waiting_feedback", "invalid", "declined"})
#: Finished, but worth starting the same job again (it resumes its checkpoint).
_RETRYABLE_STATES = frozenset({"failed", "cancelled"})
#: The training side reports "模型訓練中：Epoch 3/20" while YOLO trains.
_EPOCH_RE = re.compile(r"Epoch\s+(\d+)\s*/\s*(\d+)")
#: How long a retried job may still read as failed before the new worker's
#: first status write: the launcher's runtime check alone takes ~10 s.
_RETRY_GRACE_S = 180.0


@dataclass
class NewModelSources:
    """What the page reads and starts; built per station by the main window."""

    training_data: Path
    models_dir: Path
    station_data: Path
    project_root: Path
    list_scopes: Callable[[], Sequence[tuple[str, str]]]
    class_names_for: Callable[[str, str], Sequence[str]]
    #: ``request_path -> process``; the process ends when LabelImg closes.
    launch_labelimg: Callable[[Path], Any]
    #: ``handoff_path -> process``; the headless training worker.
    launch_training: Callable[[Path], Any]
    is_inspection_running: Callable[[], bool] = lambda: False
    #: The page only writes inside an engineering session.
    is_authorized: Callable[[], bool] = lambda: True
    #: ``(request, parent) -> result``: the 用相機拍 window. ``None`` where the
    #: page runs without a station camera.
    open_camera_capture: Callable[[CaptureRequest, QWidget], CaptureResult] | None = None
    #: Whether a live camera is there to take photos with.
    camera_ready: Callable[[], bool] = lambda: False

    @classmethod
    def for_station(
        cls,
        *,
        training_root: str | Path,
        training_data: str | Path,
        models_dir: str | Path,
        station_data: str | Path,
        project_root: str | Path,
        list_scopes: Callable[[], Sequence[tuple[str, str]]],
        is_inspection_running: Callable[[], bool],
        is_authorized: Callable[[], bool],
        open_camera_capture: Callable[[CaptureRequest, QWidget], CaptureResult] | None = None,
        camera_ready: Callable[[], bool] = lambda: False,
    ) -> NewModelSources:
        from app.gui.training_launcher import launch_labelimg, launch_retraining_worker
        from core.services.model_class_names import station_class_names

        return cls(
            training_data=Path(training_data),
            models_dir=Path(models_dir),
            station_data=Path(station_data),
            project_root=Path(project_root),
            list_scopes=list_scopes,
            class_names_for=lambda product, area: station_class_names(
                models_dir=models_dir, project_root=project_root, product=product, area=area
            ),
            launch_labelimg=lambda request: launch_labelimg(
                training_root=training_root, request_path=request
            ),
            launch_training=lambda handoff: launch_retraining_worker(
                training_root=training_root, handoff_path=handoff
            ),
            is_inspection_running=is_inspection_running,
            is_authorized=is_authorized,
            open_camera_capture=open_camera_capture,
            camera_ready=camera_ready,
        )


@dataclass(frozen=True)
class SubmittedJob:
    """A new-model job already handed to training, as the shared job list reads it.

    Read through ``load_model_update_jobs`` rather than the raw status file:
    that is where a training process that died, or stopped sending its
    heartbeat, is told apart from one still training. Read raw, a worker that
    crashed mid-epoch left the page saying 訓練中 forever.
    """

    job: NewModelJob
    state: str
    progress: int
    message: str
    error: str
    handoff_path: Path
    #: The evaluated candidate while the job awaits approval; empty otherwise.
    candidate: dict[str, Any] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        return self.state in _FINISHED_STATES

    @property
    def retryable(self) -> bool:
        return self.state in _RETRYABLE_STATES

    @property
    def awaiting_approval(self) -> bool:
        """Evaluated and waiting for an engineer; no process is running for it."""
        return self.state == AWAITING_APPROVAL


def latest_submitted_job(training_data: str | Path) -> SubmittedJob | None:
    """The newest submitted new-model job, with its process-checked state."""
    from app.gui.model_update_status_dialog import load_model_update_jobs

    root = new_models_root(training_data)
    for record in load_model_update_jobs(training_data):
        if record.job_kind != "new_model":
            continue
        data_root = record.handoff_path.parents[3]
        if data_root.parent != root:
            continue
        job = read_job(data_root)
        if job is None:
            continue
        return SubmittedJob(
            job=job,
            state=record.state,
            progress=record.progress,
            message=record.message,
            error=record.error,
            handoff_path=record.handoff_path,
            candidate=dict(record.candidate),
        )
    return None


_T: dict[str, dict[str, str]] = {
    "zh": {
        "title": "新模型",
        "subtitle": "用自己選的圖片從頭訓練一個模型，不沿用目前的模型。訓練完成後和補訓一樣，驗收後才上線。",
        "refresh": "重新整理",
        "step1": "① 產品與類別",
        "existing": "現有產品",
        "new": "新產品",
        "product": "產品",
        "area": "工位",
        "classes": "類別",
        "classes_placeholder": "例如：Red, Green, Blue（逗號分隔，順序就是類別編號）",
        "classes_locked": "{names}（沿用目前模型，順序不可改）",
        "classes_unreadable": "讀不到目前模型的類別，請依原模型的順序填寫",
        "step2": "② 圖片",
        "pick": "選擇圖片…",
        "pick_more": "加入更多圖片…",
        "capture": "用相機拍…",
        "draft_locked": "這是還沒送出的草稿 {scope}，產品與類別已固定。要換產品，請在 ② 按「放棄這個工作」。",
        "camera_unavailable": "相機未連線：請先在主畫面確認「相機已連線」，再回來拍照。",
        "capture_added": "已加入 {count} 張相機照片（目標亮度 {target}）；原檔另存在 {folder}",
        "capture_failed": "無法用相機拍照：{error}",
        "brightness_written": "已把拍照時的目標亮度 {target} 寫入這個產品的設定；第一次開線會直接調到這個亮度。",
        "brightness_failed": "無法把拍照時的目標亮度寫入產品設定：{error}。第一次開線時請在光源校正把目標亮度設為 {target}。",
        "position_failed": "無法在產品設定寫入「位置檢測關閉」：{error}。這個產品補訓前，請先在工程頁關閉位置檢測。",
        "images_none": "尚未加入圖片",
        "images_count": "已加入 {count} 張",
        "images_hint": "圖片最好來自不同的板子；同一片板子的很多張圖，報告的分數會比上線後實際的好。",
        "discard": "放棄這個工作",
        "step3": "③ 標註",
        "label": "開始標註",
        "labelling": "標註中…（關閉 LabelImg 後自動重新計算）",
        "recount": "重新計算",
        "label_hint": "LabelImg 會開在這批圖片上，類別已預先帶入。請用 YOLO 格式存檔；沒有物件的圖片也請存檔（空白標註）。",
        "label_progress": "已標註 {labelled} / {total} 張",
        "label_empty": "，其中 {empty} 張空白",
        "label_unlabelled": "；{count} 張未標註，不會納入訓練",
        "label_problems": "有 {count} 個標註問題，需先修正：",
        "step4": "④ 訓練",
        "epochs": "訓練次數（epochs）",
        "epochs_hint": "沒有 GPU 的電腦每個 epoch 要幾分鐘，次數越多越久；訓練中會顯示預估剩餘時間。",
        "eta_minutes": "，預估還要約 {minutes} 分鐘",
        "eta_hours": "，預估還要約 {hours:.1f} 小時",
        "minimum": "至少需要 {minimum} 張已標註圖片（訓練、驗證、測試各要分到圖片）。",
        "train": "開始訓練",
        "confirm_title": "開始訓練新模型",
        "confirm": "以 {count} 張已標註圖片訓練 {scope} 的新模型？\n送出後圖片與標註不能再修改。",
        "submitted": "已送出：{scope}，{state}",
        "progress": "（{progress}%）",
        "deployed_existing": "到「模型補訓」頁驗收並上線；驗收前產線仍用目前的模型。",
        "deployed_new": "這是新產品：重新載入模型後即可在頂端選擇它。",
        "reloaded_new": "已重新載入，可在頂端選擇 {scope}。",
        "failed": "訓練未完成：{reason}",
        "retry": "重新開始訓練",
        "restarting": "正在重新啟動訓練…",
        "retry_hint": "會從上次的進度接著訓練。訓練程序的輸出記錄在：{path}",
        "busy": "已有一個新模型在訓練中，完成後才能開始下一個。",
        "yes_train": "開始訓練",
        "yes_discard": "刪除",
        "cancel": "取消",
        "go_retraining": "前往模型補訓",
        "reload": "重新載入模型",
        "blocked_inspection": "檢測進行中，請先停止再操作",
        "blocked_auth": "需要工程權限",
        "launch_failed": "無法開啟：{error}",
        "labelimg_failed": "LabelImg 異常結束（代碼 {code}）：{detail}",
        "discard_confirm": "刪除這個尚未送出的工作與它的圖片、標註？",
        "approve": "同意部署（需 PIN）",
        "decline": "不部署",
        "open_report": "查看完整報告",
        "report_title": "訓練報告：{scope}",
        "close": "關閉",
        "report_missing": "找不到完整報告。",
        "approve_title": "同意部署新模型",
        "approve_confirm_new": "部署 {scope} 的新模型（權重 {sha}）？\n部署後重新載入模型，就能在頂端選擇它。",
        "approve_confirm_existing": "部署 {scope} 的新模型（權重 {sha}）？\n部署後到「模型補訓」驗收並上線；驗收前產線仍用目前的模型。",
        "yes_approve": "同意部署",
        "decline_title": "不部署",
        "decline_confirm": "不部署 {scope} 這次訓練的模型？\n之後要部署，得重新送出訓練。",
        "yes_decline": "不部署",
        "approving": "已同意，正在啟動部署…",
        "declined": "已選擇不部署，產線與模型都沒有改變。",
        "decision_failed": "無法記錄決定：{error}",
    },
    "en": {
        "title": "New model",
        "subtitle": "Train a model from scratch on images you pick; the current model is not reused. Like a retrain, it goes live only after acceptance.",
        "refresh": "Refresh",
        "step1": "1. Product and classes",
        "existing": "Existing product",
        "new": "New product",
        "product": "Product",
        "area": "Area",
        "classes": "Classes",
        "classes_placeholder": "e.g. Red, Green, Blue (comma-separated; the order is the class ID)",
        "classes_locked": "{names} (kept from the current model; order fixed)",
        "classes_unreadable": "Could not read the current model's classes; enter them in its order",
        "step2": "2. Images",
        "pick": "Choose images...",
        "pick_more": "Add more images...",
        "capture": "Take photos...",
        "draft_locked": "Unsubmitted draft {scope}: its product and classes are fixed. To change them, discard the "
        "job in step 2.",
        "camera_unavailable": "No camera: check that the main screen shows the camera connected, then come back.",
        "capture_added": "{count} camera photos added (target brightness {target}); the originals are also kept in "
        "{folder}",
        "capture_failed": "Cannot take photos: {error}",
        "brightness_written": "The photos' target brightness {target} was written into this product's settings; its "
        "first line start calibrates to it.",
        "brightness_failed": "Could not write the photos' target brightness into the product's settings: {error}. At "
        "the first line start, set the target to {target} in light calibration.",
        "position_failed": "Could not record that this product's position check is off: {error}. Before its first "
        "retrain, turn the position check off on the engineering page.",
        "images_none": "No images yet",
        "images_count": "{count} images added",
        "images_hint": "Images should come from different boards; many images of one board make the report's score "
        "better than the line will see.",
        "discard": "Discard this job",
        "step3": "3. Labelling",
        "label": "Start labelling",
        "labelling": "Labelling... (re-counted when LabelImg closes)",
        "recount": "Re-count",
        "label_hint": "LabelImg opens on these images with the classes loaded. Save in YOLO format; save images with nothing in them too (empty label).",
        "label_progress": "{labelled} / {total} labelled",
        "label_empty": ", {empty} empty",
        "label_unlabelled": "; {count} unlabelled will be left out",
        "label_problems": "{count} label problems to fix first:",
        "step4": "4. Training",
        "epochs": "Epochs",
        "epochs_hint": "Without a GPU each epoch takes minutes; more epochs take longer. The remaining time is estimated while training.",
        "eta_minutes": ", about {minutes} min left",
        "eta_hours": ", about {hours:.1f} h left",
        "minimum": "At least {minimum} labelled images are needed (train, validation and test each need some).",
        "train": "Start training",
        "confirm_title": "Train a new model",
        "confirm": "Train a new model for {scope} on {count} labelled images?\nImages and labels cannot change after this.",
        "submitted": "Submitted: {scope}, {state}",
        "progress": " ({progress}%)",
        "deployed_existing": "Accept it and go live from Retraining; until then the line keeps the current model.",
        "deployed_new": "A new product: reload models to select it in the top bar.",
        "reloaded_new": "Reloaded; select {scope} in the top bar.",
        "failed": "Training did not finish: {reason}",
        "retry": "Start training again",
        "restarting": "Restarting training...",
        "retry_hint": "Training resumes from where it stopped. The worker's output is logged at: {path}",
        "busy": "A new model is already training; start the next one when it finishes.",
        "yes_train": "Start training",
        "yes_discard": "Delete",
        "cancel": "Cancel",
        "go_retraining": "Go to Retraining",
        "reload": "Reload models",
        "blocked_inspection": "Stop inspection first",
        "blocked_auth": "Engineering access required",
        "launch_failed": "Could not open: {error}",
        "labelimg_failed": "LabelImg ended abnormally (code {code}): {detail}",
        "discard_confirm": "Delete this unsubmitted job and its images and labels?",
        "approve": "Approve deployment (PIN)",
        "decline": "Do not deploy",
        "open_report": "Full report",
        "report_title": "Training report: {scope}",
        "close": "Close",
        "report_missing": "The full report was not found.",
        "approve_title": "Approve the new model",
        "approve_confirm_new": "Deploy the new model for {scope} (weights {sha})?\nAfter it deploys, reload models to "
        "select it in the top bar.",
        "approve_confirm_existing": "Deploy the new model for {scope} (weights {sha})?\nThen accept it and go live from "
        "Retraining; until then the line keeps the current model.",
        "yes_approve": "Approve deployment",
        "decline_title": "Do not deploy",
        "decline_confirm": "Do not deploy the model this training produced for {scope}?\nTo deploy later, submit the "
        "training again.",
        "yes_decline": "Do not deploy",
        "approving": "Approved; starting the deployment...",
        "declined": "Not deployed; the line and its models are unchanged.",
        "decision_failed": "Could not record the decision: {error}",
    },
}

_STATE_TEXT = {
    "zh": {
        "queued": "排隊中",
        "preparing_dataset": "準備資料",
        "training": "訓練中",
        "evaluating": "評估中",
        "awaiting_approval": "等待同意部署",
        "declined": "不部署",
        "deploying": "部署中",
        "deployed": "已部署",
        "failed": "失敗",
        "cancelled": "已取消",
        "waiting_feedback": "未通過關卡",
        "unresponsive": "沒有回應",
    },
    "en": {},
}


class NewModelPage(QWidget):
    """The 新模型 tab of the engineering console."""

    #: Open 模型補訓 (where a deployed model is accepted and put live).
    retraining_requested = pyqtSignal()
    #: Reload the model catalogue so a newly deployed product appears.
    models_reload_requested = pyqtSignal()

    def __init__(self, *, language: str = "en", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = normalize_language(language)
        self._sources: NewModelSources | None = None
        self._job: NewModelJob | None = None
        self._progress: LabelProgress | None = None
        self._submitted: SubmittedJob | None = None
        self._labelimg_process: Any = None
        self._labelimg_reader: Any = None
        self._labelimg_tail: list[str] = []
        self._training_processes: list[tuple[Any, Any]] = []
        #: ``(job_id, started)`` while a retried worker has not reported yet.
        self._retry_pending: tuple[str, float] | None = None
        #: The new product whose models were reloaded from here, by job id.
        self._reloaded_job_id: str | None = None
        #: job_id -> target written into the deployed product's config, or
        #: ``None`` when its config already had one (nothing written).
        self._brightness_applied: dict[str, float | None] = {}
        self._position_applied: set[str] = set()
        #: job_id -> (first epoch seen, when); the pace estimate starts there.
        self._epoch_marks: dict[str, tuple[int, float]] = {}
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(_STATUS_POLL_MS)
        self._status_timer.timeout.connect(self._refresh_submitted)
        self._build()
        self.set_language(self._language)

    # -- wiring ----------------------------------------------------------------

    def set_sources(self, sources: NewModelSources | None) -> None:
        self._sources = sources
        self.refresh()

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        text = self._text
        self.title_label.setText(text("title"))
        self.subtitle_label.setText(text("subtitle"))
        self.refresh_button.setText(text("refresh"))
        self.step_titles[0].setText(text("step1"))
        self.step_titles[1].setText(text("step2"))
        self.step_titles[2].setText(text("step3"))
        self.step_titles[3].setText(text("step4"))
        self.existing_radio.setText(text("existing"))
        self.new_radio.setText(text("new"))
        self.product_caption.setText(text("product"))
        self.area_caption.setText(text("area"))
        self.classes_caption.setText(text("classes"))
        self.classes_edit.setPlaceholderText(text("classes_placeholder"))
        self.discard_button.setText(text("discard"))
        self.capture_button.setText(text("capture"))
        self.images_hint.setText(text("images_hint"))
        self.label_button.setText(text("label"))
        self.recount_button.setText(text("recount"))
        self.label_hint.setText(text("label_hint"))
        self.epochs_caption.setText(text("epochs"))
        self.epochs_hint.setText(text("epochs_hint"))
        self.minimum_label.setText(text("minimum").format(minimum=MIN_LABELLED_IMAGES))
        self.train_button.setText(text("train"))
        self.go_retraining_button.setText(text("go_retraining"))
        self.reload_button.setText(text("reload"))
        self.retry_button.setText(text("retry"))
        self.approve_button.setText(text("approve"))
        self.decline_button.setText(text("decline"))
        self.report_button.setText(text("open_report"))
        self._render()

    def refresh(self) -> None:
        """Re-read drafts, the newest submitted job and the product list."""
        sources = self._sources
        if sources is None:
            self._render()
            return
        try:
            drafts = load_draft_jobs(sources.training_data)
            self._job = drafts[0] if drafts else None
            self._submitted = latest_submitted_job(sources.training_data)
            scopes = list(sources.list_scopes())
        except OSError as exc:
            self._feedback(str(exc), "ng")
            return
        current = self.scope_combo.currentData()
        self.scope_combo.blockSignals(True)
        self.scope_combo.clear()
        for product, area in scopes:
            self.scope_combo.addItem(scope_display_text(product, area), (product, area))
        if current is not None:
            for index in range(self.scope_combo.count()):
                if self.scope_combo.itemData(index) == current:
                    self.scope_combo.setCurrentIndex(index)
        self.scope_combo.blockSignals(False)
        if not scopes:
            self.new_radio.setChecked(True)
        self._recount()
        self._load_existing_classes()
        self._apply_new_product_station_settings()
        self._render()
        self._sync_status_timer()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._sync_status_timer()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().hideEvent(event)
        self._status_timer.stop()

    # -- building ----------------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title_label = QLabel(self)
        self.title_label.setFont(theme.ui_font(14, bold=True))
        titles.addWidget(self.title_label)
        self.subtitle_label = QLabel(self)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        titles.addWidget(self.subtitle_label)
        header.addLayout(titles, 1)
        self.refresh_button = QPushButton(self)
        self.refresh_button.setObjectName("secondaryAction")
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button, 0, Qt.AlignTop)
        root.addLayout(header)

        self.feedback_label = QLabel(self)
        self.feedback_label.setWordWrap(True)
        self.feedback_label.hide()
        root.addWidget(self.feedback_label)
        # The job in training is what the page is about while it runs, so it
        # sits on top at full width, not in a corner of step 4.
        root.addWidget(self._build_job_card())

        self.step_titles: list[QLabel] = []
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(12)
        grid.addWidget(self._build_scope_card(), 0, 0)
        grid.addWidget(self._build_images_card(), 0, 1)
        grid.addWidget(self._build_label_card(), 1, 0)
        grid.addWidget(self._build_train_card(), 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)
        root.addStretch(1)

    def _card(self) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame(self)
        card.setObjectName("newModelCard")
        card.setStyleSheet(
            f"QFrame#newModelCard {{background:{theme.SURFACE};border:1px solid {theme.BORDER};border-radius:8px;}}"
            "QFrame#newModelCard QLabel {border:0;background:transparent;}"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        title = QLabel(card)
        title.setFont(theme.ui_font(12, bold=True))
        layout.addWidget(title)
        self.step_titles.append(title)
        return card, layout

    def _muted(self, parent: QWidget) -> QLabel:
        label = QLabel(parent)
        label.setWordWrap(True)
        label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        return label

    def _build_scope_card(self) -> QWidget:
        card, layout = self._card()
        self.kind_group = QButtonGroup(card)
        self.existing_radio = QRadioButton(card)
        self.new_radio = QRadioButton(card)
        self.kind_group.addButton(self.existing_radio)
        self.kind_group.addButton(self.new_radio)
        self.existing_radio.setChecked(True)
        self.existing_radio.toggled.connect(self._on_kind_changed)

        existing_row = QHBoxLayout()
        existing_row.addWidget(self.existing_radio)
        self.scope_combo = QComboBox(card)
        self.scope_combo.setMinimumWidth(180)
        self.scope_combo.currentIndexChanged.connect(self._on_kind_changed)
        existing_row.addWidget(self.scope_combo, 1)
        layout.addLayout(existing_row)

        new_row = QHBoxLayout()
        new_row.addWidget(self.new_radio)
        self.product_caption = QLabel(card)
        new_row.addWidget(self.product_caption)
        self.product_edit = QLineEdit(card)
        new_row.addWidget(self.product_edit, 1)
        self.area_caption = QLabel(card)
        new_row.addWidget(self.area_caption)
        self.area_edit = QLineEdit(card)
        self.area_edit.setMaximumWidth(90)
        self.area_edit.setText("A")
        new_row.addWidget(self.area_edit)
        layout.addLayout(new_row)

        classes_row = QHBoxLayout()
        self.classes_caption = QLabel(card)
        classes_row.addWidget(self.classes_caption)
        self.classes_edit = QLineEdit(card)
        classes_row.addWidget(self.classes_edit, 1)
        layout.addLayout(classes_row)
        self.classes_note = self._muted(card)
        layout.addWidget(self.classes_note)
        layout.addStretch(1)
        return card

    def _build_images_card(self) -> QWidget:
        card, layout = self._card()
        self.images_label = QLabel(card)
        self.images_label.setFont(theme.ui_font(12, bold=True))
        layout.addWidget(self.images_label)
        row = QHBoxLayout()
        self.pick_button = QPushButton(card)
        self.pick_button.setObjectName("primaryAction")
        self.pick_button.setMinimumHeight(40)
        self.pick_button.clicked.connect(self._pick_images)
        row.addWidget(self.pick_button)
        self.capture_button = QPushButton(card)
        self.capture_button.setObjectName("secondaryAction")
        self.capture_button.setMinimumHeight(40)
        self.capture_button.clicked.connect(self._capture_images)
        row.addWidget(self.capture_button)
        row.addStretch(1)
        layout.addLayout(row)
        # The split keeps each image's augmentations together but cannot tell two
        # images of one board apart, so where the images come from is said here.
        self.images_hint = self._muted(card)
        layout.addWidget(self.images_hint)
        self.discard_button = QPushButton(card)
        self.discard_button.setObjectName("statusBarLink")
        self.discard_button.clicked.connect(self._discard)
        layout.addWidget(self.discard_button, 0, Qt.AlignLeft)
        layout.addStretch(1)
        return card

    def _build_label_card(self) -> QWidget:
        card, layout = self._card()
        self.label_progress_label = QLabel(card)
        self.label_progress_label.setFont(theme.ui_font(12, bold=True))
        self.label_progress_label.setWordWrap(True)
        layout.addWidget(self.label_progress_label)
        self.problems_label = QLabel(card)
        self.problems_label.setWordWrap(True)
        self.problems_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.problems_label.hide()
        layout.addWidget(self.problems_label)
        row = QHBoxLayout()
        self.label_button = QPushButton(card)
        self.label_button.setObjectName("primaryAction")
        self.label_button.setMinimumHeight(40)
        self.label_button.clicked.connect(self._start_labelling)
        row.addWidget(self.label_button)
        self.recount_button = QPushButton(card)
        self.recount_button.setObjectName("secondaryAction")
        self.recount_button.clicked.connect(lambda: (self._recount(), self._render()))
        row.addWidget(self.recount_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.label_hint = self._muted(card)
        layout.addWidget(self.label_hint)
        layout.addStretch(1)
        return card

    def _build_train_card(self) -> QWidget:
        card, layout = self._card()
        row = QHBoxLayout()
        self.epochs_caption = QLabel(card)
        row.addWidget(self.epochs_caption)
        self.epochs_spin = QSpinBox(card)
        self.epochs_spin.setRange(20, 300)
        self.epochs_spin.setValue(DEFAULT_EPOCHS)
        row.addWidget(self.epochs_spin)
        row.addStretch(1)
        layout.addLayout(row)
        self.epochs_hint = self._muted(card)
        layout.addWidget(self.epochs_hint)
        self.minimum_label = self._muted(card)
        layout.addWidget(self.minimum_label)
        self.train_button = QPushButton(card)
        self.train_button.setObjectName("primaryAction")
        self.train_button.setMinimumHeight(44)
        self.train_button.clicked.connect(self._submit)
        layout.addWidget(self.train_button, 0, Qt.AlignLeft)
        layout.addStretch(1)
        return card

    def _build_job_card(self) -> QWidget:
        """The newest submitted job: where it is, how long is left, what next."""
        card = QFrame(self)
        card.setObjectName("newModelJobCard")
        self.job_card = card
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        self.status_label = QLabel(card)
        self.status_label.setWordWrap(True)
        self.status_label.setFont(theme.ui_font(11, bold=True))
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status_label)
        self.job_progress = QProgressBar(card)
        self.job_progress.setRange(0, 100)
        self.job_progress.setTextVisible(True)
        self.job_progress.setFixedHeight(14)
        layout.addWidget(self.job_progress)
        actions = QHBoxLayout()
        self.go_retraining_button = QPushButton(card)
        self.go_retraining_button.setObjectName("secondaryAction")
        self.go_retraining_button.clicked.connect(self.retraining_requested.emit)
        actions.addWidget(self.go_retraining_button)
        self.reload_button = QPushButton(card)
        self.reload_button.setObjectName("secondaryAction")
        self.reload_button.clicked.connect(self._request_reload)
        actions.addWidget(self.reload_button)
        self.retry_button = QPushButton(card)
        self.retry_button.setObjectName("primaryAction")
        self.retry_button.clicked.connect(self._retry)
        actions.addWidget(self.retry_button)
        # A candidate awaiting approval: deploy it, refuse it, or read the report first.
        self.approve_button = QPushButton(card)
        self.approve_button.setObjectName("primaryAction")
        self.approve_button.clicked.connect(self._approve_deploy)
        actions.addWidget(self.approve_button)
        self.decline_button = QPushButton(card)
        self.decline_button.setObjectName("secondaryAction")
        self.decline_button.clicked.connect(self._decline_deploy)
        actions.addWidget(self.decline_button)
        self.report_button = QPushButton(card)
        self.report_button.setObjectName("secondaryAction")
        self.report_button.clicked.connect(self._open_report)
        actions.addWidget(self.report_button)
        actions.addStretch(1)
        layout.addLayout(actions)
        card.hide()
        return card

    # -- step 1: product and classes -----------------------------------------------

    def _on_kind_changed(self, _checked: bool = False) -> None:
        self._load_existing_classes()
        self._render()

    def _load_existing_classes(self) -> None:
        """Fill the classes from the deployed model of the chosen product."""
        if self._job is not None or not self.existing_radio.isChecked():
            return
        data = self.scope_combo.currentData()
        names: Sequence[str] = ()
        if self._sources is not None and isinstance(data, tuple):
            try:
                names = tuple(self._sources.class_names_for(*data))
            except Exception as exc:  # noqa: BLE001 - unreadable means "ask"
                logger.warning("Class names for %s are unreadable: %s", data, exc)
                names = ()
        self._existing_names = tuple(names)
        self.classes_edit.setText(", ".join(names))

    def _requested_scope(self) -> tuple[str, str, list[str]]:
        if self.existing_radio.isChecked():
            data = self.scope_combo.currentData()
            if not isinstance(data, tuple):
                raise NewModelJobError("請先選擇產品")
            product, area = data
        else:
            product, area = self.product_edit.text(), self.area_edit.text()
        names = [name.strip() for name in self.classes_edit.text().split(",")]
        return product, area, names

    # -- step 2: images ------------------------------------------------------------------

    def _pick_images(self) -> None:
        if not self._writable():
            return
        patterns = " ".join(f"*{suffix}" for suffix in IMAGE_SUFFIXES)
        files, _filter = QFileDialog.getOpenFileNames(
            self, self._text("pick"), "", f"Images ({patterns})"
        )
        if files:
            self.add_picked_images([Path(file) for file in files])

    def add_picked_images(self, files: Sequence[Path]) -> None:
        """Start the job with these images, or add them to the open draft."""
        if not files or not self._writable():
            return
        try:
            if self._job is None:
                product, area, names = self._requested_scope()
                self._job = create_new_model_job(
                    self._sources.training_data,
                    product=product,
                    area=area,
                    class_names=names,
                    images=files,
                    existing_product=self.existing_radio.isChecked(),
                )
            else:
                add_images(self._job, files)
        except (NewModelJobError, OSError) as exc:
            self._feedback(str(exc), "ng")
            return
        self._feedback("", "")
        self._recount()
        self._render()

    def _capture_images(self) -> None:
        """Take photos with the station camera and add them like picked ones."""
        sources = self._sources
        if sources is None or sources.open_camera_capture is None or not self._writable():
            return
        try:
            request = self._capture_request()
        except NewModelJobError as exc:
            self._feedback(str(exc), "ng")
            return
        if not sources.camera_ready():
            self._feedback(self._text("camera_unavailable"), "warn")
            return
        try:
            result = sources.open_camera_capture(request, self)
        except StationCaptureError as exc:
            self._feedback(self._text("capture_failed").format(error=exc), "ng")
            return
        photos = list(result.photos)
        if not photos:
            return
        self.add_picked_images(photos)
        if self._job is None or not self.feedback_label.isHidden():
            return  # the job refused them; the originals stay in the capture folder
        self._record_capture_brightness(result.adjustment, photos)

    def _record_capture_brightness(self, adjustment: ExposureAdjustment | None, photos: Sequence[Path]) -> None:
        """The draft keeps the brightness its camera photos were taken at."""
        target = "-"
        if adjustment is not None:
            target = f"{adjustment.target.target_luma:g}"
            try:
                record_station_calibration(
                    self._job,
                    target_luma=adjustment.target.target_luma,
                    tolerance=adjustment.target.tolerance,
                    exposure_time=adjustment.exposure_time,
                    gain=adjustment.gain,
                )
            except (NewModelJobError, OSError, ValueError) as exc:
                self._feedback(str(exc), "ng")
                return
        self._feedback(
            self._text("capture_added").format(count=len(photos), target=target, folder=photos[-1].parent), "ok"
        )

    def _capture_request(self) -> CaptureRequest:
        """Who the photos are for, checked before the camera is touched.

        Thirty photos must not be taken only for the job to refuse the
        product name or the classes afterwards. A draft whose earlier photos
        fixed a brightness passes it on, so the new ones match.
        """
        job = self._job
        if job is not None:
            return CaptureRequest(job.product, job.area, job.existing_product, station_calibration(job))
        product, area, names = self._requested_scope()
        normalize_class_names(names)
        return CaptureRequest(
            validate_segment(product, "產品名稱"),
            validate_segment(area, "工位"),
            self.existing_radio.isChecked(),
        )

    def _apply_new_product_station_settings(self) -> None:
        """A deployed new product gets its station settings, once, in an engineering session.

        The brightness its photos were taken at (camera photos only; see
        ``apply_station_calibration``) and an explicit "position check off"
        (every new product; see ``apply_new_product_position_disabled``).
        """
        submitted = self._submitted
        sources = self._sources
        if submitted is None or sources is None or submitted.state != "deployed":
            return
        job = submitted.job
        if job.existing_product or not sources.is_authorized():
            return
        self._apply_capture_brightness(job, sources)
        self._apply_position_disabled(job, sources)

    def _apply_position_disabled(self, job: NewModelJob, sources: Any) -> None:
        if job.job_id in self._position_applied:
            return
        try:
            apply_new_product_position_disabled(job, sources.models_dir)
        except (ModelConfigEditError, OSError, ValueError) as exc:
            self._feedback(self._text("position_failed").format(error=exc), "ng")
            return
        self._position_applied.add(job.job_id)

    def _apply_capture_brightness(self, job: NewModelJob, sources: Any) -> None:
        if job.job_id in self._brightness_applied:
            return
        calibration = station_calibration(job)
        if calibration is None:
            return
        try:
            written = apply_station_calibration(job, sources.models_dir)
        except (ModelConfigEditError, OSError, ValueError) as exc:
            target = f"{calibration['target_luma']:g}"
            self._feedback(self._text("brightness_failed").format(error=exc, target=target), "ng")
            return
        self._brightness_applied[job.job_id] = calibration["target_luma"] if written else None

    def _discard(self) -> None:
        job = self._job
        if job is None or not self._writable():
            return
        if not self._confirm(self._text("discard"), self._text("discard_confirm"), self._text("yes_discard")):
            return
        try:
            discard_draft(job)
        except (NewModelJobError, OSError) as exc:
            self._feedback(str(exc), "ng")
            return
        self._job = None
        self.refresh()

    # -- step 3: labelling ------------------------------------------------------------

    def _start_labelling(self) -> None:
        job = self._job
        if job is None or self._labelimg_process is not None or not self._writable():
            return
        try:
            request = write_annotation_request(job)
            process = self._sources.launch_labelimg(request)
        except Exception as exc:  # noqa: BLE001 - any launch failure is shown, not raised
            self._feedback(self._text("launch_failed").format(error=exc), "ng")
            return
        self._feedback("", "")
        self._labelimg_process = process
        self._labelimg_tail = []
        self._labelimg_reader = self._read_output(process, self._on_labelimg_line, self._on_labelimg_closed)
        self._render()

    def _on_labelimg_line(self, line: str) -> None:
        self._labelimg_tail = (self._labelimg_tail + [line])[-5:]

    def _on_labelimg_closed(self, code: int) -> None:
        self._labelimg_process = None
        self._labelimg_reader = None
        if code != 0:
            detail = self._labelimg_tail[-1] if self._labelimg_tail else ""
            self._feedback(self._text("labelimg_failed").format(code=code, detail=detail), "ng")
        self._recount()
        self._render()

    def _recount(self) -> None:
        self._progress = label_progress(self._job) if self._job is not None else None

    # -- step 4: training --------------------------------------------------------------

    def _submit(self) -> None:
        job = self._job
        progress = self._progress
        if job is None or progress is None or not progress.ready or not self._writable():
            return
        scope = scope_display_text(job.product, job.area)
        if not self._confirm(
            self._text("confirm_title"),
            self._text("confirm").format(scope=scope, count=progress.labelled),
            self._text("yes_train"),
        ):
            return
        sources = self._sources
        try:
            handoff = submit_new_model_job(
                job,
                inference_models_dir=sources.models_dir,
                inference_station_data_dir=sources.station_data,
                inference_project_root=sources.project_root,
                epochs=self.epochs_spin.value(),
            )
            self._start_worker(handoff)
        except Exception as exc:  # noqa: BLE001 - shown on the page, never raised into Qt
            self._feedback(str(exc), "ng")
            self.refresh()
            return
        self._job = None
        self._reset_scope_fields()
        self._feedback("", "")
        self.refresh()

    def _request_reload(self) -> None:
        submitted = self._submitted
        self._reloaded_job_id = submitted.job.job_id if submitted is not None else None
        self.models_reload_requested.emit()
        self._render()

    def _retry(self) -> None:
        submitted = self._submitted
        if submitted is None or not submitted.retryable or not self._writable():
            return
        try:
            self._start_worker(submitted.handoff_path)
        except Exception as exc:  # noqa: BLE001 - shown on the page, never raised into Qt
            self._feedback(self._text("launch_failed").format(error=exc), "ng")
            return
        self._retry_pending = (submitted.job.job_id, time.monotonic())
        self._feedback("", "")
        self._refresh_submitted()

    def _approve_deploy(self) -> None:
        """Record the approval of the evaluated weights, then start the deploy.

        The approval names the weights' sha256; the training side deploys only
        those and refuses if they changed (Yolo11_auto_train operator_approval).
        """
        submitted = self._submitted
        if submitted is None or not submitted.awaiting_approval or not self._writable():
            return
        scope = scope_display_text(submitted.job.product, submitted.job.area)
        key = "approve_confirm_existing" if submitted.job.existing_product else "approve_confirm_new"
        question = self._text(key).format(scope=scope, sha=candidate_sha(submitted.candidate))
        if not self._confirm(self._text("approve_title"), question, self._text("yes_approve")):
            return
        try:
            request_deploy_decision(submitted.handoff_path.with_name("status.json"), job_id=submitted.job.job_id, approve=True)
            self._start_worker(submitted.handoff_path)
        except (RuntimeError, OSError) as exc:  # OperatorJobControlError, TrainingLaunchError
            # A launch that fails leaves the approval pending; pressing again reuses it.
            self._feedback(self._text("decision_failed").format(error=exc), "ng")
            return
        self._retry_pending = (submitted.job.job_id, time.monotonic())
        self._feedback("", "")
        self._refresh_submitted()

    def _decline_deploy(self) -> None:
        """不部署: recorded on the job; nothing is started and nothing changes."""
        submitted = self._submitted
        if submitted is None or not submitted.awaiting_approval or not self._writable():
            return
        scope = scope_display_text(submitted.job.product, submitted.job.area)
        if not self._confirm(
            self._text("decline_title"), self._text("decline_confirm").format(scope=scope), self._text("yes_decline")
        ):
            return
        try:
            request_deploy_decision(submitted.handoff_path.with_name("status.json"), job_id=submitted.job.job_id, approve=False)
        except OperatorJobControlError as exc:
            self._feedback(self._text("decision_failed").format(error=exc), "ng")
            return
        self._feedback("", "")
        self._refresh_submitted()

    def _open_report(self) -> None:
        submitted = self._submitted
        report = candidate_report(submitted.candidate) if submitted is not None else None
        if report is None:
            self._feedback(self._text("report_missing"), "warn")
            return
        from app.gui.report_viewer_dialog import ReportViewerDialog

        scope = scope_display_text(submitted.job.product, submitted.job.area)
        ReportViewerDialog(
            report, title=self._text("report_title").format(scope=scope), close_text=self._text("close"), parent=self
        ).exec_()

    def _start_worker(self, handoff: Path) -> None:
        """Launch training for ``handoff`` and keep its output beside the job.

        A worker that dies natively (this station has segfaulted mid-epoch
        under memory pressure) writes no Python traceback anywhere; its own
        console output is the only record, so it is kept, not discarded.
        """
        process = self._sources.launch_training(handoff)
        log_path = Path(handoff).parent / "worker.log"
        handle: IO[str] | None
        try:
            handle = log_path.open("a", encoding="utf-8")
        except OSError:
            handle = None

        def on_line(line: str) -> None:
            if handle is not None:
                handle.write(line + "\n")
                handle.flush()

        def on_done(code: int) -> None:
            if handle is not None:
                handle.write(f"[worker exited with code {code}]\n")
                handle.close()
            # Its status file is final now, whatever it says.
            self._retry_pending = None
            self._refresh_submitted()

        reader = self._read_output(process, on_line, on_done)
        if reader is None and handle is not None:
            handle.close()
        self._training_processes.append((process, reader))

    def _reset_scope_fields(self) -> None:
        self.product_edit.clear()
        self.area_edit.setText("A")
        self.existing_radio.setChecked(True)
        self._load_existing_classes()

    def _confirm(self, title: str, text: str, accept_label: str) -> bool:
        box = QMessageBox(QMessageBox.Question, title, text, parent=self)
        accept = box.addButton(accept_label, QMessageBox.AcceptRole)
        box.addButton(self._text("cancel"), QMessageBox.RejectRole)
        box.setDefaultButton(accept)
        box.exec_()
        return box.clickedButton() is accept

    def _refresh_submitted(self) -> None:
        if self._sources is None:
            return
        self._submitted = self._with_pending_retry(latest_submitted_job(self._sources.training_data))
        self._note_epoch(self._submitted)
        self._apply_new_product_station_settings()
        self._render()
        self._sync_status_timer()

    def _note_epoch(self, submitted: SubmittedJob | None, now: float | None = None) -> None:
        if submitted is None:
            return
        match = _EPOCH_RE.search(submitted.message)
        if match and submitted.job.job_id not in self._epoch_marks:
            self._epoch_marks[submitted.job.job_id] = (int(match.group(1)), time.monotonic() if now is None else now)

    def _remaining_text(self, submitted: SubmittedJob, now: float | None = None) -> str:
        """``，預估還要約 N 分鐘`` once two epochs have been seen, else empty.

        Measured on this run rather than assumed: the same job takes minutes
        on a GPU and hours on this station's CPU.
        """
        match = _EPOCH_RE.search(submitted.message)
        mark = self._epoch_marks.get(submitted.job.job_id)
        if not match or mark is None:
            return ""
        current, total = int(match.group(1)), int(match.group(2))
        first, since = mark
        if current <= first:
            return ""
        seconds_per_epoch = ((time.monotonic() if now is None else now) - since) / (current - first)
        remaining = max(0.0, (total - current + 1) * seconds_per_epoch)
        if remaining >= 90 * 60:
            return self._text("eta_hours").format(hours=remaining / 3600)
        return self._text("eta_minutes").format(minutes=max(1, round(remaining / 60)))

    def _with_pending_retry(self, submitted: SubmittedJob | None) -> SubmittedJob | None:
        """Until a restarted worker writes its first status, show it starting.

        A retried job still reads as failed, and an approved one as awaiting
        approval, until the new worker's first write (the launcher's runtime
        check alone takes ~10 s).
        """
        pending = self._retry_pending
        if submitted is None or pending is None or submitted.job.job_id != pending[0]:
            return submitted
        waiting = submitted.state in _RETRYABLE_STATES or submitted.awaiting_approval
        if not waiting or time.monotonic() - pending[1] > _RETRY_GRACE_S:
            self._retry_pending = None
            return submitted
        if submitted.awaiting_approval:
            return replace(submitted, state="deploying", message=self._text("approving"), error="")
        return replace(submitted, state="queued", progress=0, message=self._text("restarting"), error="")

    def _sync_status_timer(self) -> None:
        # Awaiting approval, nothing runs until the engineer acts on this page.
        active = (
            self._submitted is not None and not self._submitted.finished and not self._submitted.awaiting_approval
        )
        if active and self.isVisible():
            self._status_timer.start()
        else:
            self._status_timer.stop()

    # -- helpers -----------------------------------------------------------------------

    def _read_output(self, process: Any, on_line: Callable[[str], None], on_done: Callable[[int], None]) -> Any:
        """Drain a launched process so its pipe never blocks it; report its end."""
        if process is None or getattr(process, "stdout", None) is None:
            return None
        from app.gui.training_launcher import WorkerOutputReader

        reader = WorkerOutputReader(process)
        reader.line_ready.connect(on_line)
        reader.finished_with_code.connect(on_done)
        reader.start()
        return reader

    def _writable(self) -> bool:
        sources = self._sources
        if sources is None:
            return False
        if sources.is_inspection_running():
            self._feedback(self._text("blocked_inspection"), "warn")
            return False
        if not sources.is_authorized():
            self._feedback(self._text("blocked_auth"), "warn")
            return False
        return True

    def _show_draft_scope(self, job: NewModelJob) -> None:
        """Step 1 shows the draft's own product, not whatever the form last held.

        A draft found again on reopening left the form at its defaults
        (現有產品 · Cable1 · A) while the job was another product, and the only
        trace of the real one was a grey caption.
        """
        widgets = (self.existing_radio, self.new_radio, self.scope_combo, self.product_edit, self.area_edit)
        for widget in widgets:
            widget.blockSignals(True)
        try:
            if job.existing_product:
                self.existing_radio.setChecked(True)
                index = next(
                    (i for i in range(self.scope_combo.count()) if self.scope_combo.itemData(i) == (job.product, job.area)),
                    -1,
                )
                if index >= 0:
                    self.scope_combo.setCurrentIndex(index)
                self.product_edit.clear()
            else:
                self.new_radio.setChecked(True)
                self.product_edit.setText(job.product)
                self.area_edit.setText(job.area)
        finally:
            for widget in widgets:
                widget.blockSignals(False)

    def _feedback(self, message: str, tone_name: str) -> None:
        if not message:
            self.feedback_label.hide()
            return
        palette = theme.tone(tone_name)
        self.feedback_label.setStyleSheet(
            f"background:{palette.soft};color:{palette.on_soft};border:1px solid {palette.border};"
            "border-radius:6px;padding:8px 12px;"
        )
        self.feedback_label.setText(message)
        self.feedback_label.show()

    def _text(self, key: str) -> str:
        return _T[self._language].get(key, _T["en"].get(key, key))

    # -- rendering -----------------------------------------------------------------------

    def _render(self) -> None:
        job = self._job
        has_sources = self._sources is not None
        locked = job is not None
        if locked:
            self._show_draft_scope(job)
        existing = self.existing_radio.isChecked()

        # Step 1: editable until the job exists, then a record of what it is.
        for widget in (self.existing_radio, self.new_radio):
            widget.setEnabled(has_sources and not locked)
        self.scope_combo.setEnabled(has_sources and not locked and existing)
        self.product_edit.setEnabled(has_sources and not locked and not existing)
        self.area_edit.setEnabled(has_sources and not locked and not existing)
        existing_names = getattr(self, "_existing_names", ())
        classes_editable = not locked and (not existing or not existing_names)
        self.classes_edit.setEnabled(has_sources and classes_editable)
        if locked:
            self.classes_edit.setText(", ".join(job.class_names))
            self.classes_note.setText(
                self._text("draft_locked").format(scope=scope_display_text(job.product, job.area))
            )
        elif existing and existing_names:
            self.classes_note.setText(self._text("classes_locked").format(names="、".join(existing_names)))
        elif existing:
            self.classes_note.setText(self._text("classes_unreadable"))
        else:
            self.classes_note.setText("")

        # Step 2.
        images = len(job.images()) if job is not None else 0
        self.images_label.setText(
            self._text("images_count").format(count=images) if images else self._text("images_none")
        )
        self.pick_button.setText(self._text("pick_more" if locked else "pick"))
        busy = self._submitted is not None and not self._submitted.finished
        self.pick_button.setEnabled(has_sources and self._labelimg_process is None and (locked or not busy))
        can_capture = has_sources and self._sources.open_camera_capture is not None
        self.capture_button.setVisible(can_capture)
        self.capture_button.setEnabled(can_capture and self.pick_button.isEnabled())
        if busy and not locked:
            self.images_label.setText(self._text("busy"))
        self.discard_button.setVisible(locked)

        # Step 3.
        progress = self._progress
        labelling = self._labelimg_process is not None
        if labelling:
            self.label_progress_label.setText(self._text("labelling"))
        elif progress is not None and progress.total:
            text = self._text("label_progress").format(labelled=progress.labelled, total=progress.total)
            if progress.empty:
                text += self._text("label_empty").format(empty=progress.empty)
            if progress.unlabelled:
                text += self._text("label_unlabelled").format(count=progress.unlabelled)
            self.label_progress_label.setText(text)
        else:
            self.label_progress_label.setText("—")
        if progress is not None and progress.problems:
            shown = "\n".join(progress.problems[:6])
            more = f"\n…（+{len(progress.problems) - 6}）" if len(progress.problems) > 6 else ""
            self.problems_label.setText(
                self._text("label_problems").format(count=len(progress.problems)) + "\n" + shown + more
            )
            self.problems_label.setStyleSheet(f"color:{theme.NG.on_soft};")
            self.problems_label.show()
        else:
            self.problems_label.hide()
        self.label_button.setEnabled(locked and images > 0 and not labelling)
        self.recount_button.setEnabled(locked and not labelling)

        # Step 4.
        ready = progress is not None and progress.ready and not labelling
        self.train_button.setEnabled(has_sources and locked and ready)
        self.epochs_spin.setEnabled(locked)
        self._render_submitted()

    def _render_submitted(self) -> None:
        submitted = self._submitted
        for button in (
            self.go_retraining_button,
            self.reload_button,
            self.retry_button,
            self.approve_button,
            self.decline_button,
            self.report_button,
        ):
            button.hide()
        if submitted is None:
            self.job_card.hide()
            return
        job = submitted.job
        scope = scope_display_text(job.product, job.area)
        state = _STATE_TEXT.get(self._language, {}).get(submitted.state, submitted.state)
        text = self._text("submitted").format(scope=scope, state=state)
        # Awaiting approval nothing is running, so no progress is shown.
        running = not submitted.finished and not submitted.awaiting_approval
        if running:
            text += self._text("progress").format(progress=submitted.progress)
        detail, tone_name = self._submitted_detail(submitted, scope)
        if detail:
            text += "\n" + detail
        palette = theme.tone(tone_name)
        self.job_card.setStyleSheet(
            f"QFrame#newModelJobCard {{background:{palette.soft};border:1px solid {palette.border};"
            f"border-left:4px solid {palette.fill};border-radius:8px;}}"
            "QFrame#newModelJobCard QLabel {background:transparent;border:0;}"
        )
        self.status_label.setStyleSheet(f"color:{palette.on_soft};")
        self.status_label.setText(text)
        self.job_progress.setValue(submitted.progress)
        self.job_progress.setVisible(running)
        self.status_label.show()
        self.job_card.show()

    def _submitted_detail(self, submitted: SubmittedJob, scope: str) -> tuple[str, str]:
        """The state's own lines and tone; shows the buttons that state offers."""
        job = submitted.job
        if submitted.state == "deployed":
            existing = job.existing_product
            reloaded = not existing and self._reloaded_job_id == job.job_id
            lines = [
                self._text("reloaded_new").format(scope=scope)
                if reloaded
                else self._text("deployed_existing" if existing else "deployed_new")
            ]
            written = self._brightness_applied.get(job.job_id)
            if written is not None:
                lines.append(self._text("brightness_written").format(target=f"{written:g}"))
            self.go_retraining_button.setVisible(existing)
            self.reload_button.setVisible(not existing and not reloaded)
            return "\n".join(lines), "ok"
        if submitted.awaiting_approval:
            self.approve_button.show()
            self.decline_button.show()
            self.report_button.setVisible(candidate_report(submitted.candidate) is not None)
            return "\n".join(approval_summary_lines(submitted.candidate, self._language)), "warn"
        if submitted.state == "declined":
            return self._text("declined"), "neutral"
        if submitted.finished:
            lines = [self._text("failed").format(reason=submitted.error or submitted.message)]
            if submitted.retryable:
                log_path = submitted.handoff_path.parent / "worker.log"
                lines.append(self._text("retry_hint").format(path=log_path))
                self.retry_button.show()
            return "\n".join(lines), "ng"
        if submitted.message:
            return submitted.message + self._remaining_text(submitted), "info"
        return "", "info"
