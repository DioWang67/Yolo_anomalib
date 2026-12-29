"""Operator status, reconnect, and safe-stop screen for model update jobs."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.gui import theme
from app.gui.dialog_geometry import configure_responsive_dialog
from app.gui.training_launcher import (
    TrainingLaunchError,
    WorkerOutputReader,
    launch_retraining_worker,
)
from core.services.deployment_liveness import (
    DeploymentLiveness,
    DeploymentLivenessReader,
    DeploymentLivenessReport,
    UnknownCause,
)
from tools.operator_job_control import (
    OperatorJobControlError,
    deploy_declined,
    request_operator_job_cancel,
)
from tools.process_liveness import heartbeat_is_stale, is_process_active
from tools.record_visibility import hide_record, load_hidden_record_ids

logger = logging.getLogger(__name__)

STATE_LABELS = {
    "queued": ("等待處理", "Queued"),
    "waiting_feedback": ("累積改善案例", "Collecting corrective cases"),
    "waiting_annotation": ("等待補標", "Waiting for annotation"),
    "preparing_dataset": ("準備資料", "Preparing dataset"),
    "training": ("模型訓練", "Training"),
    "evaluating": ("品質驗證", "Evaluating"),
    # A new-model job whose evaluation passed; nothing is deployed until an
    # engineer approves it on the 新模型 page (or declines it).
    "awaiting_approval": ("等待同意部署", "Awaiting approval to deploy"),
    "declined": ("不部署", "Not deployed"),
    "deploying": ("部署模型", "Deploying"),
    "deployed": ("部署完成", "Deployed"),
    "failed": ("失敗", "Failed"),
    "cancelled": ("已停止", "Cancelled"),
    "cancelling": ("安全停止中", "Stopping safely"),
    "unresponsive": ("心跳中斷", "Heartbeat lost"),
    "invalid": ("紀錄損壞", "Invalid record"),
    "unknown": ("等待回報", "Awaiting status"),
}

STATE_COLORS = {
    "deployed": f"{theme.OK.soft}",
    "failed": f"{theme.NG.soft}",
    "cancelled": f"{theme.CANVAS}",
    "cancelling": f"{theme.WARN.soft}",
    "unresponsive": f"{theme.NG.soft}",
    "waiting_annotation": f"{theme.WARN.soft}",
    "waiting_feedback": f"{theme.WARN.soft}",
    "training": f"{theme.PRIMARY_SOFT}",
    "evaluating": f"{theme.PRIMARY_SOFT}",
    "awaiting_approval": f"{theme.WARN.soft}",
    "declined": f"{theme.CANVAS}",
    "deploying": f"{theme.OK.soft}",
    "invalid": f"{theme.NG.soft}",
}

OPERATOR_WORKFLOW_STEPS = (
    ("接收資料", "Receive data"),
    ("補齊標註", "Complete labels"),
    ("補訓模型", "Retrain model"),
    ("品質驗證", "Quality check"),
    ("安全部署", "Safe deployment"),
)

STATE_STEP_INDEX = {
    "queued": 0,
    "waiting_feedback": 0,
    "waiting_annotation": 1,
    "preparing_dataset": 2,
    "training": 2,
    "evaluating": 3,
    "awaiting_approval": 3,
    "deploying": 4,
    "deployed": 4,
    "cancelling": 2,
    "unresponsive": 2,
}

TASK_STEP_INDEX = {
    "dataset_lint": 2,
    "dataset_readiness": 2,
    "dataset_splitter": 2,
    "yolo_augmentation": 2,
    "yolo_train": 2,
    "yolo_evaluation": 3,
    "deploy": 4,
}

LIVENESS_NOTICE_STYLES = {
    DeploymentLiveness.AWAITING_RELEASE: (
        f"background: {theme.WARN.soft}; color: {theme.WARN.on_soft}; border: 1px solid {theme.WARN.border}; "
        "border-radius: 6px; padding: 8px 10px; font-weight: 600;"
    ),
    DeploymentLiveness.LIVE: (
        f"background: {theme.OK.soft}; color: {theme.OK.on_soft}; border: 1px solid {theme.OK.border}; "
        "border-radius: 6px; padding: 8px 10px;"
    ),
    DeploymentLiveness.NO_ACTIVE_RELEASE: (
        f"background: {theme.PRIMARY_SOFT}; color: {theme.PRIMARY}; border: 1px solid {theme.AUX_BLUE}; "
        "border-radius: 6px; padding: 8px 10px;"
    ),
    DeploymentLiveness.UNKNOWN: (
        f"background: {theme.CANVAS}; color: {theme.TEXT}; border: 1px solid {theme.BORDER}; "
        "border-radius: 6px; padding: 8px 10px;"
    ),
}

# Same wash as the other "needs a person" states, so the row stops reading as done.
AWAITING_RELEASE_ROW_COLOR = f"{theme.WARN.soft}"

UNKNOWN_LIVENESS_REASONS = {
    UnknownCause.INVALID_TARGET: ("產品或區域名稱無效", "the product or area name is invalid"),
    UnknownCause.NOT_DEPLOYED: ("找不到這個產品的部署紀錄", "no deployment record was found for this target"),
    UnknownCause.MANIFEST_UNREADABLE: ("部署紀錄無法讀取", "the deployment record cannot be read"),
    UnknownCause.RELEASE_UNREADABLE: ("啟用中的發版無法通過驗證", "the active release failed verification"),
    UnknownCause.RELEASE_WITHOUT_YOLO: ("啟用中的發版沒有 YOLO 模型", "the active release has no YOLO model"),
}

JOB_ROLE = Qt.UserRole
JOB_PAGE_SIZE = 100
NORMAL_REFRESH_INTERVAL_MS = 3000
LARGE_HISTORY_REFRESH_INTERVAL_MS = 15000
CLEARABLE_JOB_STATES = frozenset(
    {"deployed", "failed", "cancelled", "invalid", "waiting_feedback", "declined"}
)
RESUMABLE_JOB_STATES = frozenset(
    {"queued", "waiting_annotation", "failed", "cancelled"}
)
# A data shortage is not resumable: the operator has to collect more cases and
# submit a new batch. Offering that as the next step keeps the dead end out of
# the workflow instead of leaving a disabled button with no explanation.
COLLECT_MORE_JOB_STATES = frozenset({"waiting_feedback"})
PROCESS_BOUND_JOB_STATES = frozenset(
    {
        "queued",
        "waiting_annotation",
        "preparing_dataset",
        "training",
        "evaluating",
        "deploying",
        "cancelling",
        "unresponsive",
    }
)
POSITION_MODE_LABELS = {
    "auto": ("自動判斷", "Auto"),
    "yolo_only": ("僅 YOLO", "YOLO only"),
    "calibrate_validate": (
        "YOLO＋位置校正與驗證",
        "YOLO + position calibration/validation",
    ),
}
POSITION_ACTIVATION_LABELS = {
    "preserve": ("保留現場狀態", "Preserve station state"),
    "enable_after_gate": ("驗證通過後啟用", "Enable after gate"),
}


@dataclass(frozen=True)
class ModelUpdateJob:
    """One shared model update status record."""

    job_id: str
    state: str
    product: str
    area: str
    created_at: datetime | None
    updated_at: datetime | None
    progress: int
    ready_count: int
    pending_count: int
    message: str
    current_task: str
    error: str
    handoff_path: Path
    status_path: Path
    training_process_id: int
    training_process_host: str
    heartbeat_at: datetime | None
    cancel_request_pending: bool
    batch_version: str = ""
    epochs: int = 0
    augmentations_per_image: int = 0
    batch: int = 0
    imgsz: int = 0
    position_training_mode: str = "auto"
    position_activation: str = "preserve"
    #: Recorded by the training side when the job reaches "deployed" and the
    #: station's manifest is this job's; empty for older jobs.
    deployed_version: str = ""
    deployed_weight_sha256: str = ""
    #: "retrain", or "new_model" for a model trained from scratch (新模型).
    job_kind: str = "retrain"
    #: What an "awaiting_approval" job's evaluation judged (weights, sha256,
    #: evaluation result, report); empty otherwise.
    candidate: dict[str, Any] = field(default_factory=dict)


def _job_dirs(root: Path) -> list[Path]:
    """Every operator job folder: retraining jobs, then each new-model job's.

    A new-model job keeps its own data root under ``new_models/<job_id>`` so
    its images never mix with the accumulated retraining set; its job folder
    sits inside that root, and is listed here so progress, liveness and the
    accept-and-go-live steps treat it like any other job.
    """
    roots = [root / ".operator_handoff" / "jobs"]
    new_models = root / "new_models"
    if new_models.is_dir():
        roots.extend(
            job_root / ".operator_handoff" / "jobs"
            for job_root in sorted(new_models.iterdir())
            if job_root.is_dir()
        )
    return [
        job_dir
        for jobs_root in roots
        if jobs_root.is_dir()
        for job_dir in jobs_root.iterdir()
        if job_dir.is_dir()
    ]


def workflow_step_index(state: str, current_task: str = "") -> int:
    """Map a shared job state to the stable operator workflow step."""
    normalized_state = str(state or "unknown").strip().lower()
    normalized_task = str(current_task or "").strip().lower()
    if normalized_state in {"failed", "cancelled", "cancelling", "unresponsive"}:
        return TASK_STEP_INDEX.get(normalized_task, 0)
    return STATE_STEP_INDEX.get(normalized_state, 0)


def _normalized_sha256(value: object) -> str:
    text = str(value or "").strip().lower()
    return text if len(text) == 64 and all(char in "0123456789abcdef" for char in text) else ""


def load_model_update_jobs(data_root: str | Path) -> list[ModelUpdateJob]:
    """Load all job statuses without modifying training data.

    Args:
        data_root: Yolo11_auto_train ``data`` directory.

    Returns:
        Newest-first model update records. Corrupt records remain visible with
        the ``invalid`` state instead of disappearing silently.
    """
    root = Path(data_root).expanduser().resolve()
    hidden_job_ids = load_hidden_record_ids(root, "model_update_jobs")
    jobs: list[ModelUpdateJob] = []
    for job_dir in _job_dirs(root):
        if (
            (job_dir / "workspace.json").is_file()
            and not (job_dir / "handoff.json").is_file()
        ):
            # Draft folders belong to the selection/review workspace, not the
            # training-progress list yet.
            continue
        handoff, _handoff_valid = _read_json(job_dir / "handoff.json")
        status, status_valid = _read_json(job_dir / "status.json")
        job_id = str(status.get("job_id") or handoff.get("job_id") or job_dir.name)
        if job_id in hidden_job_ids:
            continue
        target = _single_target(handoff)
        state = str(status.get("state") or "unknown")
        if not status_valid:
            state = "invalid"
        training_process_id = _safe_int(
            status.get("training_process_id"), minimum=0
        )
        training_process_host = str(status.get("training_process_host") or "")
        heartbeat_at = _parse_datetime(status.get("heartbeat_at"))
        message = str(status.get("message") or "")
        error = str(status.get("error") or "")
        control, _control_valid = _read_json(job_dir / "control.json")
        control_request_id = str(control.get("request_id") or "").strip()
        cancel_request_pending = bool(
            control_request_id
            and str(control.get("job_id") or "") == job_id
            and str(control.get("action") or "").strip().lower() == "cancel"
            and control_request_id
            != str(status.get("handled_control_request_id") or "").strip()
        )
        if deploy_declined(status, control):
            state, message = "declined", "已選擇不部署"
        if (
            state in PROCESS_BOUND_JOB_STATES
            and training_process_id > 0
            and not is_process_active(training_process_id, training_process_host)
        ):
            if state == "cancelling" or cancel_request_pending:
                state = "cancelled"
                message = "補訓程序已停止"
            else:
                state = "failed"
                message = "補訓程序已中斷，可從此工作重新嘗試"
                if not error:
                    error = "Recorded training process is no longer active."
        elif state in PROCESS_BOUND_JOB_STATES and heartbeat_is_stale(
            status.get("heartbeat_at"),
            status.get("heartbeat_timeout_seconds"),
        ):
            state = "unresponsive"
            message = "補訓心跳已中斷；可要求安全停止，但不會冒險啟動第二個任務"
        elif cancel_request_pending and state in PROCESS_BOUND_JOB_STATES:
            state = "cancelling"
            message = "安全停止要求已送出，等待訓練程序回應"
        training_options = handoff.get("training_options")
        if not isinstance(training_options, dict):
            training_options = {}
        jobs.append(
            ModelUpdateJob(
                job_id=job_id,
                state=state if state in STATE_LABELS else "unknown",
                product=str(status.get("product") or target.get("product") or ""),
                area=str(status.get("area") or target.get("area") or ""),
                created_at=_parse_datetime(status.get("created_at") or handoff.get("created_at")),
                updated_at=_parse_datetime(status.get("updated_at")),
                progress=_safe_int(status.get("progress"), minimum=0, maximum=100),
                ready_count=_safe_int(status.get("ready_count"), minimum=0),
                pending_count=_safe_int(status.get("pending_count"), minimum=0),
                message=message,
                current_task=str(status.get("current_task") or ""),
                error=error,
                handoff_path=(job_dir / "handoff.json").resolve(),
                status_path=(job_dir / "status.json").resolve(),
                training_process_id=training_process_id,
                training_process_host=training_process_host,
                heartbeat_at=heartbeat_at,
                cancel_request_pending=cancel_request_pending,
                batch_version=str(handoff.get("batch_version") or ""),
                epochs=_safe_int(training_options.get("epochs"), minimum=0),
                augmentations_per_image=_safe_int(
                    training_options.get("augmentations_per_image"), minimum=0
                ),
                batch=_safe_int(training_options.get("batch"), minimum=0),
                imgsz=_safe_int(training_options.get("imgsz"), minimum=0),
                position_training_mode=str(
                    training_options.get("position_training_mode") or "auto"
                ),
                position_activation=str(
                    training_options.get("position_activation") or "preserve"
                ),
                deployed_version=str(status.get("deployed_version") or "").strip(),
                deployed_weight_sha256=_normalized_sha256(status.get("deployed_weight_sha256")),
                job_kind=str(handoff.get("job_kind") or "retrain"),
                candidate=dict(status.get("candidate") or {}) if isinstance(status.get("candidate"), dict) else {},
            )
        )
    return sorted(
        jobs,
        key=lambda item: (
            item.created_at.timestamp() if item.created_at else 0.0,
            item.job_id,
        ),
        reverse=True,
    )


_ACTIVE_JOB_LOAD_WORKERS: set[QThread] = set()


class ModelUpdateJobLoadWorker(QThread):
    """Load status files outside the Qt main thread."""

    loaded = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)

    def __init__(self, *, generation: int, data_root: Path) -> None:
        super().__init__()
        self.generation = generation
        self.data_root = data_root

    def run(self) -> None:
        try:
            jobs = load_model_update_jobs(self.data_root)
        except (OSError, RuntimeError, ValueError) as exc:
            self.failed.emit(self.generation, str(exc))
            return
        if not self.isInterruptionRequested():
            self.loaded.emit(self.generation, jobs)


def _retain_job_load_worker(worker: QThread) -> None:
    _ACTIVE_JOB_LOAD_WORKERS.add(worker)

    def release() -> None:
        _ACTIVE_JOB_LOAD_WORKERS.discard(worker)
        worker.deleteLater()

    worker.finished.connect(release)


class ModelUpdateStatusDialog(QDialog):
    """Display current and historical model update jobs for an operator."""

    def __init__(
        self,
        *,
        data_root: str | Path,
        language: str = "zh_TW",
        selected_product: str | None = None,
        selected_area: str | None = None,
        background_refresh: bool = False,
        embedded: bool = False,
        liveness_reader: DeploymentLivenessReader | None = None,
        parent=None,
    ) -> None:
        """Build the view.

        ``liveness_reader`` tells a deployed job apart from a live one. Without
        it the view cannot know which model the line runs, so it shows no
        liveness notice rather than guessing; production hosts pass one.
        """
        super().__init__(parent)
        self.data_root = Path(data_root).expanduser().resolve()
        self._liveness_reader = liveness_reader
        self.language = language
        self.initial_product = selected_product or ""
        self.initial_area = selected_area or ""
        self.jobs: list[ModelUpdateJob] = []
        #: What the job's status looked like when its resume was requested.
        self._resume_requests: dict[str, tuple[str, datetime | None]] = {}
        self._cancel_requested_job_ids: set[str] = set()
        self._background_refresh = bool(background_refresh)
        self._embedded = bool(embedded)
        self._load_generation = 0
        self._load_worker: ModelUpdateJobLoadWorker | None = None
        self._worker_readers: list[WorkerOutputReader] = []
        self._refresh_pending = False
        self._restore_initial_pending = True
        self._closed = False
        self._render_limit = JOB_PAGE_SIZE
        self.setWindowTitle(self._text("產線模型補訓｜進度總覽", "Production Retraining | Progress"))
        if self._embedded:
            self.setWindowFlags(Qt.Widget)
        else:
            configure_responsive_dialog(
                self,
                preferred=(1350, 780),
                minimum=(780, 520),
                parent=parent,
            )
        self._build_ui()
        self.refresh_timer = QTimer(self)
        self.refresh_timer.setInterval(NORMAL_REFRESH_INTERVAL_MS)
        self.refresh_timer.timeout.connect(self.refresh_jobs)
        self.refresh_timer.start()
        self.refresh_jobs(restore_initial=True)

    def _text(self, zh: str, en: str) -> str:
        return zh if str(self.language).lower().startswith("zh") else en

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(
            8 if self._embedded else 11,
            6 if self._embedded else 11,
            8 if self._embedded else 11,
            8 if self._embedded else 11,
        )
        layout.setSpacing(6 if self._embedded else 8)
        if not self._embedded:
            title = QLabel(
                self._text(
                    "從補標到部署都在同一個流程中；畫面會自動更新，不會中斷檢測或補訓。",
                    "Annotation through deployment stays in one workflow and refreshes automatically.",
                )
            )
            title.setStyleSheet(
                f"QLabel {{ background: {theme.PRIMARY}; color: white; padding: 12px; "
                "font-size: 13pt; font-weight: bold; }"
            )
            layout.addWidget(title)
        layout.addWidget(self._build_workflow_panel())

        filters = QHBoxLayout()
        filters.addWidget(QLabel(self._text("產品", "Product")))
        self.product_filter = QComboBox()
        filters.addWidget(self.product_filter)
        filters.addWidget(QLabel(self._text("工位", "Station")))
        self.area_filter = QComboBox()
        filters.addWidget(self.area_filter)
        filters.addWidget(QLabel(self._text("狀態", "State")))
        self.state_filter = QComboBox()
        filters.addWidget(self.state_filter)
        filters.addStretch()
        refresh_button = QPushButton(self._text("重新整理", "Refresh"))
        refresh_button.clicked.connect(self.refresh_jobs)
        filters.addWidget(refresh_button)
        layout.addLayout(filters)

        headers = [
            self._text("狀態", "State"),
            self._text("批次版本", "Batch version"),
            self._text("產品", "Product"),
            self._text("工位", "Station"),
            self._text("送出時間", "Submitted"),
            self._text("最後更新", "Updated"),
            self._text("進度", "Progress"),
            self._text("可訓練", "Ready"),
            self._text("待補標", "Pending"),
            self._text("目前說明", "Message"),
            self._text("任務編號", "Job ID"),
        ]
        self.table = QTableWidget(0, len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(9, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._update_details)
        if self._embedded:
            self.table.setMinimumHeight(120)
        layout.addWidget(self.table, 1)
        self.load_more_button = QPushButton(
            self._text("載入更多歷史任務", "Load more history")
        )
        self.load_more_button.setVisible(False)
        self.load_more_button.clicked.connect(self._load_more_jobs)
        layout.addWidget(self.load_more_button)

        details_row = QHBoxLayout()
        details_row.setSpacing(10)
        self.details_label = QLabel()
        self.details_label.setWordWrap(True)
        self.details_label.setStyleSheet(f"QLabel {{ background: {theme.CANVAS}; border: 1px solid {theme.BORDER}; padding: 8px; }}")
        details_row.addWidget(self.details_label, 1)
        self.resume_button = QPushButton(
            self._text("繼續這筆補訓", "Continue this retraining job")
        )
        self.resume_button.setObjectName("resumeOperatorJobButton")
        self.resume_button.setMinimumHeight(44)
        self.resume_button.setEnabled(False)
        self.resume_button.setStyleSheet(
            "QPushButton#resumeOperatorJobButton {"
            f"background:{theme.PRIMARY};color:white;border:0;border-radius:6px;"
            "padding:8px 18px;font-weight:bold;}"
            "QPushButton#resumeOperatorJobButton:disabled {"
            f"background:{theme.DISABLED_FILL};color:{theme.DISABLED_TEXT};}}"
        )
        self.resume_button.clicked.connect(self._resume_selected_job)
        details_row.addWidget(self.resume_button)
        layout.addLayout(details_row)

        footer = QHBoxLayout()
        self.summary_label = QLabel()
        self.summary_label.setStyleSheet("font-weight: bold;")
        footer.addWidget(self.summary_label)
        footer.addStretch()
        self.clear_record_button = QPushButton(
            self._text("清除選取紀錄", "Clear selected record")
        )
        self.clear_record_button.setEnabled(False)
        self.clear_record_button.setStyleSheet(
            f"QPushButton {{ color:{theme.NG.on_soft};background:{theme.NG.soft};border:1px solid {theme.NG.border};"
            "border-radius:4px;padding:6px 10px;font-weight:bold; }"
            f"QPushButton:disabled {{ color:{theme.DISABLED_TEXT};background:{theme.DISABLED_FILL};border-color:{theme.DISABLED_FILL}; }}"
        )
        self.clear_record_button.clicked.connect(self._clear_selected_record)
        self.cancel_button = QPushButton(
            self._text("安全停止補訓", "Stop retraining safely")
        )
        self.cancel_button.setEnabled(False)
        self.cancel_button.setStyleSheet(
            f"QPushButton {{ color:{theme.WARN.on_soft};background:{theme.WARN.soft};border:1px solid {theme.WARN.fill};"
            "border-radius:4px;padding:6px 10px;font-weight:bold; }"
            f"QPushButton:disabled {{ color:{theme.DISABLED_TEXT};background:{theme.DISABLED_FILL};border-color:{theme.DISABLED_FILL}; }}"
        )
        self.cancel_button.clicked.connect(self._cancel_selected_job)
        footer.addWidget(self.clear_record_button)
        footer.addWidget(self.cancel_button)
        # Embedded, there is nothing to close: the host page owns navigation
        # and offers "back". Accepting the dialog in place would hide this
        # widget inside the page and leave the operator on a blank screen.
        if not self._embedded:
            close_button = QPushButton(self._text("關閉", "Close"))
            close_button.clicked.connect(self.accept)
            footer.addWidget(close_button)
        layout.addLayout(footer)

        for combo in (self.product_filter, self.area_filter, self.state_filter):
            combo.currentIndexChanged.connect(self._on_filter_changed)

    def _build_workflow_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("OperatorWorkflowPanel")
        panel.setStyleSheet(
            "QFrame#OperatorWorkflowPanel { background: #ffffff; "
            f"border: 1px solid {theme.BORDER}; border-radius: 8px; }}"
        )
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(18, 14, 18, 14)
        panel_layout.setSpacing(10)

        header = QHBoxLayout()
        self.workflow_state_label = QLabel()
        self.workflow_state_label.setStyleSheet(
            f"color: {theme.TEXT}; font-size: 14px; font-weight: bold;"
        )
        self.workflow_target_label = QLabel()
        self.workflow_target_label.setStyleSheet(
            f"color: {theme.PRIMARY}; font-size: 12px; font-weight: bold;"
        )
        header.addWidget(self.workflow_state_label)
        header.addStretch()
        header.addWidget(self.workflow_target_label)
        panel_layout.addLayout(header)

        steps = QHBoxLayout()
        steps.setSpacing(7)
        self.workflow_step_labels: list[QLabel] = []
        for number, names in enumerate(OPERATOR_WORKFLOW_STEPS, start=1):
            label = QLabel(f"{number}  {self._text(*names)}")
            label.setAlignment(Qt.AlignCenter)
            label.setMinimumHeight(32)
            steps.addWidget(label, 1)
            self.workflow_step_labels.append(label)
        panel_layout.addLayout(steps)

        self.workflow_progress = QProgressBar()
        self.workflow_progress.setRange(0, 100)
        self.workflow_progress.setFormat(self._text("模型更新 %p%", "Model update %p%"))
        # The fill moves across the percentage text, so one text colour has to
        # stay readable over both the track and the fill. Dark text measures
        # 13.1:1 on this track and 7.1:1 on this fill; the darker green this
        # palette uses for filled buttons would leave 2.7:1 -- below WCAG AA --
        # for whichever part of the label the fill happens to cover.
        self.workflow_progress.setStyleSheet(
            f"QProgressBar {{ background: {theme.CANVAS}; border: 1px solid {theme.BORDER}; "
            f"border-radius: 5px; color: {theme.TEXT}; text-align: center; "
            "min-height: 18px; }"
            f"QProgressBar::chunk {{ background: {theme.OK.fill}; border-radius: 5px; }}"
        )
        panel_layout.addWidget(self.workflow_progress)

        self.liveness_label = QLabel()
        self.liveness_label.setObjectName("deploymentLivenessNotice")
        self.liveness_label.setWordWrap(True)
        self.liveness_label.setVisible(False)
        panel_layout.addWidget(self.liveness_label)
        self._clear_workflow_panel()
        return panel

    def refresh_jobs(self, _checked=False, *, restore_initial: bool = False) -> None:
        """Refresh statuses while preserving the operator's current filters."""
        if self._background_refresh:
            self._restore_initial_pending = (
                self._restore_initial_pending or restore_initial
            )
            if self._load_worker is not None and self._load_worker.isRunning():
                self._refresh_pending = True
                return
            self._load_generation += 1
            worker = ModelUpdateJobLoadWorker(
                generation=self._load_generation,
                data_root=self.data_root,
            )
            self._load_worker = worker
            self._refresh_pending = False
            worker.loaded.connect(self._on_jobs_loaded)
            worker.failed.connect(self._on_jobs_load_failed)
            worker.finished.connect(
                lambda current=worker: self._on_job_load_finished(current)
            )
            _retain_job_load_worker(worker)
            if not self.jobs:
                self.summary_label.setText(
                    self._text("正在背景載入任務…", "Loading jobs in background…")
                )
            worker.start()
            return

        jobs = load_model_update_jobs(self.data_root)
        self._apply_loaded_jobs(jobs, restore_initial=restore_initial)

    def _on_jobs_loaded(self, generation: int, jobs: object) -> None:
        if self._closed or generation != self._load_generation:
            return
        loaded_jobs = jobs if isinstance(jobs, list) else []
        restore_initial = self._restore_initial_pending
        self._restore_initial_pending = False
        self._apply_loaded_jobs(loaded_jobs, restore_initial=restore_initial)

    def _on_jobs_load_failed(self, generation: int, message: str) -> None:
        if self._closed or generation != self._load_generation:
            return
        self.summary_label.setText(
            self._text(
                f"任務載入失敗：{message}",
                f"Could not load jobs: {message}",
            )
        )

    def _on_job_load_finished(self, worker: ModelUpdateJobLoadWorker) -> None:
        if self._load_worker is worker:
            self._load_worker = None
        if self._closed or not self._refresh_pending:
            return
        self._refresh_pending = False
        QTimer.singleShot(0, self.refresh_jobs)

    def _apply_loaded_jobs(
        self,
        jobs: list[ModelUpdateJob],
        *,
        restore_initial: bool,
    ) -> None:
        selected_job = self._selected_job()
        selected_job_id = selected_job.job_id if selected_job is not None else ""
        current = (
            (self.initial_product, self.initial_area, "")
            if restore_initial
            else (
                self.product_filter.currentData() or "",
                self.area_filter.currentData() or "",
                self.state_filter.currentData() or "",
            )
        )
        self.jobs = jobs
        self.refresh_timer.setInterval(
            LARGE_HISTORY_REFRESH_INTERVAL_MS
            if len(self.jobs) > 200
            else NORMAL_REFRESH_INTERVAL_MS
        )
        self._set_filter(
            self.product_filter,
            sorted({job.product for job in self.jobs if job.product}),
            current[0],
        )
        self._set_filter(
            self.area_filter,
            sorted({job.area for job in self.jobs if job.area}),
            current[1],
        )
        self._set_filter(
            self.state_filter,
            sorted({job.state for job in self.jobs}),
            current[2],
            state_labels=True,
        )
        self._apply_filters(preferred_job_id=selected_job_id)

    def _set_filter(
        self,
        combo: QComboBox,
        values: list[str],
        selected: str,
        *,
        state_labels: bool = False,
    ) -> None:
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItem(self._text("全部", "All"), "")
            for value in values:
                label = self._state_label(value) if state_labels else value
                combo.addItem(label, value)
            index = combo.findData(selected)
            combo.setCurrentIndex(index if index >= 0 else 0)
        finally:
            combo.blockSignals(False)

    def _on_filter_changed(self, _index=None) -> None:
        self._render_limit = JOB_PAGE_SIZE
        self._apply_filters()

    def _load_more_jobs(self) -> None:
        selected = self._selected_job()
        selected_job_id = selected.job_id if selected is not None else ""
        self._render_limit += JOB_PAGE_SIZE
        self._apply_filters(preferred_job_id=selected_job_id)

    def _apply_filters(self, _index=None, *, preferred_job_id: str = "") -> None:
        product = str(self.product_filter.currentData() or "")
        area = str(self.area_filter.currentData() or "")
        state = str(self.state_filter.currentData() or "")
        visible = [
            job
            for job in self.jobs
            if (not product or job.product == product)
            and (not area or job.area == area)
            and (not state or job.state == state)
        ]
        preferred_index = next(
            (
                index
                for index, job in enumerate(visible)
                if job.job_id == preferred_job_id
            ),
            -1,
        )
        if preferred_index >= self._render_limit:
            self._render_limit = (
                (preferred_index // JOB_PAGE_SIZE) + 1
            ) * JOB_PAGE_SIZE
        rendered = visible[: self._render_limit]
        latest_deployments = self._latest_deployment_ids()
        self.table.setRowCount(0)
        for job in rendered:
            row = self.table.rowCount()
            self.table.insertRow(row)
            liveness = self._deployment_liveness_for(job, latest_deployments)
            values = [
                (self._liveness_state_label(liveness) if liveness else "") or self._state_label(job.state),
                job.batch_version or self._text("舊任務（未命名）", "Legacy (unnamed)"),
                job.product or "—",
                job.area or "—",
                _format_datetime(job.created_at),
                _format_datetime(job.updated_at),
                f"{job.progress}%",
                str(job.ready_count),
                str(job.pending_count),
                job.message or "—",
                job.job_id,
            ]
            awaiting = liveness is not None and liveness.liveness is DeploymentLiveness.AWAITING_RELEASE
            color = QColor(AWAITING_RELEASE_ROW_COLOR if awaiting else STATE_COLORS.get(job.state, "#ffffff"))
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(JOB_ROLE, job)
                item.setBackground(color)
                self.table.setItem(row, column, item)
        active = sum(job.state not in {"deployed", "failed", "cancelled", "waiting_feedback"} for job in visible)
        collecting = sum(job.state == "waiting_feedback" for job in visible)
        self.summary_label.setText(
            self._text(
                f"共 {len(visible)} 筆；顯示 {len(rendered)} 筆；"
                f"進行中 {active} 筆；累積案例 {collecting} 筆",
                f"{len(visible)} jobs; showing {len(rendered)}; "
                f"{active} active; {collecting} collecting cases",
            )
        )
        remaining = len(visible) - len(rendered)
        self.load_more_button.setVisible(remaining > 0)
        self.load_more_button.setText(
            self._text(
                f"再載入 {min(JOB_PAGE_SIZE, remaining)} 筆（尚有 {remaining} 筆）",
                f"Load {min(JOB_PAGE_SIZE, remaining)} more ({remaining} remaining)",
            )
        )
        if rendered:
            selected_row = next(
                (
                    index
                    for index, job in enumerate(rendered)
                    if job.job_id == preferred_job_id
                ),
                0,
            )
            self.table.selectRow(selected_row)
        else:
            self._update_details()

    def _selected_job(self) -> ModelUpdateJob | None:
        selected = self.table.selectionModel().selectedRows()
        if not selected:
            return None
        item = self.table.item(selected[0].row(), 0)
        value = item.data(JOB_ROLE) if item else None
        return value if isinstance(value, ModelUpdateJob) else None

    def _update_details(self) -> None:
        job = self._selected_job()
        if job is None:
            self.resume_button.setEnabled(False)
            self.cancel_button.setEnabled(False)
            self.clear_record_button.setEnabled(False)
            self._clear_workflow_panel()
            self.details_label.setText(self._text("尚無模型更新紀錄。", "No model update jobs."))
            return
        self._render_workflow(job)
        self._render_deployment_liveness(job)
        can_resume = (
            job.state in RESUMABLE_JOB_STATES and not self._is_reopening(job)
        )
        collect_more = job.state in COLLECT_MORE_JOB_STATES
        process_active = operator_process_is_active(job) if can_resume else False
        self.resume_button.setEnabled(
            collect_more or (can_resume and not process_active)
        )
        cancel_requested = (
            job.cancel_request_pending
            or job.job_id in self._cancel_requested_job_ids
        )
        can_cancel = job.state in PROCESS_BOUND_JOB_STATES and not cancel_requested
        self.cancel_button.setEnabled(can_cancel)
        self.cancel_button.setText(
            self._text("已要求安全停止", "Safe stop requested")
            if cancel_requested
            else self._text("安全停止補訓", "Stop retraining safely")
        )
        self.cancel_button.setToolTip(
            self._text(
                "要求訓練端在安全點停止；不會直接強制終止程序。",
                "Requests a cooperative stop at a safe point; the process is not force-killed.",
            )
        )
        can_clear = job.state in CLEARABLE_JOB_STATES
        self.clear_record_button.setEnabled(can_clear)
        self.clear_record_button.setToolTip(
            self._text(
                "只從操作介面清除工作紀錄，不刪除模型、主訓練集、圖片或標註。"
                if can_clear
                else "進行中的補訓紀錄不可清除。",
                "Removes only the operator-facing job record; models, main datasets, images, and labels remain."
                if can_clear
                else "Active retraining records cannot be cleared.",
            )
        )
        self.resume_button.setText(
            self._text(
                (
                    "回到複核畫面繼續收集"
                    if collect_more
                    else (
                        "開啟／繼續補標"
                        if job.pending_count > 0
                        else (
                            "修正後重新嘗試"
                            if job.state == "failed"
                            else (
                                "從中斷處繼續補訓"
                                if job.state == "cancelled"
                                else "繼續這筆補訓"
                            )
                        )
                    )
                ),
                (
                    "Back to review and keep collecting"
                    if collect_more
                    else (
                        "Open / continue annotation"
                        if job.pending_count > 0
                        else (
                            "Retry after correction"
                            if job.state == "failed"
                            else (
                                "Resume retraining from checkpoint"
                                if job.state == "cancelled"
                                else "Continue this retraining job"
                            )
                        )
                    )
                ),
            )
        )
        resume_requested = self._is_reopening(job)
        if collect_more:
            resume_tooltip = self._text(
                "這批資料已安全保存，但數量不足以開始補訓。"
                "請回到複核畫面繼續累積案例，足夠後再送出一批。",
                "This batch is stored safely but is too small to start "
                "retraining. Keep collecting cases and submit a new batch.",
            )
        elif resume_requested:
            resume_tooltip = self._text(
                "正在重新開啟補訓視窗", "Reopening the retraining window"
            )
        elif process_active:
            resume_tooltip = self._text(
                "補訓視窗仍在執行中", "The retraining window is still running"
            )
        else:
            resume_tooltip = self._text(
                "重新開啟這筆既有工作", "Reopen this existing job"
            )
        self.resume_button.setToolTip(resume_tooltip)
        version = job.batch_version or self._text(
            "舊任務（未命名）",
            "Legacy (unnamed)",
        )
        detail = self._text(
            f"補訓批次：{version}\n",
            f"Retraining batch: {version}\n",
        )
        detail += job.message or self._state_label(job.state)
        if job.epochs and job.batch and job.imgsz:
            detail += self._text(
                f"\n訓練設定：{job.epochs} Epochs／增強 {job.augmentations_per_image}／"
                f"Batch {job.batch}／{job.imgsz}px",
                f"\nTraining options: {job.epochs} epochs / "
                f"{job.augmentations_per_image} augmentations / batch {job.batch} / "
                f"{job.imgsz}px",
            )
        position_mode_labels = POSITION_MODE_LABELS.get(
            job.position_training_mode,
            (job.position_training_mode, job.position_training_mode),
        )
        activation_labels = POSITION_ACTIVATION_LABELS.get(
            job.position_activation,
            (job.position_activation, job.position_activation),
        )
        detail += self._text(
            f"\n位置設定：{position_mode_labels[0]}／{activation_labels[0]}",
            f"\nPosition: {position_mode_labels[1]} / {activation_labels[1]}",
        )
        if job.error:
            detail += f"\n{self._text('失敗原因', 'Error')}: {job.error}"
        if job.heartbeat_at is not None:
            detail += self._text(
                f"\n最後心跳：{_format_datetime(job.heartbeat_at)}",
                f"\nLast heartbeat: {_format_datetime(job.heartbeat_at)}",
            )
        self.details_label.setText(detail)

    def _cancel_selected_job(self) -> None:
        """Publish an idempotent cooperative stop request for the selected job."""
        job = self._selected_job()
        if job is None or job.state not in PROCESS_BOUND_JOB_STATES:
            return
        answer = QMessageBox.question(
            self,
            self.windowTitle(),
            self._text(
                f"要安全停止這筆補訓嗎？\n\n{job.product} / {job.area}\n{job.job_id}\n\n"
                "程序會在安全點結束，不會直接強制關閉。",
                f"Stop this retraining job safely?\n\n{job.product} / {job.area}\n{job.job_id}\n\n"
                "The process will stop at a safe point and will not be force-killed.",
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            request_operator_job_cancel(job.status_path, job_id=job.job_id)
        except OperatorJobControlError as exc:
            QMessageBox.critical(self, self.windowTitle(), str(exc))
            return
        self._cancel_requested_job_ids.add(job.job_id)
        self.refresh_jobs()

    def _clear_selected_record(self) -> None:
        """Hide one safe-to-clear job record without deleting training artifacts."""
        job = self._selected_job()
        if job is None or job.state not in CLEARABLE_JOB_STATES:
            return
        answer = QMessageBox.question(
            self,
            self.windowTitle(),
            self._text(
                f"確定清除這筆補訓紀錄？\n\n{job.product or '—'} / {job.area or '—'}\n"
                f"{job.job_id}\n\n模型、主訓練集、圖片與標註不會被刪除。",
                f"Clear this retraining record?\n\n{job.product or '—'} / {job.area or '—'}\n"
                f"{job.job_id}\n\nModels, main datasets, images, and labels will not be deleted.",
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            hide_record(self.data_root, "model_update_jobs", job.job_id)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.critical(self, self.windowTitle(), str(exc))
            return
        self.refresh_jobs()

    def _is_reopening(self, job: ModelUpdateJob) -> bool:
        """Return whether a resumed job still waits for its worker.

        The worker rewrites the status as soon as it runs, and again when it
        pauses the job, which can then be resumed once more from this page.
        """
        return self._resume_requests.get(job.job_id) == (job.state, job.updated_at)

    def _resume_selected_job(self) -> None:
        job = self._selected_job()
        if job is None:
            return
        if job.state in COLLECT_MORE_JOB_STATES:
            # Nothing to resume: close the progress view so the operator lands
            # back on the review screen and can keep accumulating cases.
            self.accept()
            return
        if job.state not in RESUMABLE_JOB_STATES:
            return
        if operator_process_is_active(job):
            self.resume_button.setEnabled(False)
            return
        training_root = self.data_root.parent
        needs_annotation = job.pending_count > 0
        # Started windowless and attached rather than detached through
        # cmd.exe: the old path raised a console over the inspection screen,
        # and reported a failure to start as nothing happening at all.
        try:
            process = launch_retraining_worker(
                training_root=training_root,
                handoff_path=job.handoff_path,
            )
        except TrainingLaunchError as exc:
            logger.warning("Retraining launch failed: %s", exc)
            QMessageBox.critical(
                self,
                self.windowTitle(),
                self._text("補訓啟動失敗。", "Failed to start retraining."),
            )
            return
        self._retain_worker(process)
        self._resume_requests[job.job_id] = (job.state, job.updated_at)
        # A stop asked for earlier ended the previous run, not this one.
        self._cancel_requested_job_ids.discard(job.job_id)
        self.resume_button.setEnabled(False)
        self.details_label.setText(
            self._text(
                (
                    "正在開啟補標工具；完成最後一張並按 Ctrl+S 後會接續補訓…"
                    if needs_annotation
                    else "正在背景重新啟動這筆補訓…"
                ),
                (
                    "Opening annotation; save the final image with Ctrl+S to continue training…"
                    if needs_annotation
                    else "Restarting this retraining job in the background…"
                ),
            )
        )

    def _clear_workflow_panel(self) -> None:
        self.workflow_state_label.setText(self._text("尚未選擇模型更新工作", "No model update selected"))
        self.workflow_target_label.setText("—")
        self.workflow_progress.setValue(0)
        self.liveness_label.setVisible(False)
        for label in self.workflow_step_labels:
            label.setStyleSheet(
                f"background: {theme.CANVAS}; color: {theme.TEXT_MUTED}; "
                f"border: 1px solid {theme.BORDER}; border-radius: 6px;"
            )

    def _render_workflow(self, job: ModelUpdateJob) -> None:
        active_step = workflow_step_index(job.state, job.current_task)
        self.workflow_state_label.setText(self._state_label(job.state))
        self.workflow_target_label.setText(f"{job.product or '—'} / {job.area or '—'}")
        self.workflow_progress.setValue(job.progress)
        is_success = job.state == "deployed"
        is_failure = job.state in {"failed", "invalid"}
        is_cancelled = job.state == "cancelled"
        # Washes, not fills: this panel sits on a light page, and dark chips
        # made it read as a window from another application. Weight carries
        # the active step as much as hue does, so the states stay apart for
        # anyone who cannot separate green from blue.
        for index, label in enumerate(self.workflow_step_labels):
            if index < active_step or (is_success and index <= active_step):
                style = (
                    f"background: {theme.OK.soft}; color: {theme.OK.on_soft}; border: 1px solid {theme.OK.border}; "
                    "border-radius: 6px; font-weight: 600;"
                )
            elif index == active_step and is_failure:
                style = (
                    f"background: {theme.NG.soft}; color: {theme.NG.on_soft}; border: 1px solid {theme.NG.border}; "
                    "border-radius: 6px; font-weight: 700;"
                )
            elif index == active_step and is_cancelled:
                style = (
                    f"background: {theme.CANVAS}; color: {theme.TEXT}; border: 1px solid {theme.BORDER}; "
                    "border-radius: 6px; font-weight: 700;"
                )
            elif index == active_step and not is_success:
                style = (
                    f"background: {theme.PRIMARY_SOFT}; color: {theme.PRIMARY}; border: 1px solid {theme.AUX_BLUE}; "
                    "border-radius: 6px; font-weight: 700;"
                )
            else:
                style = (
                    f"background: {theme.CANVAS}; color: {theme.TEXT_MUTED}; "
                    f"border: 1px solid {theme.BORDER}; border-radius: 6px;"
                )
            label.setStyleSheet(style)

    def _render_deployment_liveness(self, job: ModelUpdateJob) -> None:
        """Say whether the line runs what this job deployed.

        "Deployed" alone read as "live", but a scope with an active inspection
        release keeps inspecting with the model that release pins until a new
        release is activated. The notice names both versions so it stays true
        however the station got there.
        """
        report = self._deployment_liveness_for(job, self._latest_deployment_ids())
        if report is None:
            self.liveness_label.setVisible(False)
            return
        state_label = self._liveness_state_label(report)
        if state_label:
            self.workflow_state_label.setText(state_label)
        self.liveness_label.setText(self._liveness_notice(report))
        self.liveness_label.setStyleSheet(
            f"QLabel#deploymentLivenessNotice {{ {LIVENESS_NOTICE_STYLES[report.liveness]} }}"
        )
        self.liveness_label.setVisible(True)

    def _deployment_liveness_for(
        self, job: ModelUpdateJob, latest_deployments: frozenset[str]
    ) -> DeploymentLivenessReport | None:
        if self._liveness_reader is None or job.state != "deployed":
            return None
        if not job.deployed_weight_sha256:
            # A job from before deploys named their weights: only the newest
            # deploy for the target can be the one on disk.
            if job.job_id not in latest_deployments:
                return None
            return self._liveness_reader.read(job.product, job.area)
        report = self._liveness_reader.read(job.product, job.area)
        deployed = report.deployed
        if deployed is not None and deployed.weight_sha256 != job.deployed_weight_sha256:
            # A later deploy or an engineering import replaced this job's
            # weights on the station; its liveness is history.
            return None
        return report

    def _latest_deployment_ids(self) -> frozenset[str]:
        newest: dict[tuple[str, str], ModelUpdateJob] = {}
        for job in self.jobs:
            if job.state != "deployed":
                continue
            current = newest.get((job.product, job.area))
            if current is None or _sort_timestamp(job.updated_at) > _sort_timestamp(current.updated_at):
                newest[(job.product, job.area)] = job
        return frozenset(job.job_id for job in newest.values())

    def _liveness_state_label(self, report: DeploymentLivenessReport) -> str:
        """Return the label that replaces "deployed", or "" to keep it."""
        if report.liveness is DeploymentLiveness.AWAITING_RELEASE:
            return self._text("已部署，尚未上線", "Deployed, not live yet")
        if report.liveness is DeploymentLiveness.LIVE:
            return self._text("部署完成，產線使用中", "Deployed and live")
        return ""

    def _liveness_notice(self, report: DeploymentLivenessReport) -> str:
        deployed = report.deployed.version if report.deployed else "—"
        pinned = report.pinned.version if report.pinned else "—"
        release = report.release_display_version or "—"
        if report.liveness is DeploymentLiveness.AWAITING_RELEASE:
            return self._text(
                f"站上已部署 yolo v{deployed}，但產線仍使用發版 {release}（yolo v{pinned}）。"
                f"到「工程控制台 → 版本與上線」建立並啟用包含 v{deployed} 的發版後，產線才會切換。",
                f"yolo v{deployed} is deployed on this station, but the line still runs release "
                f"{release} (yolo v{pinned}). The line switches only after a release containing "
                f"v{deployed} is created and activated in Engineering Console → Versions & Deployment.",
            )
        if report.liveness is DeploymentLiveness.LIVE:
            return self._text(
                f"產線正在使用 yolo v{deployed}（發版 {release}）。",
                f"The line is running yolo v{deployed} (release {release}).",
            )
        if report.liveness is DeploymentLiveness.NO_ACTIVE_RELEASE:
            return self._text(
                f"這個產品沒有啟用中的發版，下一次檢測會直接載入站上部署的 yolo v{deployed}。",
                f"No inspection release is active for this target, so the next inspection "
                f"loads the deployed yolo v{deployed}.",
            )
        known_reason = (
            UNKNOWN_LIVENESS_REASONS.get(report.unknown_cause) if report.unknown_cause else None
        )
        zh_reason, en_reason = known_reason or ("原因不明", "the reason is unknown")
        return self._text(
            f"無法確認產線是否已使用新模型：{zh_reason}。請到「工程控制台 → 版本與上線」確認產線目前的版本。",
            f"Cannot confirm whether the line runs the new model: {en_reason}. Check the current "
            f"version in Engineering Console → Versions & Deployment.",
        )

    def _shutdown_refresh(self) -> None:
        self._closed = True
        self.refresh_timer.stop()
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.requestInterruption()
        # The worker processes keep running on purpose -- they are the
        # retraining, and closing this view must not abandon a half-finished
        # model update. Only the readers are released.
        for reader in self._worker_readers:
            if reader.isRunning():
                reader.requestInterruption()
        self._worker_readers.clear()

    def _retain_worker(self, process: subprocess.Popen[str]) -> None:
        """Drain a started worker's output and keep its reader alive.

        Both halves matter. The launcher gives the child a pipe, and a pipe
        nobody reads stops the child once its buffer fills -- a retrain that
        dies silently part-way through. And a ``QThread`` that goes out of
        scope while running takes the interpreter down with it, so the reader
        is held until this view is gone.
        """
        reader = WorkerOutputReader(process)
        reader.line_ready.connect(
            lambda line: logger.info("[retraining] %s", line)
        )
        reader.finished_with_code.connect(
            lambda code: logger.info("Retraining worker exited with %s", code)
        )
        self._worker_readers.append(reader)
        reader.start()

    def shutdown(self) -> None:
        """Stop refreshing and release the load worker.

        Public because an embedded host has no close event to hook: when the
        page that owns this view replaces it -- on a language change, which
        rebuilds every label -- the outgoing instance still holds a running
        timer and possibly a live ``QThread``. Dropping the reference without
        this leaves both alive against a deleted widget.
        """
        self._shutdown_refresh()

    def accept(self) -> None:
        self._shutdown_refresh()
        super().accept()

    def reject(self) -> None:
        self._shutdown_refresh()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown_refresh()
        super().closeEvent(event)

    def _state_label(self, state: str) -> str:
        labels = STATE_LABELS.get(state, STATE_LABELS["unknown"])
        return self._text(*labels)


def _single_target(handoff: dict[str, Any]) -> dict[str, Any]:
    targets = handoff.get("targets")
    if not isinstance(targets, list) or len(targets) != 1:
        return {}
    return dict(targets[0]) if isinstance(targets[0], dict) else {}


def _read_json(path: Path) -> tuple[dict[str, Any], bool]:
    if not path.is_file():
        return {}, False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}, False
    return (dict(payload), True) if isinstance(payload, dict) else ({}, False)


def _safe_int(value: Any, *, minimum: int, maximum: int | None = None) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return minimum
    parsed = max(parsed, minimum)
    return min(parsed, maximum) if maximum is not None else parsed


def _parse_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone() if parsed.tzinfo else parsed.astimezone()


def _format_datetime(value: datetime | None) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S") if value else "—"


def _sort_timestamp(value: datetime | None) -> float:
    """Order jobs by update time; a naive and an aware time still compare."""
    return value.timestamp() if value else float("-inf")


def operator_process_is_active(job: ModelUpdateJob) -> bool:
    """Return whether the recorded local training process is still active."""
    return bool(
        is_process_active(
            job.training_process_id,
            job.training_process_host,
        )
    )
