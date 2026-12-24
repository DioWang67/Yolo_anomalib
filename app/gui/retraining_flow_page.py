"""One page for a retraining batch: pick NG, label, train, accept, go live.

Replaces the 資料與補訓 tab's three launch buttons. Each step shows the batch's
actual state (``retraining_flow_state``); the tools that do the work stay
where they are and are opened from the step that needs them. Two things are
new here rather than relocated:

* after a deploy that the line does not run yet, the page asks
  ``ensure_retrain_candidate`` for a DRAFT release that swaps only the YOLO
  model, so nobody has to recompose the line's colour setup by hand;
* step 5 activates that release in place, through the same store policy and
  compare-and-swap as 版本與上線.

Everything the page reads or writes comes through ``RetrainingFlowSources``,
so tests drive it without a station.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.i18n import normalize_language
from app.gui.retraining_flow_state import (
    BLOCKED,
    CURRENT,
    DONE,
    SKIPPED,
    RetrainingFlowView,
    derive_retraining_flow,
    latest_batch,
)
from core.services.deployment_gates import GateEvidence, summarize_deployment_gates
from core.services.deployment_liveness import (
    DeploymentLiveness,
    DeploymentLivenessReport,
)
from core.services.inspection_release_models import (
    ActivationMode,
    InspectionRelease,
    InspectionReleaseError,
    ReleaseStatus,
)
from core.services.retrain_release_candidate import CandidateOutcome, CandidateResult

logger = logging.getLogger(__name__)

REFRESH_INTERVAL_MS = 5_000
_RAIL_LIMIT = 8

_T: dict[str, dict[str, str]] = {
    "zh": {
        "batch": "補訓批次 {label}",
        "no_batch": "尚無補訓批次",
        "line_runs": "產線使用中：{release}",
        "line_no_release": "產線使用中：未發版（config.yaml）",
        "refresh": "重新整理",
        "open_review": "開啟資料複核",
        "open_progress": "查看詳細進度",
        "rail_title": "最近批次",
        "rail_empty": "這個產品還沒有送出過補訓。",
        "hint_1": "誤判是模型看錯，標註後拿去補訓；真 NG 是產品真的有問題，只留紀錄。",
        "hint_2": "標註視窗（LabelImg）由背景的訓練程式開在工作列上；沒看到時按「查看詳細進度」。這頁每 5 秒更新。",
        "gate_header": "關卡|檢查什麼|現行模型|新模型|結果",
        "gate_note": "門檻寫在訓練程式裡，部署清單沒有記錄；未通過的關卡數據只留在訓練程式的紀錄。",
        "gate_evaluation": "評估指標",
        "gate_evaluation_what": "精確率、召回率、mAP 不低於門檻，且不比現行模型差",
        "gate_position": "位置檢查",
        "gate_position_what": "NG 位置抓得到、OK 不被誤判",
        "gate_runtime_provenance": "模型來源",
        "gate_runtime_provenance_what": "執行檔確實由這次訓練的權重匯出",
        "gate_runtime_match": "執行檔一致",
        "gate_runtime_match_what": "ONNX 與訓練權重輸出一致",
        "gate_acceptance": "驗收集",
        "gate_acceptance_what": "漏檢、過殺不比現行模型多",
        "gate_color_model": "顏色模型",
        "gate_color_model_what": "顏色模型檔存在並一起部署",
        "passed": "通過",
        "failed": "未通過",
        "not_recorded": "未記錄",
        "not_required": "未啟用",
        "awaiting_banner": "新模型 yolo {new} 已部署到站上，但產線還在用 {old}。驗收這個候選發版並上線後才會切換。",
        "candidate_title": "候選發版 {version}",
        "candidate_auto": "草稿 · 系統自動建立",
        "candidate_tested": "已驗收",
        "component_header": "元件|產線使用中|候選",
        "same": "相同",
        "updated": "更新",
        "removed": "（無）",
        "evidence_title": "驗收結果",
        "evidence_none": "尚未驗收。按「快速驗收」用驗收集跑一次。",
        "evidence_line": "漏檢 {fn_old} → {fn_new}　過殺 {fp_old} → {fp_new}　（驗收集 {count} 張）",
        "quick_acceptance": "快速驗收",
        "to_go_live": "驗收通過，前往上線",
        "live_banner": "按下「上線」後，下一次檢測就改用 {version}。在那之前產線仍是 {current}。",
        "mode_FULL": "正式上線",
        "mode_FULL_desc": "驗收沒有任何警告時才可選。",
        "mode_LIMITED_TRIAL": "有限試跑",
        "mode_LIMITED_TRIAL_desc": "可以上線，警告會記在發版紀錄裡。",
        "mode_RISK_ACCEPTED": "風險接受",
        "mode_RISK_ACCEPTED_desc": "已知有風險仍要上線，必須寫理由。",
        "mode_unavailable": "不可選：{reason}",
        "operator": "操作人",
        "reason": "上線理由",
        "go_live": "上線",
        "rollback_note": "上線後可以在「版本與上線」一鍵回退。",
        "need_identity": "請填寫操作人與上線理由。",
        "stop_first": "請先停止目前檢測。",
        "not_authorized": "工程權限已失效，請重新進入工程控制台。",
        "risk_confirm": "{warnings}\n\n仍要承擔風險並上線嗎？",
        "rules_drift_title": "規則和目前產線不同",
        "rules_unreadable": "無法讀取目前產線規則，不能確認候選和產線的差異，未上線：{error}",
        "rules_drift_confirm": "這個候選的檢測規則和目前產線不同：\n{fields}\n上線後產線會改用候選的規則。確定要上線嗎？",
        "activated": "已上線：{version}",
        "activate_failed": "上線失敗：{error}",
        "load_failed": "讀取補訓狀態失敗：{error}",
        "earlier_deploy": (
            "之前部署的 yolo {new} 還沒上線，產線仍用 {old}。"
            "這不屬於目前這個批次，請到「版本與上線」決定要不要上線。"
        ),
        "nothing_to_activate": "沒有可上線的候選發版。",
    },
    "en": {
        "batch": "Retraining batch {label}",
        "no_batch": "No retraining batch yet",
        "line_runs": "Line runs: {release}",
        "line_no_release": "Line runs: no release (config.yaml)",
        "refresh": "Refresh",
        "open_review": "Open data review",
        "open_progress": "Detailed progress",
        "rail_title": "Recent batches",
        "rail_empty": "No retraining submitted for this product yet.",
        "hint_1": "A misjudgement is the model's mistake and is labelled for retraining; a real NG is kept as a record.",
        "hint_2": (
            "The training program opens LabelImg on the taskbar; if it is missing, open Detailed progress. "
            "This page updates every 5 s."
        ),
        "gate_header": "Gate|Checks|Current|New|Result",
        "gate_note": "Thresholds live in the training program and are not recorded in the manifest.",
        "gate_evaluation": "Evaluation",
        "gate_evaluation_what": "Precision, recall and mAP meet the floor and do not regress",
        "gate_position": "Position",
        "gate_position_what": "NG positions caught, OK parts not rejected",
        "gate_runtime_provenance": "Provenance",
        "gate_runtime_provenance_what": "Runtime file exported from this training's weights",
        "gate_runtime_match": "Runtime match",
        "gate_runtime_match_what": "ONNX output matches the training weights",
        "gate_acceptance": "Acceptance set",
        "gate_acceptance_what": "No more escapes or overkill than the current model",
        "gate_color_model": "Colour model",
        "gate_color_model_what": "Colour model deployed alongside",
        "passed": "Passed",
        "failed": "Failed",
        "not_recorded": "Not recorded",
        "not_required": "Not enabled",
        "awaiting_banner": (
            "New model yolo {new} is deployed on the station, but the line still runs {old}. "
            "It switches once this candidate is accepted and goes live."
        ),
        "candidate_title": "Candidate {version}",
        "candidate_auto": "Draft · created automatically",
        "candidate_tested": "Accepted",
        "component_header": "Component|Line runs|Candidate",
        "same": "Same",
        "updated": "Updated",
        "removed": "(none)",
        "evidence_title": "Acceptance",
        "evidence_none": "Not accepted yet. Run Quick acceptance on the acceptance set.",
        "evidence_line": "Escapes {fn_old} → {fn_new}   Overkill {fp_old} → {fp_new}   ({count} images)",
        "quick_acceptance": "Quick acceptance",
        "to_go_live": "Accepted, go live",
        "live_banner": "After Go live, the next inspection uses {version}. Until then the line runs {current}.",
        "mode_FULL": "Full",
        "mode_FULL_desc": "Only when acceptance has no warnings.",
        "mode_LIMITED_TRIAL": "Limited trial",
        "mode_LIMITED_TRIAL_desc": "Goes live; warnings are kept in the release record.",
        "mode_RISK_ACCEPTED": "Risk accepted",
        "mode_RISK_ACCEPTED_desc": "Known risk, goes live with a written reason.",
        "mode_unavailable": "Unavailable: {reason}",
        "operator": "Operator",
        "reason": "Reason",
        "go_live": "Go live",
        "rollback_note": "Roll back any time in Versions & Deployment.",
        "need_identity": "Enter the operator and a reason.",
        "stop_first": "Stop the running inspection first.",
        "not_authorized": "Engineering access expired; re-enter Engineering.",
        "risk_confirm": "{warnings}\n\nGo live and accept the risk?",
        "rules_drift_title": "Rules differ from the line",
        "rules_unreadable": "Cannot read the rules the line runs, so the candidate cannot be compared; not put live: {error}",
        "rules_drift_confirm": "This candidate's inspection rules differ from the line:\n{fields}\nGoing live puts the candidate's rules on the line. Go live?",
        "activated": "Live: {version}",
        "activate_failed": "Go live failed: {error}",
        "load_failed": "Could not read retraining state: {error}",
        "earlier_deploy": (
            "An earlier deploy, yolo {new}, is not live; the line still runs {old}. "
            "It is not part of this batch: decide in Versions & Deployment."
        ),
        "nothing_to_activate": "No candidate release to put live.",
    },
}

_STATE_LABELS = {
    "zh": {
        "queued": "等待處理",
        "waiting_feedback": "資料不足",
        "waiting_annotation": "等待補標",
        "preparing_dataset": "準備資料",
        "training": "模型訓練",
        "evaluating": "品質驗證",
        "deploying": "部署模型",
        "deployed": "部署完成",
        "failed": "失敗",
        "cancelled": "已停止",
        "cancelling": "安全停止中",
        "unresponsive": "心跳中斷",
        "invalid": "紀錄損壞",
        "unknown": "等待回報",
    },
    "en": {
        "queued": "Queued",
        "waiting_feedback": "Needs data",
        "waiting_annotation": "Waiting for labels",
        "preparing_dataset": "Preparing data",
        "training": "Training",
        "evaluating": "Evaluating",
        "deploying": "Deploying",
        "deployed": "Deployed",
        "failed": "Failed",
        "cancelled": "Cancelled",
        "cancelling": "Stopping",
        "unresponsive": "Heartbeat lost",
        "invalid": "Invalid record",
        "unknown": "Awaiting status",
    },
}

_STATE_TONES = {
    "deployed": "ok",
    "failed": "ng",
    "invalid": "ng",
    "unresponsive": "ng",
    "waiting_feedback": "warn",
    "waiting_annotation": "warn",
    "cancelled": "neutral",
}

# The release policy words its warnings in English for logs; the page shows
# them to engineers in the GUI language. Matched by prefix, so the counts the
# policy appends survive.
_POLICY_WARNINGS = {
    "Release is a draft": ("還沒驗收（草稿）", "Not accepted yet (draft)"),
    "Validation inference errors": ("驗收有推論錯誤", "Acceptance had inference errors"),
    "Validation false negatives": ("驗收有漏檢", "Acceptance had escapes"),
    "Color NG truth is missing": (
        "驗收集缺少顏色 NG 樣本，無法確認顏色漏檢率",
        "No colour NG truth in the acceptance set; colour escape rate unknown",
    ),
}

_COMPONENT_LABELS = {
    "yolo": ("YOLO 模型", "YOLO model"),
    "anomalib": ("異常偵測模型", "Anomaly model"),
    "stats_color": ("顏色檢查", "Colour check"),
    "fusion_decision": ("判定規則", "Decision rules"),
}

_GATE_KEYS = (
    "evaluation",
    "position",
    "runtime_provenance",
    "runtime_match",
    "acceptance",
    "color_model",
)
_MODES = (ActivationMode.FULL, ActivationMode.LIMITED_TRIAL, ActivationMode.RISK_ACCEPTED)
_SOURCE_ERRORS = (OSError, RuntimeError, ValueError)


@dataclass
class RetrainingFlowSources:
    """What the page reads and writes; built per station by the main window."""

    load_jobs: Callable[[], Sequence[Any]]
    list_drafts: Callable[[str, str], Sequence[Any]]
    read_liveness: Callable[[str, str], DeploymentLivenessReport]
    read_manifest: Callable[[str, str], Mapping[str, Any] | None]
    ensure_candidate: Callable[[str, str, str, str], CandidateResult]
    release_store: Any
    is_inspection_running: Callable[[], bool] = lambda: False
    #: The page only writes (draft, activation) inside an engineering session.
    is_authorized: Callable[[], bool] = lambda: True
    candidate_cache: dict[tuple[str, str, str], CandidateResult] = field(default_factory=dict)
    #: Compares a candidate's rules with what the line runs at the moment of
    #: going live; ``None`` falls back to the comparison made when it was built.
    recheck_rules_drift: Callable[[str, str, Any], tuple[str, ...]] | None = None

    @classmethod
    def for_station(
        cls,
        *,
        training_data: str | Path,
        models_root: str | Path,
        station_data: str | Path,
        is_inspection_running: Callable[[], bool],
        is_authorized: Callable[[], bool],
    ) -> RetrainingFlowSources:
        # Imported here: these pull in the status dialog and the registry,
        # which the main window should not pay for until Engineering opens.
        from app.gui.model_update_status_dialog import load_model_update_jobs
        from core.services.deployment_gates import read_deployment_manifest
        from core.services.deployment_liveness import DeploymentLivenessReader
        from core.services.inspection_release_store import InspectionReleaseStore
        from core.services.model_version_registry import ModelVersionRegistry
        from core.services.production_rules import resolve_production_rules
        from core.services.retrain_release_candidate import (
            candidate_rules_drift,
            ensure_retrain_candidate,
        )
        from core.station_data import inspection_releases_dir
        from tools.retraining_workspaces import list_retraining_workspaces

        store = InspectionReleaseStore(inspection_releases_dir(Path(station_data)))
        liveness_reader = DeploymentLivenessReader.for_station(models_root, station_data)

        def _line_rules(product: str, area: str) -> Mapping[str, Any] | None:
            rules = resolve_production_rules(
                models_dir=Path(models_root),
                station_data_dir=Path(station_data),
                product=product,
                area=area,
            )
            return rules.config if rules is not None else None

        def ensure(product: str, area: str, weight_sha256: str, batch_label: str) -> CandidateResult:
            # What the line runs now, so the candidate can say which rules it
            # would change. Unreadable rules are not "no difference".
            try:
                rules = resolve_production_rules(
                    models_dir=Path(models_root),
                    station_data_dir=Path(station_data),
                    product=product,
                    area=area,
                )
            except ValueError as exc:  # InspectionReleaseError is a ValueError
                return CandidateResult(CandidateOutcome.UNAVAILABLE, reason=f"無法讀取目前產線規則：{exc}")
            return ensure_retrain_candidate(
                store=store,
                registry=ModelVersionRegistry(Path(models_root)),
                product=product,
                area=area,
                deployed_weight_sha256=weight_sha256,
                batch_label=batch_label,
                production_rules=rules.config if rules is not None else None,
            )

        return cls(
            load_jobs=lambda: load_model_update_jobs(training_data),
            list_drafts=lambda product, area: [
                workspace
                for workspace in list_retraining_workspaces(training_data, product=product, area=area)
                if workspace.state == "draft"
            ],
            read_liveness=liveness_reader.read,
            read_manifest=lambda product, area: read_deployment_manifest(models_root, product, area),
            ensure_candidate=ensure,
            release_store=store,
            recheck_rules_drift=lambda product, area, release: candidate_rules_drift(
                release,
                _line_rules(product, area),
                product=product,
                area=area,
            ),
            is_inspection_running=is_inspection_running,
            is_authorized=is_authorized,
        )


class _StepButton(QPushButton):
    """One step in the stepper: number, title, one-line state."""

    def __init__(self, index: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.index = index
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(64)
        self._status = ""

    def render(self, title: str, status: str, summary: str) -> None:
        self._status = status
        glyph = {DONE: "✓", BLOCKED: "✕", SKIPPED: "–"}.get(status, str(self.index))
        first_line = summary.split("。")[0].split("：")[0]
        self.setText(f"{glyph}  {title}\n{first_line[:24]}")
        self.setToolTip(summary)
        palette = {
            DONE: (theme.OK.soft, theme.OK.on_soft, theme.OK.border),
            CURRENT: (theme.PRIMARY_SOFT, theme.PRIMARY, theme.PRIMARY),
            BLOCKED: (theme.NG.soft, theme.NG.on_soft, theme.NG.border),
        }.get(status, (theme.SURFACE, theme.TEXT_MUTED, theme.BORDER))
        background, foreground, border = palette
        self.setStyleSheet(
            "QPushButton {"
            f"background:{background};color:{foreground};border:1px solid {border};"
            "border-radius:8px;padding:6px 10px;text-align:left;font-weight:600;}"
            f"QPushButton:checked {{border:2px solid {theme.PRIMARY};}}"
        )


class RetrainingFlowPage(QWidget):
    """The 模型補訓 tab of the engineering console."""

    review_requested = pyqtSignal()
    progress_requested = pyqtSignal()
    quick_acceptance_requested = pyqtSignal(object)
    release_activated = pyqtSignal(object)

    def __init__(
        self,
        sources: RetrainingFlowSources | None = None,
        *,
        language: str = "zh",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("RetrainingFlowPage")
        self._sources = sources
        self._language = normalize_language(language)
        self._scope: tuple[str, str] = ("", "")
        self._view: RetrainingFlowView | None = None
        self._candidate: CandidateResult | None = None
        self._liveness: DeploymentLivenessReport | None = None
        self._active: tuple[InspectionRelease, Mapping[str, Any]] | None = None
        self._manifest: Mapping[str, Any] | None = None
        self._scope_liveness: DeploymentLivenessReport | None = None
        self._superseded = False
        self._jobs: list[Any] = []
        self._batch: tuple[Any, bool] = (None, False)
        self._shown_step: int | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_INTERVAL_MS)
        self._timer.timeout.connect(self.refresh)
        self._build()
        self.set_language(self._language)

    # -- public ----------------------------------------------------------------

    @property
    def view(self) -> RetrainingFlowView | None:
        return self._view

    @property
    def candidate(self) -> CandidateResult | None:
        return self._candidate

    def set_sources(self, sources: RetrainingFlowSources | None) -> None:
        self._sources = sources

    def set_scope(self, product: str, area: str) -> None:
        scope = (str(product).strip(), str(area).strip())
        if scope != self._scope:
            self._scope = scope
            self._shown_step = None
        self.refresh()

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        text = self._text
        self.refresh_button.setText(text("refresh"))
        self.review_button.setText(text("open_review"))
        self.rail_title.setText(text("rail_title"))
        self.hint_1.setText(text("hint_1"))
        self.review_button_1.setText(text("open_review"))
        self.hint_2.setText(text("hint_2"))
        self.review_button_2.setText(text("open_review"))
        self.progress_button_2.setText(text("open_progress"))
        self.progress_button_3.setText(text("open_progress"))
        self.gate_note.setText(text("gate_note"))
        self.gate_table.setHorizontalHeaderLabels(text("gate_header").split("|"))
        self.component_table.setHorizontalHeaderLabels(text("component_header").split("|"))
        self.evidence_title.setText(text("evidence_title"))
        self.quick_acceptance_button.setText(text("quick_acceptance"))
        self.to_go_live_button.setText(text("to_go_live"))
        self.operator_label.setText(text("operator"))
        self.reason_label.setText(text("reason"))
        self.go_live_button.setText(text("go_live"))
        self.rollback_note.setText(text("rollback_note"))
        self._derive()
        self._render()

    def refresh(self, *, force: bool = False) -> None:
        """Re-read the batch, liveness and candidate for the scope.

        ``force`` also retries a candidate that could not be built and
        re-reads one that may have been accepted since.
        """
        product, area = self._scope
        self.error_label.hide()
        if self._sources is None or not (product and area):
            self._batch = (None, False)
            self._scope_liveness = None
            self._liveness = None
            self._candidate = None
            self._derive()
            self._render()
            return
        try:
            self._load(product, area, force=force)
        except _SOURCE_ERRORS as exc:
            logger.warning("Retraining flow for %s/%s could not be read: %s", product, area, exc)
            self.error_label.setText(self._text("load_failed").format(error=exc))
            self.error_label.show()
        self._render()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self.refresh()
        self._timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._timer.stop()
        super().hideEvent(event)

    # -- data --------------------------------------------------------------------

    def _load(self, product: str, area: str, *, force: bool) -> None:
        sources = self._sources
        assert sources is not None
        self._jobs = [job for job in sources.load_jobs() if (job.product, job.area) == (product, area)]
        drafts = list(sources.list_drafts(product, area))
        batch, is_draft = latest_batch(self._jobs, drafts)
        self._active = self._load_active(product, area)

        self._liveness = None
        self._candidate = None
        self._manifest = None
        # Read for every batch: a deploy the line does not run must stay visible
        # even after a newer batch has been started.
        self._scope_liveness = sources.read_liveness(product, area)
        self._superseded = False
        if batch is not None and not is_draft and str(batch.state).lower() == "deployed":
            recorded = str(getattr(batch, "deployed_weight_sha256", "") or "")
            on_station = self._scope_liveness.deployed
            if recorded and on_station is not None and on_station.weight_sha256 != recorded:
                # The batch named its weights and the station holds others:
                # its own deploy is history, so no candidate is built for it.
                self._superseded = True
                self._batch = (batch, is_draft)
                self._derive()
                return
            self._liveness = self._scope_liveness
            self._manifest = sources.read_manifest(product, area)
            deployed = self._liveness.deployed
            if self._liveness.liveness is DeploymentLiveness.AWAITING_RELEASE and deployed is not None:
                label = str(getattr(batch, "batch_version", "") or batch.job_id)
                self._candidate = self._candidate_for(product, area, deployed.weight_sha256, label, force=force)

        self._batch = (batch, is_draft)
        self._derive()

    def _derive(self) -> None:
        """Recompute the steps from the last read, in the current language."""
        batch, is_draft = self._batch
        state_label = _STATE_LABELS[self._language].get(str(getattr(batch, "state", "")).lower(), "")
        self._view = derive_retraining_flow(
            batch=batch,
            is_draft=is_draft,
            liveness=self._liveness,
            candidate=self._candidate,
            language=self._language,
            state_label=state_label,
            superseded=self._superseded,
        )

    def _load_active(self, product: str, area: str) -> tuple[InspectionRelease, Mapping[str, Any]] | None:
        from core.services.inspection_release_models import (
            InspectionScope,
            template_for_inference_type,
        )

        store = self._sources.release_store if self._sources else None
        if store is None:
            return None
        scope = InspectionScope(product, area, template_for_inference_type("yolo").template_id)
        pointer = store.active_pointer(scope)
        if not pointer:
            return None
        return store.load(scope, str(pointer["release_id"])), pointer

    def _candidate_for(
        self, product: str, area: str, weight_sha256: str, label: str, *, force: bool
    ) -> CandidateResult | None:
        sources = self._sources
        assert sources is not None
        key = (product, area, weight_sha256)
        cached = sources.candidate_cache.get(key)
        if cached is not None and cached.release is not None:
            # Re-read: quick acceptance turns the DRAFT into TESTED.
            release = sources.release_store.load(cached.release.scope, cached.release.release_id)
            # Keep the rules comparison and reason: rebuilding the result here
            # used to drop them, so the drift warning vanished on refresh.
            cached = replace(cached, release=release)
            sources.candidate_cache[key] = cached
            return cached
        if cached is not None and not force:
            return cached
        if not sources.is_authorized():
            return None
        result = sources.ensure_candidate(product, area, weight_sha256, label)
        sources.candidate_cache[key] = result
        return result

    # -- layout ------------------------------------------------------------------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)

        header = QHBoxLayout()
        title_column = QVBoxLayout()
        title_column.setSpacing(2)
        self.batch_label = QLabel(self)
        self.batch_label.setFont(theme.ui_font(14, bold=True))
        title_column.addWidget(self.batch_label)
        line_row = QHBoxLayout()
        line_row.setSpacing(8)
        self.line_label = QLabel(self)
        self.line_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        line_row.addWidget(self.line_label)
        self.line_badge = QLabel(self)
        line_row.addWidget(self.line_badge)
        line_row.addStretch(1)
        title_column.addLayout(line_row)
        header.addLayout(title_column, 1)
        self.refresh_button = QPushButton(self)
        self.refresh_button.setObjectName("secondaryAction")
        self.refresh_button.clicked.connect(lambda: self.refresh(force=True))
        header.addWidget(self.refresh_button)
        self.review_button = QPushButton(self)
        self.review_button.setObjectName("secondaryAction")
        self.review_button.clicked.connect(self.review_requested.emit)
        header.addWidget(self.review_button)
        root.addLayout(header)

        self.error_label = QLabel(self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(
            f"background:{theme.NG.soft};color:{theme.NG.on_soft};border:1px solid {theme.NG.border};"
            "border-radius:6px;padding:6px 10px;"
        )
        self.error_label.hide()
        root.addWidget(self.error_label)

        self.earlier_deploy_label = self._banner()
        self._style_banner(self.earlier_deploy_label, "warn")
        self.earlier_deploy_label.hide()
        root.addWidget(self.earlier_deploy_label)

        stepper = QHBoxLayout()
        stepper.setSpacing(8)
        self.step_group = QButtonGroup(self)
        self.step_group.setExclusive(True)
        self.step_buttons: list[_StepButton] = []
        for index in range(1, 6):
            button = _StepButton(index, self)
            button.clicked.connect(lambda _checked=False, i=index: self._show_step(i, user=True))
            self.step_group.addButton(button, index)
            self.step_buttons.append(button)
            stepper.addWidget(button, 1)
        root.addLayout(stepper)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.panels = QStackedWidget(self)
        self.panels.addWidget(self._build_pick_panel())
        self.panels.addWidget(self._build_label_panel())
        self.panels.addWidget(self._build_train_panel())
        self.panels.addWidget(self._build_accept_panel())
        self.panels.addWidget(self._build_live_panel())
        body.addWidget(self.panels, 1)
        body.addWidget(self._build_rail())
        root.addLayout(body, 1)

    def _card(self) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame(self)
        card.setObjectName("flowCard")
        card.setStyleSheet(
            f"QFrame#flowCard {{background:{theme.SURFACE};border:1px solid {theme.BORDER};border-radius:8px;}}"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)
        return card, layout

    def _summary_label(self) -> QLabel:
        label = QLabel(self)
        label.setWordWrap(True)
        label.setFont(theme.ui_font(12, bold=True))
        label.setStyleSheet("border:0;")
        return label

    def _hint_label(self) -> QLabel:
        label = QLabel(self)
        label.setWordWrap(True)
        label.setStyleSheet(f"color:{theme.TEXT_MUTED};border:0;")
        return label

    def _banner(self) -> QLabel:
        label = QLabel(self)
        label.setWordWrap(True)
        label.setFont(theme.ui_font(11, bold=True))
        return label

    def _style_banner(self, label: QLabel, tone_name: str) -> None:
        tone = theme.tone(tone_name)
        label.setStyleSheet(
            f"background:{tone.soft};color:{tone.on_soft};border:1px solid {tone.border};"
            "border-radius:6px;padding:8px 12px;"
        )

    def _build_pick_panel(self) -> QWidget:
        card, layout = self._card()
        self.summary_1 = self._summary_label()
        layout.addWidget(self.summary_1)
        self.hint_1 = self._hint_label()
        layout.addWidget(self.hint_1)
        self.review_button_1 = QPushButton(self)
        self.review_button_1.setObjectName("primaryAction")
        self.review_button_1.setMinimumHeight(44)
        self.review_button_1.clicked.connect(self.review_requested.emit)
        layout.addWidget(self.review_button_1, 0, Qt.AlignLeft)
        layout.addStretch(1)
        return card

    def _build_label_panel(self) -> QWidget:
        card, layout = self._card()
        self.summary_2 = self._summary_label()
        layout.addWidget(self.summary_2)
        self.hint_2 = self._hint_label()
        layout.addWidget(self.hint_2)
        row = QHBoxLayout()
        self.review_button_2 = QPushButton(self)
        self.review_button_2.setObjectName("secondaryAction")
        self.review_button_2.clicked.connect(self.review_requested.emit)
        row.addWidget(self.review_button_2)
        self.progress_button_2 = QPushButton(self)
        self.progress_button_2.setObjectName("secondaryAction")
        self.progress_button_2.clicked.connect(self.progress_requested.emit)
        row.addWidget(self.progress_button_2)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        return card

    def _build_train_panel(self) -> QWidget:
        card, layout = self._card()
        self.summary_3 = self._summary_label()
        layout.addWidget(self.summary_3)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{border:1px solid {theme.BORDER};border-radius:6px;background:{theme.CANVAS};"
            f"text-align:center;color:{theme.TEXT};height:18px;}}"
            f"QProgressBar::chunk {{background:{theme.AUX_BLUE};border-radius:5px;}}"
        )
        layout.addWidget(self.progress_bar)
        self.gate_table = QTableWidget(len(_GATE_KEYS), 5, self)
        self.gate_table.verticalHeader().hide()
        self.gate_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.gate_table.setSelectionMode(QTableWidget.NoSelection)
        self.gate_table.setFocusPolicy(Qt.NoFocus)
        header = self.gate_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        layout.addWidget(self.gate_table)
        self.gate_note = self._hint_label()
        layout.addWidget(self.gate_note)
        self.progress_button_3 = QPushButton(self)
        self.progress_button_3.setObjectName("secondaryAction")
        self.progress_button_3.clicked.connect(self.progress_requested.emit)
        layout.addWidget(self.progress_button_3, 0, Qt.AlignLeft)
        layout.addStretch(1)
        return card

    def _build_accept_panel(self) -> QWidget:
        card, layout = self._card()
        self.summary_4 = self._summary_label()
        layout.addWidget(self.summary_4)
        self.awaiting_banner = self._banner()
        self._style_banner(self.awaiting_banner, "warn")
        layout.addWidget(self.awaiting_banner)
        title_row = QHBoxLayout()
        self.candidate_title = QLabel(self)
        self.candidate_title.setFont(theme.ui_font(12, bold=True))
        self.candidate_title.setStyleSheet("border:0;")
        title_row.addWidget(self.candidate_title)
        self.candidate_badge = QLabel(self)
        title_row.addWidget(self.candidate_badge)
        title_row.addStretch(1)
        layout.addLayout(title_row)
        self.component_table = QTableWidget(0, 3, self)
        self.component_table.verticalHeader().hide()
        self.component_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.component_table.setSelectionMode(QTableWidget.NoSelection)
        self.component_table.setFocusPolicy(Qt.NoFocus)
        self.component_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.component_table)
        self.evidence_title = QLabel(self)
        self.evidence_title.setFont(theme.ui_font(11, bold=True))
        self.evidence_title.setStyleSheet("border:0;")
        layout.addWidget(self.evidence_title)
        self.evidence_label = self._hint_label()
        self.evidence_label.setStyleSheet(f"color:{theme.TEXT};border:0;")
        layout.addWidget(self.evidence_label)
        row = QHBoxLayout()
        self.quick_acceptance_button = QPushButton(self)
        self.quick_acceptance_button.setObjectName("primaryAction")
        self.quick_acceptance_button.clicked.connect(self._request_quick_acceptance)
        row.addWidget(self.quick_acceptance_button)
        self.to_go_live_button = QPushButton(self)
        self.to_go_live_button.setObjectName("primaryAction")
        self.to_go_live_button.clicked.connect(lambda: self._show_step(5, user=True))
        row.addWidget(self.to_go_live_button)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        return card

    def _build_live_panel(self) -> QWidget:
        card, layout = self._card()
        self.summary_5 = self._summary_label()
        layout.addWidget(self.summary_5)
        self.live_banner = self._banner()
        self._style_banner(self.live_banner, "info")
        layout.addWidget(self.live_banner)
        modes = QHBoxLayout()
        modes.setSpacing(10)
        self.mode_group = QButtonGroup(self)
        self.mode_buttons: dict[ActivationMode, QRadioButton] = {}
        self.mode_notes: dict[ActivationMode, QLabel] = {}
        for mode in _MODES:
            box = QFrame(self)
            box.setObjectName("modeBox")
            box.setStyleSheet(
                f"QFrame#modeBox {{border:1px solid {theme.BORDER};border-radius:8px;background:{theme.SURFACE};}}"
            )
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(12, 10, 12, 10)
            radio = QRadioButton(box)
            radio.setFont(theme.ui_font(11, bold=True))
            self.mode_group.addButton(radio)
            box_layout.addWidget(radio)
            note = QLabel(box)
            note.setWordWrap(True)
            note.setStyleSheet(f"color:{theme.TEXT_MUTED};border:0;")
            box_layout.addWidget(note)
            self.mode_buttons[mode] = radio
            self.mode_notes[mode] = note
            modes.addWidget(box, 1)
        layout.addLayout(modes)
        form = QGridLayout()
        form.setHorizontalSpacing(10)
        self.operator_label = QLabel(self)
        self.operator_edit = QLineEdit(self)
        self.reason_label = QLabel(self)
        self.reason_edit = QPlainTextEdit(self)
        self.reason_edit.setMaximumHeight(70)
        form.addWidget(self.operator_label, 0, 0)
        form.addWidget(self.operator_edit, 0, 1)
        form.addWidget(self.reason_label, 1, 0, Qt.AlignTop)
        form.addWidget(self.reason_edit, 1, 1)
        layout.addLayout(form)
        self.live_feedback = QLabel(self)
        self.live_feedback.setWordWrap(True)
        self.live_feedback.hide()
        layout.addWidget(self.live_feedback)
        row = QHBoxLayout()
        self.rollback_note = self._hint_label()
        row.addWidget(self.rollback_note, 1)
        self.go_live_button = QPushButton(self)
        self.go_live_button.setObjectName("primaryAction")
        self.go_live_button.setMinimumHeight(44)
        self.go_live_button.clicked.connect(self._activate_candidate)
        row.addWidget(self.go_live_button)
        layout.addLayout(row)
        layout.addStretch(1)
        return card

    def _build_rail(self) -> QWidget:
        rail = QFrame(self)
        rail.setObjectName("flowRail")
        rail.setFixedWidth(260)
        rail.setStyleSheet(
            f"QFrame#flowRail {{background:{theme.SURFACE};border:1px solid {theme.BORDER};border-radius:8px;}}"
        )
        layout = QVBoxLayout(rail)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        self.rail_title = QLabel(rail)
        self.rail_title.setFont(theme.ui_font(11, bold=True))
        self.rail_title.setStyleSheet("border:0;")
        layout.addWidget(self.rail_title)
        self._rail_rows = QVBoxLayout()
        self._rail_rows.setSpacing(6)
        layout.addLayout(self._rail_rows)
        layout.addStretch(1)
        return rail

    # -- render ------------------------------------------------------------------

    def _text(self, key: str) -> str:
        return _T[self._language].get(key, _T["en"].get(key, key))

    def _render(self) -> None:
        view = self._view
        if view is None:
            return
        text = self._text
        self.batch_label.setText(text("batch").format(label=view.batch_label) if view.batch_label else text("no_batch"))
        self._render_line()
        self._render_earlier_deploy()
        for step, button in zip(view.steps, self.step_buttons, strict=True):
            button.render(step.title, step.status, step.summary)
        for index, label in enumerate(
            (self.summary_1, self.summary_2, self.summary_3, self.summary_4, self.summary_5), start=1
        ):
            label.setText(view.steps[index - 1].summary)
        self._render_training(view)
        self._render_candidate()
        self._render_modes()
        self._render_rail()
        self._show_step(self._shown_step or view.focus_step, user=False)

    def _render_line(self) -> None:
        if self._active is None:
            self.line_label.setText(self._text("line_no_release"))
            self.line_badge.hide()
            return
        release, pointer = self._active
        yolo = next((c for c in release.components if c.kind == "yolo"), None)
        model = f"yolo {yolo.version} · " if yolo is not None else ""
        self.line_label.setText(self._text("line_runs").format(release=f"{model}{release.display_version}"))
        mode = str(pointer.get("mode") or "").upper()
        if mode:
            self.line_badge.setText(self._text(f"mode_{mode}") if f"mode_{mode}" in _T["zh"] else mode)
            tone = theme.tone("ok" if mode == "FULL" else "warn")
            self.line_badge.setStyleSheet(
                f"background:{tone.soft};color:{tone.on_soft};border:1px solid {tone.border};"
                "border-radius:10px;padding:2px 8px;font-weight:600;"
            )
            self.line_badge.show()
        else:
            self.line_badge.hide()

    def _render_earlier_deploy(self) -> None:
        """Warn about a deploy that is not live when the steps show another batch."""
        report = self._scope_liveness
        awaiting = report is not None and report.liveness is DeploymentLiveness.AWAITING_RELEASE
        if not awaiting or self._liveness is not None:
            self.earlier_deploy_label.hide()
            return
        deployed, pinned = report.deployed, report.pinned
        self.earlier_deploy_label.setText(
            self._text("earlier_deploy").format(
                new=deployed.version if deployed else "?",
                old=f"yolo {pinned.version}" if pinned else "?",
            )
        )
        self.earlier_deploy_label.show()

    def _render_training(self, view: RetrainingFlowView) -> None:
        job = view.job
        progress = int(getattr(job, "progress", 0) or 0) if job is not None else 0
        self.progress_bar.setValue(max(0, min(100, progress)))
        self.progress_bar.setVisible(job is not None)
        gates = summarize_deployment_gates(self._manifest) if self._manifest else ()
        self.gate_table.setVisible(bool(gates))
        self.gate_note.setVisible(bool(gates))
        by_key = {gate.key: gate for gate in gates}
        for row, key in enumerate(_GATE_KEYS):
            gate = by_key.get(key, GateEvidence(key, None))
            self._set_gate_row(row, gate)
        _fit_table_height(self.gate_table)

    def _set_gate_row(self, row: int, gate: GateEvidence) -> None:
        text = self._text
        if gate.passed is True:
            result, tone = f"✓ {text('passed')}", theme.OK
        elif gate.passed is False:
            result, tone = f"✕ {text('failed')}", theme.NG
        else:
            label = text("not_required") if gate.detail == "not_required" else text("not_recorded")
            result, tone = label, theme.NEUTRAL
        cells = (
            text(f"gate_{gate.key}"),
            text(f"gate_{gate.key}_what"),
            _format_metrics(gate.current) or "—",
            "—" if gate.detail == "not_required" else (_format_metrics(gate.candidate) or gate.detail),
            result,
        )
        for column, value in enumerate(cells):
            item = QTableWidgetItem(str(value or "—"))
            if column == 4:
                item.setForeground(_qcolor(tone.on_soft))
                item.setBackground(_qcolor(tone.soft))
            self.gate_table.setItem(row, column, item)

    def _render_candidate(self) -> None:
        text = self._text
        candidate = self._candidate.release if self._candidate is not None else None
        awaiting = self._liveness is not None and self._liveness.liveness is DeploymentLiveness.AWAITING_RELEASE
        has_candidate = candidate is not None
        # With a candidate on screen its title says the same as the summary.
        self.summary_4.setVisible(not has_candidate)
        for widget in (
            self.candidate_title,
            self.candidate_badge,
            self.component_table,
            self.evidence_title,
            self.evidence_label,
        ):
            widget.setVisible(has_candidate)
        self.awaiting_banner.setVisible(awaiting)
        if awaiting and self._liveness is not None:
            deployed = self._liveness.deployed
            pinned = self._liveness.pinned
            self.awaiting_banner.setText(
                text("awaiting_banner").format(
                    new=deployed.version if deployed else "?",
                    old=(f"yolo {pinned.version}" if pinned else "?"),
                )
            )
        self.quick_acceptance_button.setVisible(has_candidate and candidate.status is ReleaseStatus.DRAFT)
        self.to_go_live_button.setVisible(has_candidate and candidate.status is ReleaseStatus.TESTED)
        if candidate is None:
            return
        self.candidate_title.setText(text("candidate_title").format(version=candidate.display_version))
        tested = candidate.status is ReleaseStatus.TESTED
        tone = theme.OK if tested else theme.NEUTRAL
        self.candidate_badge.setText(text("candidate_tested") if tested else text("candidate_auto"))
        self.candidate_badge.setStyleSheet(
            f"background:{tone.soft};color:{tone.on_soft};border:1px solid {tone.border};"
            "border-radius:10px;padding:2px 8px;font-weight:600;"
        )
        active = self._active[0] if self._active is not None else None
        self._fill_components(active, candidate)
        self.evidence_label.setText(self._evidence_text(active, candidate))

    def _fill_components(self, active: InspectionRelease | None, candidate: InspectionRelease) -> None:
        text = self._text
        current = {c.role: c for c in active.components} if active is not None else {}
        proposed = {c.role: c for c in candidate.components}
        roles = list(dict.fromkeys([*proposed, *current]))
        self.component_table.setRowCount(len(roles))
        for row, role in enumerate(roles):
            old = current.get(role)
            new = proposed.get(role)
            kind = (new or old).kind if (new or old) is not None else role
            labels = _COMPONENT_LABELS.get(kind)
            name = (labels[0] if self._language == "zh" else labels[1]) if labels else kind
            same = old is not None and new is not None and old.artifact_sha256 == new.artifact_sha256 and (
                old.config_sha256 == new.config_sha256
            )
            new_text = text("same") if same else (f"{new.version}  ▲ {text('updated')}" if new else text("removed"))
            for column, value in enumerate((name, old.version if old else text("removed"), new_text)):
                item = QTableWidgetItem(value)
                if column == 2 and not same:
                    item.setForeground(_qcolor(theme.PRIMARY))
                self.component_table.setItem(row, column, item)
        _fit_table_height(self.component_table)

    def _evidence_text(self, active: InspectionRelease | None, candidate: InspectionRelease) -> str:
        evidence = candidate.validation
        if candidate.status is ReleaseStatus.DRAFT or not evidence.sample_count:
            return self._text("evidence_none")
        old = active.validation if active is not None else None
        return self._text("evidence_line").format(
            fn_old=_metric_text(old.metric("fn") if old else None),
            fn_new=_metric_text(evidence.metric("fn")),
            fp_old=_metric_text(old.metric("fp") if old else None),
            fp_new=_metric_text(evidence.metric("fp")),
            count=evidence.sample_count,
        )

    def _render_modes(self) -> None:
        text = self._text
        release = self._candidate.release if self._candidate is not None else None
        store = self._sources.release_store if self._sources is not None else None
        allowed: tuple[ActivationMode, ...] = ()
        warnings: tuple[str, ...] = ()
        if release is not None and store is not None:
            allowed = store.policy.allowed_modes(release)
            warnings = store.policy.validation_warnings(release)
        current = self._active[0].display_version if self._active is not None else "config.yaml"
        self.live_banner.setVisible(release is not None)
        if release is not None:
            self.live_banner.setText(text("live_banner").format(version=release.display_version, current=current))
        for mode in _MODES:
            radio = self.mode_buttons[mode]
            radio.setText(text(f"mode_{mode.value}"))
            enabled = mode in allowed
            radio.setEnabled(enabled)
            note = text(f"mode_{mode.value}_desc")
            if not enabled and release is not None:
                reason = (
                    localize_policy_warning(warnings[0], self._language)
                    if warnings
                    else text("nothing_to_activate")
                )
                note = f"{note}\n{text('mode_unavailable').format(reason=reason)}"
            self.mode_notes[mode].setText(note)
        checked = self.mode_group.checkedButton()
        if checked is None or not checked.isEnabled():
            preferred = next((mode for mode in _MODES if mode in allowed), None)
            if preferred is not None:
                self.mode_buttons[preferred].setChecked(True)
        self.go_live_button.setEnabled(bool(allowed))

    def _render_rail(self) -> None:
        while self._rail_rows.count():
            item = self._rail_rows.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        if not self._jobs:
            empty = self._hint_label()
            empty.setText(self._text("rail_empty"))
            self._rail_rows.addWidget(empty)
            return
        for job in self._jobs[:_RAIL_LIMIT]:
            state = str(job.state or "unknown").lower()
            tone = theme.tone(_STATE_TONES.get(state, "info"))
            row = QLabel(self)
            row.setWordWrap(True)
            when = job.updated_at or job.created_at
            stamp = when.astimezone().strftime("%m-%d %H:%M") if when is not None else ""
            label = _STATE_LABELS[self._language].get(state, state)
            row.setText(f"<b>{job.batch_version or job.job_id}</b><br>{label} · {stamp}")
            row.setStyleSheet(
                f"background:{tone.soft};color:{tone.on_soft};border:1px solid {tone.border};"
                "border-radius:6px;padding:6px 8px;"
            )
            self._rail_rows.addWidget(row)

    def _show_step(self, index: int, *, user: bool) -> None:
        index = max(1, min(5, int(index)))
        if user:
            self._shown_step = index
        self.panels.setCurrentIndex(index - 1)
        button = self.step_group.button(index)
        if button is not None and not button.isChecked():
            button.setChecked(True)

    # -- actions -----------------------------------------------------------------

    def _request_quick_acceptance(self) -> None:
        release = self._candidate.release if self._candidate is not None else None
        if release is not None:
            self.quick_acceptance_requested.emit(release)

    def _activate_candidate(self) -> None:
        text = self._text
        sources = self._sources
        release = self._candidate.release if self._candidate is not None else None
        if sources is None or release is None:
            self._feedback(text("nothing_to_activate"), "warn")
            return
        if not sources.is_authorized():
            self._feedback(text("not_authorized"), "ng")
            return
        if sources.is_inspection_running():
            self._feedback(text("stop_first"), "warn")
            return
        mode = next((m for m, radio in self.mode_buttons.items() if radio.isChecked()), None)
        operator = self.operator_edit.text().strip()
        reason = self.reason_edit.toPlainText().strip()
        if mode is None or not operator or not reason:
            self._feedback(text("need_identity"), "warn")
            return
        store = sources.release_store
        if not self._confirm_rules_drift(sources, release):
            return
        if mode is ActivationMode.RISK_ACCEPTED:
            warnings = "\n".join(
                localize_policy_warning(warning, self._language)
                for warning in store.policy.validation_warnings(release)
            )
            answer = QMessageBox.question(
                self,
                text("mode_RISK_ACCEPTED"),
                text("risk_confirm").format(warnings=warnings),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        pointer = store.active_pointer(release.scope)
        expected = str(pointer.get("release_id")) if pointer else None
        try:
            store.activate(
                release,
                mode=mode,
                operator=operator,
                reason=reason,
                expected_release_id=expected,
            )
        except InspectionReleaseError as exc:
            self._feedback(text("activate_failed").format(error=exc), "ng")
            return
        self._feedback(text("activated").format(version=release.display_version), "ok")
        self.reason_edit.clear()
        self.release_activated.emit(release)
        self.refresh(force=True)

    def _confirm_rules_drift(self, sources: RetrainingFlowSources, release: Any) -> bool:
        """Whether going live may proceed after showing which rules would change.

        The line may have changed since the page read it (another release
        went live), so the comparison is made again with what it runs now.
        Rules that cannot be read stop the activation.
        """
        text = self._text
        drift = self._candidate.rules_drift if self._candidate is not None else ()
        if sources.recheck_rules_drift is not None:
            try:
                drift = sources.recheck_rules_drift(release.scope.product, release.scope.area, release)
            except ValueError as exc:  # InspectionReleaseError is a ValueError
                self._feedback(text("rules_unreadable").format(error=exc), "ng")
                return False
        if not drift:
            return True
        answer = QMessageBox.question(
            self,
            text("rules_drift_title"),
            text("rules_drift_confirm").format(fields="\n".join(drift)),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return answer == QMessageBox.Yes

    def _feedback(self, message: str, tone_name: str) -> None:
        tone = theme.tone(tone_name)
        self.live_feedback.setText(message)
        self.live_feedback.setStyleSheet(
            f"background:{tone.soft};color:{tone.on_soft};border:1px solid {tone.border};"
            "border-radius:6px;padding:6px 10px;"
        )
        self.live_feedback.show()


def localize_policy_warning(warning: str, language: str) -> str:
    """The policy's English warning in the GUI language, keeping its detail."""
    zh = normalize_language(language) == "zh"
    for prefix, (zh_text, en_text) in _POLICY_WARNINGS.items():
        if not warning.startswith(prefix):
            continue
        detail = warning.split(":", 1)[1].strip().rstrip(".") if ":" in warning else ""
        if not detail:
            return zh_text if zh else en_text
        return f"{zh_text}：{detail}" if zh else f"{en_text}: {detail}"
    return warning


def _format_metrics(values: tuple[tuple[str, float], ...]) -> str:
    labels = {
        "precision": "P",
        "recall": "R",
        "map50": "mAP50",
        "map50_95": "mAP50-95",
        "ng_recall": "NG recall",
        "ok_false_reject_rate": "OK reject",
        "fn": "FN",
        "fp": "FP",
        "max_abs_error": "max err",
    }
    parts = []
    for key, value in values:
        shown = f"{value:.0f}" if key in {"fn", "fp"} else (f"{value:.1e}" if key == "max_abs_error" else f"{value:.3f}")
        parts.append(f"{labels.get(key, key)} {shown}")
    return " · ".join(parts)


def _fit_table_height(table: QTableWidget) -> None:
    """Size a short read-only table to its rows instead of a scroll box."""
    height = table.horizontalHeader().height() + 2 * table.frameWidth()
    for row in range(table.rowCount()):
        height += table.rowHeight(row)
    table.setFixedHeight(height + 2)


def _metric_text(value: object) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.0f}" if float(value).is_integer() else f"{value:.3f}"
    return str(value)


def _qcolor(hex_color: str) -> QColor:
    return QColor(hex_color)
