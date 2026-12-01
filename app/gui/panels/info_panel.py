from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.i18n import normalize_language, tr
from app.gui.verdict_presentation import (
    build_verdict_rows,
    idle_hint,
    verdict_next_action,
    verdict_subtitle,
)
from app.gui.widgets import (
    BigStatusLabel,
    FailReasonLabel,
    OperatorGuidanceCard,
    ResultDisplayWidget,
    SessionStatsWidget,
    StorageStatusLabel,
    VerdictDetailList,
)

if TYPE_CHECKING:
    from core.types import DetectionResult

# Statuses that come with a DetectionResult; every other lamp state is an
# idle or transitional one whose explanation is a fixed hint.
_RESULT_STATUSES = frozenset({"PASS", "FAIL", "DETECTION_FAIL", "INFERENCE_ERROR"})
# Below this column height the lamp and button shrink; ~1366x768 maximized
# leaves about 560 px for the column, 1920x1080 about 870.
_COMPACT_BELOW_PX = 720


class InfoPanel(QWidget):
    """The verdict column: lamp, what it found, the action, the shift count.

    Read top to bottom it answers the operator's questions in order: is this
    part good, if not where, what do I press, how is the shift going. The
    start button and auto-trigger switch are created by the control panel
    (their wiring lives there) and placed here by :meth:`install_actions`.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._log_filter_active = False
        self._idle_override: str | None = None
        self._language = "en"
        self._log_buffer: list[str] = []
        self._last_result: DetectionResult | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout()
        self._root_layout = layout
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.verdict_card = QFrame(self)
        self.verdict_card.setObjectName("verdictCard")
        card_layout = QVBoxLayout(self.verdict_card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(6)
        self.big_status_label = BigStatusLabel()
        self.big_status_label.status_changed.connect(self._on_lamp_status_changed)
        card_layout.addWidget(self.big_status_label)
        self.verdict_subtitle_label = QLabel(self.verdict_card)
        self.verdict_subtitle_label.setObjectName("verdictSubtitle")
        self.verdict_subtitle_label.setWordWrap(True)
        self.verdict_subtitle_label.setAlignment(Qt.AlignCenter)
        self.verdict_subtitle_label.setFont(theme.ui_font(13, bold=True))
        card_layout.addWidget(self.verdict_subtitle_label)
        layout.addWidget(self.verdict_card)

        # Directly under the verdict, because the two are read together but
        # mean different things: the verdict is about the board, this is about
        # whether the record survived.
        self.storage_status_label = StorageStatusLabel()
        layout.addWidget(self.storage_status_label)

        self._alert_banner = QFrame()
        self._alert_banner.setObjectName("consecutiveAlert")
        self._alert_banner.setStyleSheet(
            "QFrame#consecutiveAlert {"
            f"background-color:{theme.NG.soft};border:2px solid {theme.NG.fill};"
            "border-radius:6px;}"
        )
        banner_layout = QHBoxLayout()
        banner_layout.setContentsMargins(10, 6, 6, 6)
        self._alert_text = QLabel()
        self._alert_text.setFont(theme.ui_font(11, bold=True))
        self._alert_text.setWordWrap(True)
        self._alert_text.setStyleSheet(
            f"color:{theme.NG.on_soft};background:transparent;border:none;"
        )
        self._alert_text.setAlignment(Qt.AlignVCenter | Qt.AlignLeft)
        banner_layout.addWidget(self._alert_text, stretch=1)

        self._dismiss_alert_btn = QPushButton("✕")
        self._dismiss_alert_btn.setFixedSize(28, 28)
        self._dismiss_alert_btn.setStyleSheet(
            "QPushButton { background: transparent; border: none; "
            f"color: {theme.NG.on_soft}; font-weight: bold; padding: 0; }}"
            f"QPushButton:hover {{ background: {theme.NG.border}; border-radius: 4px; }}"
        )
        self._dismiss_alert_btn.clicked.connect(self._dismiss_alert)
        banner_layout.addWidget(self._dismiss_alert_btn)
        self._alert_banner.setLayout(banner_layout)
        self._alert_banner.setVisible(False)
        layout.addWidget(self._alert_banner)

        self.detail_list = VerdictDetailList(self)
        layout.addWidget(self.detail_list, stretch=1)

        self.action_area = QWidget(self)
        self._action_layout = QVBoxLayout(self.action_area)
        self._action_layout.setContentsMargins(0, 0, 0, 0)
        self._action_layout.setSpacing(8)
        layout.addWidget(self.action_area)

        self.session_stats = SessionStatsWidget()
        self.session_stats.consecutive_fail_reached.connect(self._show_alert)
        layout.addWidget(self.session_stats)

        # DEBT: the guidance card and the one-line fail reason are superseded
        # by the lamp subtitle and the detail rows (same sources). They stay as
        # hidden objects for one release so callers and their tests keep
        # working; remove them with the next cleanup of this panel.
        self.operator_guidance_card = OperatorGuidanceCard()
        self.operator_guidance_card.setParent(self)
        self.operator_guidance_card.hide()
        self.fail_reason_label = FailReasonLabel()
        self.fail_reason_label.setParent(self)
        self.fail_reason_label.hide()

        # Engineering detail stays one click away, out of the operator's path:
        # the toggle lives in the status bar and opens this group in place.
        self.debug_log_toggle = QPushButton("Debug Log >")
        self.debug_log_toggle.setObjectName("statusBarLink")
        self.debug_log_toggle.setCheckable(True)
        self.debug_log_toggle.toggled.connect(self._set_log_visible)

        self.log_group = QGroupBox("Debug Log")
        log_layout = QVBoxLayout()
        log_layout.setSpacing(4)

        self.result_widget = ResultDisplayWidget()
        log_layout.addWidget(self.result_widget, stretch=1)

        toolbar = QHBoxLayout()
        self._filter_chk = QCheckBox()
        self._filter_chk.toggled.connect(self._on_filter_toggled)
        toolbar.addWidget(self._filter_chk)
        toolbar.addStretch()

        self._clear_log_btn = QPushButton()
        self._clear_log_btn.setFixedWidth(90)
        self._clear_log_btn.clicked.connect(self._clear_log)
        toolbar.addWidget(self._clear_log_btn)
        log_layout.addLayout(toolbar)

        self.log_text = QTextEdit()
        self.log_text.setFont(theme.ui_font(8))
        self.log_text.setStyleSheet(
            "QTextEdit {"
            f"background-color:{theme.CANVAS};border:1px solid {theme.BORDER};"
            "border-radius:4px;}"
        )
        self.log_text.setReadOnly(True)
        log_layout.addWidget(self.log_text, stretch=1)
        self.log_group.setLayout(log_layout)
        self.log_group.setVisible(False)
        layout.addWidget(self.log_group, stretch=2)

        self.setLayout(layout)
        self.set_language(self._language)

    def set_idle_hint_override(self, text: str | None) -> None:
        """Replace the "ready" line under an idle lamp, or restore it.

        While inspection waits for the light to be calibrated, "place the
        part, then start" would contradict the disabled button below it.
        """
        text = text or None
        if text == self._idle_override:
            return
        self._idle_override = text
        if str(self.big_status_label.status).upper() not in _RESULT_STATUSES:
            self._on_lamp_status_changed(self.big_status_label.status)

    def install_source_bar(self, bar: QWidget) -> None:
        """Place the image-mode strip directly above the start button."""
        self._action_layout.insertWidget(0, bar)

    def install_actions(self, start_button: QPushButton, auto_switch: QWidget) -> None:
        """Place the primary action and the auto-trigger switch in the column."""
        self._start_button = start_button
        start_button.setFont(theme.ui_font(16, bold=True))
        self._action_layout.addWidget(start_button)

        auto_row = QHBoxLayout()
        auto_row.setSpacing(10)
        auto_row.addWidget(auto_switch)
        self.auto_hint_label = QLabel(self.action_area)
        self.auto_hint_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        auto_row.addWidget(self.auto_hint_label, 1)
        self.start_shortcut_label = QLabel(self.action_area)
        self.start_shortcut_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.start_shortcut_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        auto_row.addWidget(self.start_shortcut_label)
        self._action_layout.addLayout(auto_row)
        self._apply_action_text()
        self._apply_density()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._apply_density()

    def _apply_density(self) -> None:
        """Tighten the column on short screens (a 1366x768 panel).

        Only heights and spacing change; nothing is hidden, so an operator
        moving between stations sees the same elements in the same order.
        """
        compact = 0 < self.height() < _COMPACT_BELOW_PX
        if compact == getattr(self, "_compact", None):
            return
        self._compact = compact
        self.big_status_label.set_compact(compact)
        self.session_stats.set_compact(compact)
        self._root_layout.setSpacing(6 if compact else 10)
        start_button = getattr(self, "_start_button", None)
        if start_button is not None:
            start_button.setMinimumHeight(46 if compact else 64)

    def set_storage_state(self, state: str) -> None:
        """Show whether this inspection's record reached durable storage."""
        self.storage_status_label.set_state(state, self._language)

    def update_result(self, result: DetectionResult) -> None:
        """Update status indicators, fail reason, stats, and detail text."""
        self._last_result = result
        self.result_widget.update_result(result)
        self.fail_reason_label.update_from_result(result)
        self.operator_guidance_card.update_from_result(result)
        self.session_stats.record_result(result.status)
        self._render_result(result)
        if result.status == "PASS":
            self._dismiss_alert()

    def append_log(self, message: str) -> None:
        """Append a log line, respecting the active filter."""
        self._log_buffer.append(message)
        if self._log_filter_active and not self._is_important(message):
            return
        self.log_text.append(message)

    def set_language(self, language: str) -> None:
        """Update visible right-panel labels."""
        self._language = normalize_language(language)
        self.debug_log_toggle.setText(
            tr(self._language, "debug_log_open")
            if self.log_group.isVisible()
            else tr(self._language, "debug_log_closed")
        )
        self.log_group.setTitle(tr(self._language, "debug_log"))
        self._filter_chk.setText(tr(self._language, "filter_log"))
        self._filter_chk.setToolTip(tr(self._language, "filter_log"))
        self._clear_log_btn.setText(tr(self._language, "clear_log"))
        self._dismiss_alert_btn.setToolTip("Dismiss alert" if self._language == "en" else "關閉警示")

        self.big_status_label.set_language(self._language)
        self.detail_list.set_language(self._language)
        self.storage_status_label.set_language(self._language)
        self.fail_reason_label.set_language(self._language)
        self.operator_guidance_card.set_language(self._language)
        self.session_stats.set_language(self._language)
        self.result_widget.set_language(self._language)
        self._apply_action_text()

        if self._last_result is not None and self.big_status_label.status in _RESULT_STATUSES:
            self._render_result(self._last_result)
        else:
            self._on_lamp_status_changed(self.big_status_label.status)

        if self._alert_banner.isVisible():
            self._show_alert(self.session_stats.consecutive_fails)

    def _render_result(self, result: DetectionResult) -> None:
        self.verdict_subtitle_label.setText(verdict_subtitle(result, self._language))
        self.detail_list.set_rows(build_verdict_rows(result, self._language))
        self.detail_list.set_next_action(verdict_next_action(result, self._language))
        self._style_subtitle()

    def _style_subtitle(self) -> None:
        """Tint the subtitle with the lamp's tone, in its readable text shade."""
        color = {
            "ok": theme.OK.on_soft,
            "ng": theme.NG.on_soft,
            "warn": theme.WARN.on_soft,
        }.get(self.big_status_label.tone, theme.TEXT)
        self.verdict_subtitle_label.setStyleSheet(f"color:{color};padding:2px 6px;")

    def _on_lamp_status_changed(self, status: str) -> None:
        """Keep the subtitle and rows honest for states with no result.

        A result's own text arrives through :meth:`update_result`; for READY,
        RUNNING, AUTO and a bare ERROR the previous board's rows would
        describe a part that is no longer on the fixture, so they clear.
        """
        if str(status).upper() in _RESULT_STATUSES:
            return
        hint = idle_hint(status, self._language)
        if self._idle_override and hint == tr(self._language, "verdict_ready_hint"):
            hint = self._idle_override
        self.verdict_subtitle_label.setText(hint)
        self.detail_list.clear_rows()
        self._style_subtitle()

    def _apply_action_text(self) -> None:
        shortcut = getattr(self, "start_shortcut_label", None)
        if shortcut is not None:
            shortcut.setText(tr(self._language, "start_shortcut_hint"))
        auto_hint = getattr(self, "auto_hint_label", None)
        if auto_hint is not None:
            auto_hint.setText(tr(self._language, "auto_trigger_hint"))

    def _show_alert(self, count: int) -> None:
        self._alert_text.setText(tr(self._language, "consecutive_fail").format(count=count))
        self._alert_banner.setVisible(True)

    def _dismiss_alert(self) -> None:
        self._alert_banner.setVisible(False)

    @staticmethod
    def _is_important(message: str) -> bool:
        """Return True if the message should always be shown."""
        upper = message.upper()
        return any(
            keyword in upper
            for keyword in (
                "WARN",
                "WARNING",
                "ERROR",
                "FAIL",
                "CRITICAL",
                "EXCEPTION",
                "斷線",
                "失敗",
            )
        )

    def _on_filter_toggled(self, active: bool) -> None:
        self._log_filter_active = active
        self.log_text.clear()
        for message in self._log_buffer:
            if not active or self._is_important(message):
                self.log_text.append(message)

    def _clear_log(self) -> None:
        self._log_buffer.clear()
        self.log_text.clear()

    def _set_log_visible(self, visible: bool) -> None:
        self.log_group.setVisible(visible)
        self.debug_log_toggle.setText(
            tr(self._language, "debug_log_open")
            if visible
            else tr(self._language, "debug_log_closed")
        )
