from __future__ import annotations

import os
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PyQt5.QtCore import QRect, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPen,
    QPixmap,
)
from PyQt5.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.i18n import normalize_language, tr
from app.gui.verdict_presentation import (
    VerdictRow,
    alignment_issue_label,
    color_check_failure_text,
    color_item_label,
    verdict_headline,
)
from core.services.results.customer_message import (
    build_customer_message,
    reportable_color_failures,
)
from core.services.results.position_summary import (
    format_fixture_shift_hint,
    summarize_position_records,
)

if TYPE_CHECKING:
    from core.types import DetectionResult


class CameraStatusIndicator(QWidget):
    """Persistent, text-backed camera state for operators."""

    reconnect_requested = pyqtSignal()

    # state -> (background, text, border), all from the CIS tones.
    _STYLES = {
        "connecting": (theme.WARN.soft, theme.WARN.on_soft, theme.WARN.border),
        "reconnecting": (theme.WARN.soft, theme.WARN.on_soft, theme.WARN.border),
        "connected": (theme.INFO.soft, theme.INFO.on_soft, theme.INFO.border),
        "ready": (theme.OK.soft, theme.OK.on_soft, theme.OK.border),
        "unavailable": (theme.NG.soft, theme.NG.on_soft, theme.NG.border),
        "lost": (theme.NG.soft, theme.NG.on_soft, theme.NG.border),
        "disconnected": (
            theme.NEUTRAL.soft,
            theme.NEUTRAL.on_soft,
            theme.NEUTRAL.border,
        ),
        "image_mode": (
            theme.NEUTRAL.soft,
            theme.NEUTRAL.on_soft,
            theme.NEUTRAL.border,
        ),
    }
    _RECONNECT_STATES = frozenset({"unavailable", "lost", "disconnected"})

    def __init__(self, language: str = "en", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._language = normalize_language(language)
        self._state = "connecting"
        self._reconnect_allowed = True

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 4, 0)
        layout.setSpacing(5)

        self.state_label = QLabel(self)
        self.state_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.state_label)

        self.reconnect_button = QPushButton(self)
        self.reconnect_button.setObjectName("cameraStatusReconnect")
        self.reconnect_button.setStyleSheet(
            "QPushButton#cameraStatusReconnect {"
            "padding:2px 8px;border-radius:7px;font-size:9pt;"
            f"background:{theme.SURFACE};border:1px solid {theme.NG.border};"
            f"color:{theme.NG.on_soft};}}"
            "QPushButton#cameraStatusReconnect:hover {"
            f"background:{theme.NG.soft};}}"
            "QPushButton#cameraStatusReconnect:disabled {"
            f"background:{theme.DISABLED_FILL};color:{theme.DISABLED_TEXT};"
            f"border-color:{theme.DISABLED_FILL};}}"
        )
        self.reconnect_button.clicked.connect(self.reconnect_requested.emit)
        layout.addWidget(self.reconnect_button)
        self.set_state(self._state)

    @property
    def state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        """Update state atomically on the Qt GUI thread."""
        normalized = str(state).strip().lower()
        if normalized not in self._STYLES:
            raise ValueError(f"Unsupported camera indicator state: {state}")
        self._state = normalized
        self._render()

    def set_reconnect_allowed(self, allowed: bool) -> None:
        self._reconnect_allowed = bool(allowed)
        self._render()

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        self._render()

    def _render(self) -> None:
        background, foreground, border = self._STYLES[self._state]
        text = tr(self._language, f"camera_state_{self._state}")
        self.state_label.setText(f"● {text}")
        self.state_label.setStyleSheet(
            f"background:{background};color:{foreground};"
            f"border:1px solid {border};border-radius:11px;"
            "padding:3px 10px;font-weight:600;"
        )
        self.state_label.setToolTip(
            tr(self._language, f"camera_state_{self._state}_hint")
        )
        self.state_label.setAccessibleName(text)

        reconnect_visible = self._state in self._RECONNECT_STATES
        self.reconnect_button.setVisible(reconnect_visible)
        self.reconnect_button.setEnabled(
            reconnect_visible and self._reconnect_allowed
        )
        self.reconnect_button.setText(
            tr(self._language, "camera_status_reconnect")
        )


class BigStatusLabel(QLabel):
    """The verdict lamp: the largest thing on the operator's screen.

    Reads OK / NG in the line's own vocabulary; which pipeline stage produced
    an NG belongs in the detail rows, not in the instruction. The word is
    fitted to the lamp's width so a four-character Chinese state never clips
    on a 1366-px panel.
    """

    _MAX_PIXEL_SIZE = 96
    # Idle and transitional states stay calmer than a verdict, so OK / NG is
    # always the loudest thing the lamp has shown.
    _IDLE_MAX_PIXEL_SIZE = 56
    _MIN_PIXEL_SIZE = 28
    _HEIGHT = 128
    _COMPACT_HEIGHT = 80

    status_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__("")
        self._language = "en"
        self._status = ""
        self._tone = "neutral"
        self.setAlignment(Qt.AlignCenter)
        # Ignored width: the fitted font must never feed back into the layout.
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setFixedHeight(self._HEIGHT)
        self._render()

    @property
    def status(self) -> str:
        """The last pipeline status passed to :meth:`set_status`."""
        return self._status

    @property
    def tone(self) -> str:
        """The theme tone currently shown (``ok``, ``ng``, ``warn`` ...)."""
        return self._tone

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        self._render()

    def set_status(self, status: str) -> None:
        """Show the lamp for a pipeline status (PASS, FAIL, READY, ...)."""
        self._status = str(status or "")
        self._render()
        self.status_changed.emit(self._status)

    def set_compact(self, compact: bool) -> None:
        """A shorter lamp for short screens; the word still fills it."""
        height = self._COMPACT_HEIGHT if compact else self._HEIGHT
        if self.height() != height or self.minimumHeight() != height:
            self.setFixedHeight(height)
            self._fit_font()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._fit_font()

    def _render(self) -> None:
        headline = verdict_headline(self._status, self._language)
        self._tone = headline.tone
        palette = theme.tone(headline.tone)
        self.setText(headline.title)
        self.setAccessibleName(headline.title)
        self.setStyleSheet(
            "QLabel {"
            f"background-color:{palette.fill};color:{palette.on_fill};"
            f"border:1px solid {palette.border};border-radius:10px;"
            "padding:4px 12px;}"
        )
        self._fit_font()

    def _fit_font(self) -> None:
        available = max(self.width() - 40, 80)
        font = theme.ui_font(10, bold=True)
        is_verdict = self._tone in {"ok", "ng", "warn"}
        size = self._MAX_PIXEL_SIZE if is_verdict else self._IDLE_MAX_PIXEL_SIZE
        size = min(size, int(self.minimumHeight() * 0.72))
        while size > self._MIN_PIXEL_SIZE:
            font.setPixelSize(size)
            if QFontMetrics(font).horizontalAdvance(self.text()) <= available:
                break
            size -= 4
        font.setPixelSize(size)
        self.setFont(font)


class StorageStatusLabel(QLabel):
    """Whether this inspection's record reached durable storage.

    Deliberately separate from :class:`BigStatusLabel`. A failed write does not
    make the inspection verdict wrong — the board really was PASS or NG — it
    only means the evidence was not kept. Folding the two together would show
    ``ERROR`` for a perfectly good inspection and read to the operator as
    "the model failed", which is a different (and wrong) instruction.
    """

    #: state -> (i18n key for the value, background, text, border)
    _STATES: dict[str, tuple[str, str, str, str]] = {
        "pending": (
            "storage_state_pending",
            theme.NEUTRAL.soft,
            theme.NEUTRAL.on_soft,
            theme.NEUTRAL.border,
        ),
        "saved": (
            "storage_state_saved",
            theme.OK.soft,
            theme.OK.on_soft,
            theme.OK.border,
        ),
        "failed": (
            "storage_state_failed",
            theme.NG.soft,
            theme.NG.on_soft,
            theme.NG.border,
        ),
    }

    def __init__(self) -> None:
        super().__init__("")
        self.setWordWrap(True)
        self.setFont(theme.ui_font(9))
        self._language = "en"
        self._state = "hidden"
        self.hide()

    def set_state(self, state: str, language: str | None = None) -> None:
        """Show one of ``pending`` / ``saved`` / ``failed``; anything else hides.

        ``hidden`` is the honest state for a run with no storage stage at all
        (``persist=False``, or ``save_results`` disabled): claiming "saved"
        there would be a lie, and claiming "failed" a false alarm.
        """
        if language is not None:
            self._language = normalize_language(language)
        self._state = state if state in self._STATES else "hidden"
        self._render()

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        self._render()

    @property
    def state(self) -> str:
        """Current state, for tests and callers that need to re-render."""
        return self._state

    def _render(self) -> None:
        if self._state == "hidden":
            self.clear()
            self.setToolTip("")
            self.hide()
            return

        value_key, background, color, border = self._STATES[self._state]
        text = (
            f"{tr(self._language, 'storage_state_label')}: "
            f"{tr(self._language, value_key)}"
        )
        if self._state == "failed":
            text = f"{text}\n{tr(self._language, 'storage_failed_hint')}"
            self.setToolTip(tr(self._language, "storage_failed_hint"))
        else:
            self.setToolTip("")
        self.setText(text)
        self.setAccessibleName(text)
        self.setStyleSheet(
            f"QLabel {{ background-color: {background}; color: {color}; "
            f"border: 1px solid {border}; border-radius: 6px; padding: 3px 8px; }}"
        )
        self.show()


class AutoPhaseBanner(QLabel):
    """Always-visible phase banner for Auto Mode.

    Decouples operator state-awareness from the image tab selection: whatever
    tab the operator is on, this banner above the viewer shows the current
    auto-trigger phase in large localized text with a phase-specific colour.
    A slow background pulse on the active phases (positioning / inspecting)
    signals the system is alive — so a frozen pipeline is visually distinct
    from a genuine "waiting" state.
    """

    # Phase -> (i18n key, base colour, text colour, pulse colour or None).
    # TriggerState values are mapped to these operator-facing phases.
    _PHASES: dict[str, tuple[str, str, str, str | None]] = {
        "WAIT_EMPTY": (
            "auto_phase_wait_empty",
            theme.NEUTRAL.fill,
            theme.NEUTRAL.on_fill,
            None,
        ),
        "PRODUCT_APPEAR": (
            "auto_phase_positioning",
            theme.PRIMARY,
            "#FFFFFF",
            theme.PRIMARY_HOVER,
        ),
        "WAIT_STABLE": (
            "auto_phase_positioning",
            theme.PRIMARY,
            "#FFFFFF",
            theme.PRIMARY_HOVER,
        ),
        "CAPTURE_LOCK": (
            "auto_phase_inspecting",
            theme.WARN.fill,
            theme.WARN.on_fill,
            "#F4A97A",
        ),
        "INSPECTING": (
            "auto_phase_inspecting",
            theme.WARN.fill,
            theme.WARN.on_fill,
            "#F4A97A",
        ),
    }
    # States whose display is owned by set_result() — the banner must not
    # overwrite the PASS/FAIL shown after inspection completes.
    _RESULT_OWNED = frozenset({"SHOW_RESULT", "WAIT_REMOVE"})

    _RESULT_COLORS: dict[str, tuple[str, str]] = {
        "PASS": (theme.OK.fill, theme.OK.on_fill),
        "FAIL": (theme.NG.fill, theme.NG.on_fill),
        "DETECTION_FAIL": (theme.NG.fill, theme.NG.on_fill),
        "ERROR": (theme.WARN.fill, theme.WARN.on_fill),
        "INFERENCE_ERROR": (theme.WARN.fill, theme.WARN.on_fill),
    }

    def __init__(self) -> None:
        super().__init__("")
        self.setAlignment(Qt.AlignCenter)
        self.setFont(theme.ui_font(16, bold=True))
        self.setMinimumHeight(46)
        self.hide()
        self._pulse_on = False
        self._base_color = ""
        self._pulse_color: str | None = None
        self._text_color = "#ffffff"
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(450)
        self._pulse_timer.timeout.connect(self._tick_pulse)

    # -- public API ----------------------------------------------------

    def set_phase(self, state_name: str, language: str) -> None:
        """Show the operator-facing phase for an auto-trigger state.

        Result-owned states (SHOW_RESULT/WAIT_REMOVE) are ignored so the
        PASS/FAIL set by set_result() stays on screen until the next cycle.
        """
        if state_name in self._RESULT_OWNED:
            return
        phase = self._PHASES.get(state_name)
        if phase is None:
            return
        key, base, text_color, pulse = phase
        self._apply(tr(language, key), base, text_color, pulse)

    def set_result(self, status: str, language: str) -> None:
        """Show the inspection verdict (PASS/FAIL/ERROR) after a cycle."""
        status = (status or "").upper()
        base, text_color = self._RESULT_COLORS.get(
            status, (theme.NEUTRAL.fill, theme.NEUTRAL.on_fill)
        )
        remove_hint = tr(language, "auto_phase_remove")
        label = status.replace("_", " ") if status else remove_hint
        self._apply(f"{label}  ·  {remove_hint}", base, text_color, None)

    def activate(self, language: str) -> None:
        """Show the banner and reset it to the initial waiting phase."""
        self.set_phase("WAIT_EMPTY", language)
        self.show()

    def deactivate(self) -> None:
        """Hide the banner and stop the pulse when leaving Auto Mode."""
        self._pulse_timer.stop()
        self.hide()

    # -- internals -----------------------------------------------------

    def _apply(self, text: str, base: str, text_color: str, pulse: str | None) -> None:
        self.setText(text)
        self._base_color = base
        self._pulse_color = pulse
        self._text_color = text_color
        self._pulse_on = False
        self._render(base)
        if pulse is not None:
            self._pulse_timer.start()
        else:
            self._pulse_timer.stop()

    def _tick_pulse(self) -> None:
        if self._pulse_color is None:
            self._pulse_timer.stop()
            return
        self._pulse_on = not self._pulse_on
        self._render(self._pulse_color if self._pulse_on else self._base_color)

    def _render(self, bg: str) -> None:
        self.setStyleSheet(
            f"""
            QLabel {{
                background-color: {bg};
                color: {self._text_color};
                border-radius: 6px;
                padding: 8px;
            }}
            """
        )


class FailReasonLabel(QLabel):
    """One-line summary of why the last result failed."""

    _STYLE_FAIL = (
        f"background-color: {theme.WARN.soft}; color: {theme.WARN.on_soft};"
        f"border: 1px solid {theme.WARN.border}; border-radius: 4px;"
        "padding: 4px 8px; font-size: 10pt;"
    )
    _STYLE_CLEAR = "color: transparent; border: none; padding: 4px 8px;"

    def __init__(self) -> None:
        super().__init__("")
        self._language = "en"
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setStyleSheet(self._STYLE_CLEAR)

    def set_language(self, language: str) -> None:
        """Set display language for future updates."""
        self._language = normalize_language(language)

    def update_from_result(self, result: DetectionResult) -> None:
        """Extract top-level FAIL reasons and display them."""
        if result.status not in {"FAIL", "DETECTION_FAIL", "INFERENCE_ERROR"}:
            self.clear_reason()
            return

        if result.status == "INFERENCE_ERROR":
            self.setText(result.error or "Inference/backend runtime error")
            self.setStyleSheet(self._STYLE_FAIL)
            return

        reasons: list[str] = []
        metadata = result.metadata or {}

        if result.error:
            reasons.append(str(result.error))

        decision = metadata.get("decision")
        decision_reasons: list[str] = []
        if isinstance(decision, dict):
            decision_reasons = [str(reason) for reason in (decision.get("reasons") or [])]
        if "BOARD_ALIGNMENT" in decision_reasons:
            detail = tr(self._language, "position_offset")
            alignment_quality = metadata.get("alignment_quality")
            if isinstance(alignment_quality, dict):
                issues = alignment_quality.get("issues") or []
                if issues:
                    issue_text = ", ".join(_alignment_issue_label(str(i), self._language) for i in issues[:2])
                    detail = f"{detail}: {issue_text}"
            reasons.append(detail)

        missing = result.missing_items or []
        if missing:
            suffix = "..." if len(missing) > 3 else ""
            reasons.append(
                f"{tr(self._language, 'missing')}: {', '.join(str(i) for i in missing[:3])}{suffix}"
            )

        color_check = result.color_check or {}
        if color_check and not color_check.get("is_ok", True):
            # Shares the card's definition of which failures belong to the board,
            # so this banner cannot name a box the duplicate filter removed and
            # the operator cannot find in the image.
            bad = [
                _color_check_failure_text(c, self._language)
                for c in reportable_color_failures(result)
            ]
            reasons.append(
                "; ".join(str(i) for i in bad[:3]) if bad else tr(self._language, "color_error")
            )

        seq = result.sequence_check or {}
        if seq and not seq.get("is_ok", True):
            reason_key = seq.get("reason", "")
            reasons.append(
                tr(self._language, "sequence_order_error")
                if reason_key == "order_mismatch"
                else tr(self._language, "sequence_length_error")
            )

        position_summary = summarize_position_records(
            [{"label": item.label, **item.metadata} for item in (result.items or [])]
        )
        if position_summary.fail_count > 0:
            labels = [issue.label for issue in position_summary.issues]
            suffix = "..." if len(labels) > 3 else ""
            reasons.append(
                f"{tr(self._language, 'position_offset')}: {', '.join(labels[:3])}{suffix}"
            )
            fixture_hint = format_fixture_shift_hint(position_summary)
            if fixture_hint:
                reasons.append(fixture_hint)

        self.setText(" | ".join(reasons) if reasons else tr(self._language, "unknown_reason"))
        self.setStyleSheet(self._STYLE_FAIL)

    def clear_reason(self) -> None:
        """Hide the fail reason row."""
        self.setText("")
        self.setStyleSheet(self._STYLE_CLEAR)


class OperatorGuidanceCard(QFrame):
    """Customer-facing guidance card with next action."""

    _STYLES = {
        "success": (
            f"QFrame {{ background-color: {theme.OK.soft}; "
            f"border: 1px solid {theme.OK.border}; "
            "border-radius: 8px; padding: 8px; }"
        ),
        "warning": (
            f"QFrame {{ background-color: {theme.WARN.soft}; "
            f"border: 1px solid {theme.WARN.border}; "
            "border-radius: 8px; padding: 8px; }"
        ),
        "danger": (
            f"QFrame {{ background-color: {theme.NG.soft}; "
            f"border: 1px solid {theme.NG.border}; "
            "border-radius: 8px; padding: 8px; }"
        ),
    }

    def __init__(self) -> None:
        super().__init__()
        self._language = "en"
        self._last_result: DetectionResult | None = None
        self._headline = QLabel()
        self._action = QLabel()
        self._details = QLabel()
        self._setup_ui()
        self.show_waiting()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        self._headline.setFont(QFont("Microsoft JhengHei", 14, QFont.Bold))
        self._headline.setWordWrap(True)

        self._action.setFont(QFont("Microsoft JhengHei", 10, QFont.Bold))
        self._action.setWordWrap(True)

        self._details.setFont(QFont("Microsoft JhengHei", 9))
        self._details.setWordWrap(True)

        layout.addWidget(self._headline)
        layout.addWidget(self._action)
        layout.addWidget(self._details)
        self.setLayout(layout)

    def set_language(self, language: str) -> None:
        """Update card language and re-render the current result."""
        self._language = normalize_language(language)
        if self._last_result is None:
            self.show_waiting()
        else:
            self.update_from_result(self._last_result)

    def show_waiting(self) -> None:
        """Render the idle state."""
        self.show_message(
            tr(self._language, "waiting_detection"),
            tr(self._language, "place_part_start"),
            "warning",
            [],
        )

    def update_from_result(self, result: DetectionResult) -> None:
        """Render guidance for the latest result."""
        self._last_result = result
        if self._language == "zh":
            message = build_customer_message(result)
            self.show_message(
                message.headline,
                message.action,
                message.severity,
                message.details,
            )
            return

        missing = result.missing_items or []
        unexpected = result.unexpected_items or []
        if result.status == "PASS":
            self.show_message("PASS", "Continue production.", "success", [])
            return
        if result.status == "INFERENCE_ERROR":
            self.show_message(
                "INFERENCE ERROR",
                "Check model/backend status and run inspection again.",
                "danger",
                [result.error] if result.error else [],
            )
            return

        details: list[str] = []
        if missing:
            details.append(f"{tr(self._language, 'missing')}: {', '.join(str(i) for i in missing)}")
        if unexpected:
            details.append(
                f"{tr(self._language, 'unexpected_items')}: {', '.join(str(i) for i in unexpected)}"
            )
        self.show_message(
            "DETECTION FAIL",
            "Review listed defects, reposition the product, then inspect again.",
            "danger",
            details,
        )

    def show_message(
        self,
        headline: str,
        action: str,
        severity: str,
        details: list[str],
    ) -> None:
        """Display a guidance message."""
        self.setStyleSheet(self._STYLES.get(severity, self._STYLES["warning"]))
        self._headline.setText(headline)
        self._action.setText(action)
        self._details.setText("\n".join(f"- {detail}" for detail in details) if details else "")


class SessionStatsWidget(QGroupBox):
    """Current-shift PASS/FAIL counters and consecutive-fail alert."""

    CONSECUTIVE_FAIL_ALERT: int = 3
    consecutive_fail_reached = pyqtSignal(int)

    # Tile backgrounds for the consecutive-NG counter: calm, then alarmed.
    _STYLE_NORMAL = (
        f"color: {theme.TEXT}; background: {theme.CANVAS}; "
        "border-radius: 6px; padding: 2px 6px;"
    )
    _STYLE_ALERT = (
        f"color: {theme.NG.on_fill}; background: {theme.NG.fill}; "
        "border-radius: 6px; padding: 2px 6px;"
    )

    def __init__(self) -> None:
        super().__init__("Shift Stats")
        self._language = "en"
        self._pass = 0
        self._fail = 0
        self._consecutive_fails = 0
        self._build_ui()
        self.set_language(self._language)

    def _build_ui(self) -> None:
        grid = QGridLayout()
        grid.setContentsMargins(10, 14, 10, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)

        caption_font = theme.ui_font(9)
        number_font = theme.ui_font(20, bold=True)
        self._grid = grid

        def _header(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setFont(caption_font)
            lbl.setStyleSheet(f"color: {theme.TEXT_MUTED};")
            lbl.setAlignment(Qt.AlignCenter)
            return lbl

        def _value(color: str) -> QLabel:
            lbl = QLabel("0")
            lbl.setFont(number_font)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(f"color: {color};")
            return lbl

        self._total_lbl = _value(theme.TEXT)
        # The CIS green fails as text on white (2.3:1); its dark partner reads.
        self._pass_lbl = _value(theme.OK.on_soft)
        self._fail_lbl = _value(theme.NG.on_soft)
        self._consec_lbl = _value(theme.TEXT)

        self._total_header = _header("Inspected")
        self._pass_header = _header("OK")
        self._fail_header = _header("NG")
        self._consec_header = _header("Consecutive NG")

        for column, (value, header) in enumerate(
            (
                (self._total_lbl, self._total_header),
                (self._pass_lbl, self._pass_header),
                (self._fail_lbl, self._fail_header),
                (self._consec_lbl, self._consec_header),
            )
        ):
            grid.addWidget(value, 0, column)
            grid.addWidget(header, 1, column)
            grid.setColumnStretch(column, 1)

        # Yield is a supervisor's number, not an operator's instruction, so it
        # sits as a caption under the tiles rather than as a fifth tile.
        yield_row = QHBoxLayout()
        yield_row.setSpacing(4)
        self._yield_header = _header("Yield")
        self._yield_header.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._yield_lbl = QLabel("0.0%")
        self._yield_lbl.setFont(caption_font)
        self._yield_lbl.setStyleSheet(f"color: {theme.TEXT};")
        yield_row.addStretch(1)
        yield_row.addWidget(self._yield_header)
        yield_row.addWidget(self._yield_lbl)
        grid.addLayout(yield_row, 2, 0, 1, 4)

        self.setLayout(grid)

    @property
    def consecutive_fails(self) -> int:
        """Read-only view of the current consecutive-FAIL counter."""
        return self._consecutive_fails

    def set_compact(self, compact: bool) -> None:
        """Smaller numbers and margins for short screens."""
        number_font = theme.ui_font(15 if compact else 20, bold=True)
        for label in (self._total_lbl, self._pass_lbl, self._fail_lbl, self._consec_lbl):
            label.setFont(number_font)
        if compact:
            self._grid.setContentsMargins(10, 8, 10, 4)
        else:
            self._grid.setContentsMargins(10, 14, 10, 8)

    def set_language(self, language: str) -> None:
        """Update labels and tooltip language."""
        self._language = normalize_language(language)
        self.setTitle(tr(self._language, "shift_stats"))
        self._total_header.setText(tr(self._language, "stats_total"))
        self._pass_header.setText(tr(self._language, "stats_ok"))
        self._fail_header.setText(tr(self._language, "stats_ng"))
        self._yield_header.setText(tr(self._language, "yield"))
        self._consec_header.setText(tr(self._language, "stats_consecutive"))
        self._refresh()

    def record_result(self, status: str) -> None:
        """Update counters based on detection status."""
        if status == "PASS":
            self._pass += 1
            self._consecutive_fails = 0
        elif status in {"FAIL", "DETECTION_FAIL"}:
            self._fail += 1
            self._consecutive_fails += 1
        self._refresh()

    def reset_session(self) -> None:
        """Reset all counters to zero."""
        self._pass = 0
        self._fail = 0
        self._consecutive_fails = 0
        self._refresh()

    def _refresh(self) -> None:
        total = self._pass + self._fail
        yield_pct = f"{self._pass / total * 100:.1f}%" if total else "0.0%"

        self._total_lbl.setText(str(total))
        self._pass_lbl.setText(str(self._pass))
        self._fail_lbl.setText(str(self._fail))
        self._yield_lbl.setText(yield_pct)
        self._consec_lbl.setText(str(self._consecutive_fails))

        if self._consecutive_fails >= self.CONSECUTIVE_FAIL_ALERT:
            self._consec_lbl.setStyleSheet(self._STYLE_ALERT)
            self._consec_lbl.setToolTip(
                tr(self._language, "consecutive_fail").format(count=self._consecutive_fails)
            )
            self.consecutive_fail_reached.emit(self._consecutive_fails)
        else:
            self._consec_lbl.setStyleSheet(self._STYLE_NORMAL)
            self._consec_lbl.setToolTip("")


class CurrentPageStack(QStackedWidget):
    """A stacked widget sized by the page on screen, not its tallest page.

    A plain ``QStackedWidget`` takes the largest minimum of every page, so the
    inspection records page (about 730 px) forced the whole window taller
    than a 1366x768 panel even while the operator was on the inspection
    screen, pushing the status bar off the bottom.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # Without this the internal layout pins the stack's minimum size to
        # the largest page, overriding minimumSizeHint below.
        self.layout().setSizeConstraint(QLayout.SetNoConstraint)
        self.currentChanged.connect(lambda _index: self.updateGeometry())

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        page = self.currentWidget()
        if page is None:
            return super().minimumSizeHint()
        return page.minimumSizeHint().expandedTo(page.minimumSize())


class VerdictDetailList(QFrame):
    """One row per check: a glyph, the check's name, and what it found.

    The glyph (✓ / ✕) carries the verdict for operators who cannot tell the
    row colours apart; the colour only reinforces it.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("verdictDetailList")
        self.setStyleSheet(
            "QFrame#verdictDetailList {"
            f"background:{theme.SURFACE};border:1px solid {theme.BORDER};"
            "border-radius:8px;}"
        )
        self._language = "en"
        self._rows: tuple[VerdictRow, ...] = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 12)
        layout.setSpacing(6)

        self.title_label = QLabel(self)
        self.title_label.setFont(theme.ui_font(11, bold=True))
        self.title_label.setStyleSheet("border:0;")
        layout.addWidget(self.title_label)

        # Rows scroll inside the card: a board with many findings must not
        # push the start button off a 1366x768 panel.
        self._scroll = QScrollArea(self)
        self._scroll.setMinimumHeight(36)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet("QScrollArea { background: transparent; border: 0; }")
        self._rows_host = QWidget()
        self._rows_host.setObjectName("verdictRowsHost")
        self._rows_host.setStyleSheet("QWidget#verdictRowsHost { background: transparent; }")
        host_layout = QVBoxLayout(self._rows_host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(0)
        self._rows_layout = QVBoxLayout()
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(0)
        host_layout.addLayout(self._rows_layout)

        self.placeholder_label = QLabel(self._rows_host)
        self.placeholder_label.setWordWrap(True)
        self.placeholder_label.setStyleSheet(
            f"color:{theme.TEXT_MUTED};border:0;padding:4px 0;"
        )
        host_layout.addWidget(self.placeholder_label)

        # Directly under the rows (not pinned to the card's bottom), so the
        # instruction is read right after what it is about.
        self.next_action_label = QLabel(self._rows_host)
        self.next_action_label.setObjectName("verdictNextAction")
        self.next_action_label.setWordWrap(True)
        self.next_action_label.setFont(theme.ui_font(11, bold=True))
        self.next_action_label.setStyleSheet(
            "QLabel#verdictNextAction {"
            f"background:{theme.PRIMARY_SOFT};color:{theme.PRIMARY};"
            "border:0;border-radius:6px;padding:7px 10px;margin-top:6px;}"
        )
        self.next_action_label.hide()
        host_layout.addWidget(self.next_action_label)
        host_layout.addStretch(1)
        self._scroll.setWidget(self._rows_host)
        layout.addWidget(self._scroll, 1)
        self.set_language(self._language)

    @property
    def rows(self) -> tuple[VerdictRow, ...]:
        return self._rows

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        self.title_label.setText(tr(self._language, "detail_title"))
        self.placeholder_label.setText(tr(self._language, "detail_waiting"))
        self.set_next_action(getattr(self, "_next_action", ""))

    def set_next_action(self, action: str) -> None:
        """The instruction after the rows; empty hides it (a pass needs none)."""
        self._next_action = str(action or "").strip()
        if not self._next_action:
            self.next_action_label.clear()
            self.next_action_label.hide()
            return
        self.next_action_label.setText(
            f"{tr(self._language, 'next_action_label')}：{self._next_action}"
        )
        self.next_action_label.show()

    def set_rows(self, rows: tuple[VerdictRow, ...]) -> None:
        """Replace the listed checks; an empty tuple shows the placeholder."""
        self._rows = tuple(rows)
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # Detach now: deleteLater alone leaves the old row painted
                # under the new one until the event loop gets back around.
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        for index, row in enumerate(self._rows):
            self._rows_layout.addWidget(
                self._build_row(row, divider=index > 0)
            )
        self.placeholder_label.setVisible(not self._rows)

    def clear_rows(self) -> None:
        self.set_rows(())
        self.set_next_action("")

    def _build_row(self, row: VerdictRow, *, divider: bool) -> QWidget:
        frame = QFrame(self._rows_host)
        frame.setObjectName("verdictRow")
        frame.setStyleSheet(
            "QFrame#verdictRow {border:0;"
            + (f"border-top:1px solid {theme.BORDER};" if divider else "")
            + "}"
        )
        line = QHBoxLayout(frame)
        line.setContentsMargins(0, 7, 0, 7)
        line.setSpacing(10)

        glyph = QLabel("✓" if row.ok else "✕", frame)
        glyph.setFixedWidth(22)
        glyph.setAlignment(Qt.AlignCenter)
        glyph.setFont(theme.ui_font(12, bold=True))
        glyph.setStyleSheet(
            f"color:{theme.OK.on_soft if row.ok else theme.NG.fill};border:0;"
        )
        line.addWidget(glyph, 0, Qt.AlignTop)

        name = QLabel(row.label, frame)
        name.setMinimumWidth(48)
        name.setStyleSheet(f"color:{theme.TEXT_MUTED};border:0;")
        line.addWidget(name, 0, Qt.AlignTop)

        text = QLabel(row.text, frame)
        text.setWordWrap(True)
        text.setFont(theme.ui_font(11, bold=not row.ok))
        text.setStyleSheet(
            f"color:{theme.TEXT if row.ok else theme.NG.on_soft};border:0;"
        )
        line.addWidget(text, 1)
        frame.setAccessibleName(f"{row.label}: {row.text}")
        return frame


class ToggleSwitch(QCheckBox):
    """A checkbox drawn as an on/off switch, keeping QCheckBox's API.

    ``isChecked`` / ``setChecked`` / ``toggled`` behave exactly as before, so
    existing auto-mode wiring and tests need no change. The whole row,
    including the caption, is the hit target.
    """

    _TRACK_WIDTH = 44
    _TRACK_HEIGHT = 24
    _GAP = 10

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.PointingHandCursor)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        metrics = self.fontMetrics()
        width = (
            self._TRACK_WIDTH
            + self._GAP
            + metrics.horizontalAdvance(self.text())
            + 4
        )
        height = max(self._TRACK_HEIGHT, metrics.height()) + 6
        return QSize(width, height)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return self.sizeHint()

    def hitButton(self, pos) -> bool:  # noqa: N802 - Qt override
        return self.rect().contains(pos)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        top = (self.height() - self._TRACK_HEIGHT) / 2
        track = QRectF(1, top, self._TRACK_WIDTH, self._TRACK_HEIGHT)
        if not self.isEnabled():
            track_color = theme.DISABLED_FILL
        elif self.isChecked():
            track_color = theme.PRIMARY
        else:
            track_color = theme.AUX_GREY
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(track_color))
        radius = self._TRACK_HEIGHT / 2
        painter.drawRoundedRect(track, radius, radius)

        knob = self._TRACK_HEIGHT - 6
        knob_x = (
            track.right() - knob - 3 if self.isChecked() else track.left() + 3
        )
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(QRectF(knob_x, top + 3, knob, knob))

        if self.hasFocus():
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(theme.AUX_BLUE), 2))
            painter.drawRoundedRect(track.adjusted(-2, -2, 2, 2), radius + 2, radius + 2)

        painter.setPen(
            QColor(theme.TEXT if self.isEnabled() else theme.DISABLED_TEXT)
        )
        painter.setFont(self.font())
        text_left = self._TRACK_WIDTH + self._GAP
        painter.drawText(
            QRect(text_left, 0, self.width() - text_left, self.height()),
            Qt.AlignVCenter | Qt.AlignLeft,
            self.text(),
        )
        painter.end()


class ImageViewer(QLabel):
    """Simple image container with placeholder text."""

    def __init__(self, title: str = "image") -> None:
        super().__init__()
        self._title = title
        self._language = "en"
        self._load_token = 0
        self._last_image_path: str | None = None
        self._setup_ui()

    def _setup_ui(self) -> None:
        self.setMinimumSize(300, 300)
        # A light stage: the dark navy frame used to be the loudest thing on
        # an idle screen while carrying no information.
        self.setStyleSheet(
            "QLabel {"
            f"border: 1px solid {theme.BORDER};"
            "border-radius: 6px;"
            f"background-color: {theme.IMAGE_STAGE};"
            f"color: {theme.NEUTRAL.on_soft};"
            "font-size: 12pt;"
            "}"
        )
        self.setAlignment(Qt.AlignCenter)
        self.setScaledContents(False)
        self._set_waiting_text()

    def set_language(self, language: str) -> None:
        """Update placeholder language."""
        self._language = normalize_language(language)
        if self.pixmap() is None:
            self._set_waiting_text()

    def clear(self) -> None:
        """Cancel in-flight deferred loads before clearing."""
        self._load_token += 1
        self._last_image_path = None
        super().clear()
        self._set_waiting_text()

    def set_title(self, title: str) -> None:
        """Update placeholder title without disturbing a loaded pixmap."""
        self._title = title
        if self.pixmap() is None:
            self._set_waiting_text()

    def set_image(self, image_path: str) -> None:
        """Load and display an image from disk."""
        self._load_token += 1
        token = self._load_token

        if os.path.exists(image_path):
            self._last_image_path = image_path
            self.setText("Loading image...")
            QTimer.singleShot(0, lambda p=image_path, t=token: self._load_and_display(p, t))
        else:
            self.setText(f"Unable to load {self._title}")

    def _load_and_display(self, image_path: str, token: int) -> None:
        """Read file from disk and scale for display."""
        if token != self._load_token:
            return
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            scaled = pixmap.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.setPixmap(scaled)
        else:
            self.setText(f"Unable to load {self._title}")

    def display_image(self, image: QImage | np.ndarray) -> None:
        """Display a QImage or BGR numpy array."""
        # A live frame is also a new load request.  Cancel deferred disk loads
        # from an older inspection before updating the pixmap.
        self._load_token += 1
        try:
            if isinstance(image, QImage):
                self.setPixmap(
                    QPixmap.fromImage(image).scaled(
                        self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
                    )
                )
            elif isinstance(image, np.ndarray) and image.size > 0:
                rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_image.shape
                bytes_per_line = ch * w
                qt_image = QImage(
                    rgb_image.data,
                    w,
                    h,
                    bytes_per_line,
                    QImage.Format_RGB888,
                )
                self.setPixmap(
                    QPixmap.fromImage(qt_image).scaled(
                        self.size(), Qt.KeepAspectRatio, Qt.FastTransformation
                    )
                )
            else:
                self.clear()
                self.setText("Unable to display image")
        except Exception:
            self.clear()
            self.setText("Unable to display image")

    def _set_waiting_text(self) -> None:
        if self._language == "zh":
            self.setText(f"{tr(self._language, 'waiting_detection')}: {self._title}")
        else:
            self.setText(f"Waiting for {self._title}")


class ResultDisplayWidget(QWidget):
    """Scrollable textual representation of detection outcomes."""

    def __init__(self) -> None:
        super().__init__()
        self._language = "en"
        self._last_result: DetectionResult | None = None
        self._title = QLabel()
        self._result_text = QTextEdit()
        self._setup_ui()
        self.set_language(self._language)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout()

        self._title.setFont(QFont("Microsoft JhengHei", 12, QFont.Bold))
        self._title.setStyleSheet("color: #2c3e50; margin-bottom: 10px;")

        self._result_text.setFont(QFont("Consolas", 9))
        self._result_text.setStyleSheet(
            """
            QTextEdit {
                background-color: #ffffff;
                border: 1px solid #dee2e6;
                border-radius: 4px;
                padding: 8px;
            }
            """
        )
        self._result_text.setReadOnly(True)

        layout.addWidget(self._title)
        layout.addWidget(self._result_text)
        self.setLayout(layout)

    def set_language(self, language: str) -> None:
        """Update detail panel language."""
        self._language = normalize_language(language)
        self._title.setText(tr(self._language, "result_details"))
        if self._last_result is not None:
            self.update_result(self._last_result)

    def update_result(self, result: DetectionResult) -> None:
        """Render detection result details into the text panel."""
        self._last_result = result

        product = result.product or "N/A"
        area = result.area or "N/A"
        inference_type = result.inference_type or "N/A"
        ckpt_name = os.path.basename(result.ckpt_path) if result.ckpt_path else "N/A"
        missing = result.missing_items or []
        over = result.over_items or []
        unexpected = result.unexpected_items or []

        lines: list[str] = []
        lines.extend(self._field_decision_lines(result))

        lines.append(f"\n=== {tr(self._language, 'basic_info')} ===")
        lines.append(f"{tr(self._language, 'status')}: {result.status}")
        lines.append(f"{tr(self._language, 'product_area')}: {product} / {area}")
        lines.append(f"{tr(self._language, 'type')}: {inference_type}")
        lines.append(f"{tr(self._language, 'model_file')}: {ckpt_name}")
        lines.append(f"{tr(self._language, 'latency')}: {result.latency * 1000:.1f} ms")

        lines.append(f"\n=== {tr(self._language, 'key_counts')} ===")
        lines.append(f"{tr(self._language, 'detections')}: {len(result.items)}")
        if result.anomaly_score is not None:
            lines.append(f"{tr(self._language, 'anomaly_score')}: {result.anomaly_score}")
        lines.append(f"{tr(self._language, 'missing_count')}: {len(missing)}")
        lines.append(f"{tr(self._language, 'extra_count')}: {len(over)}")
        if isinstance(unexpected, (list, tuple)):
            lines.append(f"{tr(self._language, 'unexpected_count')}: {len(unexpected)}")

        self._append_duplicate_filter_lines(lines, result)
        self._append_sequence_lines(lines, result)
        self._append_color_lines(lines, result)
        self._append_list_section(lines, "missing_list", missing)
        self._append_list_section(lines, "extra_items", over)
        self._append_list_section(lines, "unexpected_items", unexpected)
        self._append_position_lines(lines, result)
        self._append_decision_lines(lines, result)
        self._append_alignment_lines(lines, result)
        self._append_detection_lines(lines, result)

        lines.append("===================")
        self._result_text.setPlainText("\n".join(lines))

    def _field_decision_lines(self, result: DetectionResult) -> list[str]:
        if self._language == "zh":
            message = build_customer_message(result)
            lines = [
                f"=== {tr(self._language, 'field_decision')} ===",
                f"{tr(self._language, 'conclusion')}: {message.headline}",
                f"{tr(self._language, 'next_action')}: {message.action}",
            ]
            lines.extend(f"- {detail}" for detail in message.details)
            return lines

        if result.status == "PASS":
            conclusion = "PASS"
            action = "Continue production."
        elif result.status == "INFERENCE_ERROR":
            conclusion = "INFERENCE ERROR"
            action = "Check model/backend status and run inspection again."
        else:
            conclusion = "DETECTION FAIL"
            action = "Review defects and run inspection again."
        return [
            f"=== {tr(self._language, 'field_decision')} ===",
            f"{tr(self._language, 'conclusion')}: {conclusion}",
            f"{tr(self._language, 'next_action')}: {action}",
        ]

    def _append_sequence_lines(self, lines: list[str], result: DetectionResult) -> None:
        seq_check = result.sequence_check
        if not seq_check:
            return
        is_ok = seq_check.get("is_ok", True)
        status_str = "PASS" if is_ok else "FAIL"
        lines.append(f"{tr(self._language, 'sequence_check')}: {status_str}")
        if is_ok:
            return
        reason = seq_check.get("reason", "")
        if reason == "length_mismatch":
            reason_text = tr(self._language, "sequence_length_error")
        elif reason == "order_mismatch":
            reason_text = tr(self._language, "sequence_order_error")
        else:
            reason_text = str(reason or tr(self._language, "unknown_reason"))
        lines.append(f"  - {tr(self._language, 'error_reason')}: {reason_text}")
        lines.append(f"  - {tr(self._language, 'expected_order')}: {seq_check.get('expected')}")
        lines.append(f"  - {tr(self._language, 'observed_order')}: {seq_check.get('observed')}")

    def _append_color_lines(self, lines: list[str], result: DetectionResult) -> None:
        color_info = result.color_check
        if not color_info:
            lines.append(f"\n=== {tr(self._language, 'color_check')}: {tr(self._language, 'not_run')} ===")
            return
        color_ok = color_info.get("is_ok", True)
        color_status = "PASS" if color_ok else "FAIL"
        lines.append(f"\n=== {tr(self._language, 'color_check')}: {color_status} ===")
        color_items = color_info.get("items") or []
        effective_indices = {
            int(item.metadata.get("source_index", position))
            for position, item in enumerate(result.items or [])
        }
        visible_color_items = []
        for position, color_item in enumerate(color_items):
            try:
                source_index = int(color_item.get("index", position))
            except (TypeError, ValueError):
                continue
            if source_index in effective_indices:
                visible_color_items.append(color_item)
        for color_item in visible_color_items:
            is_ok = bool(color_item.get("is_ok", True))
            item_status = "OK" if is_ok else "NG"
            if is_ok:
                cls_name = _color_item_label(color_item, self._language)
                pred = color_item.get("best_color") or tr(
                    self._language, "unknown_color"
                )
                description = f"{cls_name} -> {pred}"
            else:
                # This detail panel keeps the raw diff/threshold numbers (they
                # are debugging context); the description text itself shares
                # the same mismatch-vs-low-confidence classification as the
                # main operator guidance card so the two never read as if a
                # different item or a different color had failed.
                description = _color_check_failure_text(color_item, self._language)
            diff = color_item.get("diff", 0)
            threshold = color_item.get("threshold", 0)
            lines.append(
                f"  {item_status} {description} "
                f"(diff={diff:.2f}, thr={threshold:.2f})"
            )
        if not visible_color_items:
            lines.append(f"  ({tr(self._language, 'none')})")

    def _append_duplicate_filter_lines(
        self,
        lines: list[str],
        result: DetectionResult,
    ) -> None:
        metadata = result.metadata or {}
        duplicate_filter = metadata.get("duplicate_filter")
        if not isinstance(duplicate_filter, dict):
            return
        status = str(duplicate_filter.get("status") or "")
        proposed = duplicate_filter.get("proposed_suppressions", []) or []
        suppressions = duplicate_filter.get("suppressions", []) or []
        if not proposed and not suppressions and not status.startswith("blocked_"):
            return

        title = "跨類別重複框" if self._language == "zh" else "Cross-class Duplicates"
        lines.append(f"\n=== {title} ===")
        if status == "suppressed":
            summary = (
                f"已消除 {len(suppressions)} 個重複框"
                if self._language == "zh"
                else f"Suppressed {len(suppressions)} duplicate box(es)"
            )
        elif status == "reported":
            summary = (
                f"觀察到 {len(proposed)} 個候選，未變更判定"
                if self._language == "zh"
                else f"Reported {len(proposed)} candidate(s); verdict unchanged"
            )
        else:
            summary = (
                f"未執行自動消除：{status}"
                if self._language == "zh"
                else f"Suppression not applied: {status}"
            )
        lines.append(summary)
        for record in (suppressions or proposed)[:3]:
            try:
                lines.append(
                    "  "
                    f"#{int(record['suppressed_index'])} -> "
                    f"#{int(record['kept_index'])}, "
                    f"IoU={float(record.get('iou', 0.0)):.3f}, "
                    f"color={record.get('verified_class', '-')}"
                )
            except (KeyError, TypeError, ValueError):
                continue

    def _append_list_section(self, lines: list[str], title_key: str, items: object) -> None:
        lines.append(f"\n=== {tr(self._language, title_key)} ===")
        if items:
            for item in items:
                lines.append(f"- {item}")
        else:
            lines.append(tr(self._language, "none"))

    def _append_position_lines(self, lines: list[str], result: DetectionResult) -> None:
        position_summary = summarize_position_records(
            [{"label": item.label, **item.metadata} for item in (result.items or [])]
        )
        if position_summary.total_with_position <= 0 and position_summary.skipped_count <= 0:
            return

        pos_status = "PASS" if position_summary.fail_count == 0 else "FAIL"
        lines.append(f"\n=== {tr(self._language, 'position_check')}: {pos_status} ===")
        lines.append(
            "  "
            f"{tr(self._language, 'correct')} {position_summary.correct_count} / "
            f"{tr(self._language, 'abnormal')} {position_summary.fail_count} / "
            f"{tr(self._language, 'skipped')} {position_summary.skipped_count}"
        )
        fixture_hint = format_fixture_shift_hint(position_summary)
        if fixture_hint:
            lines.append(f"  {fixture_hint}")
        if position_summary.issues:
            for issue in position_summary.issues[:5]:
                detail = f"  - {issue.label} [{issue.status}]"
                if issue.error is not None:
                    detail += f" d={issue.error:.1f}"
                if issue.dx is not None and issue.dy is not None:
                    detail += f" dx={issue.dx:+.1f}, dy={issue.dy:+.1f}"
                lines.append(detail)
        else:
            lines.append(
                "  "
                + tr(self._language, "all_positions_ok").format(
                    count=position_summary.correct_count
                )
            )

    def _append_decision_lines(self, lines: list[str], result: DetectionResult) -> None:
        decision = result.metadata.get("decision") if result.metadata else None
        if not isinstance(decision, dict):
            return
        decision_reasons = decision.get("reasons") or []
        if decision_reasons:
            lines.append("\n=== Decision Reasons ===")
            lines.append(", ".join(str(reason) for reason in decision_reasons))

    def _append_alignment_lines(self, lines: list[str], result: DetectionResult) -> None:
        alignment_quality = result.metadata.get("alignment_quality") if result.metadata else None
        if not isinstance(alignment_quality, dict) or not alignment_quality.get("enabled"):
            return
        lines.append("\n=== Alignment Quality ===")
        lines.append("PASS" if alignment_quality.get("is_ok", True) else "FAIL")
        issues = alignment_quality.get("issues") or []
        if issues:
            lines.append(
                "issues: "
                + ", ".join(_alignment_issue_label(str(issue), self._language) for issue in issues)
            )
        try:
            dx = float(alignment_quality.get("dx", 0.0))
            dy = float(alignment_quality.get("dy", 0.0))
            lines.append(f"shift: dx={dx:+.1f}, dy={dy:+.1f}")
        except (TypeError, ValueError):
            pass
        lines.append(
            "sources: "
            f"{alignment_quality.get('observed_source_count', 0)}/"
            f"{alignment_quality.get('required_source_count', 0)}"
        )

    def _append_detection_lines(self, lines: list[str], result: DetectionResult) -> None:
        if not result.items:
            return
        lines.append(f"\n=== {tr(self._language, 'detection_details')} ===")
        for idx, item in enumerate(result.items[:5], start=1):
            source_index = item.metadata.get("source_index")
            item_label = (
                f"#{source_index} {item.label}"
                if source_index is not None
                else f"{idx}. {item.label}"
            )
            parts = [item_label, f"conf={item.confidence:.3f}"]
            pos_status = item.metadata.get("position_status")
            if pos_status:
                parts.append(f"pos={pos_status}")
            lines.append(" | ".join(parts))


# Moved to app.gui.verdict_presentation so the verdict column and this
# module share one wording; the old private names stay for callers.
_alignment_issue_label = alignment_issue_label
_color_item_label = color_item_label
_color_check_failure_text = color_check_failure_text
