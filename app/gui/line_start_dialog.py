"""The 開線校正 window: confirm what is inspected, then calibrate on the golden sample.

It opens by itself once the camera is ready and a product is selected, and
again whenever the product changes. The product selector sits at the top
because the golden sample to place depends on it: the operator confirms the
target first, places that product's golden sample, and only then presses the
button that calibrates the light. The calibration runs in the host; this
window only asks, and shows how it went.
"""

from __future__ import annotations

from collections.abc import Sequence

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.i18n import normalize_language, tr
from app.gui.panels.top_bar import scope_display_text


class LineStartDialog(QDialog):
    """Ask whether the golden sample is in place; report the answer by signal."""

    #: The operator picked another product/area in the window.
    scope_chosen = pyqtSignal(str, str)
    #: "已放好，開始校正" (or "重新校正").
    confirmed = pyqtSignal()
    bypass_requested = pyqtSignal()
    #: The product has no target brightness; an engineer is to set one.
    set_target_requested = pyqtSignal()

    def __init__(
        self,
        scopes: Sequence[tuple[str, str]],
        current: tuple[str, str] | None,
        *,
        language: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("lineStartDialog")
        # A fixed width lets the wrapped text report one height for it, so
        # adjustSize() can grow the window when the status line appears.
        self.setFixedWidth(580)
        self._language = normalize_language(language)
        self._failed = False
        self._needs_target = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 18)
        layout.setSpacing(12)

        self.title_label = QLabel(self)
        self.title_label.setFont(theme.ui_font(15, bold=True))
        self.title_label.setStyleSheet(f"color:{theme.TEXT};")
        layout.addWidget(self.title_label)

        target_row = QHBoxLayout()
        target_row.setSpacing(10)
        self.target_caption = QLabel(self)
        self.target_caption.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        target_row.addWidget(self.target_caption)
        self.scope_combo = QComboBox(self)
        self.scope_combo.setFont(theme.ui_font(13, bold=True))
        self.scope_combo.setMinimumWidth(200)
        self.scope_combo.activated.connect(self._on_scope_activated)
        target_row.addWidget(self.scope_combo)
        target_row.addStretch(1)
        layout.addLayout(target_row)

        self.instruction_label = QLabel(self)
        self.instruction_label.setWordWrap(True)
        self.instruction_label.setFont(theme.ui_font(12))
        self.instruction_label.setStyleSheet(f"color:{theme.TEXT};")
        layout.addWidget(self.instruction_label)

        self.why_label = QLabel(self)
        self.why_label.setWordWrap(True)
        self.why_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        layout.addWidget(self.why_label)

        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.status_label.hide()
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.bypass_button = QPushButton(self)
        self.bypass_button.setObjectName("statusBarLink")
        self.bypass_button.setCursor(Qt.PointingHandCursor)
        self.bypass_button.clicked.connect(self.bypass_requested)
        buttons.addWidget(self.bypass_button)
        buttons.addStretch(1)
        self.later_button = QPushButton(self)
        self.later_button.setObjectName("secondaryAction")
        self.later_button.clicked.connect(self.reject)
        buttons.addWidget(self.later_button)
        self.confirm_button = QPushButton(self)
        self.confirm_button.setObjectName("primaryAction")
        self.confirm_button.setFont(theme.ui_font(12, bold=True))
        self.confirm_button.setMinimumHeight(40)
        self.confirm_button.setDefault(True)
        self.confirm_button.clicked.connect(self._on_confirm_clicked)
        buttons.addWidget(self.confirm_button)
        layout.addLayout(buttons)

        self.set_scopes(scopes, current)
        self.set_language(self._language)

    # -- target ----------------------------------------------------------------

    def set_scopes(self, scopes: Sequence[tuple[str, str]], current: tuple[str, str] | None) -> None:
        self.scope_combo.blockSignals(True)
        self.scope_combo.clear()
        for product, area in scopes:
            self.scope_combo.addItem(scope_display_text(product, area), (str(product), str(area)))
        self.scope_combo.blockSignals(False)
        if current is not None:
            self.set_current_scope(*current)

    def set_current_scope(self, product: str, area: str) -> None:
        """Mirror the selection made elsewhere without emitting."""
        # Not findData: a Python tuple never matches through QVariant.
        wanted = (str(product), str(area))
        for index in range(self.scope_combo.count()):
            if self.scope_combo.itemData(index) == wanted:
                self.scope_combo.blockSignals(True)
                self.scope_combo.setCurrentIndex(index)
                self.scope_combo.blockSignals(False)
                return

    def current_scope(self) -> tuple[str, str] | None:
        data = self.scope_combo.currentData()
        if isinstance(data, tuple) and len(data) == 2:
            return (str(data[0]), str(data[1]))
        return None

    def _on_scope_activated(self, index: int) -> None:
        data = self.scope_combo.itemData(index)
        if isinstance(data, tuple) and len(data) == 2:
            self.show_ready()
            self.scope_chosen.emit(str(data[0]), str(data[1]))

    # -- states ----------------------------------------------------------------

    def _on_confirm_clicked(self) -> None:
        if self._needs_target:
            self.set_target_requested.emit()
        else:
            self.confirmed.emit()

    def show_needs_target(self) -> None:
        """No target brightness: the main button asks an engineer to set one."""
        self._failed = False
        self._needs_target = True
        self._style_status("warn", tr(self._language, "line_start_needs_target"))
        self._set_busy(False)
        self._apply_button_text()

    def show_ready(self) -> None:
        self._failed = False
        self._needs_target = False
        self.status_label.hide()
        self._set_busy(False)
        self._apply_button_text()
        self.adjustSize()

    def show_running(self) -> None:
        self._style_status("info", tr(self._language, "line_start_running"))
        self._set_busy(True)

    def show_failed(self, detail: str) -> None:
        """Keep the window up with the reason; the next press calibrates again."""
        self._failed = True
        self._needs_target = False
        self._style_status("ng", tr(self._language, "line_start_failed").format(detail=detail))
        self._set_busy(False)
        self._apply_button_text()

    def _set_busy(self, busy: bool) -> None:
        self.confirm_button.setEnabled(not busy)
        self.later_button.setEnabled(not busy)
        self.scope_combo.setEnabled(not busy)
        self.bypass_button.setVisible(not busy)

    def _style_status(self, tone_name: str, text: str) -> None:
        palette = theme.tone(tone_name)
        self.status_label.setStyleSheet(
            f"background:{palette.soft};color:{palette.on_soft};"
            f"border:1px solid {palette.border};border-radius:6px;padding:8px 10px;"
        )
        self.status_label.setText(text)
        self.status_label.show()
        self.adjustSize()

    # -- language ----------------------------------------------------------------

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        lang = self._language
        self.setWindowTitle(tr(lang, "line_start_dialog_title"))
        self.title_label.setText(tr(lang, "line_start_dialog_title"))
        self.target_caption.setText(tr(lang, "line_start_target"))
        self.instruction_label.setText(tr(lang, "line_start_instruction"))
        self.why_label.setText(tr(lang, "line_start_why"))
        self.bypass_button.setText(tr(lang, "line_start_bypass"))
        if self._needs_target:
            self._style_status("warn", tr(lang, "line_start_needs_target"))
        self._apply_button_text()

    def _apply_button_text(self) -> None:
        lang = self._language
        if self._needs_target:
            confirm_key = "line_start_set_target"
        else:
            confirm_key = "line_start_retry" if self._failed else "line_start_confirm"
        self.confirm_button.setText(tr(lang, confirm_key))
        self.later_button.setText(
            tr(lang, "line_start_close" if self._failed else "line_start_later")
        )
