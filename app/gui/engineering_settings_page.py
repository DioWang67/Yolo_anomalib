"""Full-width host page for PIN-protected engineering controls."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.i18n import normalize_language, tr
from app.gui.widgets import ImageViewer


class EngineeringSettingsPage(QWidget):
    """Host one persistent set of engineering controls in the main workspace."""

    back_to_inspection_requested = pyqtSignal()

    def __init__(
        self,
        engineering_controls: QScrollArea,
        *,
        language: str,
        workspace_tabs: QTabWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("EngineeringSettingsPage")
        self._language = normalize_language(language)
        self.engineering_controls = engineering_controls
        self.engineering_controls.setParent(self)
        self.engineering_controls.setVisible(True)
        self.engineering_controls.setMaximumHeight(16_777_215)
        self.engineering_controls.setFocusPolicy(Qt.NoFocus)
        self.workspace_tabs = workspace_tabs
        self._target = ("", "", "")

        self.setStyleSheet(
            "QWidget#EngineeringSettingsPage {"
            f"background:{theme.CANVAS};"
            f"font-family:{theme.font_family_css()};font-size:10pt;}}"
            "QFrame#engineeringPageHeader {"
            f"background:white;border:1px solid {theme.BORDER};border-radius:9px;}}"
            "QPushButton#engineeringBackButton {"
            f"background:transparent;color:{theme.TEXT};border:0;padding:8px 12px;"
            "font-weight:600;}"
            "QPushButton#engineeringBackButton:hover {"
            f"background:{theme.PRIMARY_SOFT};border-radius:6px;}}"
            "QFrame#engineeringPreviewCard {"
            f"background:white;border:1px solid {theme.BORDER};border-radius:9px;}}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(12)
        layout.addWidget(self._build_header())
        self.preview_card = self._build_preview_card()
        layout.addWidget(self.preview_card)
        layout.addWidget(self.engineering_controls, 1)
        self.set_language(self._language)
        if self.workspace_tabs is not None:
            self.workspace_tabs.currentChanged.connect(
                self._sync_preview_visibility
            )
            self._sync_preview_visibility(
                self.workspace_tabs.currentIndex()
            )

    def _build_header(self) -> QFrame:
        header = QFrame(self)
        header.setObjectName("engineeringPageHeader")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(10, 8, 14, 8)
        layout.setSpacing(12)

        self.back_button = QPushButton(header)
        self.back_button.setObjectName("engineeringBackButton")
        self.back_button.clicked.connect(self.back_to_inspection_requested.emit)
        layout.addWidget(self.back_button)

        divider = QFrame(header)
        divider.setFrameShape(QFrame.VLine)
        divider.setStyleSheet(f"color:{theme.BORDER};")
        layout.addWidget(divider)

        title_column = QVBoxLayout()
        title_column.setSpacing(2)
        self.title_label = QLabel(header)
        self.title_label.setStyleSheet(
            f"font-size:15pt;font-weight:700;color:{theme.TEXT};border:0;"
        )
        title_column.addWidget(self.title_label)
        self.hint_label = QLabel(header)
        self.hint_label.setWordWrap(True)
        self.hint_label.setStyleSheet(
            f"color:{theme.TEXT_MUTED};font-size:9pt;border:0;"
        )
        title_column.addWidget(self.hint_label)
        layout.addLayout(title_column, 1)

        self.scope_badge = QLabel(header)
        self.scope_badge.setAlignment(Qt.AlignCenter)
        self.scope_badge.setStyleSheet(
            f"background:{theme.OK.soft};color:{theme.OK.on_soft};border:1px solid {theme.OK.border};"
            "border-radius:11px;padding:4px 10px;font-weight:600;"
        )
        layout.addWidget(self.scope_badge)

        self.security_badge = QLabel(header)
        self.security_badge.setAlignment(Qt.AlignCenter)
        self.security_badge.setStyleSheet(
            f"background:{theme.PRIMARY_SOFT};color:{theme.PRIMARY};border:1px solid {theme.AUX_BLUE};"
            "border-radius:11px;padding:4px 10px;font-weight:600;"
        )
        layout.addWidget(self.security_badge)
        return header

    def _build_preview_card(self) -> QFrame:
        card = QFrame(self)
        card.setObjectName("engineeringPreviewCard")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(18)

        context_column = QVBoxLayout()
        context_column.setSpacing(6)
        self.preview_title_label = QLabel(card)
        self.preview_title_label.setStyleSheet(
            f"font-size:12pt;font-weight:700;color:{theme.TEXT};border:0;"
        )
        context_column.addWidget(self.preview_title_label)

        self.preview_hint_label = QLabel(card)
        self.preview_hint_label.setWordWrap(True)
        self.preview_hint_label.setStyleSheet(
            f"color:{theme.TEXT_MUTED};font-size:9pt;border:0;"
        )
        context_column.addWidget(self.preview_hint_label)

        self.preview_target_label = QLabel(card)
        self.preview_target_label.setStyleSheet(
            f"background:{theme.OK.soft};color:{theme.OK.on_soft};border:1px solid {theme.OK.border};"
            "border-radius:9px;padding:4px 9px;font-weight:600;"
        )
        context_column.addWidget(self.preview_target_label, 0, Qt.AlignLeft)
        context_column.addStretch()
        layout.addLayout(context_column, 1)

        self.preview_viewer = ImageViewer()
        self.preview_viewer.setObjectName("engineeringPreview")
        self.preview_viewer.setMinimumSize(320, 180)
        self.preview_viewer.setMaximumSize(420, 230)
        layout.addWidget(self.preview_viewer, 2)
        return card

    @pyqtSlot(object)
    def update_preview(self, image: object) -> None:
        """Render a frame routed through the existing GUI-thread image signal."""
        self.preview_viewer.display_image(image)

    def clear_preview(self) -> None:
        """Remove a stale frame when no live inspection source is active."""
        self.preview_viewer.clear()

    def set_target(
        self,
        product: str,
        area: str,
        inference_type: str = "",
    ) -> None:
        """Update the target context shown beside the calibration preview."""
        self._target = (
            str(product).strip(),
            str(area).strip(),
            str(inference_type).strip(),
        )
        self._update_target_label()

    def configure_tab_order(self, widgets: tuple[QWidget, ...]) -> None:
        """Follow visual order instead of construction order in the grid."""
        focus_chain = (self.back_button, *widgets)
        for current, following in zip(
            focus_chain[:-1],
            focus_chain[1:],
            strict=True,
        ):
            QWidget.setTabOrder(current, following)

    def _update_target_label(self) -> None:
        product, area, inference_type = self._target
        if product and area:
            text = tr(self._language, "engineer_preview_target").format(
                product=product,
                area=area,
            )
            if inference_type:
                text = f"{text} / {inference_type}"
        else:
            text = tr(self._language, "engineer_preview_target_missing")
        self.preview_target_label.setText(text)
        self.scope_badge.setText(text)

    @pyqtSlot(int)
    def _sync_preview_visibility(self, tab_index: int) -> None:
        """Show the live preview only inside the equipment workspace."""
        self.preview_card.setVisible(tab_index == 2)

    def set_language(self, language: str) -> None:
        """Update page chrome while preserving all engineering control state."""
        self._language = normalize_language(language)
        self.back_button.setText(tr(self._language, "back_to_inspection"))
        self.title_label.setText(tr(self._language, "engineer_page_title"))
        self.hint_label.setText(tr(self._language, "engineer_page_hint"))
        self.security_badge.setText(tr(self._language, "engineer_page_badge"))
        self.preview_title_label.setText(
            tr(self._language, "engineer_preview_title")
        )
        self.preview_hint_label.setText(
            tr(self._language, "engineer_preview_hint")
        )
        preview_title = tr(self._language, "engineer_preview_image")
        self.preview_viewer.set_language(self._language)
        self.preview_viewer.set_title(preview_title)
        self._update_target_label()
