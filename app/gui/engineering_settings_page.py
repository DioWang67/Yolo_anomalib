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
            f"background:{theme.CANVAS};border:1px solid {theme.BORDER};border-radius:8px;}}"
            "QFrame#engineeringNav {"
            f"background:white;border:1px solid {theme.BORDER};border-radius:9px;}}"
            "QPushButton#engineeringNavItem {"
            f"background:transparent;color:{theme.TEXT};border:0;border-left:3px solid transparent;"
            "border-radius:0;padding:10px 14px;text-align:left;font-weight:600;}"
            "QPushButton#engineeringNavItem:hover {"
            f"background:{theme.CANVAS};}}"
            "QPushButton#engineeringNavItem:checked {"
            f"background:{theme.PRIMARY_SOFT};color:{theme.PRIMARY};border-left:3px solid {theme.PRIMARY};}}"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(12)
        layout.addWidget(self._build_header())
        # Built here, shown by the calibration it serves: the main window
        # installs it in the equipment page (ControlPanel.install_calibration_preview).
        self.preview_card = self._build_preview_card()
        body = QHBoxLayout()
        body.setSpacing(12)
        self.nav = self._build_nav()
        body.addWidget(self.nav)
        body.addWidget(self.engineering_controls, 1)
        layout.addLayout(body, 1)
        self.set_language(self._language)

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
        # A QFont, not font-weight in the sheet: the sheet's bold did not
        # reach the JhengHei fallback, so the title rendered regular.
        self.title_label.setFont(theme.ui_font(15, bold=True))
        self.title_label.setStyleSheet(f"color:{theme.TEXT};border:0;")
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
        # Information, not a verdict: green is kept for OK.
        self.scope_badge.setStyleSheet(
            f"background:{theme.PRIMARY_SOFT};color:{theme.PRIMARY};border:1px solid {theme.AUX_BLUE};"
            "border-radius:11px;padding:4px 10px;font-weight:600;"
        )
        layout.addWidget(self.scope_badge)

        self.security_badge = QLabel(header)
        self.security_badge.setAlignment(Qt.AlignCenter)
        self.security_badge.setStyleSheet(
            f"background:{theme.CANVAS};color:{theme.NEUTRAL.on_soft};border:1px solid {theme.BORDER};"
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
        self.preview_title_label.setFont(theme.ui_font(11, bold=True))
        self.preview_title_label.setStyleSheet(f"color:{theme.TEXT};border:0;")
        context_column.addWidget(self.preview_title_label)

        self.preview_hint_label = QLabel(card)
        self.preview_hint_label.setWordWrap(True)
        self.preview_hint_label.setStyleSheet(
            f"color:{theme.TEXT_MUTED};font-size:9pt;border:0;"
        )
        context_column.addWidget(self.preview_hint_label)

        self.preview_target_label = QLabel(card)
        self.preview_target_label.setStyleSheet(
            f"background:{theme.PRIMARY_SOFT};color:{theme.PRIMARY};border:1px solid {theme.AUX_BLUE};"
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

    def _build_nav(self) -> QFrame:
        """A fixed list of the pages, in place of the tab strip.

        The tab bar shifted whenever a page grew a preview, and four tabs of
        different widths read as a toolbar rather than the page's sections.
        The QTabWidget stays as the model so every existing caller of
        ``engineering_tabs`` keeps working; only its bar is hidden.
        """
        nav = QFrame(self)
        nav.setObjectName("engineeringNav")
        nav.setFixedWidth(190)
        nav_layout = QVBoxLayout(nav)
        nav_layout.setContentsMargins(0, 10, 0, 10)
        nav_layout.setSpacing(2)
        self.nav_buttons: list[QPushButton] = []
        tabs = self.workspace_tabs
        if tabs is None:
            nav.hide()
            return nav
        tabs.tabBar().hide()
        tabs.setDocumentMode(True)
        for index in range(tabs.count()):
            button = QPushButton(tabs.tabText(index), nav)
            button.setObjectName("engineeringNavItem")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.clicked.connect(lambda _checked=False, i=index: tabs.setCurrentIndex(i))
            nav_layout.addWidget(button)
            self.nav_buttons.append(button)
        nav_layout.addStretch(1)
        tabs.currentChanged.connect(self._sync_nav)
        self._sync_nav(tabs.currentIndex())
        return nav

    @pyqtSlot(int)
    def _sync_nav(self, index: int) -> None:
        for position, button in enumerate(self.nav_buttons):
            button.setChecked(position == index)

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

    def set_language(self, language: str) -> None:
        """Update page chrome while preserving all engineering control state."""
        self._language = normalize_language(language)
        if self.workspace_tabs is not None:
            for index, button in enumerate(getattr(self, "nav_buttons", [])):
                button.setText(self.workspace_tabs.tabText(index))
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
