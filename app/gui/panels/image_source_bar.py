"""The image-mode strip above 開始檢測: which photo, and how to move through them."""

from __future__ import annotations

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from app.gui import theme
from app.gui.i18n import normalize_language, tr


class ImageSourceBar(QFrame):
    """Shown only when no camera is in use."""

    previous_requested = pyqtSignal()
    next_requested = pyqtSignal()
    pick_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imageSourceBar")
        self.setStyleSheet(
            "QFrame#imageSourceBar {"
            f"background:{theme.PRIMARY_SOFT};border:1px solid {theme.BORDER};border-radius:8px;}}"
            "QFrame#imageSourceBar QLabel {background:transparent;border:0;}"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 6, 6, 6)
        layout.setSpacing(4)
        self.source_label = QLabel(self)
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet(f"color:{theme.TEXT};")
        layout.addWidget(self.source_label, 1)
        self.previous_button = self._button("◀")
        self.previous_button.clicked.connect(self.previous_requested)
        layout.addWidget(self.previous_button)
        self.next_button = self._button("▶")
        self.next_button.clicked.connect(self.next_requested)
        layout.addWidget(self.next_button)
        self.pick_button = QPushButton(self)
        self.pick_button.setObjectName("statusBarLink")
        self.pick_button.setCursor(Qt.PointingHandCursor)
        self.pick_button.clicked.connect(self.pick_requested)
        layout.addWidget(self.pick_button)
        self.set_language("en")
        self.hide()

    def _button(self, text: str) -> QPushButton:
        button = QPushButton(text, self)
        button.setObjectName("secondaryAction")
        button.setFixedWidth(36)
        button.setCursor(Qt.PointingHandCursor)
        return button

    def set_language(self, language: str) -> None:
        lang = normalize_language(language)
        self.pick_button.setText(tr(lang, "image_mode_choose"))
        self.previous_button.setToolTip(tr(lang, "image_mode_previous"))
        self.next_button.setToolTip(tr(lang, "image_mode_following"))

    def show_source(self, text: str, *, has_previous: bool, has_next: bool, busy: bool) -> None:
        self.source_label.setText(text)
        self.previous_button.setEnabled(has_previous and not busy)
        self.next_button.setEnabled(has_next and not busy)
        self.pick_button.setEnabled(not busy)
        self.show()
