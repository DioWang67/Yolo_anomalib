"""Show a training report (Markdown with images beside it) inside the station app."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QTextBrowser, QVBoxLayout, QWidget

from app.gui import theme


class ReportViewerDialog(QDialog):
    """Read-only view of a training report; its images load from the report's folder."""

    def __init__(self, report: Path, *, title: str, close_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 720)
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser(self)
        self.browser.setOpenExternalLinks(False)
        self.browser.setSearchPaths([str(report.parent)])
        self.browser.setFont(theme.ui_font(10))
        self.browser.setMarkdown(report.read_text(encoding="utf-8"))
        layout.addWidget(self.browser)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.button(QDialogButtonBox.Close).setText(close_text)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
