"""The station's top bar: what is being inspected, with what, on which kit.

Everything an operator used to look for in three places now sits in one row:
the product selector, the release the line is actually running, the
camera / light / auto-trigger state, the clock, and the two ways off the
inspection screen.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from app.gui import theme
from app.gui.i18n import normalize_language, tr

_SCOPE_SEPARATOR = " · "
# Model folders a scope can offer; "fusion" appears when it has both. Listed
# in this order: YOLO is the main inspection, the others complement it.
_MODEL_TYPE_ORDER = ("yolo", "anomalib", "fusion")
_MODEL_TYPE_KEYS = {
    "yolo": "topbar_type_yolo",
    "anomalib": "topbar_type_anomalib",
    "fusion": "topbar_type_fusion",
}
_CLOCK_INTERVAL_MS = 15_000


def scope_display_text(product: str, area: str) -> str:
    """How a product/area pair reads in the selector: ``Cable1 · A``."""
    return f"{product}{_SCOPE_SEPARATOR}{area}"


def _pill_style(tone_name: str) -> str:
    palette = theme.tone(tone_name)
    return (
        f"background:{palette.soft};color:{palette.on_soft};"
        f"border:1px solid {palette.border};border-radius:11px;"
        "padding:3px 10px;font-weight:600;"
    )


def _lock_icon(color: str) -> QIcon:
    """A small padlock drawn in code, so no image asset ships with the exe."""
    pixmap = QPixmap(32, 32)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(color))
    painter.drawRoundedRect(QRectF(6, 14, 20, 15), 3, 3)
    shackle = QPainterPath()
    shackle.moveTo(QPointF(10, 15))
    shackle.lineTo(QPointF(10, 10))
    shackle.arcTo(QRectF(10, 3, 12, 14), 180, -180)
    shackle.lineTo(QPointF(22, 15))
    painter.setBrush(Qt.NoBrush)
    painter.setPen(QPen(QColor(color), 3.2))
    painter.drawPath(shackle)
    painter.end()
    return QIcon(pixmap)


class StationTopBar(QFrame):
    """One row of station context above the inspection workspace."""

    # product, area, model type ("" when the scope list gave none)
    scope_selected = pyqtSignal(str, str, str)
    #: The line-start chip was pressed: open the 開線校正 window.
    line_start_clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("stationTopBar")
        self.setStyleSheet(
            "QFrame#stationTopBar {"
            f"background:{theme.SURFACE};border-bottom:1px solid {theme.BORDER};}}"
            "QLabel { border:0; }"
            "QPushButton#topBarLink {"
            f"background:transparent;color:{theme.PRIMARY};border:0;"
            "padding:6px 10px;font-weight:600;}"
            "QPushButton#topBarLink:hover {"
            f"background:{theme.PRIMARY_SOFT};border-radius:6px;}}"
            "QPushButton#topBarLink:focus {"
            f"background:{theme.PRIMARY_SOFT};border-radius:6px;}}"
            "QComboBox#scopeSelector {"
            "font-weight:700;padding:5px 10px;min-width:150px;}"
        )
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self._language = "en"
        self._scopes: tuple[tuple[str, str, str], ...] = ()
        self._release: tuple[str, str] | None = None
        self._release_unreadable = False
        self._light_state: tuple[str, int] = ("unknown", 0)
        self._auto_trigger = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 8, 12, 8)
        layout.setSpacing(10)

        self.product_caption = self._caption()
        layout.addWidget(self.product_caption)
        self.scope_combo = QComboBox(self)
        self.scope_combo.setObjectName("scopeSelector")
        self.scope_combo.setFont(theme.ui_font(12, bold=True))
        # Entries can carry a model type ("PCBA1 · B · Anomalib"); size the
        # selector to the longest so none is cut off.
        self.scope_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.scope_combo.activated.connect(self._on_scope_activated)
        layout.addWidget(self.scope_combo)

        layout.addSpacing(14)
        self.release_caption = self._caption()
        layout.addWidget(self.release_caption)
        self.release_value = QLabel(self)
        self.release_value.setFont(theme.ui_font(11, bold=True))
        layout.addWidget(self.release_value)
        self.release_badge = QLabel(self)
        self.release_badge.setAlignment(Qt.AlignCenter)
        layout.addWidget(self.release_badge)

        # Beside the release: together they say what the line is running and
        # whether its light was calibrated on the golden sample this session.
        layout.addSpacing(8)
        self.line_start_chip = QPushButton(self)
        self.line_start_chip.setObjectName("lineStartChip")
        self.line_start_chip.setCursor(Qt.PointingHandCursor)
        self.line_start_chip.setFlat(True)
        self.line_start_chip.clicked.connect(self.line_start_clicked)
        self.line_start_chip.hide()
        layout.addWidget(self.line_start_chip)

        layout.addStretch(1)

        self._device_layout = QHBoxLayout()
        self._device_layout.setSpacing(6)
        self.light_chip = QLabel(self)
        self.auto_chip = QLabel(self)
        self._device_layout.addWidget(self.light_chip)
        self._device_layout.addWidget(self.auto_chip)
        layout.addLayout(self._device_layout)

        divider = QFrame(self)
        divider.setFrameShape(QFrame.VLine)
        divider.setStyleSheet(f"color:{theme.BORDER};")
        layout.addWidget(divider)

        self.clock_label = QLabel(self)
        self.clock_label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        layout.addWidget(self.clock_label)

        self._nav_layout = QHBoxLayout()
        self._nav_layout.setSpacing(2)
        layout.addLayout(self._nav_layout)

        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(_CLOCK_INTERVAL_MS)
        self._clock_timer.timeout.connect(self._refresh_clock)
        self._clock_timer.start()
        self._refresh_clock()
        self.set_language(self._language)

    # -- composition -------------------------------------------------------

    def install_camera_indicator(self, indicator: QWidget) -> None:
        """Put the camera state first among the device chips."""
        self._device_layout.insertWidget(0, indicator)

    def install_navigation(
        self,
        records_button: QPushButton,
        engineering_button: QPushButton,
    ) -> None:
        """Host the existing navigation buttons so their wiring is untouched."""
        for button in (records_button, engineering_button):
            button.setObjectName("topBarLink")
            button.setCursor(Qt.PointingHandCursor)
            self._nav_layout.addWidget(button)
        engineering_button.setIcon(_lock_icon(theme.PRIMARY))
        self._records_button = records_button
        self._engineering_button = engineering_button
        self._apply_navigation_text()

    # -- scope ---------------------------------------------------------------

    def set_scopes(self, scopes: Sequence[tuple[str, ...]]) -> None:
        """List every deployed scope; keeps the current one.

        Each entry is ``(product, area)`` or ``(product, area, model_type)``.
        A product/area offering more than one model type gets one entry per
        type, named after it (``PCBA1 · B · Anomalib``), so the operator can
        switch type without the engineering console; a single-type scope keeps
        its short name.
        """
        current = self._current_entry()
        entries = [
            (str(scope[0]), str(scope[1]), str(scope[2]) if len(scope) > 2 else "")
            for scope in scopes
        ]
        # Stable sort: scopes keep their order, model types follow _MODEL_TYPE_ORDER.
        first_seen = {}
        for product, area, _ in entries:
            first_seen.setdefault((product, area), len(first_seen))
        self._scopes = tuple(
            sorted(
                entries,
                key=lambda e: (
                    first_seen[(e[0], e[1])],
                    _MODEL_TYPE_ORDER.index(e[2]) if e[2] in _MODEL_TYPE_ORDER else len(_MODEL_TYPE_ORDER),
                ),
            )
        )
        self._render_scopes()
        if current is not None:
            self.set_current_scope(*current)

    def _render_scopes(self) -> None:
        types_per_scope = Counter((product, area) for product, area, _ in self._scopes)
        self.scope_combo.blockSignals(True)
        self.scope_combo.clear()
        for product, area, model_type in self._scopes:
            text = scope_display_text(product, area)
            if types_per_scope[(product, area)] > 1 and model_type:
                text += _SCOPE_SEPARATOR + self._model_type_label(model_type)
            self.scope_combo.addItem(text, (product, area, model_type))
        # The popup list is as wide as its longest entry, not the closed box.
        view = self.scope_combo.view()
        view.setMinimumWidth(view.sizeHintForColumn(0) + 2 * view.frameWidth() + 24)
        if not self._scopes:
            self.scope_combo.addItem(tr(self._language, "topbar_no_product"))
            self.scope_combo.setEnabled(False)
        else:
            self.scope_combo.setEnabled(True)
        self.scope_combo.blockSignals(False)

    def _model_type_label(self, model_type: str) -> str:
        key = _MODEL_TYPE_KEYS.get(model_type)
        return tr(self._language, key) if key else model_type

    def set_current_scope(self, product: str, area: str, model_type: str = "") -> None:
        """Mirror the selection made elsewhere without emitting.

        The exact model type's entry wins; otherwise the scope's first entry.
        """
        # Not findData: a Python tuple round-trips through QVariant as an
        # opaque object, and QComboBox.findData never matches it.
        entries = [self.scope_combo.itemData(i) for i in range(self.scope_combo.count())]
        wanted = (str(product), str(area), str(model_type))
        index = next((i for i, data in enumerate(entries) if data == wanted), -1)
        if index < 0:
            index = next(
                (
                    i
                    for i, data in enumerate(entries)
                    if isinstance(data, tuple) and data[:2] == wanted[:2]
                ),
                -1,
            )
        if index < 0:
            return
        self.scope_combo.blockSignals(True)
        self.scope_combo.setCurrentIndex(index)
        self.scope_combo.blockSignals(False)

    def _current_entry(self) -> tuple[str, str, str] | None:
        data = self.scope_combo.currentData()
        if isinstance(data, tuple) and len(data) == 3:
            return (str(data[0]), str(data[1]), str(data[2]))
        return None

    def current_scope(self) -> tuple[str, str] | None:
        entry = self._current_entry()
        return entry[:2] if entry is not None else None

    def current_model_type(self) -> str | None:
        entry = self._current_entry()
        return entry[2] if entry is not None else None

    def set_scope_enabled(self, enabled: bool) -> None:
        """Auto mode locks the selection, exactly as it locks the old combos."""
        self.scope_combo.setEnabled(bool(enabled) and bool(self._scopes))

    def _on_scope_activated(self, index: int) -> None:
        data = self.scope_combo.itemData(index)
        if isinstance(data, tuple) and len(data) == 3:
            self.scope_selected.emit(str(data[0]), str(data[1]), str(data[2]))

    # -- release -------------------------------------------------------------

    def set_release(self, display_version: str | None, mode: str | None) -> None:
        """Show the release the line runs; ``None`` means no active release."""
        self._release_unreadable = False
        self._release = (
            (str(display_version), str(mode or "").upper())
            if display_version
            else None
        )
        self._render_release()

    def set_release_unreadable(self, reason: str) -> None:
        self._release = None
        self._release_unreadable = True
        self._render_release()
        self.release_value.setToolTip(reason)

    def _render_release(self) -> None:
        lang = self._language
        if self._release_unreadable:
            self.release_value.setText(tr(lang, "topbar_release_unreadable"))
            self.release_badge.hide()
            return
        if self._release is None:
            self.release_value.setText(tr(lang, "topbar_release_none"))
            self.release_value.setToolTip(tr(lang, "topbar_release_none_hint"))
            self.release_badge.hide()
            return
        version, mode = self._release
        self.release_value.setText(version)
        self.release_value.setToolTip("")
        if not mode:
            self.release_badge.hide()
            return
        key = f"release_mode_{mode}"
        label = tr(lang, key)
        self.release_badge.setText(mode if label == key else label)
        # Anything short of a full approval is a standing risk worth seeing.
        self.release_badge.setStyleSheet(
            _pill_style("ok" if mode == "FULL" else "warn")
        )
        self.release_badge.show()

    # -- line start ----------------------------------------------------------

    def set_line_start(self, chip: tuple[str, str] | None) -> None:
        """``(text, tone)`` from :func:`line_start_chip`; ``None`` hides it."""
        if chip is None:
            self.line_start_chip.hide()
            return
        text, tone_name = chip
        self.line_start_chip.setText(f"● {text}")
        self.line_start_chip.setAccessibleName(text)
        self.line_start_chip.setStyleSheet(
            f"QPushButton#lineStartChip {{{_pill_style(tone_name)}}}"
            f"QPushButton#lineStartChip:hover {{border-color:{theme.PRIMARY};}}"
        )
        self.line_start_chip.show()

    # -- devices -------------------------------------------------------------

    def set_light_state(self, state: str, percent: int = 0) -> None:
        """``on`` / ``off`` / ``error`` / ``unknown`` (port never opened)."""
        self._light_state = (str(state), int(percent))
        self._render_devices()

    def set_auto_trigger(self, enabled: bool) -> None:
        self._auto_trigger = bool(enabled)
        self._render_devices()

    def _render_devices(self) -> None:
        lang = self._language
        state, percent = self._light_state
        light_text = {
            "on": tr(lang, "device_light_on").format(percent=percent),
            "off": tr(lang, "device_light_off"),
            "error": tr(lang, "device_light_error"),
        }.get(state, tr(lang, "device_light_unknown"))
        light_tone = {"on": "ok", "error": "ng"}.get(state, "neutral")
        self.light_chip.setText(f"● {light_text}")
        self.light_chip.setStyleSheet(_pill_style(light_tone))
        self.light_chip.setAccessibleName(light_text)

        auto_key = "device_auto_on" if self._auto_trigger else "device_auto_off"
        auto_text = tr(lang, auto_key)
        self.auto_chip.setText(f"● {auto_text}")
        self.auto_chip.setStyleSheet(
            _pill_style("info" if self._auto_trigger else "neutral")
        )
        self.auto_chip.setAccessibleName(auto_text)

    # -- language & clock ----------------------------------------------------

    def set_language(self, language: str) -> None:
        self._language = normalize_language(language)
        self.product_caption.setText(tr(self._language, "topbar_product"))
        self.release_caption.setText(tr(self._language, "topbar_release"))
        # Rebuilt, not retitled: model type names are translated.
        current = self._current_entry()
        self._render_scopes()
        if current is not None:
            self.set_current_scope(*current)
        self._render_release()
        self._render_devices()
        self._apply_navigation_text()

    def _apply_navigation_text(self) -> None:
        records = getattr(self, "_records_button", None)
        engineering = getattr(self, "_engineering_button", None)
        if records is not None:
            records.setText(tr(self._language, "topbar_records"))
        if engineering is not None:
            engineering.setText(tr(self._language, "topbar_engineering"))

    def _refresh_clock(self) -> None:
        self.clock_label.setText(datetime.now().strftime("%H:%M"))

    def _caption(self) -> QLabel:
        label = QLabel(self)
        label.setStyleSheet(f"color:{theme.TEXT_MUTED};")
        return label
