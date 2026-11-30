"""Design tokens and the application stylesheet for the inspection station.

Colours follow the company CIS. Two rules shape every token below:

* Each fill colour carries the text colour that stays readable on it. The CIS
  green measures only 2.3:1 under white text, so OK and the warning orange use
  dark text; the CIS red keeps white text (4.3:1, passes for large type).
* A verdict is never colour alone. Roughly 8% of male operators have a
  red-green deficiency, so every verdict surface pairs its tone with a word and
  an icon glyph.

The stylesheet is installed on the ``QApplication`` rather than on the main
window. A dialog opened without a parent does not inherit a window's sheet and
falls back to the system serif face (新細明體) on Traditional-Chinese Windows.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication

# -- CIS palette --------------------------------------------------------------
PRIMARY = "#00558C"  # SINBON Blue (0, 85, 140): the one primary action
PRIMARY_HOVER = "#004775"
PRIMARY_PRESSED = "#003A60"
PRIMARY_SOFT = "#E5EEF4"

TEXT = "#333333"  # (51, 51, 51): everything an operator must read
TEXT_MUTED = "#808080"  # (128, 128, 128): captions only, never instructions
AUX_GREY = "#B2B2B2"  # (178, 178, 178)
AUX_BLUE = "#7CA2C9"  # (124, 162, 201)

CANVAS = "#F2F3F5"
SURFACE = "#FFFFFF"
BORDER = "#D9DCE1"
BORDER_STRONG = "#B2B2B2"
IMAGE_STAGE = "#E4E6EA"
# Where an engineer scrutinises an image (review, acceptance, the calibration
# preview) the backdrop is dark, so the image's own contrast reads first. The
# inspection screen keeps the light IMAGE_STAGE: there the verdict, not the
# image, is the point.
IMAGE_BACKDROP = "#1F2228"
IMAGE_BACKDROP_TEXT = AUX_GREY  # 7.5:1 on the backdrop
IMAGE_BACKDROP_BORDER = "#3A3F47"
DISABLED_FILL = "#E6E8EB"
DISABLED_TEXT = "#9A9A9A"

FONT_FAMILIES: tuple[str, ...] = ("Calibri", "Microsoft JhengHei")
_FONT_FAMILY_CSS = ", ".join(f'"{family}"' for family in FONT_FAMILIES)


@dataclass(frozen=True)
class Tone:
    """A semantic colour and the text colours that stay readable with it."""

    fill: str
    on_fill: str
    soft: str
    on_soft: str
    border: str


OK = Tone(
    fill="#7DB956",  # CIS Green Energy (125, 185, 86)
    on_fill=TEXT,
    soft="#EEF6E8",
    on_soft="#3D6B21",
    border="#B5D89E",
)
NG = Tone(
    fill="#E5352C",  # CIS Medical (229, 53, 44)
    on_fill="#FFFFFF",
    soft="#FDECEB",
    on_soft="#A3221B",
    border="#F3B1AD",
)
WARN = Tone(
    fill="#F19156",  # CIS Industrial (241, 145, 86)
    on_fill=TEXT,
    soft="#FEF1E8",
    on_soft="#8F4512",
    border="#F8C9AB",
)
INFO = Tone(
    fill=PRIMARY,
    on_fill="#FFFFFF",
    soft=PRIMARY_SOFT,
    on_soft=PRIMARY,
    border=AUX_BLUE,
)
NEUTRAL = Tone(
    fill=DISABLED_FILL,
    on_fill=TEXT,
    soft=CANVAS,
    on_soft="#5C5C5C",
    border=BORDER,
)

TONES: dict[str, Tone] = {
    "ok": OK,
    "ng": NG,
    "warn": WARN,
    "info": INFO,
    "neutral": NEUTRAL,
}


def tone(name: str) -> Tone:
    """Return the named tone; unknown names fall back to neutral."""
    return TONES.get(name, NEUTRAL)


def ui_font(point_size: float, *, bold: bool = False) -> QFont:
    """Return the CIS face: Calibri for Latin glyphs, JhengHei for CJK."""
    font = QFont()
    font.setFamilies(list(FONT_FAMILIES))
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


def font_family_css() -> str:
    """The CSS ``font-family`` value matching :func:`ui_font`."""
    return _FONT_FAMILY_CSS


def application_stylesheet() -> str:
    """Base widget styling shared by every window and dialog."""
    return f"""
        QMainWindow, QDialog {{
            background-color: {CANVAS};
        }}
        QWidget {{
            font-family: {_FONT_FAMILY_CSS};
            color: {TEXT};
        }}
        QToolTip {{
            background-color: {SURFACE};
            color: {TEXT};
            border: 1px solid {BORDER_STRONG};
            padding: 4px 6px;
        }}
        QPushButton {{
            background-color: {SURFACE};
            color: {TEXT};
            border: 1px solid {BORDER_STRONG};
            padding: 8px 12px;
            border-radius: 6px;
            font-weight: 600;
        }}
        QPushButton:hover {{
            background-color: {PRIMARY_SOFT};
            border-color: {AUX_BLUE};
        }}
        QPushButton:pressed {{
            background-color: #D4E2EC;
        }}
        QPushButton:focus {{
            border-color: {AUX_BLUE};
        }}
        QPushButton#primaryAction {{
            background-color: {PRIMARY};
            color: #FFFFFF;
            border: 1px solid {PRIMARY};
        }}
        QPushButton#primaryAction:hover {{
            background-color: {PRIMARY_HOVER};
        }}
        QPushButton#primaryAction:pressed {{
            background-color: {PRIMARY_PRESSED};
        }}
        QPushButton#dangerAction {{
            background-color: {NG.fill};
            color: {NG.on_fill};
            border: 1px solid {NG.fill};
        }}
        QPushButton#dangerAction:hover {{
            background-color: #C92A22;
        }}
        QPushButton#secondaryAction {{
            background-color: {SURFACE};
            color: {PRIMARY};
            border: 1px solid {BORDER_STRONG};
        }}
        QPushButton#secondaryAction:hover {{
            background-color: {PRIMARY_SOFT};
            border-color: {AUX_BLUE};
        }}
        QPushButton:disabled,
        QPushButton#primaryAction:disabled,
        QPushButton#dangerAction:disabled,
        QPushButton#secondaryAction:disabled {{
            background-color: {DISABLED_FILL};
            color: {DISABLED_TEXT};
            border: 1px solid {DISABLED_FILL};
        }}
        QComboBox {{
            padding: 6px 10px;
            border: 1px solid {BORDER_STRONG};
            border-radius: 6px;
            background-color: {SURFACE};
            min-width: 120px;
        }}
        QComboBox:hover {{
            border-color: {AUX_BLUE};
        }}
        QComboBox:disabled {{
            background-color: {DISABLED_FILL};
            color: {DISABLED_TEXT};
        }}
        QGroupBox {{
            font-weight: 700;
            border: 1px solid {BORDER};
            border-radius: 8px;
            margin-top: 1ex;
            padding-top: 12px;
            background-color: {SURFACE};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 6px 0 6px;
            color: {TEXT};
        }}
        QStatusBar {{
            background-color: {SURFACE};
            border-top: 1px solid {BORDER};
            color: {TEXT_MUTED};
        }}
        QStatusBar::item {{
            border: none;
        }}
        QPushButton#statusBarLink {{
            background: transparent;
            color: {PRIMARY};
            border: none;
            padding: 2px 10px;
            font-weight: 600;
        }}
        QPushButton#statusBarLink:hover,
        QPushButton#statusBarLink:checked {{
            background: {PRIMARY_SOFT};
            border-radius: 4px;
        }}
    """


def apply_application_theme(app: QApplication | None = None) -> None:
    """Install the CIS font and stylesheet on the running application.

    Only the font *families* change: the point size stays the platform default
    so the thirty-odd existing dialogs keep the layout they were built for.
    """
    application = app if app is not None else QApplication.instance()
    if not isinstance(application, QApplication):
        return
    font = application.font()
    if font.families() != list(FONT_FAMILIES):
        font.setFamilies(list(FONT_FAMILIES))
        application.setFont(font)
    sheet = application_stylesheet()
    # Re-installing an identical sheet re-polishes every live widget.
    if application.styleSheet() != sheet:
        application.setStyleSheet(sheet)
