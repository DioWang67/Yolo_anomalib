"""The CIS tokens stay readable and the app-wide theme installs once."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for theme tests")

from app.gui import theme  # noqa: E402


def _luminance(hex_color: str) -> float:
    value = hex_color.lstrip("#")
    channels = [int(value[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(foreground: str, background: str) -> float:
    lighter, darker = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_cis_primary_and_verdict_colours_are_the_specified_values() -> None:
    assert theme.PRIMARY == "#00558C"  # SINBON Blue (0, 85, 140)
    assert theme.OK.fill == "#7DB956"  # Green Energy (125, 185, 86)
    assert theme.NG.fill == "#E5352C"  # Medical (229, 53, 44)
    assert theme.WARN.fill == "#F19156"  # Industrial (241, 145, 86)
    assert theme.TEXT == "#333333"
    assert theme.FONT_FAMILIES == ("Calibri", "Microsoft JhengHei")


@pytest.mark.parametrize("name", sorted(theme.TONES))
def test_lamp_text_passes_large_text_contrast(name: str) -> None:
    tone = theme.TONES[name]
    # The lamp word is at least 28 px bold: WCAG large text needs 3:1.
    assert _contrast(tone.on_fill, tone.fill) >= 3.0


@pytest.mark.parametrize("name", sorted(theme.TONES))
def test_chip_and_row_text_passes_body_text_contrast(name: str) -> None:
    tone = theme.TONES[name]
    assert _contrast(tone.on_soft, tone.soft) >= 4.5


def test_white_on_cis_green_is_why_ok_uses_dark_text() -> None:
    assert _contrast("#FFFFFF", theme.OK.fill) < 3.0
    assert theme.OK.on_fill == theme.TEXT


def test_primary_button_text_is_readable() -> None:
    assert _contrast("#FFFFFF", theme.PRIMARY) >= 4.5


def test_unknown_tone_falls_back_to_neutral() -> None:
    assert theme.tone("nonsense") is theme.NEUTRAL


def test_application_theme_installs_font_families_and_sheet_idempotently(qapp) -> None:
    theme.apply_application_theme(qapp)
    sheet = qapp.styleSheet()

    theme.apply_application_theme(qapp)

    assert qapp.styleSheet() == sheet
    assert qapp.font().families() == list(theme.FONT_FAMILIES)
    assert theme.PRIMARY in sheet


def test_image_backdrop_caption_is_readable() -> None:
    assert _contrast(theme.IMAGE_BACKDROP_TEXT, theme.IMAGE_BACKDROP) >= 4.5
