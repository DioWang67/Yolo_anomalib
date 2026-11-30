"""GUI colours come from app.gui.theme; only data colours stay literal.

Before the CIS theme the GUI carried ~200 distinct hand-picked hex values
across 30 files, which is how three greens and four navies ended up meaning
"primary". This test keeps new chrome colours out of the code: use a token
from ``app/gui/theme.py``. A colour that *encodes data* (a wire colour, a
label category, an image status, a drawing overlay) is not chrome and may
stay literal, but only once it is listed here with the reason.
"""

from __future__ import annotations

import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")
ALWAYS_ALLOWED = {"#FFFFFF", "#000000"}

ALLOWED: dict[str, set[str]] = {
    # DEBT: the model-acceptance tool still runs its own dark theme; moving
    # it onto the CIS tokens needs a visual pass of the whole window.
    "app/acceptance/window.py": {"#006F5F", "#161A20", "#197A45", "#A83B3B", "#AEB6C2"},
    # Live camera preview backdrop.
    "app/gui/calibration_dialog.py": {"#111827", "#374151", "#9CA3AF"},
    # Swatches for the physical wire colours the preflight compares.
    "app/gui/color_preflight_dialog.py": {
        "#1E8449",
        "#1F6FEB",
        "#2B3137",
        "#6B3FA0",
        "#7A4A2B",
        "#8899A6",
        "#C0392B",
        "#D98324",
        "#E8C33C",
        "#F2F4F6",
    },
    # Golden-sample drawing overlays.
    "app/gui/golden_sample_view.py": {"#00E5FF", "#66788A"},
    # One hue per review label (ACTION_COLORS), the image backdrop, and the
    # DUP purple the operator manual names.
    "app/gui/review_cases_dialog.py": {
        "#00796B",
        "#1565C0",
        "#202124",
        "#237A3B",
        "#326B85",
        "#5F6368",
        "#6A4C93",
        "#6F42C1",
        "#8754A1",
        "#8F2D56",
        "#A13B32",
        "#B42318",
        "#D97706",
    },
    # Image-load status markers (loading / missing / denied / unsupported / corrupt).
    "app/gui/review_selection_gallery.py": {"#7C3AED", "#991B1B", "#B91C1C", "#D0D5DD", "#DC2626", "#F59E0B"},
    "app/gui/review_workspace.py": {"#202124", "#7C3AED", "#991B1B", "#B91C1C", "#D0D5DD", "#DC2626", "#F59E0B"},
    # Training-route categories (direct / annotation / colour / hold) and DUP purple.
    "app/gui/training_batch_dialog.py": {
        "#00796B",
        "#237A3B",
        "#6F42C1",
        "#8B63D2",
        "#AD641F",
        "#E0F2F1",
        "#E8F5E9",
        "#FFEBEE",
        "#FFF3E0",
    },
}


def _string_colours(path: Path) -> set[str]:
    colours: set[str] = set()
    source = path.read_text(encoding="utf-8")
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.STRING:
            colours.update(match.group(0).upper() for match in HEX.finditer(token.string))
    return colours


def test_gui_chrome_colours_come_from_the_theme() -> None:
    offenders: dict[str, list[str]] = {}
    for path in sorted((ROOT / "app").rglob("*.py")):
        if path.name == "theme.py":
            continue
        relative = path.relative_to(ROOT).as_posix()
        extra = _string_colours(path) - ALWAYS_ALLOWED - ALLOWED.get(relative, set())
        if extra:
            offenders[relative] = sorted(extra)

    assert not offenders, (
        "Hard-coded colours outside app/gui/theme.py; use a theme token, or list a "
        f"data colour in ALLOWED with its reason: {offenders}"
    )


def test_the_allowlist_does_not_outlive_its_colours() -> None:
    """A colour removed from the code must leave the allowlist too."""
    stale = {
        relative: sorted(colours - _string_colours(ROOT / relative))
        for relative, colours in ALLOWED.items()
        if colours - _string_colours(ROOT / relative)
    }

    assert not stale, f"Allowlisted colours no longer in the code: {stale}"
