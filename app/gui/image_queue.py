"""Inspecting saved images one after another when no camera is in use.

Verifying with photos used to mean: open the engineering console (PIN),
choose one image in a non-native dialog, go back (which locks the console
again), press 開始檢測 --- and all of it again for the next photo. Now the
start button itself picks several images and inspects the first, and each
further press inspects the next one; images or folders can also be dropped
on the window.

Pure: no Qt. The main window owns one :class:`ImageQueue` and renders it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from app.gui.i18n import normalize_language, tr

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def expand_dropped(paths: Iterable[str | Path]) -> list[Path]:
    """Image files as given, and the images directly inside any folder, in order."""
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.extend(sorted((child for child in path.iterdir() if child.is_file() and is_image(child)), key=lambda p: p.name.lower()))
        elif path.is_file() and is_image(path):
            found.append(path)
    return found


@dataclass(frozen=True)
class ImageQueue:
    """The picked images, which one is current, and whether it was inspected."""

    paths: tuple[Path, ...] = ()
    index: int = 0
    inspected: bool = False

    @classmethod
    def of(cls, paths: Iterable[str | Path]) -> ImageQueue:
        unique: list[Path] = []
        seen: set[str] = set()
        for raw in paths:
            path = Path(raw)
            key = str(path.resolve()).casefold()
            if is_image(path) and key not in seen:
                seen.add(key)
                unique.append(path)
        return cls(paths=tuple(unique))

    @property
    def current(self) -> Path | None:
        return self.paths[self.index] if self.paths else None

    @property
    def has_next(self) -> bool:
        return self.index + 1 < len(self.paths)

    @property
    def has_previous(self) -> bool:
        return self.index > 0

    def next_to_inspect(self) -> tuple[ImageQueue, Path | None]:
        """The image the next press inspects: this one, the next, or none left."""
        if not self.paths:
            return self, None
        if not self.inspected:
            return self, self.current
        if self.has_next:
            moved = replace(self, index=self.index + 1, inspected=False)
            return moved, moved.current
        return self, None

    def mark_inspected(self) -> ImageQueue:
        return replace(self, inspected=True)

    def step(self, delta: int) -> ImageQueue:
        """Move to another image; it has not been inspected in its new place yet."""
        if not self.paths:
            return self
        index = max(0, min(len(self.paths) - 1, self.index + delta))
        return replace(self, index=index, inspected=False)


def start_button_text(queue: ImageQueue, language: str) -> str:
    """What 開始檢測 does in image mode, said on the button."""
    lang = normalize_language(language)
    if not queue.paths:
        return tr(lang, "image_mode_pick")
    if not queue.inspected:
        return tr(lang, "start")
    if queue.has_next:
        return tr(lang, "image_mode_next").format(position=queue.index + 2, total=len(queue.paths))
    return tr(lang, "image_mode_more")


def source_text(queue: ImageQueue, language: str) -> str:
    lang = normalize_language(language)
    current = queue.current
    if current is None:
        return tr(lang, "image_mode_empty")
    return tr(lang, "image_mode_position").format(
        position=queue.index + 1, total=len(queue.paths), name=current.name
    )
