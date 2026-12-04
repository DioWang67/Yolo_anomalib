"""Whether this session's light has been calibrated on the golden sample.

The exposure loop drives the mean brightness of the *whole frame* to the
station's target, so whatever board sits in the fixture when it runs decides
the exposure for the rest of the session. On 2026-11-30 it ran by itself at
camera-ready with a darker-PCB board in the fixture: it settled on 25088 us,
the normal board then read 17% too bright, and two good parts failed on Green.

So it no longer runs by itself. Once the operator has confirmed what this
session inspects, a window asks whether the golden sample is in the fixture,
and the light is calibrated only after they say yes. Software cannot tell the
golden unit from another unit of the same product, so the operator's word is
what makes the calibration trustworthy.

Pure: no Qt, no I/O. :mod:`app.gui.line_start_handler` owns the state and the
widgets; this module decides what the state means and how it reads.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum

from app.gui.i18n import normalize_language, tr

Scope = tuple[str, str, str]


class LineStartPhase(str, Enum):
    #: No recorded target brightness: an engineer sets one on the golden
    #: sample (or signs for running without) before the camera inspects.
    #: Until 2026-12-03 such a product was never held, and ran the camera on
    #: whatever exposure its config or the global default held.
    NEEDS_TARGET = "needs_target"
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    #: The calibration did not land; the configured exposure is in force.
    FAILED = "failed"
    #: An engineer let the line run uncalibrated, on the configured exposure.
    BYPASSED = "bypassed"


_BLOCKING = frozenset(
    {
        LineStartPhase.NEEDS_TARGET,
        LineStartPhase.PENDING,
        LineStartPhase.RUNNING,
        LineStartPhase.FAILED,
    }
)


@dataclass(frozen=True)
class LineStartStatus:
    """One station's line start in this camera session.

    Immutable: every transition returns a new value, so a stale reference a
    callback is still holding cannot be mutated into the current one.
    """

    scope: Scope
    phase: LineStartPhase
    at: datetime | None = None
    detail: str = ""

    @classmethod
    def fresh(cls, scope: Scope, *, has_target: bool) -> LineStartStatus:
        """A station with no target waits for an engineer to set one."""
        phase = LineStartPhase.PENDING if has_target else LineStartPhase.NEEDS_TARGET
        return cls(scope=scope, phase=phase)

    def blocks_inspection(self) -> bool:
        return self.phase in _BLOCKING

    def running(self) -> LineStartStatus:
        return replace(self, phase=LineStartPhase.RUNNING, at=None, detail="")

    def passed(self, at: datetime, detail: str = "") -> LineStartStatus:
        return replace(self, phase=LineStartPhase.PASSED, at=at, detail=detail)

    def failed(self, detail: str, at: datetime | None = None) -> LineStartStatus:
        return replace(self, phase=LineStartPhase.FAILED, at=at, detail=detail)

    def bypassed(self, at: datetime) -> LineStartStatus:
        return replace(self, phase=LineStartPhase.BYPASSED, at=at, detail="")


def line_start_chip(status: LineStartStatus | None, language: str) -> tuple[str, str] | None:
    """``(text, tone)`` for the top bar, or ``None`` when there is nothing to show."""
    if status is None:
        return None
    lang = normalize_language(language)
    phase = status.phase
    if phase is LineStartPhase.NEEDS_TARGET:
        return tr(lang, "line_start_chip_needs_target"), "warn"
    if phase is LineStartPhase.PASSED:
        moment = status.at.strftime("%H:%M") if status.at is not None else "--:--"
        return tr(lang, "line_start_chip_passed").format(time=moment), "ok"
    if phase is LineStartPhase.BYPASSED:
        return tr(lang, "line_start_chip_bypassed"), "warn"
    if phase is LineStartPhase.RUNNING:
        return tr(lang, "line_start_chip_running"), "info"
    if phase is LineStartPhase.FAILED:
        return tr(lang, "line_start_chip_failed"), "ng"
    return tr(lang, "line_start_chip_pending"), "warn"


def line_start_block_message(status: LineStartStatus, language: str) -> str:
    """Why 開始檢測 did nothing, for the status bar."""
    lang = normalize_language(language)
    if status.phase is LineStartPhase.RUNNING:
        return tr(lang, "line_start_blocks_running")
    if status.phase is LineStartPhase.NEEDS_TARGET:
        return tr(lang, "line_start_blocks_needs_target")
    return tr(lang, "line_start_blocks_start")
