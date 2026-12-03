"""When the light still needs calibrating on the golden sample, and how it reads."""

from __future__ import annotations

from datetime import datetime

import pytest

from app.gui.i18n import tr
from app.gui.line_start_state import (
    LineStartPhase,
    LineStartStatus,
    line_start_block_message,
    line_start_chip,
)

SCOPE = ("Cable1", "A", "yolo")
AT = datetime(2026, 12, 1, 8, 5)


def test_a_station_with_a_target_waits_for_its_calibration() -> None:
    status = LineStartStatus.fresh(SCOPE, has_target=True)

    assert status.phase is LineStartPhase.PENDING
    assert status.blocks_inspection()


def test_a_station_without_a_target_waits_for_an_engineer_to_set_one() -> None:
    """Changed 2026-12-03 at the user's request (was: never held).

    A product with no recorded target brightness ran the camera on whatever
    exposure its config or the global default held: on 2026-12-03 a new
    product inspected at 51170 us where 22411 us was right, and every board
    read as anomalous. The camera now waits until an engineer sets a target
    on the golden sample, or signs for running without one.
    """
    status = LineStartStatus.fresh(SCOPE, has_target=False)

    assert status.phase is LineStartPhase.NEEDS_TARGET
    assert status.blocks_inspection()
    assert line_start_chip(status, "zh") == (tr("zh", "line_start_chip_needs_target"), "warn")


@pytest.mark.parametrize(
    ("phase", "blocks"),
    [
        (LineStartPhase.PENDING, True),
        (LineStartPhase.RUNNING, True),
        (LineStartPhase.FAILED, True),
        (LineStartPhase.PASSED, False),
        (LineStartPhase.BYPASSED, False),
        (LineStartPhase.NEEDS_TARGET, True),
    ],
)
def test_only_a_calibration_or_an_engineering_bypass_releases_inspection(phase, blocks) -> None:
    assert LineStartStatus(SCOPE, phase).blocks_inspection() is blocks


def test_transitions_return_new_values_and_leave_the_old_one_alone() -> None:
    pending = LineStartStatus.fresh(SCOPE, has_target=True)

    running = pending.running()
    passed = running.passed(AT, "曝光已調為 21413 µs")
    failed = running.failed("相機未就緒", AT)
    bypassed = failed.bypassed(AT)

    assert pending.phase is LineStartPhase.PENDING
    assert running.phase is LineStartPhase.RUNNING
    assert (passed.phase, passed.at, passed.detail) == (LineStartPhase.PASSED, AT, "曝光已調為 21413 µs")
    assert (failed.phase, failed.detail) == (LineStartPhase.FAILED, "相機未就緒")
    assert (bypassed.phase, bypassed.detail) == (LineStartPhase.BYPASSED, "")
    assert {s.scope for s in (running, passed, failed, bypassed)} == {SCOPE}


@pytest.mark.parametrize(
    ("phase", "tone"),
    [
        (LineStartPhase.PENDING, "warn"),
        (LineStartPhase.RUNNING, "info"),
        (LineStartPhase.PASSED, "ok"),
        (LineStartPhase.FAILED, "ng"),
        (LineStartPhase.BYPASSED, "warn"),
    ],
)
def test_chip_tone_per_phase(phase, tone) -> None:
    chip = line_start_chip(LineStartStatus(SCOPE, phase, at=AT), "zh")
    assert chip is not None and chip[1] == tone


def test_a_calibrated_chip_says_when() -> None:
    status = LineStartStatus(SCOPE, LineStartPhase.PASSED, at=AT)

    assert line_start_chip(status, "zh") == ("已校正 08:05", "ok")
    assert line_start_chip(status, "en") == ("Light calibrated 08:05", "ok")


def test_a_bypass_never_reads_as_calibrated() -> None:
    text, _tone = line_start_chip(LineStartStatus(SCOPE, LineStartPhase.BYPASSED, at=AT), "zh")
    assert "未校正" in text


def test_no_status_no_chip() -> None:
    assert line_start_chip(None, "zh") is None


def test_the_refusal_says_what_is_running_or_what_to_do() -> None:
    pending = LineStartStatus.fresh(SCOPE, has_target=True)

    assert "Golden Sample" in line_start_block_message(pending, "zh")
    assert "校正中" in line_start_block_message(pending.running(), "zh")
