"""Training must not depend on anyone reading what it prints.

Its output used to come back through a pipe. A pipe holds a few kilobytes; once
the progress page that read it was closed or rebuilt, training stopped at its
next line while its heartbeat went on, so the page said 訓練中 for ever
(reproduced 2026-12-31: 365 of 600 lines).
"""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import pytest

import app.gui.training_launcher as training_launcher
from _fake_training import LINES, FakeTraining, printed_lines

REPO = Path(training_launcher.__file__).resolve().parents[2]


@pytest.fixture()
def job(tmp_path: Path) -> Path:
    handoff = tmp_path / "job" / "handoff.json"
    handoff.parent.mkdir()
    handoff.write_text("{}", encoding="utf-8")
    return handoff


@pytest.fixture()
def training(tmp_path: Path):
    started: list[FakeTraining] = []

    def _make(name: str = "training", **kwargs) -> FakeTraining:
        started.append(FakeTraining(tmp_path / name, **kwargs))
        return started[-1]

    yield _make
    for fake in started:
        fake.stop()


def _launch(training: FakeTraining, job: Path):
    return training_launcher.launch_retraining_worker(training_root=training.root, handoff_path=job)


def test_worker_output_goes_to_the_jobs_log_from_the_first_line(training, job) -> None:
    fake = training()
    worker = _launch(fake, job)  # held, and never read
    fake.release()

    assert fake.outcome() == "finished"
    assert printed_lines(job.parent / "worker.log") == LINES
    del worker


def _start_and_disappear(launch: str, *arguments: object) -> None:
    """Start training from another program, which is gone before it prints."""
    starter = (
        "import os, sys; sys.path.insert(0, sys.argv[1])\n"
        "import app.gui.training_launcher as launcher\n"
        f"worker = launcher.{launch}\n"
        "os._exit(0)\n"
    )
    subprocess.run(
        [sys.executable, "-c", starter, str(REPO), *map(str, arguments)],
        stdin=subprocess.DEVNULL, timeout=30, check=True,
    )


def test_the_worker_finishes_after_the_program_that_started_it_is_gone(training, job) -> None:
    fake = training()
    _start_and_disappear(
        "launch_retraining_worker(training_root=sys.argv[2], handoff_path=sys.argv[3])", fake.root, job
    )
    fake.release()

    assert fake.outcome() == "finished"
    assert printed_lines(job.parent / "worker.log") == LINES


def test_the_tool_keeps_running_after_the_inspection_program_closes(training, tmp_path) -> None:
    """The training tool can be training too, and it is not a part of this program."""
    fake = training()
    _start_and_disappear(
        "launch_training_workbench(training_root=sys.argv[2], log_dir=sys.argv[3])",
        fake.root, tmp_path / "logs",
    )
    fake.release()

    assert fake.outcome() == "finished"
    (log,) = (tmp_path / "logs").glob("training_tool_*.log")
    assert printed_lines(log) == LINES


def test_a_second_run_is_added_after_the_first(training, job) -> None:
    for name in ("first", "second"):
        fake = training(name)
        fake.release()
        _launch(fake, job)
        assert fake.outcome() == "finished"

    log = job.parent / "worker.log"
    headers = [line for line in log.read_text(encoding="utf-8").splitlines() if line.startswith("[")]
    assert printed_lines(log) == 2 * LINES
    assert ["開始" in headers[0], "續跑" in headers[1]] == [True, True]
    assert len(headers) == 2


def test_chinese_output_is_readable(training, job) -> None:
    fake = training(child="print('補標已暫停')\nimport pathlib\n(pathlib.Path(__file__).parent / 'ended').write_text('finished')\n")
    _launch(fake, job)

    assert fake.outcome() == "finished"
    assert "補標已暫停" in (job.parent / "worker.log").read_text(encoding="utf-8")


def test_training_starts_even_when_the_log_cannot_be_opened(training, job, caplog) -> None:
    (job.parent / "worker.log").mkdir()
    fake = training()
    fake.release()

    with caplog.at_level(logging.WARNING):
        worker = _launch(fake, job)

    assert fake.outcome() == "finished"
    assert worker.process.wait(10) == 0
    assert any("worker.log" in record.getMessage() for record in caplog.records)


def test_the_exit_code_is_logged_after_the_worker_ends(training, job, qtbot) -> None:
    # No line end: a program that crashes may stop anywhere.
    fake = training(child="print('last words', end='')\nraise SystemExit(3)\n")
    codes: list[int] = []

    watcher = training_launcher.watch_worker(_launch(fake, job))
    watcher.finished_with_code.connect(codes.append)

    qtbot.waitUntil(lambda: bool(codes), timeout=10_000)
    qtbot.wait(1200)  # two more turns of the timer
    assert codes == [3]
    lines = (job.parent / "worker.log").read_text(encoding="utf-8").splitlines()
    assert [line for line in lines if line][-2:] == ["last words", "[worker exited with code 3]"]
