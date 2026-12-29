"""Maintenance commands stop instead of "succeeding" in the wrong folder."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

import core.station_data as station_data
from core.services.inspection_database import InspectionDatabaseManager
from core.services.inspection_repository import InspectionRepository
from tools import (
    maintain_inspection_data,
    rebuild_inspection_database,
    restore_inspection_database,
)

DATABASE = "inspection_records.sqlite3"


@pytest.fixture
def canonical(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "workspace" / "Result"
    monkeypatch.setattr(
        station_data,
        "load_station_data_paths",
        lambda _start=None: SimpleNamespace(
            results=root, source_root=tmp_path / "yolo11_inference"
        ),
    )
    return root


@pytest.fixture
def backup(tmp_path: Path) -> Path:
    manager = InspectionDatabaseManager(tmp_path / "elsewhere" / DATABASE)
    manager.initialize()
    return manager.backup().path


COMMANDS = {
    "restore": lambda backup: (
        restore_inspection_database.main,
        ["--backup", str(backup), "--confirm-application-closed"],
    ),
    "verify": lambda backup: (restore_inspection_database.main, ["--backup", str(backup)]),
    "rebuild": lambda _: (rebuild_inspection_database.main, []),
    "preview": lambda _: (maintain_inspection_data.main, []),
    "cleanup": lambda _: (maintain_inspection_data.main, ["--apply"]),
    "backup": lambda _: (maintain_inspection_data.main, ["--backup-only"]),
}


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("exists", [True, False])
def test_a_folder_without_a_database_stops_the_command(
    command, exists, canonical, backup, tmp_path, capsys
):
    wrong = tmp_path / "yolo11_inference" / "Result"
    if exists:
        wrong.mkdir(parents=True)
    main, arguments = COMMANDS[command](backup)

    assert main(["--result-root", str(wrong), *arguments]) == 2

    message = capsys.readouterr().err
    assert str(wrong) in message
    assert str(canonical) in message
    assert "沒有變更任何資料" in message
    assert wrong.exists() is exists
    assert not list(wrong.glob("*")) and not canonical.exists()


@pytest.mark.parametrize("command", COMMANDS)
def test_a_database_left_behind_by_the_old_manuals_stops_the_command(
    command, canonical, backup, tmp_path, capsys
):
    """2.6.0 created one there, so finding a database does not make it the right one."""
    leftover = tmp_path / "yolo11_inference" / "Result" / DATABASE
    InspectionDatabaseManager(leftover).initialize()
    before = leftover.read_bytes()
    main, arguments = COMMANDS[command](backup)

    assert main([*arguments, "--result-root", str(leftover.parent)]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(canonical) in captured.err
    assert leftover.read_bytes() == before
    assert not canonical.exists()


@pytest.mark.parametrize("explicit", [True, False])
def test_a_lost_database_can_be_restored_in_the_right_place(
    explicit, canonical, backup, capsys
):
    location = ["--result-root", str(canonical)] if explicit else []

    exit_code = restore_inspection_database.main(
        [*location, "--backup", str(backup), "--confirm-application-closed"]
    )

    assert exit_code == 0
    assert (canonical / DATABASE).is_file()


def test_a_lost_database_can_be_rebuilt_in_the_right_place(canonical, capsys):
    assert rebuild_inspection_database.main([]) == 0
    assert (canonical / DATABASE).is_file()


def test_rebuilding_from_an_archive_into_a_named_database_is_allowed(
    canonical, tmp_path, capsys
):
    archive = tmp_path / "archive"
    archive.mkdir()
    target = tmp_path / "copy" / DATABASE

    exit_code = rebuild_inspection_database.main(
        ["--result-root", str(archive), "--database", str(target)]
    )

    assert exit_code == 0
    assert target.is_file()


def test_another_folder_that_has_a_database_is_used(canonical, tmp_path, capsys):
    other = tmp_path / "other"
    InspectionRepository(other / DATABASE)

    assert maintain_inspection_data.main(["--result-root", str(other), "--backup-only"]) == 0
    assert list((other / "database_backups").glob("*.bak"))
