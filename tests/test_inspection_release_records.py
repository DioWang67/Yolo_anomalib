"""Every inspection record names the release that produced its verdict.

The release used to live only on the in-memory result, so nobody could tell
afterwards which release had judged a board.
"""

from __future__ import annotations

import logging
import queue
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from openpyxl import load_workbook

from core.config import DetectionConfig
from core.detection_system import DetectionSystem
from core.exceptions import ModelInferenceError
from core.services.inspection_database import SCHEMA_VERSION, UNRELEASED
from core.services.inspection_excel_report import InspectionExcelReportService
from core.services.inspection_history import (
    InspectionHistoryFilters,
    InspectionHistoryService,
    release_label,
)
from core.services.inspection_repository import InspectionRepository
from core.services.inspection_sync import InspectionSyncOutbox, InspectionSyncPolicy
from core.workers import DetectionTask, InferenceWorker, StorageWorker

LOGGER = logging.getLogger("test_inspection_release_records")
V1 = SimpleNamespace(release_id="id-1", display_version="inspection-v1.0.10")
V2 = SimpleNamespace(release_id="id-2", display_version="inspection-v1.0.11")


class _Sink:
    def __init__(self) -> None:
        self.saved: list[dict[str, Any]] = []

    def save(self, **kwargs: Any) -> dict[str, Any]:
        self.saved.append(kwargs)
        return {"status": "SUCCESS"}


class _Engine:
    def __init__(self, result: dict[str, Any] | Exception) -> None:
        self.result = result

    def infer(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        if isinstance(self.result, Exception):
            raise self.result
        return dict(self.result)


def _system(release: Any, result: dict[str, Any] | Exception) -> DetectionSystem:
    """Real orchestration without start-up, cameras or files."""
    config = DetectionConfig(weights="dummy.pt")
    config.expected_items = {}
    config.pipeline = None
    config.steps = {}
    config.enable_color_check = False
    system = object.__new__(DetectionSystem)
    system.config = config
    system.color_service = SimpleNamespace(is_ready=lambda: False)
    system.result_sink = _Sink()
    system.logger = SimpleNamespace(logger=LOGGER, log_detection=lambda *_: None)
    system._inference_lock = threading.RLock()
    system.inference_engine = _Engine(result)
    system._active_inspection_release = release
    return system


def _frame() -> np.ndarray:
    return np.zeros((8, 8, 3), dtype=np.uint8)


def _passing() -> dict[str, Any]:
    return {"status": "PASS", "detections": [], "model_info": {"model_version": "1.0.6"}}


def _automatic(system: DetectionSystem, before_storage=lambda: None) -> dict[str, Any]:
    """Run the automatic path's own workers without their threads."""
    task = DetectionTask("t0", 0.0, "P", "A", "yolo", frame=_frame())
    InferenceWorker(
        in_queue=queue.Queue(), out_queue=queue.Queue(), detection_system=system
    ).process(task)
    before_storage()
    StorageWorker(in_queue=queue.Queue(), detection_system=system).process(task)
    assert len(system.result_sink.saved) == 1
    return system.result_sink.saved[0]["model_info"]


@pytest.mark.parametrize(
    ("release", "expected_id", "expected_version"),
    [(V1, "id-1", "inspection-v1.0.10"), (None, "", UNRELEASED)],
)
def test_the_result_carries_its_release_next_to_the_model(
    release, expected_id, expected_version
):
    result = _system(release, _passing()).run_inference(_frame(), "P", "A", "yolo", LOGGER)

    assert result["model_info"] == {
        "model_version": "1.0.6",
        "inspection_release_id": expected_id,
        "inspection_release_version": expected_version,
    }


def test_automatic_inspection_keeps_the_release_that_judged_the_board():
    """Storage runs later; switching release in between must not relabel it."""
    system = _system(V1, _passing())

    saved = _automatic(
        system, lambda: setattr(system, "_active_inspection_release", V2)
    )

    assert saved["inspection_release_version"] == "inspection-v1.0.10"


def test_a_release_activated_while_the_model_runs_does_not_relabel_the_board():
    system = _system(V1, _passing())
    judge = system.inference_engine.infer

    def infer(*args: Any, **kwargs: Any) -> dict[str, Any]:
        system._active_inspection_release = V2
        return judge(*args, **kwargs)

    system.inference_engine.infer = infer
    result = system.run_inference(_frame(), "P", "A", "yolo", LOGGER)

    assert result["model_info"]["inspection_release_version"] == "inspection-v1.0.10"


@pytest.mark.parametrize(
    "outcome",
    [
        {"status": "INFERENCE_ERROR", "error": "backend error"},
        ModelInferenceError("backend raised"),
    ],
)
def test_error_records_name_the_release_too(outcome):
    saved = _automatic(_system(V1, outcome))

    assert saved["inspection_release_version"] == "inspection-v1.0.10"


def _insert(database: Path, name: str, version: str | None) -> None:
    model_info = {"model_version": "1.0.6"}
    if version is not None:
        model_info["inspection_release_version"] = version
    InspectionRepository(database).upsert_snapshot(
        {
            "timestamp": f"2026-12-29T0{len(name)}:00:00+08:00",
            "status": "PASS",
            "detector": "yolo",
            "product": "Cable1",
            "area": "A",
            "model_info": model_info,
        },
        snapshot_path=database.parent / f"{name}.json",
    )


def _drop_release_column(database: Path) -> None:
    """Turn the database back into the one an earlier version wrote."""
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("ALTER TABLE inspections DROP COLUMN inspection_release")


def _releases(database: Path) -> list[str]:
    records = InspectionHistoryService(database).load(InspectionHistoryFilters()).records
    return sorted(record.inspection_release for record in records)


def test_database_stores_the_release_without_a_new_schema_version(tmp_path: Path):
    """Version 3 must stay: 2.6.0 refuses to open anything newer."""
    database = tmp_path / "inspection_records.sqlite3"
    _insert(database, "a", "inspection-v1.0.10")
    _insert(database, "bb", UNRELEASED)

    assert _releases(database) == [UNRELEASED, "inspection-v1.0.10"]
    assert SCHEMA_VERSION == 3


def test_an_earlier_database_gains_the_column_and_keeps_its_rows(tmp_path: Path):
    database = tmp_path / "inspection_records.sqlite3"
    _insert(database, "a", None)
    _drop_release_column(database)
    query = "SELECT inspection_id, product, model_version, created_at FROM inspections"
    with closing(sqlite3.connect(database)) as connection:
        before = connection.execute(query).fetchall()

    repository = InspectionRepository(database)

    assert [tuple(row.values()) for row in repository.query(query)] == before
    _insert(database, "bb", "inspection-v1.0.10")
    assert _releases(database) == ["", "inspection-v1.0.10"]


def test_indexing_a_record_again_updates_its_release(tmp_path: Path):
    database = tmp_path / "inspection_records.sqlite3"
    _insert(database, "a", None)
    _insert(database, "a", "inspection-v1.0.10")

    assert _releases(database) == ["inspection-v1.0.10"]


def test_history_and_export_open_a_database_that_has_no_release_column(tmp_path: Path):
    """The history page can open before the first inspection upgrades the file."""
    database = tmp_path / "inspection_records.sqlite3"
    _insert(database, "a", "inspection-v1.0.10")
    _drop_release_column(database)

    assert _releases(database) == [""]
    report = InspectionExcelReportService(database).export(
        tmp_path / "report.xlsx", InspectionHistoryFilters()
    )
    assert report.record_count == 1


@pytest.mark.parametrize(
    ("language", "sheet", "header", "unreleased", "unrecorded"),
    [
        ("zh", "檢測明細", "檢測發版", "未發版", "未記錄"),
        ("en", None, "Inspection release", "Not released", "Not recorded"),
    ],
)
def test_export_has_a_release_column(
    tmp_path: Path, language, sheet, header, unreleased, unrecorded
):
    database = tmp_path / "inspection_records.sqlite3"
    _insert(database, "a", "inspection-v1.0.10")
    _insert(database, "bb", UNRELEASED)
    _insert(database, "ccc", None)

    InspectionExcelReportService(database).export(
        tmp_path / "report.xlsx", InspectionHistoryFilters(), language=language
    )

    workbook = load_workbook(tmp_path / "report.xlsx")
    details = workbook[sheet or workbook.sheetnames[1]]
    headers = [cell.value for cell in details[1]]
    column = headers.index(header) + 1
    values = {details.cell(row, column).value for row in range(2, 5)}
    assert values == {"inspection-v1.0.10", unreleased, unrecorded}
    assert details.auto_filter.ref == f"A1:{details.cell(4, len(headers)).coordinate}"


def test_release_labels():
    assert release_label("inspection-v1.0.10", "zh") == "inspection-v1.0.10"
    assert release_label(UNRELEASED, "zh") == "未發版"
    assert release_label("", "zh") == "未記錄"


def test_the_company_server_payload_does_not_change(tmp_path: Path):
    """The payload copies the whole row, so the new column is held back."""
    database = tmp_path / "inspection_records.sqlite3"
    _insert(database, "a", "inspection-v1.0.10")
    outbox = InspectionSyncOutbox(database)
    (claim,) = outbox.claim(InspectionSyncPolicy())

    assert "inspection_release" not in outbox.load_payload(claim)["inspection"]
