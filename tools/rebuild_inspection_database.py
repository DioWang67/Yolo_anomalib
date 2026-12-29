"""Backfill the SQLite inspection index from existing result snapshots."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.services.inspection_repository import InspectionRepository
from core.station_data import (
    INSPECTION_DATABASE_NAME,
    InspectionDatabaseLocationError,
    resolve_inspection_database_root,
    resolve_result_root,
)


def rebuild_inspection_database(
    result_root: str | Path,
    *,
    database_path: str | Path | None = None,
) -> tuple[int, list[str]]:
    """Index every readable snapshot without deleting current review records."""
    root = Path(result_root).resolve()
    repository = InspectionRepository(
        database_path or root / "inspection_records.sqlite3"
    )
    indexed_count = 0
    errors: list[str] = []
    for directory, child_dirs, filenames in os.walk(
        root, onerror=lambda error: errors.append(str(error))
    ):
        child_dirs.sort()
        for filename in sorted(filenames):
            if not filename.endswith("_config_snapshot.json"):
                continue
            snapshot_path = Path(directory) / filename
            try:
                repository.upsert_snapshot_file(snapshot_path)
                indexed_count += 1
            except (OSError, ValueError, sqlite3.Error) as exc:
                errors.append(f"{snapshot_path}: {exc}")
    return indexed_count, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", default=None)
    parser.add_argument("--database")
    args = parser.parse_args(argv)
    # With --database the root is only where the records are read from.
    resolve_root = (
        resolve_result_root if args.database else resolve_inspection_database_root
    )
    try:
        result_root = resolve_root(args.result_root)
    except InspectionDatabaseLocationError as exc:
        print(exc, file=sys.stderr)
        return 2
    indexed_count, errors = rebuild_inspection_database(
        result_root,
        database_path=args.database,
    )
    database = args.database or result_root / INSPECTION_DATABASE_NAME
    print(f"Indexed {indexed_count} inspection snapshot(s) in {database}")
    for error in errors:
        print(f"WARNING: {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
