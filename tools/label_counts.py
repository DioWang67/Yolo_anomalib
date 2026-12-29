"""Compare the boxes of a label with the parts the product is meant to have.

A label that misses a wire teaches the detector to overlook that wire. The
product's own ``expected_items`` already says how many parts of each class a
board carries, and every inspection saves the settings it used, so the check
needs no second list to maintain.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LABEL_COUNT_REASON = "label_counts_differ_from_product"


def expected_class_counts(row: Mapping[str, Any]) -> dict[str, int]:
    """Return how many parts of each class the inspected product has.

    An empty result means the counts are unknown, not that the board is empty:
    the snapshot is gone or unreadable, or the product lists no expected items.
    Callers must report such a case as unchecked.
    """
    path = str(row.get("config_snapshot_path") or "").strip()
    if not path:
        return {}
    try:
        items = _expected_items(path)
    except (OSError, ValueError) as exc:
        logger.warning("Label counts cannot be checked without %s: %s", path, exc)
        return {}
    for key in (row.get("product"), row.get("area")):
        items = items.get(str(key or "")) if isinstance(items, dict) else None
    if not isinstance(items, list):
        return {}
    return dict(sorted(Counter(name for item in items if (name := str(item).strip())).items()))


def label_class_counts(label_lines: Iterable[str], class_names: Sequence[str]) -> dict[str, int]:
    """Count the boxes of a YOLO label per class name."""
    counts = Counter(class_names[int(line.split()[0])] for line in label_lines if line.strip())
    return dict(sorted(counts.items()))


@lru_cache(maxsize=4096)
def _expected_items(snapshot_path: str) -> Any:
    """Read one inspection's settings; a saved snapshot never changes.

    A failed read raises, so that the cache does not remember it.
    """
    snapshot = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
    config = snapshot.get("config") if isinstance(snapshot, dict) else None
    return config.get("expected_items") if isinstance(config, dict) else None
