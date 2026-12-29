"""Boxes that do not match the product's own counts never train unconfirmed."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from tools.export_review_dataset import (
    export_operator_handoff,
    needs_label_count_review,
)
from tools.label_counts import (
    LABEL_COUNT_REASON,
    expected_class_counts,
    label_class_counts,
)

CLASS_NAMES = ["Black", "Green", "Orange", "Red", "Yellow"]
EXPECTED_ITEMS = ["Red", "Green", "Orange", "Yellow", "Black", "Black"]
EXPECTED_COUNTS = {"Black": 2, "Green": 1, "Orange": 1, "Red": 1, "Yellow": 1}
FIELDS = [
    "product",
    "area",
    "status",
    "config_snapshot_path",
    "original_path",
    "preprocessed_path",
    "detections_json",
    "class_names_json",
    "review_label",
    "training_selected",
]


def _detections(names: list[str]) -> str:
    """One separate box per wire, left to right."""
    return json.dumps(
        [
            {
                "class_id": CLASS_NAMES.index(name),
                "class": name,
                "confidence": 0.9,
                "bbox": [5 + 15 * index, 20, 15 + 15 * index, 60],
                "image_width": 100,
                "image_height": 100,
            }
            for index, name in enumerate(names)
        ]
    )


def _case(
    folder: Path,
    names: list[str],
    *,
    review_label: str = "confirmed_ng",
    snapshot: object = None,
    shade: int = 1,
) -> dict[str, str]:
    """A reviewed inspection with its saved image and configuration snapshot."""
    folder.mkdir(parents=True, exist_ok=True)
    image = folder / f"board_{shade}.jpg"
    Image.new("RGB", (100, 100), (shade, shade, shade)).save(image)
    path = folder / f"board_{shade}_{len(names)}_config_snapshot.json"
    if snapshot is None:
        snapshot = {"config": {"expected_items": {"Cable1": {"A": EXPECTED_ITEMS}}}}
    if snapshot != "missing":
        path.write_text(
            snapshot if isinstance(snapshot, str) else json.dumps(snapshot),
            encoding="utf-8",
        )
    return {
        "product": "Cable1",
        "area": "A",
        "status": "FAIL",
        "config_snapshot_path": str(path),
        "original_path": str(image),
        "preprocessed_path": str(image),
        "detections_json": _detections(names),
        "class_names_json": json.dumps(CLASS_NAMES),
        "review_label": review_label,
    }


def _export(tmp_path: Path, *rows: dict[str, str]):
    manifest = tmp_path / "review.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "training-data"
    report = export_operator_handoff(
        manifest, output, inference_models_dir=tmp_path / "models"
    )
    return report, output / "Cable1" / "A"


def _pending_rows(dataset: Path) -> list[dict[str, str]]:
    path = dataset / "review_pending" / "manifest.csv"
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _raw_labels(dataset: Path) -> list[Path]:
    return list((dataset / "raw" / "labels").glob("*.txt"))


def test_expected_counts_come_from_the_settings_the_inspection_used(tmp_path):
    assert expected_class_counts(_case(tmp_path, EXPECTED_ITEMS)) == EXPECTED_COUNTS


def test_label_counts_use_the_names_of_the_class_list():
    lines = ["3 0.1 0.5 0.1 0.1", "0 0.2 0.5 0.1 0.1", "0 0.3 0.5 0.1 0.1", ""]
    assert label_class_counts(lines, CLASS_NAMES) == {"Red": 1, "Black": 2}


@pytest.mark.parametrize("review_label", ["confirmed_ng", "position_false_reject"])
@pytest.mark.parametrize(
    "names",
    [
        ["Red", "Green", "Yellow", "Black", "Black"],
        ["Red", "Orange", "Orange", "Yellow", "Black", "Black"],
        [*EXPECTED_ITEMS, "Green"],
    ],
    ids=["a wire without a box", "right total, wrong colours", "one box too many"],
)
def test_boxes_that_do_not_fit_the_product_go_to_annotation(
    tmp_path, names, review_label
):
    report, dataset = _export(
        tmp_path, _case(tmp_path / "in", names, review_label=review_label)
    )

    assert (report.ready_count, report.pending_count) == (0, 1)
    assert _raw_labels(dataset) == []
    (row,) = _pending_rows(dataset)
    assert row["reason"] == LABEL_COUNT_REASON
    assert json.loads(row["expected_class_counts_json"]) == EXPECTED_COUNTS
    draft = Path(row["output_label"]).read_text(encoding="utf-8").splitlines()
    assert len(draft) == len(names)
    assert len(row["label_baseline_sha256"]) == 64


@pytest.mark.parametrize(
    "names",
    [EXPECTED_ITEMS, ["Orange", "Green", "Red", "Yellow", "Black", "Black"]],
    ids=["correct order", "swapped wires, every wire boxed"],
)
def test_complete_boxes_still_train_directly(tmp_path, names):
    report, dataset = _export(tmp_path, _case(tmp_path / "in", names))

    assert (report.ready_count, report.pending_count) == (1, 0)
    assert report.label_counts_unchecked == 0
    assert len(_raw_labels(dataset)) == 1


def test_an_explicit_no_target_review_is_not_questioned(tmp_path):
    report, _dataset = _export(
        tmp_path, _case(tmp_path / "in", [], review_label="verified_empty")
    )

    assert (report.ready_count, report.pending_count) == (1, 0)


@pytest.mark.parametrize(
    "snapshot",
    [
        "missing",
        "{ not json",
        "[]",
        {"config": None},
        {"config": {"expected_items": {"Cable1": {"A": []}}}},
        {"config": {"expected_items": {"LED": {"A": ["White"]}}}},
        {"config": {"expected_items": ["Red"]}},
    ],
)
def test_without_expected_counts_the_case_trains_as_before_and_is_counted(
    tmp_path, snapshot
):
    report, dataset = _export(
        tmp_path,
        _case(tmp_path / "in", ["Red", "Green"], snapshot=snapshot),
    )

    assert (report.ready_count, report.pending_count) == (1, 0)
    assert report.label_counts_unchecked == 1
    assert len(_raw_labels(dataset)) == 1


def test_only_the_incomplete_case_of_a_batch_waits(tmp_path):
    report, dataset = _export(
        tmp_path,
        _case(tmp_path / "in", EXPECTED_ITEMS, shade=1),
        _case(tmp_path / "in", EXPECTED_ITEMS[:-1], shade=60),
    )

    assert (report.ready_count, report.pending_count) == (1, 1)
    assert len(_raw_labels(dataset)) == 1
    assert len(_pending_rows(dataset)) == 1


def test_resubmitting_with_a_box_missing_withdraws_the_earlier_sample(tmp_path):
    _export(tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS))
    report, dataset = _export(tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS[:-1]))

    assert (report.total_ready_count, report.total_pending_count) == (0, 1)
    assert _raw_labels(dataset) == []


def _correct_by_hand(dataset: Path, label: str) -> None:
    """Turn the only trained sample into one the operator labelled."""
    manifest = dataset / "metadata" / "review_dataset_manifest.csv"
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    row["annotation_status"] = "verified_annotation"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    Path(row["output_label"]).write_text(label, encoding="utf-8")


@pytest.mark.parametrize("with_another_case", [False, True])
def test_resubmitting_a_case_keeps_the_label_the_operator_corrected(
    tmp_path, with_another_case
):
    """The saved detections still miss a box; the operator already added it."""
    _report, dataset = _export(tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS))
    corrected = "0 0.5 0.5 0.1 0.1\n"
    _correct_by_hand(dataset, corrected)
    (label,) = _raw_labels(dataset)
    others = [_case(tmp_path / "in", EXPECTED_ITEMS, shade=60)] if with_another_case else []

    report, _dataset = _export(
        tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS[:-1]), *others
    )

    assert (report.ready_count, report.pending_count) == (len(others), 0)
    assert label.read_text(encoding="utf-8") == corrected
    assert _pending_rows(dataset) == []
    assert len(_raw_labels(dataset)) == 1 + len(others)


def test_taking_a_corrected_case_out_of_training_still_withdraws_it(tmp_path):
    _report, dataset = _export(tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS))
    _correct_by_hand(dataset, "0 0.5 0.5 0.1 0.1\n")

    _export(
        tmp_path,
        {**_case(tmp_path / "in", EXPECTED_ITEMS[:-1]), "training_selected": "0"},
    )

    assert _raw_labels(dataset) == []


def test_a_corrected_label_that_is_gone_does_not_hold_the_case_back(tmp_path):
    _report, dataset = _export(tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS))
    _correct_by_hand(dataset, "0 0.5 0.5 0.1 0.1\n")
    _raw_labels(dataset)[0].unlink()

    report, _dataset = _export(tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS[:-1]))

    assert (report.ready_count, report.pending_count) == (0, 1)


@pytest.mark.parametrize(
    ("review_label", "unchecked"),
    [("wrong_box", 1), ("false_positive", 1), ("verified_empty", 0)],
)
def test_cases_sent_to_annotation_without_expected_counts_are_reported(
    tmp_path, review_label, unchecked
):
    """The training window that would say so is hidden while it labels."""
    names = [] if review_label == "verified_empty" else ["Red", "Green"]
    report, _dataset = _export(
        tmp_path,
        _case(tmp_path / "in", names, review_label=review_label, snapshot="missing"),
    )

    assert report.label_counts_unchecked == unchecked


def test_a_correction_case_with_expected_counts_is_not_reported_as_unchecked(tmp_path):
    report, _dataset = _export(
        tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS, review_label="wrong_box")
    )

    assert report.label_counts_unchecked == 0


def test_settings_that_could_not_be_read_once_are_read_again(tmp_path):
    case = _case(tmp_path, EXPECTED_ITEMS)
    snapshot = Path(case["config_snapshot_path"])
    content = snapshot.read_text(encoding="utf-8")
    snapshot.unlink()
    assert expected_class_counts(case) == {}

    snapshot.write_text(content, encoding="utf-8")

    assert expected_class_counts(case) == EXPECTED_COUNTS


def test_other_correction_cases_carry_the_expected_counts_too(tmp_path):
    _report, dataset = _export(
        tmp_path, _case(tmp_path / "in", EXPECTED_ITEMS, review_label="wrong_box")
    )

    (row,) = _pending_rows(dataset)
    assert row["reason"] == "box_geometry_requires_correction"
    assert json.loads(row["expected_class_counts_json"]) == EXPECTED_COUNTS


def test_only_directly_trained_reviews_are_reclassified(tmp_path):
    incomplete = EXPECTED_ITEMS[:-1]

    def ask(review_label: str) -> bool:
        return needs_label_count_review(
            _case(tmp_path, incomplete, review_label=review_label)
        )

    assert ask("confirmed_ng") is True
    assert ask("position_false_reject") is True
    assert ask("wrong_box") is False
    assert ask("verified_empty") is False
    assert ask("confirmed_ok") is False
    assert ask("") is False
