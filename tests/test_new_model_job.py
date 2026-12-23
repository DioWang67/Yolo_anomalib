"""A new model from picked images: layout, labelling checks, and the handoff.

The handoff written here is read by the training project's
``load_operator_handoff`` (job_kind ``new_model``); its shape is pinned on that
side by ``Yolo11_auto_train/tests/test_new_model_handoff.py``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from core.services.new_model_job import (
    LABELLING_DIRNAME,
    MIN_LABELLED_IMAGES,
    NEW_MODELS_DIRNAME,
    NewModelJobError,
    add_images,
    apply_new_product_position_disabled,
    apply_station_calibration,
    class_schema_hash,
    create_new_model_job,
    discard_draft,
    label_progress,
    load_draft_jobs,
    normalize_class_names,
    record_station_calibration,
    station_calibration,
    submit_new_model_job,
    validate_segment,
    write_annotation_request,
)

CLASSES = ("Red", "Green", "Blue")


def _images(folder: Path, count: int, *, start: int = 0) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(start, start + count):
        path = folder / f"photo_{index}.jpg"
        path.write_bytes(f"pixels-{index}".encode())
        paths.append(path)
    return paths


def _job(tmp_path, count=3, **kwargs):
    return create_new_model_job(
        tmp_path / "data",
        product=kwargs.pop("product", "Widget"),
        area=kwargs.pop("area", "A"),
        class_names=kwargs.pop("class_names", CLASSES),
        images=_images(tmp_path / "picked", count),
        **kwargs,
    )


def _label_all(job, line="0 0.5 0.5 0.2 0.2"):
    for image in job.images():
        (job.label_dir / f"{image.stem}.txt").write_text(line + "\n", encoding="utf-8")


def _station(tmp_path):
    for name in ("models", "station_data", "inference"):
        (tmp_path / name).mkdir(exist_ok=True)
    return {
        "inference_models_dir": tmp_path / "models",
        "inference_station_data_dir": tmp_path / "station_data",
        "inference_project_root": tmp_path / "inference",
    }


# -- names ------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["Cable1", "LED-2", "新產品", "A.b_c"])
def test_product_names_the_training_side_accepts(value):
    assert validate_segment(value, "產品名稱") == value


@pytest.mark.parametrize("value", ["", "a/b", "a b", "..", ".labelling", "x:y"])
def test_product_names_that_would_be_unsafe_folders_are_refused(value):
    with pytest.raises(NewModelJobError):
        validate_segment(value, "產品名稱")


def test_class_names_keep_their_order_and_refuse_duplicates():
    assert normalize_class_names([" Red", "Green ", ""]) == ("Red", "Green")
    with pytest.raises(NewModelJobError, match="重複"):
        normalize_class_names(["Red", "Red"])
    with pytest.raises(NewModelJobError):
        normalize_class_names([])


def test_the_class_checksum_matches_the_training_sides():
    # sha256 of the compact JSON list, as operator_handoff._class_schema_hash.
    import hashlib

    expected = hashlib.sha256(json.dumps(list(CLASSES), separators=(",", ":")).encode()).hexdigest()
    assert class_schema_hash(CLASSES) == expected


# -- the draft ------------------------------------------------------------------------


def test_a_job_keeps_its_images_apart_from_the_retraining_set(tmp_path):
    job = _job(tmp_path)

    assert job.data_root == (tmp_path / "data" / NEW_MODELS_DIRNAME / job.job_id).resolve()
    assert job.image_dir == job.data_root / LABELLING_DIRNAME / "images"
    assert len(job.images()) == 3
    assert not (tmp_path / "data" / "Widget").exists()


def test_the_same_photo_picked_twice_is_kept_once(tmp_path):
    job = _job(tmp_path, count=2)

    added = add_images(job, _images(tmp_path / "picked", 2) + _images(tmp_path / "more", 1, start=7))

    assert added == 1
    assert len(job.images()) == 3


def test_a_draft_is_found_again_with_its_decisions(tmp_path):
    job = _job(tmp_path, existing_product=True)

    (found,) = load_draft_jobs(tmp_path / "data")

    assert found.job_id == job.job_id
    assert found.class_names == CLASSES
    assert found.existing_product is True


def test_discarding_removes_only_that_draft(tmp_path):
    job = _job(tmp_path)
    keep = tmp_path / "data" / "Widget" / "A" / "raw"
    keep.mkdir(parents=True)

    discard_draft(job)

    assert not job.data_root.exists()
    assert keep.is_dir()


def test_the_annotation_request_carries_folders_and_ordered_classes(tmp_path):
    job = _job(tmp_path)

    request = json.loads(write_annotation_request(job).read_text(encoding="utf-8"))

    assert request == {"images": str(job.image_dir), "labels": str(job.label_dir), "classes": list(CLASSES)}


# -- labelling --------------------------------------------------------------------------


def test_progress_counts_labelled_empty_and_unlabelled(tmp_path):
    job = _job(tmp_path, count=4)
    images = job.images()
    (job.label_dir / f"{images[0].stem}.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (job.label_dir / f"{images[1].stem}.txt").write_text("", encoding="utf-8")

    progress = label_progress(job)

    assert (progress.total, progress.labelled, progress.empty, progress.unlabelled) == (4, 2, 1, 2)
    assert progress.problems == ()


def test_a_class_typed_into_labelimg_is_named_as_the_problem(tmp_path):
    """LabelImg appends unknown classes, so their IDs fall past the list."""
    job = _job(tmp_path, count=1)
    image = job.images()[0]
    (job.label_dir / f"{image.stem}.txt").write_text("3 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    (problem,) = label_progress(job).problems

    assert image.name in problem and "類別編號 3" in problem and "共 3 類" in problem


@pytest.mark.parametrize("line", ["0 0.5 0.5 0.1", "a 0.5 0.5 0.1 0.1", "0 1.5 0.5 0.1 0.1", "0 0.5 0.5 0 0.1"])
def test_malformed_label_lines_are_problems(tmp_path, line):
    job = _job(tmp_path, count=1)
    (job.label_dir / f"{job.images()[0].stem}.txt").write_text(line + "\n", encoding="utf-8")

    assert label_progress(job).problems


def test_too_few_labelled_images_are_not_ready(tmp_path):
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES - 1)
    _label_all(job)

    assert not label_progress(job).ready


# -- submission -----------------------------------------------------------------------


def test_submission_refuses_too_few_or_problem_labels(tmp_path):
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES)
    _label_all(job, "9 0.5 0.5 0.1 0.1")

    with pytest.raises(NewModelJobError, match="標註有問題"):
        submit_new_model_job(job, **_station(tmp_path))

    small = _job(tmp_path / "small", count=3)
    _label_all(small)
    with pytest.raises(NewModelJobError, match=str(MIN_LABELLED_IMAGES)):
        submit_new_model_job(small, **_station(tmp_path))


def test_submission_copies_only_labelled_pairs_and_writes_the_handoff(tmp_path):
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES + 2)
    _label_all(job)
    unlabelled = job.images()[0]
    (job.label_dir / f"{unlabelled.stem}.txt").unlink()

    handoff_path = submit_new_model_job(job, epochs=120, **_station(tmp_path))

    raw_images = sorted(p.name for p in (job.dataset_root / "raw" / "images").iterdir())
    assert unlabelled.name not in raw_images, "an unlabelled image would train as empty"
    assert len(raw_images) == MIN_LABELLED_IMAGES + 1
    with (job.dataset_root / "metadata" / "review_dataset_manifest.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["annotation_status"] for row in rows} == {"verified_annotation"}
    assert all(Path(row["output_label"]).is_file() for row in rows)

    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 7
    assert payload["job_kind"] == "new_model"
    assert handoff_path == job.data_root / ".operator_handoff" / "jobs" / job.job_id / "handoff.json"
    assert payload["data_root"] == str(job.data_root)
    assert payload["training_options"]["epochs"] == 120
    (target,) = payload["targets"]
    assert target["dataset_root"] == str(job.data_root / "Widget" / "A")
    assert target["class_names"] == list(CLASSES)
    assert target["class_schema_hash"] == class_schema_hash(CLASSES)
    assert target["pending_count"] == 0
    assert sorted(target["sample_ids"]) == sorted(row["sample_id"] for row in rows)
    status = json.loads(job.status_path.read_text(encoding="utf-8"))
    assert status["state"] == "queued" and status["job_id"] == job.job_id


def test_a_saved_empty_label_is_a_verified_negative(tmp_path):
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES)
    _label_all(job)
    (job.label_dir / f"{job.images()[0].stem}.txt").write_text("", encoding="utf-8")

    submit_new_model_job(job, **_station(tmp_path))

    with (job.dataset_root / "metadata" / "review_dataset_manifest.csv").open(encoding="utf-8") as handle:
        statuses = [row["annotation_status"] for row in csv.DictReader(handle)]
    assert statuses.count("verified_empty") == 1


def test_a_submitted_job_is_frozen(tmp_path):
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES)
    _label_all(job)
    submit_new_model_job(job, **_station(tmp_path))

    with pytest.raises(NewModelJobError):
        add_images(job, _images(tmp_path / "late", 1, start=99))
    with pytest.raises(NewModelJobError):
        discard_draft(job)
    assert load_draft_jobs(tmp_path / "data") == []


# -- the brightness the camera photos were taken at --------------------------------


def _deployed_config(tmp_path, job, text="weights: model.onnx\n"):
    """What deployment leaves for a new product: a config with no camera keys."""
    config = tmp_path / "models" / job.product / job.area / "yolo" / "config.yaml"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(text, encoding="utf-8")
    return config


def _record(job, target=46.0, exposure=20910.0):
    record_station_calibration(job, target_luma=target, tolerance=1.0, exposure_time=exposure, gain=23.0)


def test_a_job_remembers_the_brightness_its_camera_photos_were_taken_at(tmp_path):
    job = _job(tmp_path)
    assert station_calibration(job) is None

    _record(job)

    assert station_calibration(job) == {
        "target_luma": 46.0, "tolerance": 1.0, "exposure_time": 20910.0, "gain": 23.0
    }


def test_a_later_session_at_the_same_target_keeps_its_own_exposure(tmp_path):
    """The light moves between sessions; the target is what must not."""
    job = _job(tmp_path)
    _record(job, exposure=20910.0)

    _record(job, exposure=21980.0)

    assert station_calibration(job)["exposure_time"] == 21980.0


def test_one_jobs_photos_cannot_be_at_two_brightnesses(tmp_path):
    job = _job(tmp_path)
    _record(job, target=46.0)

    with pytest.raises(NewModelJobError, match="46"):
        _record(job, target=60.0)
    assert station_calibration(job)["target_luma"] == 46.0


def test_a_deployed_new_product_gets_its_photos_brightness(tmp_path):
    """Its first line start then calibrates to it instead of holding the line."""
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES)
    _record(job)
    _label_all(job)
    submit_new_model_job(job, **_station(tmp_path))
    config = _deployed_config(tmp_path, job)

    assert apply_station_calibration(job, tmp_path / "models") == config

    written = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert written["calibration"]["target_luma"] == 46.0
    assert written["calibration"]["tolerance"] == 1.0
    assert float(written["exposure_time"]) == 20910.0
    assert float(written["gain"]) == 23.0
    assert written["weights"] == "model.onnx", "the rest of the deployed config is kept"
    assert apply_station_calibration(job, tmp_path / "models") is None, "only once"


def test_a_target_a_person_recorded_is_never_overwritten(tmp_path):
    job = _job(tmp_path)
    _record(job)
    config = _deployed_config(tmp_path, job, "calibration:\n  target_luma: 52.0\n  tolerance: 2.0\n")

    assert apply_station_calibration(job, tmp_path / "models") is None
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["calibration"]["target_luma"] == 52.0


def test_nothing_is_written_for_an_existing_product_or_without_camera_photos(tmp_path):
    existing = _job(tmp_path, product="Cable1", existing_product=True)
    _record(existing)
    cable1 = _deployed_config(tmp_path, existing)
    plain = _job(tmp_path / "second", product="Widget")
    _deployed_config(tmp_path, plain)

    assert apply_station_calibration(existing, tmp_path / "models") is None
    assert "calibration" not in cable1.read_text(encoding="utf-8")
    assert apply_station_calibration(plain, tmp_path / "models") is None


def test_nothing_is_written_before_the_product_is_deployed(tmp_path):
    job = _job(tmp_path)
    _record(job)

    assert apply_station_calibration(job, tmp_path / "models") is None


# -- production rules for an existing product (schema 7) -------------------------


def test_existing_product_new_model_handoff_carries_rules(tmp_path):
    from _release_helpers import write_live_config

    job = _job(tmp_path, count=MIN_LABELLED_IMAGES, existing_product=True)
    _label_all(job)
    station = _station(tmp_path)
    write_live_config(station["inference_models_dir"], {"conf_thres": 0.33}, product="Widget", area="A")

    payload = json.loads(submit_new_model_job(job, **station).read_text(encoding="utf-8"))

    assert payload["schema_version"] == 7
    (target,) = payload["targets"]
    assert target["station_rules"]["config"] == {"conf_thres": 0.33}
    assert target["station_rules"]["source"] == "live_config"


def test_new_product_new_model_handoff_has_no_rules(tmp_path):
    job = _job(tmp_path, count=MIN_LABELLED_IMAGES)
    _label_all(job)

    payload = json.loads(submit_new_model_job(job, **_station(tmp_path)).read_text(encoding="utf-8"))

    (target,) = payload["targets"]
    assert "station_rules" not in target


# -- a new product's position check is explicitly off --------------------------------


def test_position_is_disabled_for_a_new_product_without_camera_photos(tmp_path):
    job = _job(tmp_path)
    config = _deployed_config(tmp_path, job)

    written = apply_new_product_position_disabled(job, tmp_path / "models")

    assert written == config
    assert yaml.safe_load(config.read_text(encoding="utf-8"))["position_config"] == {"Widget": {"A": {"enabled": False}}}


def test_existing_position_config_is_never_overwritten(tmp_path):
    job = _job(tmp_path)
    text = "weights: model.onnx\nposition_config:\n  Widget:\n    A:\n      enabled: true\n"
    config = _deployed_config(tmp_path, job, text)

    assert apply_new_product_position_disabled(job, tmp_path / "models") is None
    assert config.read_text(encoding="utf-8") == text


def test_existing_product_gets_no_position_write(tmp_path):
    job = _job(tmp_path, existing_product=True)
    config = _deployed_config(tmp_path, job)

    assert apply_new_product_position_disabled(job, tmp_path / "models") is None
    assert "position_config" not in config.read_text(encoding="utf-8")


def test_no_deployed_config_means_no_position_write(tmp_path):
    job = _job(tmp_path)

    assert apply_new_product_position_disabled(job, tmp_path / "models") is None
