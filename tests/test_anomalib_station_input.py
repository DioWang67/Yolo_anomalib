"""The station refuses an Anomalib model trained on a different picture (spec GAP-19).

``AnomalibInferenceModel.infer`` never hands Anomalib the camera frame: it
letterboxes the frame to ``config.imgsz`` with black bars and writes a JPEG.
On 2026-12-02 a model trained on raw frames scored every station frame 1.0,
and the PCBA1/B package in this repository, trained on YOLO split images,
does the same. Yolo11_auto_train 0.5.0 trains on the station's input and
records it in the stamp as ``input_transform``; these tests pin the station's
side of that contract.
"""

import pytest

from core.anomalib_station_input import (
    STATION_INPUT_FILL,
    AnomalibInputMismatch,
    check_input_transform,
    station_input_transform,
)

# Exactly what Yolo11_auto_train 0.5.0 writes
# (src/picture_tool/train/anomalib_station_input.py::STATION_INPUT_TRANSFORM).
# The repositories never import each other, so this is a deliberate copy.
TRAINING_0_5_0_TRANSFORM = {
    "kind": "letterbox_jpeg",
    "version": 1,
    "size": [640, 640],
    "fill": [0, 0, 0],
    "interpolation": "area",
    "encoding": "jpeg",
}


def test_default_station_input_is_what_training_0_5_0_records():
    assert station_input_transform((640, 640)) == TRAINING_0_5_0_TRANSFORM


def test_the_fill_the_station_paints_is_the_fill_it_declares():
    assert list(STATION_INPUT_FILL) == station_input_transform((640, 640))["fill"]


def test_size_follows_config_imgsz_in_letterbox_order():
    # ImageUtils.letterbox reads size as (height, width); imgsz is passed as is.
    assert station_input_transform((480, 640))["size"] == [480, 640]


def test_a_matching_transform_is_accepted():
    stamp = {"input_transform": dict(TRAINING_0_5_0_TRANSFORM)}
    check_input_transform(stamp, station_input_transform((640, 640)))


def test_key_order_in_the_stamp_does_not_matter():
    # YAML round trips sort keys; the training side writes them in another order.
    stamp = {"input_transform": dict(sorted(TRAINING_0_5_0_TRANSFORM.items()))}
    check_input_transform(stamp, station_input_transform((640, 640)))


def test_a_stamp_without_input_transform_is_refused_with_the_fix():
    with pytest.raises(AnomalibInputMismatch, match=r"no input_transform.*0\.5\.0"):
        check_input_transform({"artifact_schema": 2}, station_input_transform((640, 640)))


def test_no_stamp_at_all_is_refused():
    with pytest.raises(AnomalibInputMismatch):
        check_input_transform(None, station_input_transform((640, 640)))


@pytest.mark.parametrize(
    "field, value",
    [
        ("size", [256, 256]),
        ("fill", [114, 114, 114]),
        ("interpolation", "linear"),
        ("encoding", "png"),
        ("kind", "resize"),
        ("version", 2),
    ],
)
def test_any_difference_is_refused_and_both_sides_are_named(field, value):
    trained = dict(TRAINING_0_5_0_TRANSFORM, **{field: value})
    with pytest.raises(AnomalibInputMismatch) as excinfo:
        check_input_transform({"input_transform": trained}, station_input_transform((640, 640)))
    message = str(excinfo.value)
    assert field in message
    assert repr(value) in message or str(value) in message


def test_a_station_with_another_imgsz_refuses_a_640_model():
    stamp = {"input_transform": dict(TRAINING_0_5_0_TRANSFORM)}
    with pytest.raises(AnomalibInputMismatch, match="size"):
        check_input_transform(stamp, station_input_transform((320, 320)))


def test_the_mismatch_is_a_value_error_like_every_other_refusal():
    # ModelManager rolls a model switch back on ValueError.
    assert issubclass(AnomalibInputMismatch, ValueError)
