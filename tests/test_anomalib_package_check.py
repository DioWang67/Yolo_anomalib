"""``yolo11_inference.exe --check-anomalib``: what the build check verifies.

verify_build.py runs it inside the built exe. It must keep proving that the
bundled Anomalib stack can load and score every packaged model, and it must
say, without failing the build, when the station would still refuse a model
because it was trained on another picture (spec GAP-19). The PCBA1/B package
in this repository is such a model: it loads and scores, but its stamp records
no input_transform.
"""

from pathlib import Path

import pytest
import yaml

from core.anomalib_package_check import PackageCheckReport, verify_packaged_models
from core.anomalib_station_input import AnomalibInputMismatch, station_input_transform


def _package(root: Path, product: str, area: str, *, ckpt: bytes = b"weights", imgsz=None):
    folder = root / "models" / product / area / "anomalib"
    (folder / "weights").mkdir(parents=True)
    (folder / "weights" / "model.ckpt").write_bytes(ckpt)
    config = {
        "anomalib_config": {
            "compatibility": {"artifact_schema": 2},
            "models": {
                product: {area: {"ckpt_path": f"models/{product}/{area}/anomalib/weights/model.ckpt"}}
            },
        }
    }
    if imgsz is not None:
        config["imgsz"] = imgsz
    (folder / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def test_every_package_is_loaded_with_the_station_input(tmp_path):
    _package(tmp_path, "Cable1", "A")
    _package(tmp_path, "LED", "B", imgsz=[480, 640])
    calls = []

    def initialize(*, config, product, area, station_input):
        calls.append((product, area, station_input, config["models"][product][area]["ckpt_path"]))

    report = verify_packaged_models(tmp_path, initialize)

    assert report.verified == ("Cable1/A", "LED/B")
    assert calls[0][2] == station_input_transform((640, 640))
    assert calls[1][2] == station_input_transform((480, 640))
    # The checkpoint is resolved against the app root, as the exe sees it.
    assert Path(calls[0][3]) == tmp_path / "models/Cable1/A/anomalib/weights/model.ckpt"


def test_a_model_the_station_would_refuse_is_reported_not_fatal(tmp_path):
    _package(tmp_path, "Cable1", "A")
    _package(tmp_path, "PCBA1", "B")

    def initialize(*, config, product, area, station_input):
        if product == "PCBA1":
            raise AnomalibInputMismatch("stamp has no input_transform")

    report = verify_packaged_models(tmp_path, initialize)

    assert report.verified == ("Cable1/A",)
    assert report.refused == (("PCBA1/B", "stamp has no input_transform"),)
    assert "PCBA1/B" in report.summary().splitlines()[0]
    assert "no input_transform" in report.summary()


def test_any_other_refusal_fails_and_names_the_model(tmp_path):
    _package(tmp_path, "PCBA1", "B")

    def initialize(*, config, product, area, station_input):
        raise ValueError("Checkpoint is not the stamped file")

    with pytest.raises(ValueError, match="not the stamped file") as excinfo:
        verify_packaged_models(tmp_path, initialize)
    assert any("PCBA1/B" in note for note in getattr(excinfo.value, "__notes__", ()))


def test_a_git_lfs_pointer_is_import_only(tmp_path):
    _package(tmp_path, "PCBA1", "B", ckpt=b"version https://git-lfs.github.com/spec/v1\noid sha256:0\n")

    def initialize(**_):
        raise AssertionError("an LFS pointer must not be loaded")

    report = verify_packaged_models(tmp_path, initialize)

    assert report == PackageCheckReport(import_only=("PCBA1/B",))


def test_the_summary_line_stays_readable_in_verify_build(tmp_path):
    # verify_build.py prints the first 300 characters of stdout.
    report = PackageCheckReport(
        verified=("Cable1/A",), refused=(("PCBA1/B", "x" * 400),), import_only=()
    )
    first_line = report.summary().splitlines()[0]
    assert len(first_line) < 300
    assert first_line.startswith("Anomalib preflight OK")
    assert "PCBA1/B" in first_line
