from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.config_validation import validate_model_cfg


def _baseline(tmp_path: Path, *colors: str) -> Path:
    path = tmp_path / "color_stats.json"
    path.write_text(
        json.dumps({"summary": {color: {"count": 30} for color in colors}}),
        encoding="utf-8",
    )
    return path


def _station_config(*expected_items: str) -> dict:
    return {
        "enable_color_check": True,
        "color_checker_type": "stats",
        "color_model_path": "color_stats.json",
        "expected_items": {"Cable1": {"A": list(expected_items)}},
    }


@pytest.mark.parametrize("enforcement", [None, "warn", "strict"], ids=["unset", "warn", "strict"])
def test_a_missing_color_model_stops_the_station_whatever_the_enforcement(
    tmp_path: Path, enforcement: str | None
) -> None:
    """GAP-02: this used to switch the color check off and carry on.

    Replaying saved Cable1/A boards with the color model file renamed away
    turned two color-NG boards into PASS, with only a log warning to show for
    it. ``color_baseline_algorithm_enforcement`` is about which algorithm built
    the baseline, not whether one exists, so ``warn`` no longer excuses it.
    """
    config = {
        "enable_color_check": True,
        "color_checker_type": "stats",
        "color_model_path": "missing.json",
    }
    if enforcement is not None:
        config["color_baseline_algorithm_enforcement"] = enforcement

    with pytest.raises(ValueError, match="Color model not found: missing.json"):
        validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    assert config["enable_color_check"] is True


def test_color_check_switched_on_without_a_model_path_stops_the_station(
    tmp_path: Path,
) -> None:
    config = {"enable_color_check": True, "color_checker_type": "stats"}

    with pytest.raises(ValueError, match="color_model_path"):
        validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)


def test_a_station_with_the_color_check_off_needs_no_color_model(tmp_path: Path) -> None:
    config = {"enable_color_check": False, "color_model_path": "missing.json"}

    validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)


def _anomalib_config(ckpt_path: str | None) -> dict:
    models = {} if ckpt_path is None else {"PCBA1": {"B": {"ckpt_path": ckpt_path}}}
    return {"enable_anomalib": True, "anomalib_config": {"models": models}}


def test_missing_anomalib_weights_stop_the_station_instead_of_switching_anomalib_off(
    tmp_path: Path,
) -> None:
    """The anomalib-only path did end in ERROR, but blamed a 'custom backend'."""
    config = _anomalib_config("weights/missing.ckpt")

    with pytest.raises(ValueError, match="Anomalib checkpoint not found: weights/missing.ckpt"):
        validate_model_cfg(config, "PCBA1", "B", model_cfg_dir=tmp_path)

    assert config["enable_anomalib"] is True


def test_anomalib_switched_on_without_a_checkpoint_path_stops_the_station(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="ckpt_path"):
        validate_model_cfg(_anomalib_config(None), "PCBA1", "B", model_cfg_dir=tmp_path)


def test_present_anomalib_weights_validate(tmp_path: Path) -> None:
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights" / "model.ckpt").write_bytes(b"checkpoint")
    config = _anomalib_config("weights/model.ckpt")

    validate_model_cfg(config, "PCBA1", "B", model_cfg_dir=tmp_path)

    assert config["enable_anomalib"] is True


def test_a_color_the_baseline_cannot_score_is_a_startup_failure(
    tmp_path: Path,
) -> None:
    """Adding a color the baseline lacks used to fail every board instead.

    The runtime folds an unscoreable candidate into every item's verdict, so
    the station kept running and rejected everything. Naming the color at
    startup is the difference between a five-minute fix and a lost shift.
    """
    _baseline(tmp_path, "Red", "Green", "Orange", "Yellow", "Black")
    config = _station_config("Red", "Green", "Orange", "Yellow", "Black", "Blue")

    with pytest.raises(ValueError, match="Blue") as excinfo:
        validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    # The message has to carry the fix, not just the complaint.
    assert "rebuild the baseline" in str(excinfo.value)


def test_a_misspelled_color_is_reported_rather_than_quietly_dropped(
    tmp_path: Path,
) -> None:
    _baseline(tmp_path, "Red", "Black")
    config = _station_config("Red", "Blakc")

    with pytest.raises(ValueError, match="Blakc"):
        validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)


def test_configured_colors_present_in_the_baseline_validate(tmp_path: Path) -> None:
    _baseline(tmp_path, "Red", "Green", "Orange", "Yellow", "Black")
    # Duplicates and casing differences are how real station configs are
    # written, and neither is a missing color.
    config = _station_config("red", "Green", "Orange", "Yellow", "Black", "Black")

    validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    assert config["enable_color_check"] is True


def test_a_generic_detector_class_is_not_expected_in_the_baseline(
    tmp_path: Path,
) -> None:
    """``LED`` names a part, not a color, and the runtime excludes it too.

    Rejecting it here would take down a station that is configured correctly.
    """
    _baseline(tmp_path, "Red", "Black")
    config = _station_config("LED", "Red", "Black")

    validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    assert config["enable_color_check"] is True


def test_a_declared_generic_class_is_honored(tmp_path: Path) -> None:
    _baseline(tmp_path, "Red")
    config = _station_config("Lamp", "Red")
    config["steps"] = {"color_check": {"generic_classes": ["Lamp"]}}

    validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    assert config["enable_color_check"] is True


def test_an_unreadable_baseline_is_left_to_the_loader(tmp_path: Path) -> None:
    """A corrupt file must not be reported as every color being wrong."""
    (tmp_path / "color_stats.json").write_text("{ not json", encoding="utf-8")
    config = _station_config("Red", "Blue")

    validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    assert config["enable_color_check"] is True


def test_the_legacy_color_qc_checker_is_not_held_to_the_stats_vocabulary(
    tmp_path: Path,
) -> None:
    """``color_qc`` artifacts keep their colors under a different key."""
    _baseline(tmp_path, "Red")
    config = _station_config("Red", "Blue")
    config["color_checker_type"] = "color_qc"

    validate_model_cfg(config, "Cable1", "A", model_cfg_dir=tmp_path)

    assert config["enable_color_check"] is True
