"""Which inspection rules differ between two model configs."""

from __future__ import annotations

from core.services.rules_diff import changed_rule_fields, retrain_rules_drift

PIPELINE = ["color_check", "cross_class_duplicate_filter", "count_check", "save_results"]


def _rules(**overrides: object) -> dict:
    rules = {
        "conf_thres": 0.4,
        "pipeline": list(PIPELINE),
        "steps": {
            "cross_class_duplicate_filter": {"enabled": True, "mode": "suppress"},
            "count_check": {"strict": False},
        },
        "position_config": {"Cable1": {"A": {"enabled": False, "tolerance": 5}}},
        "exposure_time": "1000",
        "save_fail_only": False,
        "color_roi_policy": {"shrink": 0.1},
    }
    rules.update(overrides)
    return rules


def test_identical_configs_have_no_changes() -> None:
    assert changed_rule_fields(_rules(), _rules()) == ()


def test_station_fields_never_count() -> None:
    after = _rules(exposure_time="2222", save_fail_only=True, color_roi_policy={"shrink": 0.3})

    assert changed_rule_fields(_rules(), after) == ()


def test_steps_are_reported_per_step() -> None:
    after = _rules(
        steps={
            "cross_class_duplicate_filter": {"enabled": True, "mode": "report_only"},
            "count_check": {"strict": False},
        }
    )

    assert changed_rule_fields(_rules(), after) == ("steps.cross_class_duplicate_filter",)


def test_position_is_reported_per_key() -> None:
    after = _rules(position_config={"Cable1": {"A": {"enabled": False, "tolerance": 7}}})

    assert changed_rule_fields(_rules(), after) == ("position_config.Cable1.A.tolerance",)


def test_missing_key_counts_as_change() -> None:
    before = _rules()
    after = _rules()
    del after["conf_thres"]

    assert changed_rule_fields(before, after) == ("conf_thres",)


def test_retrain_drift_ignores_model_fields_but_not_position_enabled() -> None:
    production = {
        "weights": "a.onnx",
        "model_version": "1.0.6",
        "imgsz": [640, 640],
        "conf_thres": 0.45,
        "position_config": {"Cable1": {"A": {"enabled": False, "tolerance": 5}}},
    }
    candidate = {
        "weights": "b.onnx",
        "model_version": "1.0.7",
        "imgsz": [1280, 1280],
        "conf_thres": 0.4,
        "position_config": {"Cable1": {"A": {"enabled": True, "tolerance": 7}}},
    }

    assert retrain_rules_drift(production, candidate, product="Cable1", area="A") == (
        "conf_thres",
        "position_config.Cable1.A.enabled",
    )
