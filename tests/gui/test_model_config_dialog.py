from __future__ import annotations

import yaml
from PyQt5.QtWidgets import QDialog, QGroupBox, QMessageBox

from app.gui.model_config_dialog import ModelConfigDialog


def test_model_config_dialog_loads_duplicate_filter_controls(qtbot, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "weights": "best.onnx",
                "enable_color_check": True,
                "pipeline": [
                    "color_check",
                    "cross_class_duplicate_filter",
                    "save_results",
                ],
                "steps": {
                    "cross_class_duplicate_filter": {
                        "enabled": True,
                        "mode": "suppress",
                        "iou_threshold": 0.91,
                        "center_distance_ratio_max": 0.08,
                        "area_similarity_min": 0.85,
                    }
                },
                "position_config": {
                    "Cable1": {
                        "A": {
                            "enabled": True,
                            "mode": "region",
                            "tolerance": 8.5,
                            "tolerance_unit": "pixel",
                        }
                    }
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    dialog = ModelConfigDialog(
        product="Cable1",
        area="A",
        inference_type="yolo",
        config_path=config_path,
        language="zh",
    )
    qtbot.addWidget(dialog)

    changes = dialog.changes()
    assert dialog.windowTitle() == "檢測參數設定｜Cable1 / A / yolo"
    assert {group.title() for group in dialog.findChildren(QGroupBox)} >= {
        "推論模型",
        "檢測模組與判定規則",
        "跨類別重複框處理",
        "位置與缺件判定",
        "結果與證據保存",
        "應檢元件清單",
    }
    assert changes["duplicate_filter_enabled"] is True
    assert changes["duplicate_filter_mode"] == "suppress"
    assert changes["duplicate_filter_iou_threshold"] == 0.91
    assert changes["duplicate_filter_center_distance_ratio_max"] == 0.08
    assert changes["duplicate_filter_area_similarity_min"] == 0.85
    assert dialog.position_mode_combo.currentText() == "允許區域"
    assert changes["position_mode"] == "region"
    assert dialog.position_unit_combo.currentText() == "像素"
    assert changes["position_tolerance_unit"] == "pixel"


def test_model_config_dialog_requires_confirmation_before_active_update(
    qtbot, tmp_path, monkeypatch
):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("weights: best.onnx\n", encoding="utf-8")
    dialog = ModelConfigDialog(
        product="PCBA1",
        area="A",
        inference_type="yolo",
        config_path=config_path,
        language="zh",
    )
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *_args, **_kwargs: QMessageBox.Save,
    )

    dialog._confirm_active_update()

    assert dialog.result() == QDialog.Accepted


# --- 2.5.0: the dialog shows what the line runs and returns only edits -------

from pathlib import Path  # noqa: E402

from _release_helpers import activate_cable1_release, write_live_config  # noqa: E402
from PyQt5.QtWidgets import QDialogButtonBox, QLabel  # noqa: E402

from core.services.model_parameter_service import (  # noqa: E402
    ParameterView,
    load_parameter_view,
)

_PIPELINE = ["color_check", "cross_class_duplicate_filter", "count_check", "save_results"]
_SNAPSHOT = {
    "weights": "snapshots/Cable1_A_v1.0.6.onnx",
    "conf_thres": 0.4,
    "enable_color_check": True,
    "pipeline": _PIPELINE,
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "suppress"}},
}
_LIVE = {
    **_SNAPSHOT,
    "steps": {"cross_class_duplicate_filter": {"enabled": True, "mode": "report_only"}},
}


def _released_view(tmp_path: Path) -> ParameterView:
    station_data = tmp_path / "station_data"
    activate_cable1_release(tmp_path, station_data, _SNAPSHOT)
    write_live_config(tmp_path / "models", _LIVE)
    return load_parameter_view(
        models_dir=tmp_path / "models",
        station_data_dir=station_data,
        product="Cable1",
        area="A",
        inference_type="yolo",
    )


def _dialog(qtbot, view: ParameterView) -> ModelConfigDialog:
    dialog = ModelConfigDialog(
        product="Cable1", area="A", inference_type="yolo", view=view, language="zh"
    )
    qtbot.addWidget(dialog)
    return dialog


def test_release_mode_shows_the_line_values_and_source(qtbot, tmp_path):
    dialog = _dialog(qtbot, _released_view(tmp_path))

    assert dialog.duplicate_filter_mode_combo.currentData() == "suppress"
    assert any("inspection-v1.0.10" in label.text() for label in dialog.findChildren(QLabel))
    for widget in (
        dialog.weights_edit,
        dialog.color_model_edit,
        dialog.color_checker_combo,
        dialog.imgsz_w_spin,
        dialog.imgsz_h_spin,
    ):
        assert widget.isEnabled() is False


def test_edited_changes_is_empty_when_nothing_changed(qtbot, tmp_path):
    dialog = _dialog(qtbot, _released_view(tmp_path))

    assert dialog.edited_changes() == {}


def test_edited_changes_only_returns_what_changed(qtbot, tmp_path):
    dialog = _dialog(qtbot, _released_view(tmp_path))

    dialog.conf_spin.setValue(0.5)
    assert dialog.edited_changes() == {"conf_thres": 0.5}

    dialog.duplicate_filter_mode_combo.setCurrentIndex(
        dialog.duplicate_filter_mode_combo.findData("report_only")
    )
    edited = dialog.edited_changes()
    assert {
        "duplicate_filter_enabled",
        "duplicate_filter_mode",
        "duplicate_filter_iou_threshold",
        "duplicate_filter_center_distance_ratio_max",
        "duplicate_filter_area_similarity_min",
    } <= set(edited)
    assert edited["duplicate_filter_mode"] == "report_only"


def test_timeout_is_no_longer_offered(qtbot, tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("weights: best.onnx\ntimeout: 5\n", encoding="utf-8")
    dialog = ModelConfigDialog(
        product="PCBA1", area="A", inference_type="yolo", config_path=config_path, language="zh"
    )
    qtbot.addWidget(dialog)

    assert "timeout" not in dialog.changes()
    assert not hasattr(dialog, "timeout_spin")


def test_read_only_view_disables_save(qtbot, tmp_path):
    view = _released_view(tmp_path)
    read_only = ParameterView(
        values=view.values,
        live_config_path=view.live_config_path,
        release=view.release,
        snapshot_path=view.snapshot_path,
        editable=False,
    )
    dialog = ModelConfigDialog(
        product="Cable1", area="A", inference_type="anomalib", view=read_only, language="zh"
    )
    qtbot.addWidget(dialog)

    save = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.Save)
    assert save.isEnabled() is False


def test_release_mode_names_the_release_colour_component(qtbot, tmp_path):
    dialog = _dialog(qtbot, _released_view(tmp_path))

    assert "stats-5color" in dialog.color_model_edit.text()
    assert dialog.edited_changes() == {}
