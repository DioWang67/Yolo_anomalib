"""Dialog for editing common per-model settings without opening YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.gui import theme
from app.gui.dialog_geometry import configure_responsive_dialog
from app.gui.i18n import normalize_language
from core.services.model_config_editor import load_model_config
from core.services.model_parameter_service import ParameterView

#: Fields grouped so an edit to one sends the whole group, as the dialog always did.
_EDIT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset(
        {
            "position_check_enabled",
            "position_mode",
            "position_tolerance",
            "position_tolerance_unit",
            "position_alignment_enabled",
            "missing_slot_check_enabled",
        }
    ),
    frozenset(
        {
            "duplicate_filter_enabled",
            "duplicate_filter_mode",
            "duplicate_filter_iou_threshold",
            "duplicate_filter_center_distance_ratio_max",
            "duplicate_filter_area_similarity_min",
        }
    ),
)


class ModelConfigDialog(QDialog):
    """Edit common model config fields for one product/area/type."""

    def __init__(
        self,
        *,
        product: str,
        area: str,
        inference_type: str,
        config_path: Path | None = None,
        view: ParameterView | None = None,
        language: str = "en",
        parent=None,
    ) -> None:
        super().__init__(parent)
        if view is None:
            if config_path is None:
                raise ValueError("ModelConfigDialog needs a view or a config_path")
            view = ParameterView(
                values=load_model_config(config_path),
                live_config_path=config_path,
                release=None,
                snapshot_path=None,
                editable=True,
            )
        self.product = product
        self.area = area
        self.inference_type = inference_type
        self.view = view
        self.config_path = view.live_config_path
        self.language = normalize_language(language)
        self._config = dict(view.values)
        self.setWindowTitle(
            f"{self._l('Inspection Parameter Settings', '檢測參數設定')}｜"
            f"{product} / {area} / {inference_type}"
        )
        configure_responsive_dialog(
            self,
            preferred=(640, 720),
            minimum=(480, 420),
            parent=parent,
        )
        self._build_ui()
        self._load_values()
        self._apply_edit_mode()
        self._initial_changes = self.changes()

    def _l(self, en: str, zh: str) -> str:
        """Return local dialog text for the active language."""
        return zh if self.language == "zh" else en

    def changes(self) -> dict[str, Any]:
        """Return normalized values from the form."""
        return {
            "weights": self.weights_edit.text().strip(),
            "device": self.device_combo.currentText().strip(),
            "conf_thres": self.conf_spin.value(),
            "iou_thres": self.iou_spin.value(),
            "imgsz": [self.imgsz_w_spin.value(), self.imgsz_h_spin.value()],
            "output_dir": self.output_dir_edit.text().strip(),
            "enable_yolo": self.enable_yolo_chk.isChecked(),
            "enable_anomalib": self.enable_anomalib_chk.isChecked(),
            "enable_color_check": self.enable_color_chk.isChecked(),
            "color_model_path": self.color_model_edit.text().strip() or None,
            "color_checker_type": self.color_checker_combo.currentText().strip(),
            "color_score_threshold": self.color_score_spin.value(),
            "position_check_enabled": self.position_check_chk.isChecked(),
            "position_mode": str(self.position_mode_combo.currentData()),
            "position_tolerance": self.position_tolerance_spin.value(),
            "position_tolerance_unit": str(self.position_unit_combo.currentData()),
            "position_alignment_enabled": self.position_alignment_chk.isChecked(),
            "missing_slot_check_enabled": self.missing_slot_chk.isChecked(),
            "count_check_strict": self.count_check_strict_chk.isChecked(),
            "duplicate_filter_enabled": self.duplicate_filter_enabled_chk.isChecked(),
            "duplicate_filter_mode": self.duplicate_filter_mode_combo.currentData(),
            "duplicate_filter_iou_threshold": self.duplicate_filter_iou_spin.value(),
            "duplicate_filter_center_distance_ratio_max": (
                self.duplicate_filter_center_spin.value()
            ),
            "duplicate_filter_area_similarity_min": (
                self.duplicate_filter_area_spin.value()
            ),
            "fail_on_unexpected": self.fail_on_unexpected_chk.isChecked(),
            "save_original": self.save_original_chk.isChecked(),
            "save_processed": self.save_processed_chk.isChecked(),
            "save_annotated": self.save_annotated_chk.isChecked(),
            "save_crops": self.save_crops_chk.isChecked(),
            "save_fail_only": self.save_fail_only_chk.isChecked(),
            "expected_items": self.expected_items_edit.toPlainText(),
        }

    def edited_changes(self) -> dict[str, Any]:
        """Return only what the user changed since the dialog opened.

        Saving untouched values would write defaults into configs that never
        had them and, with an active release, create a candidate for nothing.
        A position or duplicate-filter edit sends its whole group, which is
        how those settings have always been written.
        """
        current = self.changes()
        edited = {
            key: value
            for key, value in current.items()
            if value != self._initial_changes.get(key)
        }
        for group in _EDIT_GROUPS:
            if group & edited.keys():
                edited.update({key: current[key] for key in group if key in current})
        return edited

    def _impact_text(self) -> str:
        release = self.view.release
        if not self.view.editable:
            return self._l(
                "This inspection type runs an active release; values are shown "
                "read-only here. Change them with the release tools.",
                "這個檢測類型有生效中的發版，這裡只能查看。參數請用發版工具修改。",
            )
        if release is not None:
            version = release.display_version
            return self._l(
                f"The line runs release {version}. Saving and output settings take "
                "effect when saved; other parameters create a release candidate that "
                "takes effect only after acceptance and activation. Model weights, "
                "color model, color checker and input size follow the release and "
                "cannot be changed here.",
                f"這個產品的產線目前使用發版 {version}。存檔開關與輸出資料夾存檔後立即生效；"
                "其他參數存檔後會建立候選發版，驗收並上線後才生效。模型權重、顏色模型、"
                "顏色檢查器與輸入尺寸跟著發版，這裡不能改。",
            )
        return self._l(
            "Production impact: saving directly updates the active inspection "
            "parameters. The next inspection will use the new values.",
            "正式檢測影響：儲存後會直接更新目前檢測參數，下一次檢測將使用新值。",
        )

    def _source_text(self) -> str:
        release = self.view.release
        if release is None:
            return f"{self._l('Settings source', '設定來源')}：{self.config_path}"
        return self._l(
            f"Settings source: release {release.display_version} "
            f"({release.release_id}) + station settings {self.config_path}",
            f"設定來源：發版 {release.display_version}（{release.release_id}）"
            f"＋站點設定 {self.config_path}",
        )

    def _apply_edit_mode(self) -> None:
        """Lock what this page may not change for the view it shows."""
        save_button = self._buttons.button(QDialogButtonBox.Save)
        if not self.view.editable:
            self._content.setEnabled(False)
            save_button.setEnabled(False)
            return
        if self.view.release is None:
            return
        for widget in (
            self.weights_edit,
            self._browse_weights_btn,
            self.color_model_edit,
            self._browse_color_btn,
            self.color_checker_combo,
            self.imgsz_w_spin,
            self.imgsz_h_spin,
        ):
            widget.setEnabled(False)
        save_button.setText(
            self._l(
                "Save (rule changes create a release candidate)",
                "儲存（規則參數會建立候選發版）",
            )
        )

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        content = QWidget()
        self._content = content
        content_layout = QVBoxLayout(content)

        scope_label = QLabel(
            self._l("Editing scope", "編輯範圍")
            + f"：{self.product} / {self.area} / {self.inference_type}"
        )
        scope_label.setStyleSheet(f"font-size:11pt;font-weight:600;color:{theme.TEXT};")
        content_layout.addWidget(scope_label)

        impact_label = QLabel(self._impact_text())
        impact_label.setWordWrap(True)
        impact_label.setStyleSheet(
            f"background:{theme.WARN.soft};color:{theme.WARN.on_soft};border:1px solid {theme.WARN.border};"
            "border-radius:6px;padding:10px;font-weight:600;"
        )
        content_layout.addWidget(impact_label)

        source_label = QLabel(self._source_text())
        source_label.setWordWrap(True)
        content_layout.addWidget(source_label)

        model_group = QGroupBox(self._l("Inference Model", "推論模型"))
        model_form = QFormLayout(model_group)
        self.weights_edit = QLineEdit()
        weights_row = QHBoxLayout()
        weights_row.addWidget(self.weights_edit)
        browse_weights_btn = QPushButton(self._l("Browse", "選擇"))
        browse_weights_btn.clicked.connect(self._browse_weights)
        weights_row.addWidget(browse_weights_btn)
        self._browse_weights_btn = browse_weights_btn
        model_form.addRow(self._l("Model weights", "模型權重"), weights_row)

        self.device_combo = QComboBox()
        self.device_combo.addItems(["cpu", "cuda:0"])
        self.device_combo.setEditable(True)
        model_form.addRow(self._l("Device", "運算裝置"), self.device_combo)

        self.conf_spin = self._ratio_spin()
        self.iou_spin = self._ratio_spin()
        model_form.addRow(
            self._l("Minimum confidence (conf)", "最低信心度（conf）"),
            self.conf_spin,
        )
        model_form.addRow(
            self._l("YOLO NMS IoU (same-class)", "YOLO NMS IoU（同類框）"),
            self.iou_spin,
        )

        imgsz_row = QHBoxLayout()
        self.imgsz_w_spin = self._size_spin()
        self.imgsz_h_spin = self._size_spin()
        imgsz_row.addWidget(self.imgsz_w_spin)
        imgsz_row.addWidget(QLabel("x"))
        imgsz_row.addWidget(self.imgsz_h_spin)
        model_form.addRow(self._l("Input size (imgsz)", "模型輸入尺寸（imgsz）"), imgsz_row)
        content_layout.addWidget(model_group)

        behavior_group = QGroupBox(
            self._l("Inspection Modules & Verdict Rules", "檢測模組與判定規則")
        )
        behavior_form = QFormLayout(behavior_group)
        self.enable_yolo_chk = QCheckBox(self._l("Enable YOLO", "啟用 YOLO"))
        self.enable_anomalib_chk = QCheckBox(self._l("Enable Anomalib", "啟用 Anomalib"))
        self.enable_color_chk = QCheckBox(self._l("Enable color check", "啟用顏色檢查"))
        behavior_form.addRow(self.enable_yolo_chk)
        behavior_form.addRow(self.enable_anomalib_chk)
        behavior_form.addRow(self.enable_color_chk)

        self.color_model_edit = QLineEdit()
        color_row = QHBoxLayout()
        color_row.addWidget(self.color_model_edit)
        browse_color_btn = QPushButton(self._l("Browse", "選擇"))
        browse_color_btn.clicked.connect(self._browse_color_model)
        color_row.addWidget(browse_color_btn)
        self._browse_color_btn = browse_color_btn
        behavior_form.addRow(self._l("Color model", "顏色模型"), color_row)

        self.color_checker_combo = QComboBox()
        self.color_checker_combo.addItems(["color_qc", "stats"])
        self.color_checker_combo.setEditable(True)
        behavior_form.addRow(
            self._l("Color checker", "顏色檢查器"), self.color_checker_combo
        )

        self.color_score_spin = self._ratio_spin()
        behavior_form.addRow(
            self._l("Color score threshold", "顏色分數閾值"),
            self.color_score_spin,
        )

        self.fail_on_unexpected_chk = QCheckBox(
            self._l(
                "Fail when unexpected classes appear",
                "出現非預期類別時判 FAIL",
            )
        )
        behavior_form.addRow(self.fail_on_unexpected_chk)

        self.count_check_strict_chk = QCheckBox(
            self._l(
                "Strict count check (extra parts also fail)",
                "數量檢查嚴格模式（多件也判 FAIL）",
            )
        )
        behavior_form.addRow(self.count_check_strict_chk)
        content_layout.addWidget(behavior_group)

        duplicate_group = QGroupBox(
            self._l("Cross-class Duplicate Handling", "跨類別重複框處理")
        )
        duplicate_form = QFormLayout(duplicate_group)
        self.duplicate_filter_enabled_chk = QCheckBox(
            self._l(
                "Enable conservative duplicate-box handling",
                "啟用保守型重複框處理",
            )
        )
        duplicate_form.addRow(self.duplicate_filter_enabled_chk)

        self.duplicate_filter_mode_combo = QComboBox()
        self.duplicate_filter_mode_combo.addItem(
            self._l("Observe only (no verdict change)", "僅觀察（不改判定）"),
            "report_only",
        )
        self.duplicate_filter_mode_combo.addItem(
            self._l("Suppress qualified duplicates", "消除符合條件的重複框"),
            "suppress",
        )
        duplicate_form.addRow(
            self._l("Mode", "模式"),
            self.duplicate_filter_mode_combo,
        )

        self.duplicate_filter_iou_spin = self._ratio_spin()
        self.duplicate_filter_center_spin = self._ratio_spin()
        self.duplicate_filter_area_spin = self._ratio_spin()
        duplicate_form.addRow(
            self._l("Cross-class overlap IoU", "跨類別重疊 IoU"),
            self.duplicate_filter_iou_spin,
        )
        duplicate_form.addRow(
            self._l("Maximum center-distance ratio", "中心距離比例上限"),
            self.duplicate_filter_center_spin,
        )
        duplicate_form.addRow(
            self._l("Minimum area similarity", "面積相似度下限"),
            self.duplicate_filter_area_spin,
        )
        duplicate_note = QLabel(
            self._l(
                "Suppression requires different YOLO classes, the same verified "
                "color, both color checks passing, and position check disabled.",
                "只有「YOLO 原類別不同、顏色複核相同、兩者顏色皆通過，且位置檢測停用」"
                "時才會消除；原始框仍會寫入檢測紀錄。",
            )
        )
        duplicate_note.setWordWrap(True)
        duplicate_form.addRow(duplicate_note)
        content_layout.addWidget(duplicate_group)

        position_group = QGroupBox(
            self._l("Position & Missing-Part Decisions", "位置與缺件判定")
        )
        position_form = QFormLayout(position_group)
        self.position_check_chk = QCheckBox(self._l("Enable position check", "啟用位置檢測"))
        position_form.addRow(self.position_check_chk)

        self.position_mode_combo = QComboBox()
        self.position_mode_combo.addItem(
            self._l("Center offset", "中心點偏差"), "center"
        )
        self.position_mode_combo.addItem(
            self._l("Allowed region", "允許區域"), "region"
        )
        self.position_mode_combo.addItem(
            self._l("Box overlap (IoU)", "邊界框重疊率（IoU）"), "iou"
        )
        position_form.addRow(self._l("Decision mode", "判定模式"), self.position_mode_combo)

        tolerance_row = QHBoxLayout()
        self.position_tolerance_spin = QDoubleSpinBox()
        self.position_tolerance_spin.setRange(0.0, 10000.0)
        self.position_tolerance_spin.setSingleStep(0.1)
        self.position_tolerance_spin.setDecimals(3)
        tolerance_row.addWidget(self.position_tolerance_spin)
        self.position_unit_combo = QComboBox()
        self.position_unit_combo.addItem(self._l("Percent", "百分比"), "percent")
        self.position_unit_combo.addItem(self._l("Pixels", "像素"), "pixel")
        tolerance_row.addWidget(self.position_unit_combo)
        position_form.addRow(self._l("Tolerance", "容許偏差"), tolerance_row)

        self.position_alignment_chk = QCheckBox(
            self._l(
                "Enable fixture shift auto-correction",
                "啟用治具偏移自動校正",
            )
        )
        self.missing_slot_chk = QCheckBox(self._l("Enable missing-slot check", "啟用缺槽補判"))
        position_form.addRow(self.position_alignment_chk)
        position_form.addRow(self.missing_slot_chk)
        content_layout.addWidget(position_group)

        output_group = QGroupBox(
            self._l("Results & Evidence Retention", "結果與證據保存")
        )
        output_form = QFormLayout(output_group)
        self.output_dir_edit = QLineEdit()
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_dir_edit)
        browse_output_btn = QPushButton(self._l("Browse", "選擇"))
        browse_output_btn.clicked.connect(self._browse_output_dir)
        output_row.addWidget(browse_output_btn)
        output_form.addRow(self._l("Output folder", "輸出資料夾"), output_row)

        self.save_original_chk = QCheckBox(self._l("Save original image", "儲存原圖"))
        self.save_processed_chk = QCheckBox(
            self._l("Save processed image", "儲存處理後影像")
        )
        self.save_annotated_chk = QCheckBox(self._l("Save annotated image", "儲存標註圖"))
        self.save_crops_chk = QCheckBox(self._l("Save crop images", "儲存裁切圖"))
        self.save_fail_only_chk = QCheckBox(self._l("Save FAIL only", "只存 FAIL"))
        for checkbox in (
            self.save_original_chk,
            self.save_processed_chk,
            self.save_annotated_chk,
            self.save_crops_chk,
            self.save_fail_only_chk,
        ):
            output_form.addRow(checkbox)
        content_layout.addWidget(output_group)

        items_group = QGroupBox(self._l("Expected Components", "應檢元件清單"))
        items_layout = QVBoxLayout(items_group)
        self.expected_items_edit = QPlainTextEdit()
        self.expected_items_edit.setPlaceholderText(
            self._l("One class per line, for example J5-1", "每行一個類別，例如 J5-1")
        )
        self.expected_items_edit.setMinimumHeight(80)
        items_layout.addWidget(self.expected_items_edit)
        content_layout.addWidget(items_group)

        content_layout.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self._buttons = buttons
        buttons.button(QDialogButtonBox.Save).setText(
            self._l(
                "Apply to Active Inspection",
                "套用至目前正式檢測",
            )
        )
        buttons.button(QDialogButtonBox.Cancel).setText(self._l("Cancel", "取消"))
        buttons.accepted.connect(self._confirm_active_update)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _confirm_active_update(self) -> None:
        """Require explicit confirmation before changing production parameters."""
        if self.view.release is not None:
            message = self._l(
                "Rule parameters do not change the line directly: a release "
                "candidate is created and takes effect only after acceptance and "
                "activation. Saving and output settings take effect at once. Continue?",
                "規則參數不會直接改產線：會建立候選發版，驗收並上線後才生效。"
                "存檔開關與輸出資料夾會立即生效。是否繼續？",
            )
        else:
            message = self._l(
                "This changes the active inspection parameters directly. The next "
                "inspection will use the new values. A backup will be created, but "
                "this action does not run combination acceptance. Continue?",
                "此操作會直接修改目前正式檢測參數，下一次檢測將使用新值。"
                "系統會建立備份，但不會自動執行組合驗收。是否繼續？",
            )
        answer = QMessageBox.warning(
            self,
            self._l(
                "Confirm Active Inspection Update",
                "確認更新正式檢測參數",
            ),
            message,
            QMessageBox.Save | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        if answer == QMessageBox.Save:
            self.accept()

    def _load_values(self) -> None:
        cfg = self._config
        self.weights_edit.setText(str(cfg.get("weights", "")))
        self.device_combo.setCurrentText(str(cfg.get("device", "cpu")))
        self.conf_spin.setValue(float(cfg.get("conf_thres", 0.25) or 0.25))
        self.iou_spin.setValue(float(cfg.get("iou_thres", 0.45) or 0.45))
        imgsz = cfg.get("imgsz") or [640, 640]
        if isinstance(imgsz, (list, tuple)) and len(imgsz) == 2:
            self.imgsz_w_spin.setValue(int(imgsz[0]))
            self.imgsz_h_spin.setValue(int(imgsz[1]))
        self.output_dir_edit.setText(str(cfg.get("output_dir", "Result")))
        self.enable_yolo_chk.setChecked(bool(cfg.get("enable_yolo", True)))
        self.enable_anomalib_chk.setChecked(bool(cfg.get("enable_anomalib", False)))
        self.enable_color_chk.setChecked(bool(cfg.get("enable_color_check", False)))
        self.color_model_edit.setText(self._color_model_text(cfg))
        # Show the start (which component) rather than the end of a long path.
        self.color_model_edit.setCursorPosition(0)
        self.color_model_edit.setToolTip(self.color_model_edit.text())
        self.color_checker_combo.setCurrentText(
            str(cfg.get("color_checker_type", "color_qc") or "color_qc")
        )
        self.color_score_spin.setValue(float(cfg.get("color_score_threshold", 0.0) or 0.0))

        position_cfg = self._position_area_config()
        self.position_check_chk.setChecked(bool(position_cfg.get("enabled", False)))
        position_mode = str(position_cfg.get("mode", "center") or "center")
        position_mode_index = self.position_mode_combo.findData(position_mode)
        self.position_mode_combo.setCurrentIndex(max(0, position_mode_index))
        self.position_tolerance_spin.setValue(float(position_cfg.get("tolerance", 0.0) or 0.0))
        position_unit = str(
            position_cfg.get("tolerance_unit", "percent") or "percent"
        )
        position_unit_index = self.position_unit_combo.findData(position_unit)
        self.position_unit_combo.setCurrentIndex(max(0, position_unit_index))
        alignment_cfg = position_cfg.get("alignment", {})
        self.position_alignment_chk.setChecked(
            bool(alignment_cfg.get("enabled", True)) if isinstance(alignment_cfg, dict) else True
        )
        missing_slot_cfg = position_cfg.get("missing_slot_check", {})
        self.missing_slot_chk.setChecked(
            bool(missing_slot_cfg.get("enabled", False))
            if isinstance(missing_slot_cfg, dict)
            else False
        )
        steps_cfg = cfg.get("steps", {})
        count_cfg = steps_cfg.get("count_check", {}) if isinstance(steps_cfg, dict) else {}
        self.count_check_strict_chk.setChecked(
            bool(count_cfg.get("strict", False)) if isinstance(count_cfg, dict) else False
        )
        duplicate_cfg = (
            steps_cfg.get("cross_class_duplicate_filter", {})
            if isinstance(steps_cfg, dict)
            else {}
        )
        if not isinstance(duplicate_cfg, dict):
            duplicate_cfg = {}
        self.duplicate_filter_enabled_chk.setChecked(
            bool(duplicate_cfg.get("enabled", False))
        )
        duplicate_mode = str(duplicate_cfg.get("mode", "report_only"))
        mode_index = self.duplicate_filter_mode_combo.findData(duplicate_mode)
        self.duplicate_filter_mode_combo.setCurrentIndex(max(0, mode_index))
        self.duplicate_filter_iou_spin.setValue(
            float(duplicate_cfg.get("iou_threshold", 0.90))
        )
        self.duplicate_filter_center_spin.setValue(
            float(duplicate_cfg.get("center_distance_ratio_max", 0.10))
        )
        self.duplicate_filter_area_spin.setValue(
            float(duplicate_cfg.get("area_similarity_min", 0.80))
        )
        self.fail_on_unexpected_chk.setChecked(bool(cfg.get("fail_on_unexpected", True)))
        self.save_original_chk.setChecked(bool(cfg.get("save_original", True)))
        self.save_processed_chk.setChecked(bool(cfg.get("save_processed", True)))
        self.save_annotated_chk.setChecked(bool(cfg.get("save_annotated", True)))
        self.save_crops_chk.setChecked(bool(cfg.get("save_crops", True)))
        self.save_fail_only_chk.setChecked(bool(cfg.get("save_fail_only", False)))

        expected = cfg.get("expected_items", {})
        values: list[str] = []
        if isinstance(expected, dict):
            product_map = expected.get(self.product, {})
            if isinstance(product_map, dict):
                area_values = product_map.get(self.area, [])
                if isinstance(area_values, list):
                    values = [str(item) for item in area_values]
        self.expected_items_edit.setPlainText("\n".join(values))

    def _color_model_text(self, cfg: dict[str, Any]) -> str:
        """The colour model the line uses: a release's colour component overrides the snapshot's path."""
        release = self.view.release
        component = release.component_for_role("color_check") if release is not None else None
        if component is None:
            return str(cfg.get("color_model_path", "") or "")
        override = release.color_model_override()
        location = f"：{override}" if override is not None else ""
        return self._l(
            f"Release colour component {component.version}{location}",
            f"發版顏色元件 {component.version}{location}",
        )

    def _position_area_config(self) -> dict[str, Any]:
        position_cfg = self._config.get("position_config", {})
        if not isinstance(position_cfg, dict):
            return {}
        product_cfg = position_cfg.get(self.product, {})
        if not isinstance(product_cfg, dict):
            return {}
        area_cfg = product_cfg.get(self.area, {})
        return area_cfg if isinstance(area_cfg, dict) else {}

    def _browse_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._l("Choose weights file", "選擇權重檔"),
            str(self.config_path.parent),
            "Model files (*.pt *.onnx *.ckpt);;All files (*)",
        )
        if path:
            self.weights_edit.setText(path)

    def _browse_color_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            self._l("Choose color model", "選擇顏色模型"),
            str(self.config_path.parent),
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.color_model_edit.setText(path)

    def _browse_output_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            self._l("Choose output folder", "選擇輸出資料夾"),
            self.output_dir_edit.text() or str(self.config_path.parent),
        )
        if path:
            self.output_dir_edit.setText(path)

    @staticmethod
    def _ratio_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.01)
        spin.setDecimals(3)
        return spin

    @staticmethod
    def _size_spin() -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(1, 8192)
        spin.setSingleStep(32)
        return spin
