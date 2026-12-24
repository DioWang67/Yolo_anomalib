"""The 模型補訓 page against a real release store and fake job records."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("PyQt5", reason="PyQt5 is required for GUI tests")
pytest.importorskip("pytestqt", reason="pytest-qt is required for GUI tests")
pytestmark = pytest.mark.gui

from PyQt5.QtTest import QSignalSpy  # noqa: E402

from app.gui.retraining_flow_page import RetrainingFlowPage, RetrainingFlowSources  # noqa: E402
from app.gui.retraining_flow_state import BLOCKED, CURRENT, DONE  # noqa: E402
from core.services.deployment_liveness import (  # noqa: E402
    DeploymentLiveness,
    DeploymentLivenessReport,
    ModelIdentity,
)
from core.services.inspection_release_builder import build_draft_release  # noqa: E402
from core.services.inspection_release_models import (  # noqa: E402
    ActivationMode,
    ComponentBinding,
    ReleaseStatus,
)
from core.services.inspection_release_store import InspectionReleaseStore  # noqa: E402
from core.services.model_version_registry import ModelVersionRecord  # noqa: E402
from core.services.retrain_release_candidate import ensure_retrain_candidate  # noqa: E402

NOW = datetime(2026, 11, 30, 2, 0, tzinfo=timezone.utc)


@dataclass
class _Job:
    state: str
    product: str = "Cable1"
    area: str = "A"
    job_id: str = "Cable1_A_v0.0.3"
    batch_version: str = "Cable1_A_v0.0.3"
    created_at: datetime = NOW
    updated_at: datetime = NOW
    progress: int = 100
    ready_count: int = 19
    pending_count: int = 0
    message: str = ""
    error: str = ""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model(root: Path, version: str) -> ModelVersionRecord:
    weight = root / f"Cable1_A_v{version}.onnx"
    weight.write_bytes(f"weights-{version}".encode())
    config = root / f"Cable1_A_v{version}.onnx.config.yaml"
    config.write_text(f"weights: {weight.as_posix()}\n", encoding="utf-8")
    return ModelVersionRecord(
        product="Cable1",
        area="A",
        model_type="yolo",
        version=version,
        weight_path=weight,
        is_current=False,
        trained_at=NOW,
        deployed_at=NOW,
        activated_at=None,
        training_time_inferred=False,
        weight_sha256=_sha(weight),
        config_snapshot_path=config,
        file_size=weight.stat().st_size,
    )


class _Registry:
    def __init__(self, records):
        self.records = records

    def list_versions(self, *, product, area, model_type):
        return list(self.records)


class _Station:
    """A release store with v1.0.10 (yolo 1.0.6 + colour) live, and yolo 1.0.7 deployed."""

    def __init__(self, root: Path) -> None:
        models = root / "models"
        models.mkdir()
        self.store = InspectionReleaseStore(root / "station_data" / ".inspection_releases")
        colour = root / "colour.json"
        colour.write_text("{}", encoding="utf-8")
        self.colour = ComponentBinding(
            component_id="stats-color",
            kind="stats_color",
            role="color_check",
            version="stats-5color",
            config_path=str(colour.resolve()),
            config_sha256=_sha(colour),
        )
        self.old = _model(models, "1.0.6")
        self.new = _model(models, "1.0.7")
        active = build_draft_release(self.old, display_version="inspection-v1.0.10", operator="eng", reason="base")
        self.active = self.store.commit(replace(active, components=(*active.components, self.colour)))
        self.store.activate(
            self.active, mode=ActivationMode.RISK_ACCEPTED, operator="eng", reason="base", expected_release_id=None
        )
        self.jobs: list[_Job] = []
        self.liveness = DeploymentLivenessReport(DeploymentLiveness.NO_ACTIVE_RELEASE)
        self.manifest: dict | None = None
        self.authorized = True
        self.running = False
        self.candidate_calls = 0
        #: What the line runs, for the candidate's rules comparison (None: not compared).
        self.production_rules: dict | None = None

    def awaiting(self) -> None:
        self.jobs = [_Job("deployed")]
        self.liveness = DeploymentLivenessReport(
            DeploymentLiveness.AWAITING_RELEASE,
            deployed=ModelIdentity("1.0.7", self.new.weight_sha256),
            pinned=ModelIdentity("1.0.6", self.old.weight_sha256),
            release_display_version="inspection-v1.0.10",
        )

    def ensure(self, product, area, sha, label):
        self.candidate_calls += 1
        return ensure_retrain_candidate(
            store=self.store,
            registry=_Registry([self.old, self.new]),
            product=product,
            area=area,
            deployed_weight_sha256=sha,
            batch_label=label,
            production_rules=self.production_rules,
        )

    def sources(self) -> RetrainingFlowSources:
        return RetrainingFlowSources(
            load_jobs=lambda: self.jobs,
            list_drafts=lambda product, area: [],
            read_liveness=lambda product, area: self.liveness,
            read_manifest=lambda product, area: self.manifest,
            ensure_candidate=self.ensure,
            release_store=self.store,
            is_inspection_running=lambda: self.running,
            is_authorized=lambda: self.authorized,
        )


@pytest.fixture
def station(tmp_path: Path) -> _Station:
    return _Station(tmp_path)


@pytest.fixture
def page(qtbot, station):
    widget = RetrainingFlowPage(station.sources(), language="zh")
    qtbot.addWidget(widget)
    widget.resize(1500, 800)
    return widget


def _statuses(page) -> list[str]:
    return [step.status for step in page.view.steps]


def test_without_sources_the_page_starts_at_step_one(qtbot) -> None:
    widget = RetrainingFlowPage(None, language="zh")
    qtbot.addWidget(widget)

    widget.set_scope("Cable1", "A")

    assert _statuses(widget)[0] == CURRENT
    assert widget.batch_label.text() == "尚無補訓批次"
    assert widget.panels.currentIndex() == 0


def test_header_names_the_release_the_line_runs(page, station) -> None:
    page.set_scope("Cable1", "A")

    assert page.line_label.text() == "產線使用中：yolo 1.0.6 · inspection-v1.0.10"
    assert page.line_badge.text() == "風險接受"


def test_waiting_annotation_focuses_labelling_and_offers_the_tools(page, station) -> None:
    station.jobs = [_Job("waiting_annotation", pending_count=7, progress=10)]
    review = QSignalSpy(page.review_requested)
    progress = QSignalSpy(page.progress_requested)

    page.set_scope("Cable1", "A")
    page.review_button_2.click()
    page.progress_button_2.click()

    assert page.panels.currentIndex() == 1
    assert "7 張" in page.summary_2.text()
    assert len(review) == 1 and len(progress) == 1
    assert page.batch_label.text() == "補訓批次 Cable1_A_v0.0.3"


def test_failed_training_blocks_step_three_with_the_reported_error(page, station) -> None:
    station.jobs = [_Job("failed", error="Deployment quality gate failed: recall 0.86")]

    page.set_scope("Cable1", "A")

    assert _statuses(page)[2] == BLOCKED
    assert page.panels.currentIndex() == 2
    assert "recall 0.86" in page.summary_3.text()
    assert page.gate_table.isHidden()


def test_awaiting_release_creates_one_draft_and_shows_what_changes(page, station) -> None:
    station.awaiting()
    quick = QSignalSpy(page.quick_acceptance_requested)

    page.set_scope("Cable1", "A")
    page.refresh()

    assert station.candidate_calls == 1, "the candidate is cached, not rebuilt per refresh"
    assert len(station.store.list_releases(product="Cable1", area="A")) == 2
    assert _statuses(page)[3] == CURRENT
    assert page.panels.currentIndex() == 3
    assert "inspection-v1.0.11" in page.candidate_title.text()
    assert "1.0.7" in page.awaiting_banner.text() and "1.0.6" in page.awaiting_banner.text()
    rows = {
        page.component_table.item(row, 0).text(): page.component_table.item(row, 2).text()
        for row in range(page.component_table.rowCount())
    }
    assert rows["顏色檢查"] == "相同"
    assert rows["YOLO 模型"].startswith("1.0.7")
    assert not page.quick_acceptance_button.isHidden()

    page.quick_acceptance_button.click()

    assert len(quick) == 1
    assert quick[0][0].display_version == "inspection-v1.0.11"


def test_no_candidate_is_written_outside_an_engineering_session(page, station) -> None:
    station.awaiting()
    station.authorized = False

    page.set_scope("Cable1", "A")

    assert station.candidate_calls == 0
    assert len(station.store.list_releases(product="Cable1", area="A")) == 1
    assert _statuses(page)[3] == BLOCKED


def test_draft_candidate_can_go_live_only_as_trial_or_risk(page, station) -> None:
    station.awaiting()
    page.set_scope("Cable1", "A")
    page.step_buttons[4].click()

    assert page.panels.currentIndex() == 4
    assert not page.mode_buttons[ActivationMode.FULL].isEnabled()
    assert "不可選：還沒驗收（草稿）" in page.mode_notes[ActivationMode.FULL].text()
    assert page.mode_buttons[ActivationMode.LIMITED_TRIAL].isChecked()


def test_going_live_switches_the_line_and_reports_it(page, station) -> None:
    station.awaiting()
    page.set_scope("Cable1", "A")
    activated = QSignalSpy(page.release_activated)
    page.operator_edit.setText("A1234")
    page.reason_edit.setPlainText("補訓修正 Orange 誤判，試跑一個班")

    page.go_live_button.click()

    pointer = station.store.active_pointer(station.active.scope)
    candidate = page.candidate
    assert pointer["display_version"] == "inspection-v1.0.11"
    assert pointer["mode"] == ActivationMode.LIMITED_TRIAL.value
    assert len(activated) == 1
    assert "已上線" in page.live_feedback.text()
    assert candidate is not None


@pytest.mark.parametrize(
    ("setup", "message"),
    (
        (lambda station, page: setattr(station, "running", True), "停止"),
        (lambda station, page: page.operator_edit.clear(), "操作人"),
        (lambda station, page: setattr(station, "authorized", False), "工程權限"),
    ),
)
def test_go_live_refuses_without_its_preconditions(page, station, setup, message) -> None:
    station.awaiting()
    page.set_scope("Cable1", "A")
    page.operator_edit.setText("A1234")
    page.reason_edit.setPlainText("trial")
    setup(station, page)

    page.go_live_button.click()

    assert station.store.active_pointer(station.active.scope)["display_version"] == "inspection-v1.0.10"
    assert message in page.live_feedback.text()


def test_a_tested_candidate_moves_the_focus_to_going_live(page, station) -> None:
    station.awaiting()
    page.set_scope("Cable1", "A")
    draft = page.candidate.release
    tested = replace(draft, status=ReleaseStatus.TESTED)
    station.store.load = lambda scope, release_id, _orig=station.store.load: (
        tested if release_id == draft.release_id else _orig(scope, release_id)
    )

    page.refresh()

    assert _statuses(page)[3:] == [DONE, CURRENT]
    assert page.panels.currentIndex() == 4
    assert not page.to_go_live_button.isHidden()


def test_deployed_gates_are_listed_from_the_manifest(page, station) -> None:
    station.awaiting()
    station.manifest = {
        "evaluation_gate_passed": True,
        "evaluation_metrics": {"recall": 0.95},
        "model_acceptance_gate_passed": True,
        "model_acceptance_metrics": {"fn": 0, "fp": 9},
        "model_acceptance_baseline_metrics": {"fn": 0, "fp": 12},
    }

    page.set_scope("Cable1", "A")
    page.step_buttons[2].click()

    assert not page.gate_table.isHidden()
    cells = {
        page.gate_table.item(row, 0).text(): [page.gate_table.item(row, col).text() for col in (2, 3, 4)]
        for row in range(page.gate_table.rowCount())
    }
    assert cells["評估指標"] == ["—", "R 0.950", "✓ 通過"]
    assert cells["驗收集"] == ["FN 0 · FP 12", "FN 0 · FP 9", "✓ 通過"]
    assert cells["位置檢查"][2] == "未記錄"


def test_rail_lists_recent_batches_for_the_scope_only(page, station) -> None:
    station.jobs = [_Job("deployed"), _Job("failed", job_id="x", batch_version="Cable1_A_v0.0.2"), _Job("deployed", area="B")]

    page.set_scope("Cable1", "A")

    texts = [
        page._rail_rows.itemAt(index).widget().text() for index in range(page._rail_rows.count())
    ]
    assert len(texts) == 2
    assert "Cable1_A_v0.0.2" in texts[1] and "失敗" in texts[1]


def test_language_switch_relabels_the_steps(page, station) -> None:
    page.set_scope("Cable1", "A")

    page.set_language("en")

    assert "Pick NG" in page.step_buttons[0].text()
    assert page.go_live_button.text() == "Go live"


@pytest.mark.parametrize("language", ("zh", "en"))
def test_every_button_on_the_page_has_a_label(qtbot, language: str) -> None:
    # Step 1's main button (開啟資料複核) shipped with no text: a blank blue box
    # on the station from the 11-30 redesign until 2.1.2.
    from PyQt5.QtWidgets import QPushButton

    widget = RetrainingFlowPage(None, language="zh")
    qtbot.addWidget(widget)
    widget.set_language(language)

    unlabelled = [
        button.objectName() or repr(button)
        for button in widget.findChildren(QPushButton)
        if not button.text().strip() and button.icon().isNull()
    ]
    assert unlabelled == []
    assert widget.review_button_1.text() == ("開啟資料複核" if language == "zh" else "Open data review")


@pytest.mark.parametrize(
    ("warning", "expected"),
    (
        ("Release is a draft and has not completed validation.", "還沒驗收（草稿）"),
        ("Validation false negatives: 2.", "驗收有漏檢：2"),
        ("Validation inference errors: None.", "驗收有推論錯誤：None"),
        ("Something new.", "Something new."),
    ),
)
def test_policy_warnings_are_shown_in_the_gui_language(warning: str, expected: str) -> None:
    from app.gui.retraining_flow_page import localize_policy_warning

    assert localize_policy_warning(warning, "zh") == expected


def test_component_table_names_components_for_people(page, station) -> None:
    station.awaiting()
    page.set_scope("Cable1", "A")

    names = [page.component_table.item(row, 0).text() for row in range(page.component_table.rowCount())]

    assert names == ["YOLO 模型", "顏色檢查"]
    assert page.summary_4.isHidden()


def test_an_earlier_deploy_that_is_not_live_stays_visible_under_a_new_batch(page, station) -> None:
    station.awaiting()
    station.jobs = [_Job("training", progress=40, job_id="v4", batch_version="Cable1_A_v0.0.4"), *station.jobs]

    page.set_scope("Cable1", "A")

    assert not page.earlier_deploy_label.isHidden()
    assert "1.0.7" in page.earlier_deploy_label.text() and "1.0.6" in page.earlier_deploy_label.text()
    assert station.candidate_calls == 0, "the newer batch's page does not build the older deploy's draft"


def test_no_earlier_deploy_warning_when_the_steps_show_that_deploy(page, station) -> None:
    station.awaiting()

    page.set_scope("Cable1", "A")

    assert page.earlier_deploy_label.isHidden()


def test_a_batch_whose_deploy_was_replaced_builds_no_candidate(page, station) -> None:
    station.awaiting()
    job = station.jobs[0]
    job.deployed_version = "1.0.5"  # type: ignore[attr-defined]
    job.deployed_weight_sha256 = "9" * 64  # type: ignore[attr-defined]

    page.set_scope("Cable1", "A")

    assert station.candidate_calls == 0
    assert [step.status for step in page.view.steps][3:] == ["skipped", "skipped"]
    assert "已被之後的部署取代" in page.summary_4.text()
    # The deploy that is on the station still is not live, and still says so.
    assert not page.earlier_deploy_label.isHidden()


def test_a_batch_that_owns_the_station_weights_proceeds_to_acceptance(page, station) -> None:
    station.awaiting()
    job = station.jobs[0]
    job.deployed_version = "1.0.7"  # type: ignore[attr-defined]
    job.deployed_weight_sha256 = station.new.weight_sha256  # type: ignore[attr-defined]

    page.set_scope("Cable1", "A")

    assert station.candidate_calls == 1
    assert page.view.steps[3].status == "current"
    assert page.summary_3.text() == "已通過關卡並部署 yolo 1.0.7。"



# --- 2.5.0: going live asks first when the candidate changes the line's rules

def test_activation_asks_before_putting_drifted_rules_on_the_line(page, station, monkeypatch) -> None:
    from PyQt5.QtWidgets import QMessageBox

    station.production_rules = {"conf_thres": 0.45}
    station.awaiting()
    page.set_scope("Cable1", "A")
    asked: list[str] = []

    def answer_no(_parent, _title, text, *_args, **_kwargs):
        asked.append(text)
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "question", answer_no)
    page.operator_edit.setText("A1234")
    page.reason_edit.setPlainText("補訓試跑")

    page.go_live_button.click()

    assert asked and "conf_thres" in asked[0]
    assert station.store.active_pointer(station.active.scope)["display_version"] == "inspection-v1.0.10"
    assert "規則和目前產線不同" in page.step_buttons[3].toolTip()


def test_unreadable_rules_make_the_candidate_unavailable(tmp_path) -> None:
    from _release_helpers import activate_cable1_release, write_yaml

    from core.services.retrain_release_candidate import CandidateOutcome

    station_data = tmp_path / "station_data"
    snapshot = activate_cable1_release(tmp_path, station_data, {"conf_thres": 0.4})
    write_yaml(snapshot, {"conf_thres": 0.9})
    (tmp_path / "models").mkdir()
    sources = RetrainingFlowSources.for_station(
        training_data=tmp_path / "training",
        models_root=tmp_path / "models",
        station_data=station_data,
        is_inspection_running=lambda: False,
        is_authorized=lambda: True,
    )

    result = sources.ensure_candidate("Cable1", "A", "ab" * 32, "")

    assert result.outcome is CandidateOutcome.UNAVAILABLE
    assert result.reason.startswith("無法讀取目前產線規則")


def test_drift_survives_a_refresh(page, station) -> None:
    station.production_rules = {"conf_thres": 0.45}
    station.awaiting()
    page.set_scope("Cable1", "A")

    page.refresh(force=True)

    assert page.candidate.rules_drift == ("conf_thres",)
    assert "規則和目前產線不同" in page.step_buttons[3].toolTip()


def test_going_live_rechecks_the_rules_the_line_runs_now(qtbot, station, monkeypatch) -> None:
    from dataclasses import replace as dc_replace

    from PyQt5.QtWidgets import QMessageBox

    from core.services.retrain_release_candidate import candidate_rules_drift

    station.awaiting()
    sources = dc_replace(
        station.sources(),
        recheck_rules_drift=lambda product, area, release: candidate_rules_drift(
            release, station.production_rules, product=product, area=area
        ),
    )
    widget = RetrainingFlowPage(sources, language="zh")
    qtbot.addWidget(widget)
    widget.set_scope("Cable1", "A")
    assert widget.candidate.rules_drift == ()
    station.production_rules = {"conf_thres": 0.45}  # the line changed after the page read it
    asked: list[str] = []

    def answer_no(_parent, _title, text, *_args, **_kwargs):
        asked.append(text)
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "question", answer_no)
    widget.operator_edit.setText("A1234")
    widget.reason_edit.setPlainText("補訓試跑")

    widget.go_live_button.click()

    assert asked and "conf_thres" in asked[0]
    assert station.store.active_pointer(station.active.scope)["display_version"] == "inspection-v1.0.10"


def test_going_live_is_refused_when_the_line_rules_cannot_be_read(qtbot, station) -> None:
    from dataclasses import replace as dc_replace

    from core.services.inspection_release_models import InspectionReleaseError

    def unreadable(_product, _area, _release):
        raise InspectionReleaseError("snapshot checksum mismatch")

    station.awaiting()
    widget = RetrainingFlowPage(dc_replace(station.sources(), recheck_rules_drift=unreadable), language="zh")
    qtbot.addWidget(widget)
    widget.set_scope("Cable1", "A")
    widget.operator_edit.setText("A1234")
    widget.reason_edit.setPlainText("補訓試跑")

    widget.go_live_button.click()

    assert station.store.active_pointer(station.active.scope)["display_version"] == "inspection-v1.0.10"
    assert "無法讀取目前產線規則" in widget.live_feedback.text()
