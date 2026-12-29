"""Every pipeline state maps onto the five steps the engineer acts on."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pytest

from app.gui.retraining_flow_state import (
    BLOCKED,
    CURRENT,
    DONE,
    SKIPPED,
    TODO,
    derive_retraining_flow,
    latest_batch,
)
from core.services.deployment_liveness import (
    DeploymentLiveness,
    DeploymentLivenessReport,
    UnknownCause,
)
from core.services.inspection_release_models import ReleaseStatus
from core.services.retrain_release_candidate import CandidateOutcome, CandidateResult

T0 = datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc)


@dataclass
class _Job:
    state: str
    job_id: str = "Cable1_A_v0.0.3"
    batch_version: str = "Cable1_A_v0.0.3"
    created_at: datetime = T0
    ready_count: int = 18
    pending_count: int = 0
    progress: int = 0
    message: str = ""
    error: str = ""


@dataclass
class _Draft:
    batch_version: str = "Cable1_A_v0.0.4"
    created_at: datetime = T0 + timedelta(hours=1)


@dataclass
class _Release:
    display_version: str
    status: ReleaseStatus


def _statuses(view) -> list[str]:
    return [step.status for step in view.steps]


def _flow(job, *, liveness=None, candidate=None, language="zh"):
    return derive_retraining_flow(
        batch=job,
        is_draft=False,
        liveness=liveness,
        candidate=candidate,
        language=language,
        state_label="模型訓練",
    )


def test_no_batch_starts_at_picking_ng() -> None:
    view = derive_retraining_flow(batch=None, is_draft=False, liveness=None, candidate=None, language="zh")

    assert _statuses(view) == [CURRENT, TODO, TODO, TODO, TODO]
    assert view.focus_step == 1
    assert view.batch_label == ""
    assert [step.title for step in view.steps] == ["挑選 NG", "標註", "訓練與關卡", "驗收候選發版", "上線"]


def test_a_newer_draft_wins_over_the_last_submitted_job() -> None:
    job, draft = _Job("deployed"), _Draft()

    batch, is_draft = latest_batch([job], [draft])
    view = derive_retraining_flow(batch=batch, is_draft=is_draft, liveness=None, candidate=None, language="zh")

    assert batch is draft and is_draft
    assert view.batch_label == "Cable1_A_v0.0.4"
    assert _statuses(view)[0] == CURRENT
    assert latest_batch([job], [_Draft(created_at=T0 - timedelta(hours=1))]) == (job, False)
    assert latest_batch([], []) == (None, False)


def test_waiting_annotation_says_how_many_images_remain() -> None:
    view = _flow(_Job("waiting_annotation", ready_count=12, pending_count=7))

    assert _statuses(view)[:3] == [DONE, CURRENT, TODO]
    assert view.steps[0].summary == "已送出 19 張"
    assert "7 張" in view.steps[1].summary
    assert "自動接續" in view.steps[1].summary
    assert view.focus_step == 2


def test_data_shortage_blocks_labelling_with_the_reported_reason() -> None:
    view = _flow(_Job("waiting_feedback", message="Orange 樣本不足"))

    assert _statuses(view)[1] == BLOCKED
    assert "Orange 樣本不足" in view.steps[1].summary


@pytest.mark.parametrize("state", ["queued", "preparing_dataset", "training", "evaluating", "deploying"])
def test_running_states_sit_on_training(state: str) -> None:
    view = _flow(_Job(state, progress=62))

    assert _statuses(view) == [DONE, DONE, CURRENT, TODO, TODO]
    assert view.focus_step == 3


def test_running_summary_carries_the_progress() -> None:
    assert _flow(_Job("training", progress=62)).steps[2].summary == "模型訓練 · 62%"


@pytest.mark.parametrize("state", ["failed", "cancelled", "unresponsive", "invalid", "unknown"])
def test_stopped_states_block_training_with_the_error(state: str) -> None:
    view = _flow(_Job(state, error="Deployment quality gate failed: recall"))

    assert _statuses(view)[2] == BLOCKED
    assert "recall" in view.steps[2].summary


def test_deployed_and_live_completes_every_step() -> None:
    liveness = DeploymentLivenessReport(DeploymentLiveness.LIVE, release_display_version="inspection-v1.0.11")

    view = _flow(_Job("deployed"), liveness=liveness)

    assert _statuses(view) == [DONE] * 5
    assert "inspection-v1.0.11" in view.steps[4].summary
    assert view.focus_step == 5


def test_deployed_without_a_release_skips_acceptance() -> None:
    view = _flow(_Job("deployed"), liveness=DeploymentLivenessReport(DeploymentLiveness.NO_ACTIVE_RELEASE))

    assert _statuses(view)[3:] == [SKIPPED, DONE]


def test_unknown_liveness_blocks_acceptance_rather_than_claiming_live() -> None:
    liveness = DeploymentLivenessReport(DeploymentLiveness.UNKNOWN, unknown_cause=UnknownCause.MANIFEST_UNREADABLE)

    view = _flow(_Job("deployed"), liveness=liveness)

    assert _statuses(view)[3:] == [BLOCKED, TODO]


def _awaiting(status: ReleaseStatus | None, outcome=CandidateOutcome.CREATED, reason=""):
    release = _Release("inspection-v1.0.11", status) if status is not None else None
    return _flow(
        _Job("deployed"),
        liveness=DeploymentLivenessReport(DeploymentLiveness.AWAITING_RELEASE),
        candidate=CandidateResult(outcome, release=release, reason=reason),
    )


def test_awaiting_release_with_a_draft_candidate_asks_for_acceptance() -> None:
    view = _awaiting(ReleaseStatus.DRAFT)

    assert _statuses(view)[3:] == [CURRENT, TODO]
    assert "inspection-v1.0.11" in view.steps[3].summary
    assert view.focus_step == 4


def test_a_tested_candidate_moves_on_to_going_live() -> None:
    view = _awaiting(ReleaseStatus.TESTED, CandidateOutcome.EXISTING)

    assert _statuses(view)[3:] == [DONE, CURRENT]
    assert view.focus_step == 5


def test_blocked_or_unavailable_candidate_blocks_with_a_reason() -> None:
    assert _statuses(_awaiting(ReleaseStatus.BLOCKED, CandidateOutcome.EXISTING))[3] == BLOCKED

    view = _awaiting(None, CandidateOutcome.UNAVAILABLE, reason="站上找不到模型檔")
    assert _statuses(view)[3] == BLOCKED
    assert "站上找不到模型檔" in view.steps[3].summary


def test_english_wording_is_available() -> None:
    view = _flow(_Job("waiting_annotation", pending_count=3), language="en")

    assert view.steps[1].title == "Label"
    assert "3 images" in view.steps[1].summary


def test_a_recorded_deploy_names_its_version() -> None:
    job = _Job("deployed")
    job.deployed_version = "1.0.7"  # type: ignore[attr-defined]

    view = _flow(job, liveness=DeploymentLivenessReport(DeploymentLiveness.NO_ACTIVE_RELEASE))

    assert view.steps[2].summary == "已通過關卡並部署 yolo 1.0.7。"


def test_a_superseded_deploy_does_not_ask_for_acceptance() -> None:
    job = _Job("deployed")
    job.deployed_version = "1.0.6"  # type: ignore[attr-defined]

    view = derive_retraining_flow(
        batch=job, is_draft=False, liveness=None, candidate=None, language="zh", superseded=True
    )

    assert _statuses(view) == [DONE, DONE, DONE, SKIPPED, SKIPPED]
    assert "已被之後的部署取代" in view.steps[3].summary
    assert "1.0.6" in view.steps[3].summary


def test_draft_candidate_with_drift_says_so() -> None:
    view = _flow(
        _Job("deployed"),
        liveness=DeploymentLivenessReport(DeploymentLiveness.AWAITING_RELEASE),
        candidate=CandidateResult(
            CandidateOutcome.CREATED,
            release=_Release("inspection-v1.0.11", ReleaseStatus.DRAFT),
            rules_drift=("conf_thres",),
        ),
    )

    assert "規則和目前產線不同" in view.steps[3].summary
    assert "conf_thres" in view.steps[3].summary


@pytest.mark.parametrize("state", ["cancelled", "failed", "unresponsive"])
def test_a_job_that_stopped_with_labels_missing_waits_at_the_labels(state: str) -> None:
    """Saying 標註完成 there hides the only thing left to do."""
    view = _flow(_Job(state, ready_count=12, pending_count=5, message="補標已暫停"))

    assert _statuses(view) == [DONE, BLOCKED, TODO, TODO, TODO]
    assert "5" in view.steps[1].summary
    assert "補標已暫停" in view.steps[1].summary
    assert view.focus_step == 2
