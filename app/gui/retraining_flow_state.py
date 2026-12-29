"""Where a retraining batch stands, as five steps an engineer can act on.

Pure: the page feeds in the newest batch for a scope (a draft workspace or a
submitted job), the deployment liveness and the auto candidate, and gets back
one status and one sentence per step. Keeping it off Qt lets every state of
the training pipeline be tested as data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from app.gui.i18n import normalize_language
from core.services.deployment_liveness import (
    DeploymentLiveness,
    DeploymentLivenessReport,
)
from core.services.inspection_release_models import ReleaseStatus
from core.services.retrain_release_candidate import CandidateOutcome, CandidateResult

DONE = "done"
CURRENT = "current"
BLOCKED = "blocked"
TODO = "todo"
SKIPPED = "skipped"

STEP_COUNT = 5

_RUNNING_STATES = frozenset(
    {"queued", "preparing_dataset", "training", "evaluating", "deploying", "cancelling"}
)
_STOPPED_STATES = frozenset({"failed", "cancelled", "unresponsive", "invalid", "unknown"})

_TEXT: dict[str, dict[str, str]] = {
    "zh": {
        "title_1": "挑選 NG",
        "title_2": "標註",
        "title_3": "訓練與關卡",
        "title_4": "驗收候選發版",
        "title_5": "上線",
        "no_batch": "還沒有補訓批次：開啟資料複核，挑出模型判錯的影像。",
        "draft": "批次編輯中：複核完成後送出訓練。",
        "submitted": "已送出 {count} 張",
        "todo_2": "需要補框的影像會在這裡列出。",
        "todo_3": "送出後由訓練程式在背景訓練。",
        "todo_4": "部署後系統自動建立候選發版。",
        "todo_5": "驗收後選擇上線方式。",
        "waiting_annotation": "還有 {count} 張需要補框，標完會自動接續訓練。",
        "annotation_done": "標註完成",
        "annotation_left": "還有 {count} 張沒完成補標：{message}",
        "waiting_feedback": "訓練程式回報資料不足：{message}",
        "queued": "排隊中，等待訓練程式接手。",
        "running": "{task} · {progress}%",
        "stopped": "訓練未完成：{message}",
        "deployed": "已通過關卡並部署到站上。",
        "deployed_version": "已通過關卡並部署 yolo {version}。",
        "superseded": "這批部署的 yolo {version} 已被之後的部署取代，不會再上線；目前站上的部署請看「版本與上線」。",
        "liveness_unknown": "無法確認產線使用的版本，請到「版本與上線」查看。",
        "no_release": "此產品沒有生效中的發版，部署後下一次檢測就使用新模型。",
        "no_release_live": "產線已使用新模型。",
        "live": "產線使用中：{release}",
        "candidate_unavailable": "無法建立候選發版：{reason}",
        "candidate_draft": "候選發版 {version} 已建立，待驗收。",
        "candidate_tested": "候選發版 {version} 已驗收。",
        "candidate_rules_drift": "⚠ 規則和目前產線不同：{fields}",
        "candidate_blocked": "候選發版 {version} 已被封鎖，不能上線。",
        "choose_mode": "選擇上線方式後上線。",
        "unknown_reason": "原因不明",
    },
    "en": {
        "title_1": "Pick NG",
        "title_2": "Label",
        "title_3": "Train & gates",
        "title_4": "Accept candidate",
        "title_5": "Go live",
        "no_batch": "No retraining batch yet: open data review and pick the images the model got wrong.",
        "draft": "Batch being edited: submit it for training once reviewed.",
        "submitted": "{count} images submitted",
        "todo_2": "Images that need boxes are listed here.",
        "todo_3": "The training program trains in the background after submission.",
        "todo_4": "A candidate release is created automatically after deploy.",
        "todo_5": "Choose how to go live after acceptance.",
        "waiting_annotation": "{count} images still need boxes; training resumes once they are done.",
        "annotation_done": "Labelling done",
        "annotation_left": "{count} images still need labels: {message}",
        "waiting_feedback": "The training program reports too little data: {message}",
        "queued": "Queued for the training program.",
        "running": "{task} · {progress}%",
        "stopped": "Training did not finish: {message}",
        "deployed": "Passed the gates and deployed to the station.",
        "deployed_version": "Passed the gates and deployed yolo {version}.",
        "superseded": (
            "This batch's yolo {version} was replaced by a later deploy and will not go live; "
            "see Versions & Deployment for what is on the station."
        ),
        "liveness_unknown": "Cannot confirm which version the line runs; check Versions & Deployment.",
        "no_release": "No active release for this product, so the next inspection uses the new model.",
        "no_release_live": "The line uses the new model.",
        "live": "Line runs: {release}",
        "candidate_unavailable": "Cannot create a candidate release: {reason}",
        "candidate_draft": "Candidate {version} created, awaiting acceptance.",
        "candidate_tested": "Candidate {version} accepted.",
        "candidate_rules_drift": "⚠ Rules differ from the line: {fields}",
        "candidate_blocked": "Candidate {version} is blocked and cannot go live.",
        "choose_mode": "Choose how to go live.",
        "unknown_reason": "unknown reason",
    },
}


@dataclass(frozen=True)
class FlowStep:
    index: int
    title: str
    status: str
    summary: str


@dataclass(frozen=True)
class RetrainingFlowView:
    batch_label: str
    steps: tuple[FlowStep, ...]
    focus_step: int
    #: The submitted job the view describes, if any (a ``ModelUpdateJob``).
    job: Any = None
    #: True when the newest batch is a draft that has not been submitted.
    is_draft: bool = False


def latest_batch(jobs: Sequence[Any], drafts: Sequence[Any]) -> tuple[Any, bool]:
    """The newest batch for the scope and whether it is an unsubmitted draft.

    ``jobs`` are submitted ``ModelUpdateJob`` records, ``drafts`` are
    ``RetrainingWorkspace`` records in the ``draft`` state; both newest first.
    """
    job = jobs[0] if jobs else None
    draft = drafts[0] if drafts else None
    if draft is None:
        return job, False
    if job is None or _timestamp(draft.created_at) > _timestamp(job.created_at):
        return draft, True
    return job, False


def derive_retraining_flow(
    *,
    batch: Any,
    is_draft: bool,
    liveness: DeploymentLivenessReport | None,
    candidate: CandidateResult | None,
    language: str,
    state_label: str = "",
    superseded: bool = False,
) -> RetrainingFlowView:
    """One status and one sentence per step for the newest batch.

    ``superseded`` means the batch's own deploy is no longer the one on the
    station (its job recorded other weights than the manifest now names).
    """
    text = _TEXT[normalize_language(language)]
    titles = [text[f"title_{index}"] for index in range(1, STEP_COUNT + 1)]
    statuses = [TODO] * STEP_COUNT
    summaries = [
        "",
        text["todo_2"],
        text["todo_3"],
        text["todo_4"],
        text["todo_5"],
    ]

    if batch is None:
        statuses[0] = CURRENT
        summaries[0] = text["no_batch"]
        return _view("", titles, statuses, summaries, None, False)

    label = str(getattr(batch, "batch_version", "") or getattr(batch, "job_id", ""))
    if is_draft:
        statuses[0] = CURRENT
        summaries[0] = text["draft"]
        return _view(label, titles, statuses, summaries, None, True)

    job = batch
    state = str(job.state or "unknown").lower()
    submitted = int(job.ready_count or 0) + int(job.pending_count or 0)
    statuses[0] = DONE
    summaries[0] = text["submitted"].format(count=submitted)
    message = str(job.error or job.message or text["unknown_reason"]).strip()

    if state == "waiting_annotation":
        statuses[1] = CURRENT
        summaries[1] = text["waiting_annotation"].format(count=int(job.pending_count or 0))
        return _view(label, titles, statuses, summaries, job, False)
    if state == "waiting_feedback":
        statuses[1] = BLOCKED
        summaries[1] = text["waiting_feedback"].format(message=message)
        return _view(label, titles, statuses, summaries, job, False)

    unlabelled = int(job.pending_count or 0)
    if unlabelled and state not in _RUNNING_STATES | {"queued", "deployed"}:
        statuses[1] = BLOCKED
        summaries[1] = text["annotation_left"].format(count=unlabelled, message=message)
        return _view(label, titles, statuses, summaries, job, False)

    statuses[1] = DONE
    summaries[1] = text["annotation_done"]
    if state == "queued":
        statuses[2] = CURRENT
        summaries[2] = text["queued"]
        return _view(label, titles, statuses, summaries, job, False)
    if state in _RUNNING_STATES:
        statuses[2] = CURRENT
        summaries[2] = text["running"].format(
            task=state_label or state,
            progress=max(0, min(100, int(job.progress or 0))),
        )
        return _view(label, titles, statuses, summaries, job, False)
    if state != "deployed":
        statuses[2] = BLOCKED
        summaries[2] = text["stopped"].format(message=message)
        return _view(label, titles, statuses, summaries, job, False)

    statuses[2] = DONE
    version = str(getattr(job, "deployed_version", "") or "")
    summaries[2] = text["deployed_version"].format(version=version) if version else text["deployed"]
    if superseded:
        statuses[3], summaries[3] = SKIPPED, text["superseded"].format(version=version or "?")
        statuses[4], summaries[4] = SKIPPED, text["superseded"].format(version=version or "?")
        return _view(label, titles, statuses, summaries, job, False)
    _derive_release_steps(statuses, summaries, liveness, candidate, text)
    return _view(label, titles, statuses, summaries, job, False)


def _derive_release_steps(
    statuses: list[str],
    summaries: list[str],
    liveness: DeploymentLivenessReport | None,
    candidate: CandidateResult | None,
    text: dict[str, str],
) -> None:
    kind = liveness.liveness if liveness is not None else DeploymentLiveness.UNKNOWN
    if kind is DeploymentLiveness.UNKNOWN:
        statuses[3] = BLOCKED
        summaries[3] = text["liveness_unknown"]
        return
    if kind is DeploymentLiveness.NO_ACTIVE_RELEASE:
        statuses[3], summaries[3] = SKIPPED, text["no_release"]
        statuses[4], summaries[4] = DONE, text["no_release_live"]
        return
    if kind is DeploymentLiveness.LIVE:
        release = liveness.release_display_version if liveness is not None else ""
        statuses[3], summaries[3] = DONE, text["live"].format(release=release)
        statuses[4], summaries[4] = DONE, text["live"].format(release=release)
        return

    # AWAITING_RELEASE: deployed, but the line still runs the release's model.
    release = candidate.release if candidate is not None else None
    if candidate is None or release is None or candidate.outcome is CandidateOutcome.UNAVAILABLE:
        reason = candidate.reason if candidate is not None and candidate.reason else text["unknown_reason"]
        statuses[3] = BLOCKED
        summaries[3] = text["candidate_unavailable"].format(reason=reason)
        return
    version = release.display_version
    if release.status is ReleaseStatus.BLOCKED:
        statuses[3] = BLOCKED
        summaries[3] = text["candidate_blocked"].format(version=version)
        return
    drift = getattr(candidate, "rules_drift", ())
    drift_note = (
        " " + text["candidate_rules_drift"].format(fields="、".join(drift)) if drift else ""
    )
    if release.status is ReleaseStatus.DRAFT:
        statuses[3] = CURRENT
        summaries[3] = text["candidate_draft"].format(version=version) + drift_note
        return
    statuses[3] = DONE
    summaries[3] = text["candidate_tested"].format(version=version) + drift_note
    statuses[4] = CURRENT
    summaries[4] = text["choose_mode"]


def _view(
    label: str,
    titles: list[str],
    statuses: list[str],
    summaries: list[str],
    job: Any,
    is_draft: bool,
) -> RetrainingFlowView:
    steps = tuple(
        FlowStep(index + 1, titles[index], statuses[index], summaries[index])
        for index in range(STEP_COUNT)
    )
    focus = next(
        (step.index for step in steps if step.status in {CURRENT, BLOCKED}),
        STEP_COUNT,
    )
    return RetrainingFlowView(label, steps, focus, job, is_draft)


def _timestamp(value: datetime | None) -> float:
    """Comparable instant; a naive legacy timestamp reads as local wall time."""
    return value.timestamp() if value is not None else 0.0
