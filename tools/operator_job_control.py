"""Cross-process control requests for operator retraining jobs."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TERMINAL_JOB_STATES = frozenset({"deployed", "failed", "cancelled", "invalid"})
#: A new-model job whose evaluation passed waits here for an engineer
#: (Yolo11_auto_train ``operator_approval``).
AWAITING_APPROVAL = "awaiting_approval"
APPROVE_DEPLOY = "approve_deploy"
DECLINE_DEPLOY = "decline_deploy"


class OperatorJobControlError(RuntimeError):
    """Raised when a retraining control request cannot be published safely."""


@dataclass(frozen=True)
class OperatorJobControlReceipt:
    """Durable identity returned for an idempotent control request."""

    job_id: str
    request_id: str
    action: str
    requested_at: str
    control_path: Path
    reused_existing: bool


def request_operator_job_cancel(
    status_path: str | Path,
    *,
    job_id: str,
) -> OperatorJobControlReceipt:
    """Durably request cooperative cancellation without touching job status.

    Status has a single writer (the training process) and ``control.json`` has
    a single writer (the inference process). This avoids a lost-update race
    between heartbeat/status publication and operator control requests.
    """
    path = Path(status_path).expanduser().resolve()
    normalized_job_id = str(job_id or "").strip()
    if path.name != "status.json" or path.parent.name != normalized_job_id:
        raise OperatorJobControlError("Invalid retraining job status identity.")
    status = _read_json_mapping(path)
    if str(status.get("job_id") or "") != normalized_job_id:
        raise OperatorJobControlError("Retraining status does not match the selected job.")
    state = str(status.get("state") or "").strip().lower()
    if state in TERMINAL_JOB_STATES:
        raise OperatorJobControlError(f"Retraining job is already terminal ({state}).")

    control_path = path.with_name("control.json")
    existing = _read_json_mapping(control_path)
    existing_request_id = str(existing.get("request_id") or "").strip()
    if (
        str(existing.get("job_id") or "") == normalized_job_id
        and str(existing.get("action") or "").strip().lower() == "cancel"
        and existing_request_id
        and existing_request_id
        != str(status.get("handled_control_request_id") or "").strip()
    ):
        return _receipt(control_path, existing, reused_existing=True)

    payload = {
        "schema_version": 1,
        "job_id": normalized_job_id,
        "request_id": uuid.uuid4().hex,
        "action": "cancel",
        "requested_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        _write_json_atomic(control_path, payload)
    except OSError as exc:
        raise OperatorJobControlError(
            f"Unable to write retraining cancellation request: {exc}"
        ) from exc
    persisted = _read_json_mapping(control_path)
    if persisted != payload:
        raise OperatorJobControlError(
            "Retraining cancellation request failed read-back verification."
        )
    return _receipt(control_path, payload, reused_existing=False)


def request_deploy_decision(
    status_path: str | Path,
    *,
    job_id: str,
    approve: bool,
) -> OperatorJobControlReceipt:
    """Record an engineer's decision on an evaluated new-model candidate.

    An approval names the sha256 of the weights the evaluation judged; the
    training side deploys only those weights and refuses if they changed. A
    decline is final: the job then reads as 不部署 and nothing is started.
    The caller starts the training worker after an approval.

    Raises:
        OperatorJobControlError: The job is not awaiting approval, records no
            candidate, was already declined, or the request cannot be written.
    """
    path = Path(status_path).expanduser().resolve()
    normalized_job_id = str(job_id or "").strip()
    status = _awaiting_approval_status(path, normalized_job_id)
    candidate = status.get("candidate")
    candidate_sha = str(candidate.get("weights_sha256") or "") if isinstance(candidate, dict) else ""
    if approve and not candidate_sha:
        raise OperatorJobControlError("The job records no evaluated candidate to approve.")

    action = APPROVE_DEPLOY if approve else DECLINE_DEPLOY
    control_path = path.with_name("control.json")
    existing = _read_json_mapping(control_path)
    if _reusable_decision(existing, status, normalized_job_id, action):
        return _receipt(control_path, existing, reused_existing=True)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "job_id": normalized_job_id,
        "request_id": uuid.uuid4().hex,
        "action": action,
        "requested_at": datetime.now(timezone.utc).isoformat(),
    }
    if approve:
        payload["approved_weight_sha256"] = candidate_sha
    try:
        _write_json_atomic(control_path, payload)
    except OSError as exc:
        raise OperatorJobControlError(f"Unable to write the deploy decision: {exc}") from exc
    if _read_json_mapping(control_path) != payload:
        raise OperatorJobControlError("The deploy decision failed read-back verification.")
    return _receipt(control_path, payload, reused_existing=False)


def _awaiting_approval_status(path: Path, job_id: str) -> dict[str, Any]:
    if path.name != "status.json" or path.parent.name != job_id:
        raise OperatorJobControlError("Invalid model update job status identity.")
    status = _read_json_mapping(path)
    if str(status.get("job_id") or "") != job_id:
        raise OperatorJobControlError("Model update status does not match the selected job.")
    state = str(status.get("state") or "").strip().lower()
    if state != AWAITING_APPROVAL:
        raise OperatorJobControlError(f"The job is not awaiting approval ({state or 'unknown'}).")
    return status


def _reusable_decision(existing: dict[str, Any], status: dict[str, Any], job_id: str, action: str) -> bool:
    """Whether ``existing`` already records this decision; a decline is final."""
    if str(existing.get("job_id") or "") != job_id:
        return False
    existing_action = str(existing.get("action") or "").strip().lower()
    if existing_action == DECLINE_DEPLOY:
        if action == APPROVE_DEPLOY:
            raise OperatorJobControlError("The candidate was already declined.")
        return True
    request_id = str(existing.get("request_id") or "").strip()
    return (
        existing_action == action
        and bool(request_id)
        and request_id != str(status.get("handled_control_request_id") or "")
    )


def deploy_declined(status: dict[str, Any], control: dict[str, Any]) -> bool:
    """Whether an engineer declined this job's candidate (the job reads 不部署)."""
    return (
        str(status.get("state") or "").strip().lower() == AWAITING_APPROVAL
        and str(control.get("job_id") or "") == str(status.get("job_id") or "")
        and str(control.get("action") or "").strip().lower() == DECLINE_DEPLOY
    )


def _receipt(
    control_path: Path,
    payload: dict[str, Any],
    *,
    reused_existing: bool,
) -> OperatorJobControlReceipt:
    return OperatorJobControlReceipt(
        job_id=str(payload.get("job_id") or ""),
        request_id=str(payload.get("request_id") or ""),
        action=str(payload.get("action") or ""),
        requested_at=str(payload.get("requested_at") or ""),
        control_path=control_path,
        reused_existing=reused_existing,
    )


def _read_json_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, dict) else {}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
