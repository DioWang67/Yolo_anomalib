from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from tools.operator_job_control import (
    OperatorJobControlError,
    request_deploy_decision,
    request_operator_job_cancel,
)


def _write_status(root: Path, *, state: str = "training") -> Path:
    status_path = root / "jobs" / "job-1" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps({"job_id": "job-1", "state": state}),
        encoding="utf-8",
    )
    return status_path


def test_cancel_request_is_atomic_read_back_verified_and_idempotent(
    tmp_path: Path,
) -> None:
    status_path = _write_status(tmp_path)

    first = request_operator_job_cancel(status_path, job_id="job-1")
    second = request_operator_job_cancel(status_path, job_id="job-1")

    assert first.request_id == second.request_id
    assert first.reused_existing is False
    assert second.reused_existing is True
    persisted = json.loads(first.control_path.read_text(encoding="utf-8"))
    assert persisted["action"] == "cancel"
    assert persisted["job_id"] == "job-1"
    assert not list(first.control_path.parent.glob("*.tmp"))


def test_acknowledged_cancel_can_be_followed_by_a_new_request(tmp_path: Path) -> None:
    status_path = _write_status(tmp_path)
    first = request_operator_job_cancel(status_path, job_id="job-1")
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["handled_control_request_id"] = first.request_id
    status_path.write_text(json.dumps(status), encoding="utf-8")

    second = request_operator_job_cancel(status_path, job_id="job-1")

    assert second.request_id != first.request_id
    assert second.reused_existing is False


def test_terminal_or_mismatched_job_rejects_cancel_request(tmp_path: Path) -> None:
    terminal = _write_status(tmp_path, state="deployed")
    with pytest.raises(OperatorJobControlError, match="terminal"):
        request_operator_job_cancel(terminal, job_id="job-1")
    with pytest.raises(OperatorJobControlError, match="identity"):
        request_operator_job_cancel(terminal, job_id="other-job")


def test_cancel_request_burst_reuses_one_durable_request(tmp_path: Path) -> None:
    status_path = _write_status(tmp_path)

    started = time.perf_counter()
    receipts = [
        request_operator_job_cancel(status_path, job_id="job-1")
        for _iteration in range(500)
    ]
    elapsed_seconds = time.perf_counter() - started

    assert len({receipt.request_id for receipt in receipts}) == 1
    assert receipts[0].reused_existing is False
    assert all(receipt.reused_existing for receipt in receipts[1:])
    assert elapsed_seconds < 5.0


CANDIDATE_SHA = "c" * 64


def _awaiting(root: Path) -> Path:
    status_path = root / "jobs" / "job-1" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps(
            {
                "job_id": "job-1",
                "state": "awaiting_approval",
                "candidate": {"weights": "best.pt", "weights_sha256": CANDIDATE_SHA},
            }
        ),
        encoding="utf-8",
    )
    return status_path


def test_an_approval_names_the_evaluated_weights(tmp_path: Path) -> None:
    """Training deploys only the weights the approval names (operator_approval)."""
    status_path = _awaiting(tmp_path)

    receipt = request_deploy_decision(status_path, job_id="job-1", approve=True)

    persisted = json.loads(receipt.control_path.read_text(encoding="utf-8"))
    assert persisted["action"] == "approve_deploy"
    assert persisted["approved_weight_sha256"] == CANDIDATE_SHA
    assert persisted["job_id"] == "job-1"
    assert request_deploy_decision(status_path, job_id="job-1", approve=True).reused_existing


def test_declining_is_recorded_without_naming_weights(tmp_path: Path) -> None:
    status_path = _awaiting(tmp_path)

    receipt = request_deploy_decision(status_path, job_id="job-1", approve=False)

    persisted = json.loads(receipt.control_path.read_text(encoding="utf-8"))
    assert persisted["action"] == "decline_deploy"
    assert "approved_weight_sha256" not in persisted


def test_a_declined_candidate_cannot_be_approved_afterwards(tmp_path: Path) -> None:
    status_path = _awaiting(tmp_path)
    request_deploy_decision(status_path, job_id="job-1", approve=False)

    with pytest.raises(OperatorJobControlError, match="declined"):
        request_deploy_decision(status_path, job_id="job-1", approve=True)


@pytest.mark.parametrize("state", ["training", "deployed", "failed"])
def test_only_a_job_awaiting_approval_takes_a_decision(tmp_path: Path, state: str) -> None:
    status_path = _write_status(tmp_path, state=state)
    with pytest.raises(OperatorJobControlError, match="not awaiting"):
        request_deploy_decision(status_path, job_id="job-1", approve=True)


def test_an_approval_needs_a_recorded_candidate(tmp_path: Path) -> None:
    status_path = _awaiting(tmp_path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    del status["candidate"]
    status_path.write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(OperatorJobControlError, match="candidate"):
        request_deploy_decision(status_path, job_id="job-1", approve=True)
