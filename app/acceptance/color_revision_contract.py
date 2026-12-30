"""CLI verifier for an acceptance report's active color-revision contract."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from core.services.color_revision_contract import (
    ColorRevisionContractError,
    verify_active_color_revision_contract,
)
from core.services.inspection_release_models import InspectionReleaseError
from core.services.inspection_release_store import InspectionReleaseStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify that active color revisions still match an acceptance report."
    )
    parser.add_argument("--revisions-root", required=True)
    parser.add_argument("--report", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_report_path = Path(args.report).expanduser()
    try:
        if raw_report_path.is_symlink():
            raise ColorRevisionContractError(
                f"Acceptance report cannot be a symbolic link: {raw_report_path}"
            )
        report_path = raw_report_path.resolve()
        if not report_path.is_file():
            raise ColorRevisionContractError(
                f"Acceptance report is missing or unsafe: {report_path}"
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ColorRevisionContractError(
                "Acceptance report must contain an object."
            )
        expected = report.get("color_revisions")
        if not isinstance(expected, dict):
            raise ColorRevisionContractError(
                "Acceptance report has no color revision contract."
            )
        verified = verify_active_color_revision_contract(
            expected,
            revisions_root=args.revisions_root,
        )
        _verify_line_release(report.get("line_release"), verified["target"])
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ColorRevisionContractError,
        InspectionReleaseError,
    ) as exc:
        print(f"[color-revisions] BLOCKED {exc}", file=sys.stderr, flush=True)
        return 2
    print(
        "[color-revisions] VERIFIED "
        f"identity={verified['identity_sha256']}",
        flush=True,
    )
    return 0


def _verify_line_release(judged: Any, target: dict[str, str]) -> None:
    """Stop when the line no longer runs the release whose colour judged the model."""
    if judged is None:
        return
    if not isinstance(judged, dict) or not judged.get("releases_root") or "release_id" not in judged:
        raise ColorRevisionContractError("Acceptance report has an invalid line release.")
    active = InspectionReleaseStore(judged["releases_root"]).resolve_active(
        target["product"], target["area"], target["inference_type"]
    )
    if (active.release_id if active else "") != judged["release_id"]:
        before = judged.get("version") or "沒有發版"
        now = active.display_version if active else "沒有發版"
        raise ColorRevisionContractError(
            f"產線在驗收之後換了發版（驗收時：{before}；現在：{now}）。請重新送出補訓。"
        )


if __name__ == "__main__":
    raise SystemExit(main())
