"""Command-line entry point for deployment-blocking model acceptance."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.services.acceptance_artifacts import (
    build_acceptance_artifact_bundle,
    resolve_effective_color_model,
)
from core.services.acceptance_gate import (
    AcceptanceGatePolicy,
    run_candidate_acceptance,
)
from core.services.acceptance_matrix import resolve_line_combination
from core.services.color_revision_contract import (
    capture_candidate_color_revision_contract,
    color_revision_overrides,
    verify_active_color_revision_contract,
)
from core.services.inspection_release_models import InspectionReleaseError
from core.station_data import load_station_data_paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a candidate model against a frozen acceptance snapshot."
    )
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--models-root", required=True)
    parser.add_argument("--global-config", required=True)
    parser.add_argument("--color-revisions-root")
    parser.add_argument(
        "--inspection-releases-root",
        help="Judge with the colour of the release active in this store, when there is one.",
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--snapshot-manifest", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--area", required=True)
    parser.add_argument("--inference-type", default="yolo")
    parser.add_argument("--candidate-version", default="candidate")
    parser.add_argument("--candidate-weight", required=True)
    parser.add_argument("--candidate-config", required=True)
    parser.add_argument("--color-model")
    parser.add_argument("--min-confirmed", type=int, required=True)
    parser.add_argument("--max-false-positives", type=int, required=True)
    parser.add_argument("--max-false-negatives", type=int, required=True)
    parser.add_argument("--max-regressions", type=int, default=0)
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Allow unconfirmed samples in the frozen snapshot.",
    )
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Do not fail solely because candidate inference returned errors.",
    )
    return parser


@dataclass(frozen=True)
class _GateColor:
    """The colour one gate run judges with, and the release that decided it."""

    baseline: Path | None
    is_override: bool
    # ``None`` leaves the choice to the active revisions, as without a release.
    pinned_revisions: dict[str, str] | None = None
    line_release: dict[str, Any] | None = None


def _resolve_gate_color(args: argparse.Namespace, config_path: Path) -> _GateColor:
    """Pick the colour the line runs; without a release, the one the caller gave.

    A deployed retrain reaches the line as the active release with only the model
    replaced. The model folder's baseline can be older than that release's, and
    judging with it rejects boards the line passes.

    Raises:
        InspectionReleaseError: The active release cannot be verified, or the job
            was submitted under a release with the opposite colour setting.
    """
    given = _required_file(args.color_model, "color model") if args.color_model else None
    line = None
    record: dict[str, Any] | None = None
    if args.inspection_releases_root:
        root = Path(args.inspection_releases_root).expanduser().resolve()
        line = resolve_line_combination(root, args.product, args.area, args.inference_type, args.project_root)
        record = {
            "releases_root": str(root),
            "release_id": line.release_id if line else "",
            "version": line.release_version if line else "",
            "color": line.color.label if line else "模型資料夾（沒有啟用中的發版）",
            "color_model_sha256": None,
        }
    if line is None and given is not None:
        return _GateColor(given, True, line_release=record)
    effective = resolve_effective_color_model(
        model_config_path=config_path, global_config_path=args.global_config, models_root=args.models_root
    )
    if line is None or record is None:
        return _GateColor(effective.path if effective else None, False, line_release=record)
    if _checks_color(line.model.config_path, Path(args.global_config)) != (effective is not None):
        raise InspectionReleaseError(
            f"送出補訓後，產線換過「要不要檢查顏色」的設定（現在是 {line.release_version}）。請重新送出補訓。"
        )
    if effective is None:
        return _GateColor(None, False, {}, {**record, "color_model_sha256": ""})
    pinned = line.color.color_model_path
    if pinned is None:
        # The baseline is the model folder's; the release can still pin revisions of it.
        return _GateColor(given or effective.path, given is not None, line.color.override_mapping(), record)
    record["color_model_sha256"] = line.color.color_model_sha256
    return _GateColor(pinned, True, line.color.override_mapping(), record)


def _checks_color(*configs: Path) -> bool:
    for config in configs:
        enabled = (yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("enable_color_check")
        if enabled is not None:
            return bool(enabled)
    return False


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    weight_path = _required_file(args.candidate_weight, "candidate weight")
    config_path = _required_file(args.candidate_config, "candidate config")
    try:
        color = _resolve_gate_color(args, config_path)
    except InspectionReleaseError as exc:
        print(f"[acceptance] BLOCKED 產線的發版無法使用：{exc}", file=sys.stderr, flush=True)
        return 2
    if color.line_release is not None:
        print(f"[acceptance] 顏色基準：{color.line_release['color']}", flush=True)
    color_revisions_root = (
        Path(args.color_revisions_root).expanduser().resolve()
        if args.color_revisions_root
        else load_station_data_paths(args.project_root).color_revisions
    )
    color_revision_contract = capture_candidate_color_revision_contract(
        revisions_root=color_revisions_root,
        candidate_config_path=config_path,
        global_config_path=args.global_config,
        color_model_present=color.baseline is not None,
        force_color_enabled=color.is_override,
        color_checker_type_override=("stats" if color.is_override else None),
        product=args.product,
        area=args.area,
        inference_type=args.inference_type,
    )
    revision_overrides = (
        color_revision_overrides(color_revision_contract)
        if color.pinned_revisions is None
        else color.pinned_revisions
    )
    artifact_bundle = build_acceptance_artifact_bundle(
        product=args.product,
        area=args.area,
        inference_type=args.inference_type,
        version=str(args.candidate_version),
        global_config_path=args.global_config,
        model_config_path=config_path,
        models_root=args.models_root,
        model_weight_path=weight_path,
        color_model_path=color.baseline,
        color_model_is_override=color.is_override,
        color_revision_overrides=revision_overrides,
        include_active_color_revisions=False,
        color_revision_contract=color_revision_contract,
    )
    policy = AcceptanceGatePolicy(
        min_confirmed=args.min_confirmed,
        max_false_positives=args.max_false_positives,
        max_false_negatives=args.max_false_negatives,
        max_regressions=args.max_regressions,
        require_all_confirmed=not args.allow_pending,
        require_no_errors=not args.allow_errors,
    )

    def report_progress(index: int, total: int, sample_id: str) -> None:
        if index == 1 or index == total or index % 25 == 0:
            print(
                f"[acceptance] {index}/{total} sample={sample_id}",
                flush=True,
            )

    def verify_color_revisions() -> tuple[str, ...]:
        verify_active_color_revision_contract(
            color_revision_contract,
            revisions_root=color_revisions_root,
        )
        return ()

    result = run_candidate_acceptance(
        project_root=args.project_root,
        models_root=args.models_root,
        global_config_path=args.global_config,
        color_revisions_root=color_revisions_root,
        dataset_root=args.dataset_root,
        snapshot_manifest_path=args.snapshot_manifest,
        report_path=args.report,
        product=args.product,
        area=args.area,
        inference_type=args.inference_type,
        artifact_bundle=artifact_bundle,
        policy=policy,
        color_revision_contract=color_revision_contract,
        color_revision_contract_validator=verify_color_revisions,
        line_release=color.line_release,
        progress_callback=report_progress,
    )
    if result.passed:
        print(f"[acceptance] PASSED report={result.report_path}", flush=True)
        return 0
    print(
        "[acceptance] BLOCKED " + "; ".join(result.failures),
        file=sys.stderr,
        flush=True,
    )
    return 2


def _required_file(raw_path: str, label: str) -> Path:
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


if __name__ == "__main__":
    raise SystemExit(main())
