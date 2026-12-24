"""Turn an engineering-page rule edit into a DRAFT inspection release.

With an active inspection release the line runs the release's pinned config
snapshot, so editing the live ``config.yaml`` changes nothing on the line
(GAP-07, second layer). Instead the edit is applied to a copy of the snapshot
the line runs, saved as a new immutable snapshot, and bound into a DRAFT that
differs from the active release only in the YOLO config. The DRAFT reaches the
line only through the existing acceptance and activation flow, and a rollback
restores the previous parameters with the previous release.

Mirrors ``retrain_release_candidate``, which does the same for a new model.
"""

from __future__ import annotations

import copy
import enum
import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from core.services.acceptance_artifacts import (
    AcceptanceArtifactError,
    ArtifactRef,
    resolve_configured_model_weight,
)
from core.services.inspection_release_builder import unvalidated_evidence
from core.services.inspection_release_models import (
    ComponentBinding,
    InspectionRelease,
    InspectionReleaseError,
    ReleaseStatus,
)
from core.services.inspection_release_store import InspectionReleaseStore, sha256_file
from core.services.model_config_editor import apply_model_config_changes
from core.services.retrain_release_candidate import next_release_display_version
from core.services.rules_diff import changed_rule_fields

PARAMETER_CANDIDATE_OPERATOR = "工程頁參數修改"
PARAMETER_CANDIDATE_SOURCE = "engineering_parameters"
PARAMETER_SNAPSHOT_DIRNAME = "params"
_YOLO = "yolo"
_PRIMARY_DETECTOR = "primary_detector"


class ParameterCandidateError(InspectionReleaseError):
    """The edit cannot become a release candidate; nothing was committed."""


class ParameterCandidateOutcome(enum.Enum):
    """What :func:`create_parameter_candidate` did."""

    #: A new DRAFT was committed.
    CREATED = "created"
    #: A non-blocked release with the same components already exists.
    EXISTING = "existing"
    #: The edit leaves every rule as the line runs it; nothing was written.
    NO_CHANGE = "no_change"


@dataclass(frozen=True)
class ParameterCandidateResult:
    outcome: ParameterCandidateOutcome
    active_release: InspectionRelease
    release: InspectionRelease | None = None
    changed_fields: tuple[str, ...] = ()


def create_parameter_candidate(
    *,
    store: InspectionReleaseStore,
    models_dir: Path,
    product: str,
    area: str,
    rules_changes: Mapping[str, Any],
    operator: str = PARAMETER_CANDIDATE_OPERATOR,
) -> ParameterCandidateResult:
    """Return the DRAFT that would put ``rules_changes`` on the line.

    The new snapshot is written under ``models_dir`` -- never beside the
    release's own snapshot, which may live in another tree (a sandbox copy of
    a station's releases still points at the station's files).

    Raises:
        ParameterCandidateError: no active release, or the new snapshot would
            not load the release's model.
        InspectionReleaseError: the active release's snapshot was modified.
        ModelConfigEditError: a value is invalid.
    """
    active = store.resolve_active(product, area, _YOLO)
    if active is None:
        raise ParameterCandidateError("沒有生效中的發版")
    yolo = active.component_for_role(_PRIMARY_DETECTOR)
    if yolo is None or yolo.kind != _YOLO:
        raise ParameterCandidateError("生效中的發版沒有 YOLO 模型元件")
    base = _verified_snapshot(yolo)

    edited = copy.deepcopy(base)
    apply_model_config_changes(edited, rules_changes, product=product, area=area)
    changed = changed_rule_fields(base, edited)
    if not changed:
        return ParameterCandidateResult(ParameterCandidateOutcome.NO_CHANGE, active_release=active)

    snapshot_path, weight = _publish_snapshot(
        edited,
        models_dir=Path(models_dir),
        product=product,
        area=area,
        expected_weight_sha256=yolo.artifact_sha256,
    )
    metadata = {
        **dict(yolo.metadata),
        "source": PARAMETER_CANDIDATE_SOURCE,
        "parameter_base_release_id": active.release_id,
    }
    new_yolo = replace(
        yolo,
        artifact_path=str(weight.path),
        config_path=str(snapshot_path),
        config_sha256=sha256_file(snapshot_path),
        metadata=tuple(sorted(metadata.items())),
    )
    components = tuple(new_yolo if component is yolo else component for component in active.components)

    scope_releases = tuple(
        release
        for release in store.list_releases(product=product, area=area)
        if release.scope == active.scope
    )
    identity = _content_identity(components)
    for release in scope_releases:
        if release.status is not ReleaseStatus.BLOCKED and _content_identity(release.components) == identity:
            return ParameterCandidateResult(
                ParameterCandidateOutcome.EXISTING,
                active_release=active,
                release=release,
                changed_fields=changed,
            )

    draft = InspectionRelease(
        release_id=str(uuid4()),
        display_version=next_release_display_version(scope_releases),
        scope=active.scope,
        components=components,
        status=ReleaseStatus.DRAFT,
        created_at=datetime.now(timezone.utc).isoformat(),
        operator=operator,
        reason=(
            f"工程頁修改檢測參數：{'、'.join(changed)}。"
            f"沿用 {active.display_version} 的模型與其他元件。"
        ),
        validation=unvalidated_evidence(),
    )
    return ParameterCandidateResult(
        ParameterCandidateOutcome.CREATED,
        active_release=active,
        release=store.commit(draft),
        changed_fields=changed,
    )


def _verified_snapshot(component: ComponentBinding) -> dict[str, Any]:
    path = Path(component.config_path)
    if path.is_symlink() or not path.is_file():
        raise InspectionReleaseError(f"生效中發版的設定快照不存在：{path}")
    if sha256_file(path) != component.config_sha256.lower():
        raise InspectionReleaseError(f"生效中發版的設定快照已被修改：{path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise InspectionReleaseError(f"生效中發版的設定快照無法讀取：{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise InspectionReleaseError(f"生效中發版的設定快照不是 mapping：{path}")
    return data


def _publish_snapshot(
    config: Mapping[str, Any],
    *,
    models_dir: Path,
    product: str,
    area: str,
    expected_weight_sha256: str,
) -> tuple[Path, ArtifactRef]:
    """Write ``config`` once, named by its content, after proving it loads the release's model."""
    payload = yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True).encode("utf-8")
    name = hashlib.sha256(payload).hexdigest()[:16]
    directory = (models_dir / product / area / _YOLO / "versions" / PARAMETER_SNAPSHOT_DIRNAME).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}.config.yaml"
    staging = directory / f".{name}.{uuid4().hex}.tmp"
    staging.write_bytes(payload)
    try:
        try:
            weight = resolve_configured_model_weight(staging, models_root=models_dir)
        except AcceptanceArtifactError as exc:
            raise ParameterCandidateError(f"新設定的權重找不到：{exc}") from exc
        if weight.sha256.lower() != expected_weight_sha256.lower():
            raise ParameterCandidateError("新設定的權重不是產線發版的模型")
        if target.exists():
            if target.read_bytes() != payload:
                raise ParameterCandidateError(f"設定快照已存在但內容不同：{target}")
        else:
            os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target, weight


def _content_identity(components: tuple[ComponentBinding, ...]) -> tuple[tuple[Any, ...], ...]:
    """What makes two combinations run the same: kinds and file hashes, not paths."""
    return tuple(
        (
            component.kind,
            component.role,
            component.artifact_sha256.lower(),
            component.config_sha256.lower(),
            component.revision_overrides,
        )
        for component in components
    )
