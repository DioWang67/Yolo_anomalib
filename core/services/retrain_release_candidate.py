"""Turn a deployed retrain into a draft inspection release, once.

On a scope with an active inspection release, a deploy changes nothing on the
line: inspection keeps loading the config snapshot that release pins (see
``core.services.deployment_liveness``). Before this module an engineer had to
notice that, open the release composer, pick the new model and re-pick the
colour profile the line already used. Now the retraining flow asks for a
candidate here and gets a DRAFT that differs from the line in exactly one
component: the YOLO model.

A DRAFT never reaches the line by itself; activating it still goes through
``InspectionReleaseStore.activate`` and its policy.
"""

from __future__ import annotations

import enum
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from core.services.inspection_release_builder import build_draft_release
from core.services.inspection_release_models import (
    InspectionRelease,
    InspectionReleaseError,
    InspectionScope,
    ReleaseStatus,
    template_for_inference_type,
)
from core.services.inspection_release_store import sha256_file
from core.services.model_version_registry import ModelVersionRecord

logger = logging.getLogger(__name__)

RELEASE_VERSION_PREFIX = "inspection-v1.0."
_RELEASE_VERSION_RE = re.compile(r"inspection-v1\.0\.([0-9]+)")
AUTO_CANDIDATE_OPERATOR = "系統自動建立"
AUTO_CANDIDATE_SOURCE = "retrain_auto_candidate"
_YOLO = "yolo"


class CandidateOutcome(enum.Enum):
    """What :func:`ensure_retrain_candidate` did."""

    #: A new DRAFT was committed.
    CREATED = "created"
    #: A non-blocked release with these weights already exists; it is reused.
    EXISTING = "existing"
    #: Nothing to do: no active release (the deploy is already live through
    #: ``config.yaml``) or the active release already pins these weights.
    NOT_NEEDED = "not_needed"
    #: A candidate is needed but cannot be built; ``reason`` says why.
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class CandidateResult:
    outcome: CandidateOutcome
    release: InspectionRelease | None = None
    active_release: InspectionRelease | None = None
    reason: str = ""


class ReleaseStore(Protocol):
    def active_pointer(self, scope: InspectionScope) -> dict | None: ...

    def load(self, scope: InspectionScope, release_id: str) -> InspectionRelease: ...

    def list_releases(
        self, *, product: str | None = None, area: str | None = None
    ) -> tuple[InspectionRelease, ...]: ...

    def commit(self, release: InspectionRelease) -> InspectionRelease: ...


class ModelRegistry(Protocol):
    def list_versions(
        self, *, product: str, area: str, model_type: str
    ) -> Sequence[ModelVersionRecord]: ...


def next_release_display_version(releases: Iterable[Any]) -> str:
    """``inspection-v1.0.<highest patch + 1>`` over the given releases.

    The one numbering rule for every place that proposes a release version
    (the composer, the version workspace, the acceptance matrix and the auto
    candidate), so they cannot propose different numbers for the same scope.
    """
    patches: list[int] = []
    for release in releases:
        match = _RELEASE_VERSION_RE.fullmatch(str(release.display_version).strip())
        if match:
            patches.append(int(match.group(1)))
    return f"{RELEASE_VERSION_PREFIX}{max(patches, default=0) + 1}"


def yolo_weight_sha256(release: InspectionRelease) -> str:
    """The YOLO weights a release pins, lower-cased; empty if it has none."""
    for component in release.components:
        if component.kind == _YOLO:
            return str(component.artifact_sha256 or "").strip().lower()
    return ""


def ensure_retrain_candidate(
    *,
    store: ReleaseStore,
    registry: ModelRegistry,
    product: str,
    area: str,
    deployed_weight_sha256: str,
    batch_label: str = "",
) -> CandidateResult:
    """Return the DRAFT that would put the deployed weights on the line.

    Idempotent by weights: if any non-blocked release of the scope already
    pins ``deployed_weight_sha256`` it is returned instead of a new draft.
    Two windows racing past that check would leave a second, identical
    draft; that costs nothing on the line, so no cross-process lock is taken.
    """
    deployed_sha = str(deployed_weight_sha256 or "").strip().lower()
    if not deployed_sha:
        return CandidateResult(CandidateOutcome.UNAVAILABLE, reason="部署清單沒有模型檔雜湊值。")
    scope = InspectionScope(product, area, template_for_inference_type(_YOLO).template_id)

    pointer = store.active_pointer(scope)
    if not pointer:
        return CandidateResult(CandidateOutcome.NOT_NEEDED, reason="此產品沒有生效中的發版。")
    active = store.load(scope, str(pointer["release_id"]))
    if yolo_weight_sha256(active) == deployed_sha:
        return CandidateResult(
            CandidateOutcome.NOT_NEEDED,
            active_release=active,
            reason="產線發版已使用這個模型。",
        )

    scope_releases = tuple(
        release
        for release in store.list_releases(product=product, area=area)
        if release.scope == scope
    )
    for release in scope_releases:  # newest first
        if release.status is not ReleaseStatus.BLOCKED and yolo_weight_sha256(release) == deployed_sha:
            return CandidateResult(CandidateOutcome.EXISTING, release=release, active_release=active)

    record = _find_deployed_model(registry, product, area, deployed_sha)
    if record is None:
        return CandidateResult(
            CandidateOutcome.UNAVAILABLE,
            active_release=active,
            reason="站上找不到部署清單指的模型檔或它的設定快照。",
        )

    batch_text = f"補訓 {batch_label} " if batch_label else "補訓"
    try:
        draft = build_draft_release(
            record,
            display_version=next_release_display_version(scope_releases),
            operator=AUTO_CANDIDATE_OPERATOR,
            reason=(
                f"{batch_text}部署後自動建立：沿用 {active.display_version} 的其他元件，"
                f"只換 YOLO 模型為 {record.version}。"
            ),
        )
        candidate = store.commit(_carry_over_components(draft, active, batch_label))
    except (InspectionReleaseError, OSError, ValueError) as exc:
        logger.warning("Auto candidate for %s/%s could not be committed: %s", product, area, exc)
        return CandidateResult(CandidateOutcome.UNAVAILABLE, active_release=active, reason=str(exc))
    logger.info(
        "Auto candidate %s created for %s/%s (yolo %s)",
        candidate.display_version,
        product,
        area,
        record.version,
    )
    return CandidateResult(CandidateOutcome.CREATED, release=candidate, active_release=active)


def _find_deployed_model(
    registry: ModelRegistry, product: str, area: str, deployed_sha: str
) -> ModelVersionRecord | None:
    """The registry record whose file hashes to the deployed weights."""
    records = registry.list_versions(product=product, area=area, model_type=_YOLO)
    for record in records:
        if str(record.weight_sha256 or "").lower() == deployed_sha and record.exists:
            return record
    # Records without a recorded hash: hash the file rather than trusting a
    # version label, which can be reused for different weights.
    for record in records:
        if record.weight_sha256 or not record.exists:
            continue
        try:
            if sha256_file(record.weight_path) == deployed_sha:
                return record
        except OSError:
            continue
    return None


def _carry_over_components(
    draft: InspectionRelease,
    active: InspectionRelease,
    batch_label: str,
) -> InspectionRelease:
    """New YOLO component from the draft; every other component as the line runs it."""
    yolo = next(component for component in draft.components if component.kind == _YOLO)
    metadata = dict(yolo.metadata)
    metadata["source"] = AUTO_CANDIDATE_SOURCE
    if batch_label:
        metadata["retrain_batch"] = batch_label
    yolo = replace(yolo, metadata=tuple(sorted(metadata.items())))
    others = tuple(component for component in active.components if component.kind != _YOLO)
    return replace(draft, components=(yolo, *others))
