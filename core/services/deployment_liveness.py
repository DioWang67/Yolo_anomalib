"""Tell whether a deployed retrain is the model the line actually inspects with.

A deploy writes ``config.yaml`` and ``deployment_manifest.yaml`` under
``models/<product>/<area>/yolo``. When the scope has an active inspection
release, ``DetectionSystem.load_model_configs`` loads the config snapshot that
release pins instead, so a deploy changes nothing on the line until someone
creates and activates a release that contains it. The retraining status
screens reported "deployed" either way, and on Cable1/A that read as "live"
while the line kept running the previous model.

This module answers the question those screens skipped. It only reads: it never
changes the active release or the deployed files.
"""

from __future__ import annotations

import enum
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

from core.services.inspection_release_store import (
    InspectionReleaseResolver,
    InspectionReleaseStore,
)
from core.station_data import inspection_releases_dir

logger = logging.getLogger(__name__)

DEPLOYMENT_MANIFEST_NAME = "deployment_manifest.yaml"
_YOLO = "yolo"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class DeploymentLiveness(enum.Enum):
    """Where the deployed model stands relative to what the line runs."""

    #: The active release pins exactly the deployed weights.
    LIVE = "live"
    #: Deployed, but the active release pins other weights, so the line does
    #: not use it until a release containing it is activated.
    AWAITING_RELEASE = "awaiting_release"
    #: No release is active; the next inspection reads ``config.yaml``.
    NO_ACTIVE_RELEASE = "no_active_release"
    UNKNOWN = "unknown"


class UnknownCause(enum.Enum):
    """Why liveness could not be decided. Screens word each one differently."""

    INVALID_TARGET = "invalid_target"
    NOT_DEPLOYED = "not_deployed"
    MANIFEST_UNREADABLE = "manifest_unreadable"
    RELEASE_UNREADABLE = "release_unreadable"
    RELEASE_WITHOUT_YOLO = "release_without_yolo"


@dataclass(frozen=True)
class ModelIdentity:
    version: str
    weight_sha256: str


@dataclass(frozen=True)
class DeploymentLivenessReport:
    liveness: DeploymentLiveness
    deployed: ModelIdentity | None = None
    pinned: ModelIdentity | None = None
    release_display_version: str = ""
    unknown_cause: UnknownCause | None = None


class ReleaseResolver(Protocol):
    def resolve(self, product: str, area: str, inference_type: str) -> Any: ...


def assess_deployment_liveness(
    deployed: ModelIdentity,
    pinned: ModelIdentity | None,
    *,
    release_display_version: str = "",
) -> DeploymentLivenessReport:
    """Compare the deployed weights with the weights the active release pins.

    ``pinned`` is ``None`` when the scope has no active release. Weights are
    compared by SHA-256, not by version label: a label can be reused for
    different weights, a hash cannot.
    """
    if pinned is None:
        return DeploymentLivenessReport(DeploymentLiveness.NO_ACTIVE_RELEASE, deployed=deployed)
    liveness = (
        DeploymentLiveness.LIVE
        if deployed.weight_sha256 == pinned.weight_sha256
        else DeploymentLiveness.AWAITING_RELEASE
    )
    return DeploymentLivenessReport(
        liveness,
        deployed=deployed,
        pinned=pinned,
        release_display_version=release_display_version,
    )


class DeploymentLivenessReader:
    """Read one target's deployment and active release for a status screen.

    It holds one release resolver, so a release's artifacts are hashed on the
    first read and later polls of the same target only ``stat`` them. Status
    screens poll every few seconds, which is also why a failure is logged once
    per change of cause rather than on every poll. Meant for the GUI thread;
    the resolver guards its own cache.
    """

    def __init__(self, models_root: str | Path, release_resolver: ReleaseResolver) -> None:
        self._models_root = Path(models_root).expanduser().resolve()
        self._release_resolver = release_resolver
        self._logged_causes: dict[tuple[str, str], UnknownCause] = {}

    @classmethod
    def for_station(
        cls, models_root: str | Path, station_data_root: str | Path
    ) -> DeploymentLivenessReader:
        store = InspectionReleaseStore(inspection_releases_dir(Path(station_data_root).expanduser().resolve()))
        return cls(models_root, InspectionReleaseResolver(store))

    def read(self, product: str, area: str) -> DeploymentLivenessReport:
        if not (_is_plain_name(product) and _is_plain_name(area)):
            return self._unknown(product, area, UnknownCause.INVALID_TARGET, "not a plain directory name")
        manifest_path = self._models_root / product / area / _YOLO / DEPLOYMENT_MANIFEST_NAME
        try:
            deployed = _read_deployed_model(manifest_path)
        except FileNotFoundError:
            return self._unknown(product, area, UnknownCause.NOT_DEPLOYED, str(manifest_path))
        except (OSError, yaml.YAMLError, ValueError) as exc:
            return self._unknown(product, area, UnknownCause.MANIFEST_UNREADABLE, f"{manifest_path}: {exc}")
        try:
            release = self._release_resolver.resolve(product, area, _YOLO)
        except (OSError, ValueError) as exc:
            # InspectionReleaseError is a ValueError. A release whose evidence
            # no longer verifies is exactly what inspection would also refuse.
            return self._unknown(product, area, UnknownCause.RELEASE_UNREADABLE, str(exc))
        if release is None:
            report = assess_deployment_liveness(deployed, None)
        else:
            pinned = _pinned_yolo_model(release)
            if pinned is None:
                return self._unknown(
                    product, area, UnknownCause.RELEASE_WITHOUT_YOLO, str(getattr(release, "display_version", ""))
                )
            report = assess_deployment_liveness(
                deployed, pinned, release_display_version=str(release.display_version)
            )
        self._logged_causes.pop((product, area), None)
        return report

    def _unknown(self, product: str, area: str, cause: UnknownCause, detail: str) -> DeploymentLivenessReport:
        key = (product, area)
        if self._logged_causes.get(key) is not cause:
            self._logged_causes[key] = cause
            logger.warning(
                "Cannot tell whether the deployed model for %s/%s is live (%s): %s",
                product,
                area,
                cause.value,
                detail,
            )
        return DeploymentLivenessReport(DeploymentLiveness.UNKNOWN, unknown_cause=cause)


def _is_plain_name(value: str) -> bool:
    """Reject anything that could step outside ``models/`` when joined."""
    text = str(value or "")
    return bool(text) and text not in {".", ".."} and "/" not in text and "\\" not in text and Path(text).name == text


def _normalized_sha256(value: object) -> str:
    text = str(value or "").strip().lower()
    return text if _SHA256_RE.fullmatch(text) else ""


def _read_deployed_model(manifest_path: Path) -> ModelIdentity:
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("manifest is not a mapping")
    version = str(payload.get("deployed_version") or "").strip()
    weight_sha256 = _normalized_sha256(payload.get("weight_sha256"))
    if not version or not weight_sha256:
        raise ValueError("manifest lacks deployed_version or a valid weight_sha256")
    return ModelIdentity(version=version, weight_sha256=weight_sha256)


def _pinned_yolo_model(release: Any) -> ModelIdentity | None:
    for component in getattr(release, "components", ()):
        if component.kind != _YOLO:
            continue
        weight_sha256 = _normalized_sha256(component.artifact_sha256)
        version = str(component.version or "").strip()
        return ModelIdentity(version=version, weight_sha256=weight_sha256) if weight_sha256 and version else None
    return None
