"""Verify every Anomalib package shipped under ``models/`` (``--check-anomalib``).

verify_build.py runs ``yolo11_inference.exe --check-anomalib`` as a required
step: the exe never imports Anomalib on start-up, so a broken or partial bundle
would otherwise pass the build and fail on the line. Each package goes through
the same ``initialize()`` the station uses: stamp check, weights-only load,
probe re-score, and the station-input check (spec GAP-19).

The station-input check runs last, so a model it refuses has still proved that
the bundle can load and score it. Such a model is reported, not fatal: the
build is sound, and the station will refuse that model with an ERROR naming
the reason. Every other refusal fails the check.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.anomalib_station_input import AnomalibInputMismatch, station_input_transform

#: DetectionConfig.imgsz when neither the global nor the model config sets it.
_DEFAULT_IMGSZ = (640, 640)


@dataclass(frozen=True)
class PackageCheckReport:
    verified: tuple[str, ...] = ()
    #: (product/area, reason): loads and scores, but the station refuses it.
    refused: tuple[tuple[str, str], ...] = ()
    #: No checkpoint file (e.g. a Git LFS pointer): only the import was checked.
    import_only: tuple[str, ...] = ()

    def summary(self) -> str:
        """One line verify_build.py can show, then one line per refused model."""
        head = (
            f"Anomalib preflight OK (verified: {', '.join(self.verified) or 'none'}; "
            f"loads but the station refuses it: "
            f"{', '.join(scope for scope, _ in self.refused) or 'none'}; "
            f"no checkpoint file, import only: {', '.join(self.import_only) or 'none'})"
        )
        details = [f"  {scope}: {reason}" for scope, reason in self.refused]
        return "\n".join([head, *details])


def is_lfs_pointer(path: Path) -> bool:
    """A checkout without Git LFS leaves a small text pointer instead of the file."""
    if path.stat().st_size > 1024:
        return False
    return path.read_bytes().startswith(b"version https://git-lfs")


def verify_packaged_models(
    app_root: Path, initialize: Callable[..., Any]
) -> PackageCheckReport:
    """Run ``initialize`` on every ``models/*/*/anomalib`` package under ``app_root``.

    Args:
        app_root: The folder holding ``models/`` (the exe's folder when frozen).
        initialize: ``core.anomalib_lightning_inference.initialize``.

    Raises:
        Whatever ``initialize`` raises for a refusal other than the station-input
        check, with a note naming the package.
    """
    verified: list[str] = []
    refused: list[tuple[str, str]] = []
    import_only: list[str] = []
    for config_path in sorted((app_root / "models").glob("*/*/anomalib/config.yaml")):
        product, area = config_path.parts[-4], config_path.parts[-3]
        scope = f"{product}/{area}"
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        config = dict(loaded.get("anomalib_config") or {})
        model_cfg = dict(((config.get("models") or {}).get(product) or {}).get(area) or {})
        ckpt = app_root / str(model_cfg.get("ckpt_path", ""))
        if not ckpt.is_file() or is_lfs_pointer(ckpt):
            import_only.append(scope)
            continue
        model_cfg["ckpt_path"] = str(ckpt)
        config["models"] = {product: {area: model_cfg}}
        # The model config's imgsz, else DetectionConfig's default. A global
        # config.yaml imgsz would also apply at the station; none is shipped.
        station_input = station_input_transform(loaded.get("imgsz") or _DEFAULT_IMGSZ)
        try:
            initialize(config=config, product=product, area=area, station_input=station_input)
        except AnomalibInputMismatch as exc:
            refused.append((scope, str(exc)))
            continue
        except Exception as exc:
            exc.add_note(f"while verifying the Anomalib package {scope}")
            raise
        verified.append(scope)
    return PackageCheckReport(tuple(verified), tuple(refused), tuple(import_only))
