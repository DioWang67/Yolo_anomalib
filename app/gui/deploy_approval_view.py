"""What the 新模型 page says about a candidate that is waiting for approval.

The training side records the candidate in the job's status (weights, sha256,
evaluation result, report; Yolo11_auto_train ``operator_approval``). This turns
it into the few lines an engineer approves on. Pure, so it is tested without Qt.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

_METRICS = (("precision", "precision"), ("recall", "recall"), ("map50", "mAP50"), ("map50_95", "mAP50-95"))

_TEXT = {
    "zh": {
        "verdict": "評估通過，可以部署（{split} 切分、信心門檻 {conf}）。",
        "verdict_bare": "評估通過，可以部署。",
        "evidence": "評估用了 {originals} 張原圖（含增強共 {images} 張）；原圖拍自幾片板子，系統無法確認。",
        "evidence_unknown": "評估用的原圖數沒有記錄。",
        "metric": "{name} {value:.3f}（門檻 ≥ {threshold:.3f}）",
        "metric_bare": "{name} {value:.3f}",
        "weakest": "最弱的類別：{name}（recall {recall:.3f}、precision {precision:.3f}）",
        "weights": "評估的權重：{file}（{sha}）",
        "until": "按「同意部署」才會部署；在那之前，產線與模型都不會改變。",
    },
    "en": {
        "verdict": "The evaluation passed; it can be deployed ({split} split, confidence {conf}).",
        "verdict_bare": "The evaluation passed; it can be deployed.",
        "evidence": (
            "Evaluated on {originals} original photos ({images} images with augmented copies); "
            "the system cannot tell how many boards they show."
        ),
        "evidence_unknown": "The number of original photos evaluated was not recorded.",
        "metric": "{name} {value:.3f} (threshold ≥ {threshold:.3f})",
        "metric_bare": "{name} {value:.3f}",
        "weakest": "Weakest class: {name} (recall {recall:.3f}, precision {precision:.3f})",
        "weights": "Evaluated weights: {file} ({sha})",
        "until": "Nothing is deployed until you approve; the line and its models stay as they are.",
    },
}


def candidate_sha(candidate: Mapping[str, Any]) -> str:
    """The first 12 characters of the candidate weights' sha256."""
    return str(candidate.get("weights_sha256") or "")[:12]


def candidate_report(candidate: Mapping[str, Any]) -> Path | None:
    """The candidate's full report, when it was recorded and still exists."""
    value = str(candidate.get("report") or "").strip()
    path = Path(value) if value else None
    return path if path is not None and path.is_file() else None


def approval_summary_lines(candidate: Mapping[str, Any], language: str) -> list[str]:
    """The lines shown for a job awaiting approval."""
    text = _TEXT.get(language, _TEXT["en"])
    evaluation = candidate.get("evaluation") if isinstance(candidate.get("evaluation"), Mapping) else {}
    split, conf = evaluation.get("split"), evaluation.get("conf")
    lines = [
        text["verdict"].format(split=split, conf=f"{float(conf):.2f}")
        if split is not None and conf is not None
        else text["verdict_bare"],
        _evidence_line(evaluation, text),
    ]
    metrics = evaluation.get("metrics") or {}
    thresholds = evaluation.get("thresholds") or {}
    parts = []
    for key, name in _METRICS:
        if key not in metrics:
            continue
        if key in thresholds:
            parts.append(text["metric"].format(name=name, value=float(metrics[key]), threshold=float(thresholds[key])))
        else:
            parts.append(text["metric_bare"].format(name=name, value=float(metrics[key])))
    if parts:
        lines.append("、".join(parts) if language == "zh" else ", ".join(parts))
    weakest = _weakest_class(evaluation.get("per_class") or {})
    if weakest is not None:
        name, values = weakest
        lines.append(
            text["weakest"].format(
                name=name, recall=float(values.get("recall", 0)), precision=float(values.get("precision", 0))
            )
        )
    weights = str(candidate.get("weights") or "")
    if weights:
        lines.append(text["weights"].format(file=Path(weights).name, sha=candidate_sha(candidate)))
    lines.append(text["until"])
    return lines


def _evidence_line(evaluation: Mapping[str, Any], text: Mapping[str, str]) -> str:
    """How many original photos the verdict rests on; augmented copies are not separate evidence."""
    images, originals = evaluation.get("evaluated_images"), evaluation.get("evaluated_originals")
    if images is None or originals is None:
        return text["evidence_unknown"]
    return text["evidence"].format(originals=int(originals), images=int(images))


def _weakest_class(per_class: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]] | None:
    """The class with the lowest recall: a missed part is what the line check catches."""
    rows = [(str(name), values) for name, values in per_class.items() if isinstance(values, Mapping)]
    if not rows:
        return None
    return min(rows, key=lambda row: (float(row[1].get("recall", 0)), float(row[1].get("precision", 0))))
