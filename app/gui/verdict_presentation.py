"""Turn a detection result into what the operator's verdict column shows.

Pure functions, no Qt: the verdict column is the line's primary instruction,
so its wording is tested on plain data rather than through rendered widgets.

The rows read the same evidence as the existing fail-reason banner and the
customer message (``core.services.results.customer_message``), so the detail
list cannot name a component that the duplicate filter removed, and a colour
swap is described the same way everywhere it appears.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.gui.i18n import normalize_language, tr
from core.services.results.customer_message import (
    COLOR_FAILURE_LOW_CONFIDENCE,
    COLOR_FAILURE_MISMATCH,
    build_customer_message,
    classify_color_check_failure,
    reportable_color_failures,
)
from core.services.results.position_summary import (
    format_fixture_shift_hint,
    summarize_position_records,
)
from core.types import DetectionResult

_PASS = frozenset({"PASS"})
_FAIL = frozenset({"FAIL", "DETECTION_FAIL"})
_ERROR = frozenset({"ERROR", "INFERENCE_ERROR"})
_RUNNING = frozenset({"RUNNING", "RUNNING..."})
_LIST_LIMIT = 3


@dataclass(frozen=True)
class VerdictHeadline:
    """The big lamp: a tone name from ``app.gui.theme`` and its word."""

    tone: str
    title: str


@dataclass(frozen=True)
class VerdictRow:
    """One check in the detail list."""

    check: str
    label: str
    ok: bool
    text: str


def verdict_headline(status: str, language: str) -> VerdictHeadline:
    """Map a pipeline status onto the operator's lamp.

    ``FAIL`` and ``DETECTION_FAIL`` both read NG: which internal stage failed
    is in the detail rows, not in the instruction to the operator.
    """
    lang = normalize_language(language)
    normalized = str(status or "").strip().upper()
    if normalized in _PASS:
        return VerdictHeadline("ok", tr(lang, "verdict_ok"))
    if normalized in _FAIL:
        return VerdictHeadline("ng", tr(lang, "verdict_ng"))
    if normalized in _ERROR:
        return VerdictHeadline("warn", tr(lang, "verdict_error"))
    if normalized in _RUNNING:
        return VerdictHeadline("info", tr(lang, "verdict_running"))
    if normalized == "AUTO":
        return VerdictHeadline("info", tr(lang, "verdict_auto"))
    if normalized in {"", "READY"}:
        return VerdictHeadline("neutral", tr(lang, "verdict_ready"))
    return VerdictHeadline("neutral", normalized)


def idle_hint(status: str, language: str) -> str:
    """The line under the lamp when there is no result to explain."""
    lang = normalize_language(language)
    normalized = str(status or "").strip().upper()
    if normalized in _RUNNING:
        return tr(lang, "verdict_running_hint")
    if normalized == "AUTO":
        return tr(lang, "verdict_auto_hint")
    if normalized in _ERROR:
        return tr(lang, "verdict_error_hint")
    return tr(lang, "verdict_ready_hint")


def verdict_subtitle(result: DetectionResult, language: str) -> str:
    """One short line under the lamp: what happened."""
    lang = normalize_language(language)
    if lang == "zh":
        return build_customer_message(result).headline
    if result.status in _PASS:
        return tr(lang, "verdict_ok_hint")
    if result.status in _ERROR:
        return tr(lang, "verdict_error")
    failing = [row for row in build_verdict_rows(result, lang) if not row.ok]
    return failing[0].label if failing else tr(lang, "verdict_ng")


def verdict_next_action(result: DetectionResult, language: str) -> str:
    """What the operator should do about an NG; empty for a pass.

    Read after the detail rows (where it is shown), so it can be an
    instruction rather than a restatement of what failed.
    """
    if result.status in _PASS:
        return ""
    lang = normalize_language(language)
    if lang == "zh":
        return build_customer_message(result).action
    if result.status in _ERROR:
        return tr(lang, "verdict_error_hint")
    return tr(lang, "next_action_reinspect")


def build_verdict_rows(
    result: DetectionResult,
    language: str,
) -> tuple[VerdictRow, ...]:
    """List each check that ran, in the order an operator fixes them.

    An NG always carries at least one failing row: when no individual check
    explains it, a ``reason`` row carries the pipeline's own error text.
    """
    lang = normalize_language(language)
    if result.status == "INFERENCE_ERROR":
        return (
            VerdictRow(
                "system",
                tr(lang, "row_system"),
                False,
                str(result.error or tr(lang, "unknown_reason")),
            ),
        )

    rows: list[VerdictRow] = []
    for builder in (
        _sequence_row,
        _color_row,
        _count_row,
        _position_row,
        _alignment_row,
        _anomaly_row,
    ):
        row = builder(result, lang)
        if row is not None:
            rows.append(row)

    if result.status in _FAIL and all(row.ok for row in rows):
        rows.append(
            VerdictRow(
                "reason",
                tr(lang, "row_reason"),
                False,
                str(result.error or tr(lang, "unknown_reason")),
            )
        )
    return tuple(rows)


# -- individual checks ---------------------------------------------------------


def _join(lang: str, values: Sequence[object]) -> str:
    shown = [str(value) for value in values[:_LIST_LIMIT]]
    suffix = "…" if len(values) > _LIST_LIMIT else ""
    return tr(lang, "list_separator").join(shown) + suffix


def _sequence_row(result: DetectionResult, lang: str) -> VerdictRow | None:
    check = result.sequence_check
    if not isinstance(check, dict) or not check:
        return None
    label = tr(lang, "row_sequence")
    expected = _as_list(check.get("expected"))
    observed = _as_list(check.get("observed"))
    if check.get("is_ok", True):
        count = len(observed) or len(expected)
        return VerdictRow(
            "sequence",
            label,
            True,
            tr(lang, "row_sequence_ok").format(count=count),
        )
    if len(expected) != len(observed):
        return VerdictRow(
            "sequence",
            label,
            False,
            tr(lang, "row_sequence_length").format(
                expected=len(expected),
                observed=len(observed),
            ),
        )
    wrong = [
        index
        for index, (want, got) in enumerate(
            zip(expected, observed, strict=True), start=1
        )
        if want != got
    ]
    if not wrong:
        return VerdictRow(
            "sequence", label, False, tr(lang, "sequence_order_error")
        )
    return VerdictRow(
        "sequence",
        label,
        False,
        tr(lang, "row_sequence_swapped").format(
            positions=_join(lang, wrong),
            expected=_join(lang, [expected[i - 1] for i in wrong]),
        ),
    )


def _color_row(result: DetectionResult, lang: str) -> VerdictRow | None:
    check = result.color_check
    if not isinstance(check, dict) or not check:
        return None
    label = tr(lang, "row_color")
    if check.get("is_ok", True):
        return VerdictRow(
            "color",
            label,
            True,
            tr(lang, "row_color_ok").format(
                count=_visible_color_item_count(result)
            ),
        )
    failures = [
        color_check_failure_text(item, lang)
        for item in reportable_color_failures(result)
    ]
    text = _join(lang, failures) if failures else tr(lang, "color_error")
    return VerdictRow("color", label, False, text)


def _count_row(result: DetectionResult, lang: str) -> VerdictRow | None:
    missing = list(result.missing_items or [])
    unexpected = list(result.unexpected_items or [])
    items = list(result.items or [])
    if not (items or missing or unexpected):
        return None
    label = tr(lang, "row_count")
    problems: list[str] = []
    if missing:
        problems.append(
            tr(lang, "row_count_missing").format(items=_join(lang, missing))
        )
    if unexpected:
        problems.append(
            tr(lang, "row_count_unexpected").format(
                items=_join(lang, unexpected)
            )
        )
    if problems:
        return VerdictRow("count", label, False, "；".join(problems))
    return VerdictRow(
        "count",
        label,
        True,
        tr(lang, "row_count_ok").format(count=len(items)),
    )


def _position_row(result: DetectionResult, lang: str) -> VerdictRow | None:
    summary = summarize_position_records(
        [{"label": item.label, **item.metadata} for item in (result.items or [])]
    )
    if summary.total_with_position <= 0:
        return None
    label = tr(lang, "row_position")
    if summary.fail_count <= 0:
        return VerdictRow(
            "position",
            label,
            True,
            tr(lang, "all_positions_ok").format(count=summary.correct_count),
        )
    text = (
        f"{tr(lang, 'position_offset')}："
        f"{_join(lang, [issue.label for issue in summary.issues])}"
    )
    fixture_hint = format_fixture_shift_hint(summary)
    if fixture_hint:
        text = f"{text}（{fixture_hint}）"
    return VerdictRow("position", label, False, text)


def _alignment_row(result: DetectionResult, lang: str) -> VerdictRow | None:
    """Only a failure is listed: a passing alignment is not an instruction."""
    quality = (result.metadata or {}).get("alignment_quality")
    if not isinstance(quality, dict) or not quality.get("enabled"):
        return None
    if quality.get("is_ok", True):
        return None
    issues = [
        alignment_issue_label(str(issue), lang)
        for issue in (quality.get("issues") or [])
    ]
    text = _join(lang, issues) if issues else tr(lang, "position_offset")
    return VerdictRow("alignment", tr(lang, "row_alignment"), False, text)


def _anomaly_row(result: DetectionResult, lang: str) -> VerdictRow | None:
    """Anomaly models have no components to count; show their score."""
    if result.anomaly_score is None or result.items:
        return None
    try:
        score = f"{float(result.anomaly_score):.3f}"
    except (TypeError, ValueError):
        score = str(result.anomaly_score)
    return VerdictRow(
        "anomaly",
        tr(lang, "row_anomaly"),
        result.status in _PASS,
        tr(lang, "row_anomaly_score").format(score=score),
    )


def _visible_color_item_count(result: DetectionResult) -> int:
    """Colour items that belong to a component still on the board."""
    check: dict[str, Any] = result.color_check or {}
    effective = {
        _safe_int(item.metadata.get("source_index", position))
        for position, item in enumerate(result.items or [])
    }
    count = 0
    for position, item in enumerate(check.get("items") or []):
        if not isinstance(item, dict):
            continue
        index = _safe_int(item.get("index", position))
        if index is not None and (not effective or index in effective):
            count += 1
    return count


_ALIGNMENT_ISSUE_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "insufficient_alignment_sources": "Insufficient alignment sources",
        "insufficient_alignment_inliers": "Insufficient alignment inliers",
        "alignment_dx_out_of_range": "Horizontal shift out of range",
        "alignment_dy_out_of_range": "Vertical shift out of range",
        "alignment_shift_out_of_range": "Board shift out of range",
    },
    "zh": {
        "insufficient_alignment_sources": "可用對位特徵不足",
        "insufficient_alignment_inliers": "對位特徵一致性不足",
        "alignment_dx_out_of_range": "水平偏移超出範圍",
        "alignment_dy_out_of_range": "垂直偏移超出範圍",
        "alignment_shift_out_of_range": "整板偏移超出範圍",
    },
}


def alignment_issue_label(issue: str, language: str = "en") -> str:
    """Return localized text for an alignment-quality issue code."""
    lang = normalize_language(language)
    labels = _ALIGNMENT_ISSUE_LABELS.get(lang, _ALIGNMENT_ISSUE_LABELS["en"])
    return labels.get(issue, issue)


def color_item_label(item: dict[str, object], language: str) -> str:
    """Return a localized label for a serialized color-check item."""
    label = item.get("class_name") or item.get("class")
    if label:
        return str(label)
    key = "full_frame" if item.get("index") == -1 else "unknown_item"
    return tr(normalize_language(language), key)


def color_check_failure_text(item: dict[str, object], language: str) -> str:
    """Return a localized description of one failed color-check item.

    Shares its classification with the main verdict message
    (:func:`core.services.results.customer_message.classify_color_check_failure`)
    so a colour swap and a confidence shortfall read the same in every view.
    """
    description = classify_color_check_failure(item)
    lang = normalize_language(language)
    if description.kind == COLOR_FAILURE_MISMATCH:
        return tr(lang, "color_mismatch").format(
            class_name=description.class_name,
            predicted=description.predicted_color,
        )
    if description.kind == COLOR_FAILURE_LOW_CONFIDENCE:
        return tr(lang, "color_low_confidence").format(
            class_name=description.class_name
        )
    return color_item_label(item, language)


def _safe_int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[call-overload]
    except (TypeError, ValueError):
        return None


def _as_list(value: object) -> list[object]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return []
