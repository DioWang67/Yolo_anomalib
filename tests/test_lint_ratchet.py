"""The guardrail lint ratchet: findings may fall, never rise, and noqa does not hide them."""

from __future__ import annotations

import json

import pytest

from tools import lint_ratchet
from tools.lint_ratchet import Change, RatchetError, compare, count_findings, load_baseline


def finding(root, relative, code):
    return {"filename": str(root / relative), "code": code}


def test_findings_are_counted_per_file_and_rule(tmp_path) -> None:
    findings = [
        finding(tmp_path, "core/a.py", "BLE001"),
        finding(tmp_path, "core/a.py", "BLE001"),
        finding(tmp_path, "core/a.py", "C901"),
        finding(tmp_path, "tests/b.py", "S110"),
    ]

    assert count_findings(findings, tmp_path) == {
        "core/a.py": {"BLE001": 2, "C901": 1},
        "tests/b.py": {"S110": 1},
    }


def test_a_file_ruff_cannot_parse_still_counts(tmp_path) -> None:
    assert count_findings([finding(tmp_path, "core/a.py", None)], tmp_path) == {
        "core/a.py": {"syntax-error": 1}
    }


def test_one_more_finding_in_a_file_is_worse() -> None:
    worse, better = compare({"core/a.py": {"BLE001": 2}}, {"core/a.py": {"BLE001": 3}})

    assert worse == [Change("core/a.py", "BLE001", 2, 3)]
    assert better == []


def test_a_new_file_with_a_finding_is_worse() -> None:
    worse, _ = compare({}, {"core/new.py": {"S110": 1}})

    assert worse == [Change("core/new.py", "S110", 0, 1)]


def test_moving_a_finding_to_another_rule_in_the_same_file_is_still_worse() -> None:
    worse, better = compare({"core/a.py": {"S110": 1}}, {"core/a.py": {"BLE001": 1}})

    assert worse == [Change("core/a.py", "BLE001", 0, 1)]
    assert better == [Change("core/a.py", "S110", 1, 0)]


def test_a_fixed_finding_is_reported_so_the_baseline_gets_lowered() -> None:
    worse, better = compare({"core/a.py": {"C901": 2}, "core/gone.py": {"S110": 1}}, {"core/a.py": {"C901": 1}})

    assert worse == []
    assert better == [Change("core/a.py", "C901", 2, 1), Change("core/gone.py", "S110", 1, 0)]


def test_unchanged_counts_pass() -> None:
    counts = {"core/a.py": {"BLE001": 2, "C901": 1}}

    assert compare(counts, counts) == ([], [])


def test_noqa_comments_cannot_hide_a_finding() -> None:
    assert "--ignore-noqa" in lint_ratchet.ruff_command()


def write_baseline(path, **overrides) -> None:
    document = lint_ratchet.baseline_document("0.14.10", {"core/a.py": {"C901": 1}})
    document.update(overrides)
    path.write_text(json.dumps(document), encoding="utf-8")


def test_the_baseline_loads_when_rules_paths_and_ruff_match(tmp_path) -> None:
    write_baseline(tmp_path / "b.json")

    assert load_baseline(tmp_path / "b.json", "0.14.10") == {"core/a.py": {"C901": 1}}


@pytest.mark.parametrize(
    "overrides",
    [{"rules": ["C901"]}, {"paths": ["core"]}, {"ruff": "0.16.0"}],
    ids=["other-rules", "other-paths", "other-ruff"],
)
def test_a_baseline_counted_differently_is_refused(tmp_path, overrides) -> None:
    write_baseline(tmp_path / "b.json", **overrides)

    with pytest.raises(RatchetError):
        load_baseline(tmp_path / "b.json", "0.14.10")


def test_a_missing_baseline_says_how_to_create_one(tmp_path) -> None:
    with pytest.raises(RatchetError, match="--update"):
        load_baseline(tmp_path / "missing.json", "0.14.10")
