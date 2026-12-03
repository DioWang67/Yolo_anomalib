"""Keep the guardrail lint findings from growing, file by file.

The guardrail rules catch swallowed exceptions, oversized functions and
hard-coded secrets. On 2026-12-02 the existing code already had hundreds of
findings: too many to fix in one go, and silencing each with ``# noqa`` would
only hide them. So CI counts findings per (file, rule) and fails when

* a count rises above ``lint_baseline.json`` (new code added a finding), or
* a count falls below it and the baseline was not lowered too. Left alone, that
  slack could be spent again later without anyone noticing.

``# noqa`` is ignored on purpose: a suppression comment is not a way past this
gate. A justified new exception, such as a catch-all at a thread boundary, is
made by raising its count with ``--update``, which shows up in review.

Per-file ignores in ``pyproject.toml`` still apply (tests may hold fake tokens).
This file is kept identical, apart from ``PATHS``, in both repos: yolo11_inference
``tools/`` and Yolo11_auto_train ``scripts/``.

Usage, from the repo root::

    python <this file>            # check, as CI does
    python <this file> --update   # rewrite the baseline after fixing code
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(__file__).with_name("lint_baseline.json")
PATHS = ("core", "app", "camera", "tools", "tests")
RULES = (
    "BLE001",  # except Exception without re-raising or logging the traceback
    "C901",  # cyclomatic complexity above 10
    "E722",  # bare except
    "PLR0912",  # more than 12 branches in one function
    "PLR0915",  # more than 50 statements in one function
    "S105",  # hard-coded password / token string
    "S106",  # hard-coded password passed as an argument
    "S107",  # hard-coded password as a default argument
    "S110",  # try / except Exception / pass
    "S112",  # try / except Exception / continue
)

Counts = dict[str, dict[str, int]]  # file -> rule -> findings


class RatchetError(RuntimeError):
    """ruff could not run, or the baseline does not belong to this checker."""


@dataclass(frozen=True)
class Change:
    path: str
    rule: str
    baseline: int
    current: int


def ruff_command() -> list[str]:
    return [
        sys.executable, "-m", "ruff", "check", *PATHS,
        "--select", ",".join(RULES),
        "--ignore-noqa",
        "--output-format", "json",
        "--exit-zero",
        "--no-cache",
    ]


def run_ruff(root: Path) -> list[dict]:
    completed = subprocess.run(
        ruff_command(), cwd=root, capture_output=True, text=True, encoding="utf-8", check=False
    )
    if completed.returncode != 0:
        raise RatchetError(f"ruff exited {completed.returncode}: {completed.stderr.strip()}")
    findings: list[dict] = json.loads(completed.stdout or "[]")
    return findings


def ruff_version() -> str:
    completed = subprocess.run(
        [sys.executable, "-m", "ruff", "--version"], capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise RatchetError("ruff is not installed; install the quality requirements")
    return completed.stdout.strip().split()[-1]


def count_findings(findings: list[dict], root: Path) -> Counts:
    counts: dict[str, Counter] = {}
    resolved_root = root.resolve()
    for finding in findings:
        try:
            path = Path(finding["filename"]).resolve().relative_to(resolved_root).as_posix()
        except ValueError as exc:
            raise RatchetError(f"ruff reported a file outside {resolved_root}: {finding['filename']}") from exc
        # A file ruff cannot parse has no rule code; count it so it cannot slip by.
        counts.setdefault(path, Counter())[finding.get("code") or "syntax-error"] += 1
    return {path: dict(sorted(rules.items())) for path, rules in sorted(counts.items())}


def compare(baseline: Counts, current: Counts) -> tuple[list[Change], list[Change]]:
    """Return the (file, rule) pairs that got ``(worse, better)`` than the baseline."""
    worse: list[Change] = []
    better: list[Change] = []
    for path in sorted(set(baseline) | set(current)):
        before, after = baseline.get(path, {}), current.get(path, {})
        for rule in sorted(set(before) | set(after)):
            change = Change(path, rule, before.get(rule, 0), after.get(rule, 0))
            if change.current > change.baseline:
                worse.append(change)
            elif change.current < change.baseline:
                better.append(change)
    return worse, better


def baseline_document(version: str, counts: Counts) -> dict:
    return {"ruff": version, "rules": list(RULES), "paths": list(PATHS), "counts": counts}


def load_baseline(path: Path, version: str) -> Counts:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RatchetError(f"no baseline at {path}; create it with --update") from exc
    if document.get("rules") != list(RULES) or document.get("paths") != list(PATHS):
        raise RatchetError("the baseline was made for other rules or paths; regenerate it with --update")
    if document.get("ruff") != version:
        raise RatchetError(
            f"the baseline was counted with ruff {document.get('ruff')}, this is ruff {version}; "
            "install the version pinned in the quality requirements"
        )
    counts: Counts = document["counts"]
    return counts


def total(counts: Counts) -> int:
    return sum(sum(rules.values()) for rules in counts.values())


def report(worse: list[Change], better: list[Change]) -> None:
    for change in worse:
        print(f"WORSE   {change.path}  {change.rule}: {change.baseline} -> {change.current}")
    for change in better:
        print(f"BETTER  {change.path}  {change.rule}: {change.baseline} -> {change.current}")
    script = Path(__file__).relative_to(ROOT).as_posix()
    if worse:
        print(
            "\nNew guardrail findings. Fix them. If one is a justified exception, run "
            f"`python {script} --update` and give the reason in the commit message."
        )
    elif better:
        print(f"\nFewer findings than the baseline: run `python {script} --update` and commit it.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="rewrite the baseline from the current code")
    args = parser.parse_args(argv)
    try:
        version = ruff_version()
        current = count_findings(run_ruff(ROOT), ROOT)
        if args.update:
            BASELINE.write_text(
                json.dumps(baseline_document(version, current), indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"baseline written: {total(current)} findings in {len(current)} files")
            return 0
        worse, better = compare(load_baseline(BASELINE, version), current)
    except RatchetError as exc:
        print(f"lint ratchet: {exc}", file=sys.stderr)
        return 2
    report(worse, better)
    if worse or better:
        return 1
    print(f"lint ratchet: {total(current)} findings, none above the baseline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
