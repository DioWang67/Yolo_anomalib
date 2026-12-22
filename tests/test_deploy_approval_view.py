from __future__ import annotations

from app.gui.deploy_approval_view import approval_summary_lines, candidate_report, candidate_sha

CANDIDATE = {
    "weights": "D:/runs/NewPCB/A/train/weights/best.pt",
    "weights_sha256": "0123456789abcdef" * 4,
    "report": "",
    "evaluation": {
        "passed": True,
        "metrics": {"precision": 0.97, "recall": 0.95, "map50": 0.98, "map50_95": 0.71},
        "thresholds": {"precision": 0.8, "recall": 0.9, "map50": 0.8, "map50_95": 0.5, "max_regression": 0.02},
        "per_class": {
            "C22A": {"precision": 0.93, "recall": 1.0},
            "J3": {"precision": 1.0, "recall": 0.9},
        },
        "split": "test",
        "conf": 0.4,
    },
}


def test_the_summary_says_deployable_with_numbers_against_thresholds():
    lines = approval_summary_lines(CANDIDATE, "zh")

    assert lines[0] == "評估通過，可以部署（test 切分、信心門檻 0.40）。"
    assert "recall 0.950（門檻 ≥ 0.900）" in lines[2]
    assert "mAP50-95 0.710（門檻 ≥ 0.500）" in lines[2]
    assert lines[3] == "最弱的類別：J3（recall 0.900、precision 1.000）"
    assert lines[4] == "評估的權重：best.pt（0123456789ab）"
    assert "按「同意部署」才會部署" in lines[-1]


def test_the_english_summary_mirrors_it():
    lines = approval_summary_lines(CANDIDATE, "en")

    assert lines[0].startswith("The evaluation passed")
    assert "Weakest class: J3" in lines[3]


def test_the_summary_says_how_many_originals_the_judgement_rests_on():
    """Augmented copies are not independent evidence (TrialPCB: test=99 was 10 photos)."""
    evaluation = {**CANDIDATE["evaluation"], "evaluated_images": 99, "evaluated_originals": 10}

    lines = approval_summary_lines({**CANDIDATE, "evaluation": evaluation}, "zh")

    assert lines[1] == "評估用了 10 張原圖（含增強共 99 張）；原圖拍自幾片板子，系統無法確認。"


def test_unrecorded_originals_are_said_not_hidden():
    assert approval_summary_lines(CANDIDATE, "zh")[1] == "評估用的原圖數沒有記錄。"
    assert approval_summary_lines(CANDIDATE, "en")[1] == "The number of original photos evaluated was not recorded."


def test_a_candidate_without_details_still_reads_as_awaiting_approval():
    lines = approval_summary_lines({}, "zh")

    assert lines == [
        "評估通過，可以部署。",
        "評估用的原圖數沒有記錄。",
        "按「同意部署」才會部署；在那之前，產線與模型都不會改變。",
    ]


def test_the_report_is_offered_only_when_it_exists(tmp_path):
    report = tmp_path / "report.md"
    assert candidate_report({"report": str(report)}) is None
    report.write_text("# report", encoding="utf-8")
    assert candidate_report({"report": str(report)}) == report
    assert candidate_report({}) is None


def test_the_sha_shown_is_a_prefix():
    assert candidate_sha(CANDIDATE) == "0123456789ab"
