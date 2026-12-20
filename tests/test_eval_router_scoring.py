"""Offline checks for tests/eval_router.py: the labels and the scoring, no LLM calls.

The live eval's numbers go into the README, so its arithmetic and its answer key are
tested like production code: a typo in an expected target would otherwise fail a
correct router, quietly.
"""

from pathlib import Path

import pandas as pd
import pytest

from autods.nodes.profiler import fit_to_budget, profile_dataset
from autods.nodes.router import validate_decision
from autods.state import TaskDecision
from tests.eval_router import (
    CASES,
    UNSUPPORTED,
    EvalCase,
    calibration,
    case_path,
    derive,
    failure_kind,
    is_correct,
    rejected_target,
    run_record,
    sanity_effect,
    scope_scores,
    summarize,
)

TASK_TYPES = {"binary_classification", "multiclass_classification", "regression", UNSUPPORTED}


@pytest.fixture(scope="module")
def derived(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("derived")
    derive(out)
    return out


# --- The answer key -----------------------------------------------------------------------


def test_case_names_are_unique_and_v1_is_kept_whole() -> None:
    names = [c.name for c in CASES]
    assert len(names) == len(set(names))
    assert sum(c.category == "explicit" for c in CASES) == 10  # v1, comparable with Phase 2


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
def test_every_expected_target_is_a_real_column(case: EvalCase, derived: Path) -> None:
    path = case_path(case, derived)
    columns = set(pd.read_csv(path, nrows=0).columns)

    assert set(case.expected_task_types) <= TASK_TYPES
    if case.expected_task_types == [UNSUPPORTED]:
        assert case.expected_targets == []  # nothing to score
    else:
        assert case.expected_targets, "an in-scope case must name its target"
        assert set(case.expected_targets) <= columns


WIDE = [c for c in CASES if c.category == "wide_table"]


@pytest.mark.parametrize("case", WIDE, ids=lambda c: c.name)
def test_wide_table_targets_are_named_but_have_no_detail(case: EvalCase, derived: Path) -> None:
    # The category's premise: the router gets only the target's name -- no statistics,
    # no candidate hint. If a profiler change starts showing these columns in detail,
    # this fails on purpose: the category then measures something else.
    profile = fit_to_budget(profile_dataset(pd.read_csv(case_path(case, derived)), None))
    shown = {c.name for c in profile.columns}

    assert profile.columns_truncated
    assert not set(case.expected_targets) & shown
    assert not set(case.expected_targets) & set(profile.target_candidates)
    assert set(case.expected_targets) <= set(profile.columns_without_detail)


def test_plant_table_hides_its_target_mid_file(derived: Path) -> None:
    columns = list(pd.read_csv(derived / "derived_wide_plant.csv", nrows=0).columns)
    assert len(columns) == 300
    assert columns.index("yield_pct") == 150  # column 151: neither first nor last


def test_derived_data_is_the_same_every_run(derived: Path, tmp_path: Path) -> None:
    derive(tmp_path)
    for path in sorted(derived.glob("derived_*.csv")):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), path.name


def test_synthetic_labels_are_imbalanced_as_described(derived: Path) -> None:
    fraud = pd.read_csv(derived / "derived_transactions.csv")["is_fraud"].mean()
    churn = (pd.read_csv(derived / "derived_churn.csv")["churned"] == "yes").mean()
    assert fraud == pytest.approx(0.04, abs=0.005)
    assert churn == pytest.approx(0.25, abs=0.005)


# --- Scoring ------------------------------------------------------------------------------

COUNT = EvalCase(
    name="count",
    category="adversarial",
    file="planets.csv",
    description="d",
    expected_task_types=["regression", "multiclass_classification"],
    expected_targets=["number"],
)
REFUSE = EvalCase(
    name="refuse",
    category="out_of_scope",
    file="flights.csv",
    description="d",
    expected_task_types=[UNSUPPORTED],
    expected_targets=[],
)


def test_any_defensible_answer_is_correct() -> None:
    assert is_correct(COUNT, ("regression", "number"))
    assert is_correct(COUNT, ("multiclass_classification", "number"))
    assert not is_correct(COUNT, ("regression", "year"))  # right task, wrong column
    assert not is_correct(COUNT, ("binary_classification", "number"))
    assert not is_correct(COUNT, None)  # the router gave no decision
    assert is_correct(REFUSE, (UNSUPPORTED, "anything"))  # target not scored
    assert not is_correct(REFUSE, ("regression", "passengers"))


def _run(should_refuse: bool, refused: bool, **extra: object) -> dict:
    return {"should_refuse": should_refuse, "refused": refused, **extra}


def test_scope_counts_both_kinds_of_mistake() -> None:
    runs = [
        _run(True, True),
        _run(True, True),
        _run(True, False),  # impossible work let through
        _run(False, True),  # valid work turned away
        _run(False, False),
    ]
    scores = scope_scores(runs)
    assert (scores["refused_correctly"], scores["refused_wrongly"]) == (2, 1)
    assert scores["accepted_wrongly"] == 1
    assert scores["precision"] == pytest.approx(2 / 3)
    assert scores["recall"] == pytest.approx(2 / 3)


def test_scope_without_refusals_has_no_precision() -> None:
    assert scope_scores([_run(False, False)])["precision"] is None


def test_calibration_bands_and_ece_by_hand() -> None:
    runs = [
        {"confidence": 0.95, "correct": True},
        {"confidence": 0.95, "correct": False},  # band 0.9-1.0: conf 0.95, acc 0.5
        {"confidence": 0.70, "correct": True},  # band 0.6-0.8: conf 0.70, acc 1.0
        {"confidence": None, "correct": False},  # no decision: not in calibration
    ]
    cal = calibration(runs)
    assert [(b["band"], b["runs"]) for b in cal["bands"]] == [("0.6-0.8", 1), ("0.9-1.0", 2)]
    # ECE = 1/3 * |1.0 - 0.70| + 2/3 * |0.5 - 0.95| = 0.1 + 0.3
    assert cal["ece"] == pytest.approx(0.4)
    assert cal["mean_confidence_correct"] == pytest.approx(0.825)
    assert cal["mean_confidence_wrong"] == pytest.approx(0.95)


def test_sanity_effect_counts_fixes_and_breaks() -> None:
    runs = [
        {"raw": ("binary_classification", "y"), "final": ("multiclass_classification", "y"),
         "raw_correct": False, "correct": True},  # fixed
        {"raw": ("regression", "y"), "final": ("multiclass_classification", "y"),
         "raw_correct": True, "correct": False},  # broke
        {"raw": ("regression", "y"), "final": ("regression", "y"),
         "raw_correct": True, "correct": True},  # untouched
    ]  # fmt: skip
    assert sanity_effect(runs) == {"changed": 2, "fixed": 1, "broke": 1}


def _decision(task: str, target: str, confidence: float = 0.9) -> TaskDecision:
    return TaskDecision(
        task_type=task,
        target_column=target,
        reasoning="r",
        confidence=confidence,
        unsupported_reason="out of scope" if task == UNSUPPORTED else None,
    )


def test_run_record_scores_a_run_and_treats_no_decision_as_a_refusal() -> None:
    good = run_record(COUNT, {"task_decision": _decision("regression", "number"),
                              "token_cost_usd": 0.001}, {})  # fmt: skip
    assert good["correct"] and good["task_ok"] and good["target_ok"]
    assert not good["refused"] and good["cost_usd"] == 0.001

    failed = run_record(COUNT, {"task_decision": None, "warnings": ["Routing failed"]}, {})
    assert failed["final"] is None and failed["refused"] and not failed["correct"]
    assert failed["confidence"] is None

    fixed = run_record(
        COUNT,
        {"task_decision": _decision("binary_classification", "number")},
        {"task_decision": _decision("multiclass_classification", "number", 0.5)},
    )
    assert not fixed["raw_correct"] and fixed["correct"] and fixed["confidence"] == 0.5


def _real_rejection_warning(target: str) -> str:
    """The warning router_node writes when validate_decision refuses a hidden target."""
    profile = profile_dataset(pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}), None)
    with pytest.raises(ValueError) as exc:
        validate_decision(_decision("regression", target), profile, None)
    return f"Routing failed: {exc.value}"


def test_rejected_target_reads_the_routers_real_message() -> None:
    # Built from the real error, so a reworded message breaks this test, not the eval.
    assert rejected_target(["other", _real_rejection_warning("GarageCars")]) == "GarageCars"
    assert rejected_target(["Routing failed: API timeout"]) is None
    assert rejected_target([]) is None


def test_a_hidden_target_the_model_named_is_told_apart_from_other_failures() -> None:
    routed = {"task_decision": None, "warnings": [_real_rejection_warning("number")]}
    record = run_record(COUNT, routed, {})
    assert record["rejected_target"] == "number"
    assert record["failure"] == "hidden_target_rejected"
    assert record["refused"]  # the graph still ends early, as with any missing decision

    assert failure_kind(COUNT, None, "year") == "target_rejected"
    assert failure_kind(COUNT, None, None) == "router_failed"
    assert failure_kind(COUNT, (UNSUPPORTED, ""), None) == "refused"
    assert failure_kind(COUNT, ("binary_classification", "number"), None) == "wrong_task_type"
    assert failure_kind(COUNT, ("regression", "year"), None) == "wrong_target"
    assert failure_kind(COUNT, ("regression", "number"), None) is None
    assert failure_kind(REFUSE, ("regression", "passengers"), None) == "wrong_task_type"


def test_summary_votes_per_case_and_groups_by_category() -> None:
    ok = {"task_decision": _decision("regression", "number")}
    wrong = {"task_decision": _decision("regression", "year")}
    runs = [run_record(COUNT, ok, {}), run_record(COUNT, ok, {}), run_record(COUNT, wrong, {})]
    runs += [run_record(REFUSE, {"task_decision": _decision(UNSUPPORTED, "x")}, {})] * 3

    summary = summarize([COUNT, REFUSE], runs)

    assert summary["cases_passed"] == 2  # COUNT passes 2 of 3 by majority
    assert summary["stable_cases"] == 1  # COUNT's runs disagree
    assert summary["run_accuracy"] == pytest.approx(5 / 6)
    assert summary["target_accuracy_in_scope"] == pytest.approx(2 / 3)
    assert summary["by_category"]["adversarial"] == {
        "cases_passed": 1,
        "cases": 1,
        "run_accuracy": pytest.approx(2 / 3),
    }
    assert summary["scope"]["recall"] == 1.0
    assert summary["failures"] == {"wrong_target": 1}
