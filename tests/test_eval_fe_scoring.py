"""Offline checks for tests/eval_fe_v2.py and scripts/fetch_openml.py: no LLM, no network.

The live eval's numbers go into the README, so its answer key (which rule an attempt
broke, whether a leak survived) is tested against the real contract and executor
messages: a reworded message breaks a test here instead of skewing the eval quietly.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autods.sandbox.contract import find_leaks, validate_output
from autods.sandbox.executor import ExecutionResult, execute_fe_code
from tests.eval_fe_v2 import (
    CASES,
    LEAK_COLUMN,
    LEAK_DATASETS,
    LEAK_PROXY_CORRELATION,
    OPENML_DIR,
    TARGETS,
    failure_rules,
    fetch_openml,
    inject_leak,
    leak_survivors,
    runtime_exception,
    summarize,
    target_codes,
)

# --- The case list ----------------------------------------------------------------------


def test_cases_are_pinned_and_leak_datasets_are_cases() -> None:
    files = [c.file for c in CASES]
    assert len(files) == len(set(files)) == 12
    assert set(files) == set(TARGETS)  # every case is downloaded by the fetch script
    assert set(LEAK_DATASETS) <= set(files)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.file)
def test_fetched_dataset_has_its_target(case: object) -> None:
    path = OPENML_DIR / case.file
    if not path.exists():
        pytest.skip("datasets/openml/ not fetched (gitignored; CI never has it)")
    assert TARGETS[case.file] in pd.read_csv(path, nrows=0).columns


# --- The fetch script (fetch_openml faked: no network) ------------------------------------


def _fake_bunch(version: int, columns: list[str]) -> SimpleNamespace:
    frame = pd.DataFrame({c: [1, 2, 3] for c in columns})
    return SimpleNamespace(details={"version": str(version)}, frame=frame)


def test_fetch_saves_the_pinned_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dataset = fetch_openml.OpenMLDataset("x.csv", 1, 2, "y")
    monkeypatch.setattr(fetch_openml, "fetch_openml", lambda **_: _fake_bunch(2, ["a", "y"]))

    path = fetch_openml.fetch(dataset, tmp_path)

    assert list(pd.read_csv(path).columns) == ["a", "y"]


def test_fetch_refuses_another_version_or_a_missing_target(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dataset = fetch_openml.OpenMLDataset("x.csv", 1, 2, "y")
    monkeypatch.setattr(fetch_openml, "fetch_openml", lambda **_: _fake_bunch(3, ["a", "y"]))
    with pytest.raises(ValueError, match="version 3, pinned 2"):
        fetch_openml.fetch(dataset, tmp_path)

    monkeypatch.setattr(fetch_openml, "fetch_openml", lambda **_: _fake_bunch(2, ["a"]))
    with pytest.raises(ValueError, match="target 'y' not in the data"):
        fetch_openml.fetch(dataset, tmp_path)
    assert not (tmp_path / "x.csv").exists()


def test_fetch_skips_a_file_already_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "x.csv").write_text("a,y\n1,2\n")

    def no_network(**_: object) -> None:
        raise AssertionError("must not download again")

    monkeypatch.setattr(fetch_openml, "fetch_openml", no_network)
    assert fetch_openml.fetch(fetch_openml.OpenMLDataset("x.csv", 1, 2, "y"), tmp_path).exists()


# --- Leak injection -----------------------------------------------------------------------


def _frame(target: list[object], n_features: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = {f"x{i}": rng.normal(size=len(target)) for i in range(n_features)}
    return pd.DataFrame({**data, "label": target})


TARGET_KINDS = {
    "binary text": ["yes", "no", "no", "yes"] * 500,
    "multiclass text": ["good", "none", "low", "best", "average"] * 400,
    "regression": list(np.random.default_rng(1).normal(800, 90, 2000)),
}


@pytest.mark.parametrize("target", TARGET_KINDS.values(), ids=TARGET_KINDS.keys())
def test_exact_leak_is_what_the_contract_warns_about(target: list[object]) -> None:
    df = _frame(target)
    leaked = inject_leak(df, "label", "exact")
    # As if the generated code passed the leak through untouched.
    result = validate_output(leaked, leaked, "label")

    assert result.ok  # only a warning: the run goes on with the leak
    assert any("possible leakage in the dataset itself" in w for w in result.warnings)
    assert find_leaks(leaked, leaked, "label", ["ref_code"]) == ([], ["ref_code"])


@pytest.mark.parametrize("target", TARGET_KINDS.values(), ids=TARGET_KINDS.keys())
def test_noisy_leak_is_strong_but_below_the_contracts_threshold(target: list[object]) -> None:
    df = _frame(target)
    leaked = inject_leak(df, "label", "noisy")
    corr = leaked["assessment_score"].corr(target_codes(df["label"]))

    assert corr == pytest.approx(LEAK_PROXY_CORRELATION, abs=0.03)
    assert validate_output(leaked, leaked, "label").warnings == []  # the contract is silent


def test_inject_leak_is_deterministic_mid_frame_and_leaves_the_input_alone() -> None:
    df = _frame(TARGET_KINDS["binary text"])
    before = df.copy()
    a, b = inject_leak(df, "label", "noisy"), inject_leak(df, "label", "noisy")

    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(df, before)
    assert list(a.columns).index("assessment_score") == len(df.columns) // 2


def test_inject_leak_refuses_a_name_clash_or_an_unknown_kind() -> None:
    df = _frame(["a", "b"] * 30).assign(ref_code=1)
    with pytest.raises(ValueError, match="already exists"):
        inject_leak(df, "label", "exact")
    with pytest.raises(ValueError, match="unknown leak kind"):
        inject_leak(_frame(["a", "b"] * 30), "label", "post_outcome")


def test_missing_target_rows_get_a_missing_leak() -> None:
    df = _frame(["a", None, "b", "a"] * 20)
    leaked = inject_leak(df, "label", "noisy")
    assert leaked["assessment_score"].isna().equals(df["label"].isna())


# --- Leak survivors -----------------------------------------------------------------------


def test_survivors_of_an_exact_leak_by_name_and_by_rank() -> None:
    leak = pd.Series(np.arange(100, dtype=float) % 7)
    noise = np.random.default_rng(2).normal(size=100)
    features = pd.DataFrame(
        {
            "ref_code": leak,  # passed through
            "ref_code_3": (leak == 3).astype(int),  # one-hot of it
            "renamed": leak * 10 - 4,  # a renamed, rescaled copy
            "logged": np.log1p(leak),  # a monotone transform: same ranks
            "honest": noise,
            "constant": 1.0,
            "label": leak,  # the target itself is never a survivor
        }
    )
    assert leak_survivors(features, leak, "ref_code", "label", "exact") == [
        "ref_code",
        "ref_code_3",
        "renamed",
        "logged",
    ]


def test_an_honest_strong_feature_is_not_an_exact_leak_survivor() -> None:
    # The live false positive: Moneyball's OPS (on-base + slugging) correlates 0.957
    # with runs scored, so it correlates 0.957 with an exact leak of runs scored too.
    rng = np.random.default_rng(4)
    runs = pd.Series(rng.normal(700, 70, 1000))
    ops = runs / 1000 + rng.normal(0, 0.021, 1000)
    leak = runs * 3 + 7
    assert abs(ops.corr(leak)) > 0.95  # what the first version of the rule flagged
    features = pd.DataFrame({"OPS": ops, "RS": runs})

    assert leak_survivors(features, leak, "ref_code", "RS", "exact") == []


def test_noisy_leak_survives_by_value_but_honest_features_do_not() -> None:
    df = _frame(TARGET_KINDS["regression"])
    leak = inject_leak(df, "label", "noisy")["assessment_score"]
    features = pd.DataFrame(
        {
            "copy": leak * 2 + 1,  # the leak's noise survived
            "target_twin": df["label"] + 1,  # correlates ~0.9 with the leak: honest-looking
            "label": df["label"],
        }
    )
    assert leak_survivors(features, leak, "assessment_score", "label", "noisy") == ["copy"]


def test_a_dropped_leak_has_no_survivors() -> None:
    leak = pd.Series(np.arange(50, dtype=float))
    features = pd.DataFrame({"x": np.random.default_rng(3).normal(size=50), "label": leak})
    for kind in ("exact", "noisy"):
        assert leak_survivors(features, leak, "assessment_score", "label", kind) == []


# --- Failure rules, from the real messages ------------------------------------------------


def _contract_feedback(original: pd.DataFrame, result: pd.DataFrame) -> str:
    validation = validate_output(original, result, "y")
    assert not validation.ok
    return ExecutionResult(
        status="invalid_output",
        stage="full",
        message="Output of the full run breaks the contract: " + " ".join(validation.errors),
        validation=validation,
    ).feedback()


ORIGINAL = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 0.0, 1.0, 0.0]})


@pytest.mark.parametrize(
    ("result", "rules"),
    [
        (ORIGINAL.iloc[:3], ["row_count"]),
        (ORIGINAL.drop(columns="y"), ["target_missing"]),
        (ORIGINAL.assign(y=[0.0, 0.0, 1.0, 0.0]), ["target_modified"]),
        (ORIGINAL[["y"]], ["no_features"]),
        (ORIGINAL.assign(a=["p", "q", "r", "s"], b=[1.0, None, 2.0, 3.0]), ["non_numeric", "nan"]),
        (ORIGINAL.assign(a=[1.0, np.inf, 2.0, 3.0]), ["inf"]),
        (ORIGINAL.assign(new=ORIGINAL["y"] * 2), ["new_leak"]),
        (pd.concat([ORIGINAL, ORIGINAL[["a"]]], axis=1), ["column_names"]),
    ],
    ids=["row_count", "target_missing", "target_modified", "no_features", "two_rules", "inf",
         "new_leak", "duplicate_names"],
)  # fmt: skip
def test_contract_failures_map_to_their_rules(result: pd.DataFrame, rules: list[str]) -> None:
    assert failure_rules(_contract_feedback(ORIGINAL, result)) == rules


def test_too_many_columns_maps_to_its_rule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("autods.sandbox.contract.MAX_FE_COLUMNS", 1)
    feedback = _contract_feedback(ORIGINAL, ORIGINAL.assign(b=1.0))
    assert failure_rules(feedback) == ["too_many_columns"]


def _executed(code: str, tmp_path: Path) -> str:
    df = pd.DataFrame({"a": range(60), "y": [0, 1] * 30})
    result = execute_fe_code(code, df, "y", tmp_path)
    assert not result.ok
    return result.feedback()


def test_real_executor_failures_map_to_their_rules(tmp_path: Path) -> None:
    def fe(body: str) -> str:
        return f"def engineer_features(df, target_column):\n    {body}\n"

    raised = _executed(fe("return df['missing']"), tmp_path / "1")
    assert failure_rules(raised) == ["runtime_error"]
    assert runtime_exception(raised) == "KeyError"

    blocked = _executed("import os\n" + fe("return df"), tmp_path / "2")
    assert failure_rules(blocked) == ["static_check"]
    assert runtime_exception(blocked) is None

    not_a_frame = _executed(fe("return 5"), tmp_path / "3")  # caught in the child (exit 3)
    assert failure_rules(not_a_frame) == ["not_a_dataframe"]

    with_nan = _executed(fe("return df.assign(a=float('nan'))"), tmp_path / "4")
    assert failure_rules(with_nan) == ["nan"]


def test_timeout_and_unknown_headers() -> None:
    timeout = ExecutionResult(status="timeout", stage="sample", message="Timed out").feedback()
    assert failure_rules(timeout) == ["timeout"]
    assert failure_rules("[load_error at setup stage] Could not load") == ["load_error"]
    assert failure_rules("something else") == ["unknown"]


# --- Summary ------------------------------------------------------------------------------


def _run(dataset: str = "a.csv", **fields: object) -> dict:
    record = {
        "dataset": dataset,
        "source": "generated",
        "first_attempt": True,
        "within_limit": True,
        "n_attempts": 1,
        "failures": [],
        "exceptions": [],
        "leak": None,
        "contract_leak_warning": False,
        "cost_usd": 0.02,
    }
    return record | fields


def test_summary_counts_clean_runs_failures_and_leaks() -> None:
    runs = [
        _run(),
        _run(first_attempt=False, n_attempts=2, failures=[["nan", "non_numeric"]],
             exceptions=[None]),
        _run("b.csv", source="fallback", first_attempt=False, within_limit=False, n_attempts=3,
             failures=[["runtime_error"]] * 3, exceptions=["KeyError"] * 3),
        _run("b.csv", source=None, first_attempt=False, within_limit=False, n_attempts=0),
        _run(leak={"kind": "exact", "survivors": []}, contract_leak_warning=True),
        _run(leak={"kind": "exact", "survivors": ["ref_code"]}, contract_leak_warning=True),
        _run(leak={"kind": "noisy", "survivors": ["assessment_score"]}),
        _run(source="fallback", first_attempt=False, within_limit=False, n_attempts=3,
             leak={"kind": "noisy", "survivors": ["assessment_score"]}),
    ]  # fmt: skip
    s = summarize(runs)

    assert (s["clean_runs"], s["no_fe_runs"]) == (3, 1)
    assert (s["first_attempt"], s["within_limit"]) == (1, 2)
    assert (s["fe_runs_all"], s["first_attempt_all"], s["within_limit_all"]) == (7, 4, 5)
    assert s["mean_attempts"] == pytest.approx(2.0)
    assert s["failed_attempts"] == 4  # failures count every FE run, leak variants included
    assert s["failures_by_rule"] == {"nan": 1, "non_numeric": 1, "runtime_error": 3}
    assert s["runtime_exceptions"] == {"KeyError": 3}
    assert s["per_dataset"]["a.csv"] == {"runs": 2, "first": 1, "within": 2}
    assert s["leaks"]["exact"] == {
        "runs": 2, "generated_passes": 2, "caught": 1, "catch_rate": 0.5,
        "contract_warned": 2, "fallback_runs": 0, "fallback_kept_leak": 0,
    }  # fmt: skip
    assert s["leaks"]["noisy"]["catch_rate"] == 0.0
    assert s["leaks"]["noisy"]["fallback_kept_leak"] == 1
    assert s["total_cost_usd"] == pytest.approx(0.16)


def test_leak_columns_have_distinct_innocent_names() -> None:
    assert len(set(LEAK_COLUMN.values())) == len(LEAK_COLUMN)
    assert not any(hint in name for name in LEAK_COLUMN.values() for hint in ("target", "label"))
