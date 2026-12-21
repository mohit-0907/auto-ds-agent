"""Offline checks for tests/eval_ablation.py: the verdicts, the pairing, the leak removal.

The README's "does the LLM help?" answer comes from these functions, so they are tested
like production code. The last test runs the real fallback and arena nodes on iris, to
prove the pieces fit: no LLM, a few seconds.
"""

from pathlib import Path

import pandas as pd
import pytest

from autods.arena.candidates import candidates
from autods.config import PROJECT_ROOT
from autods.nodes.fallback_fe import fallback_fe_node
from autods.state import ModelResult, TaskDecision
from tests.eval_ablation import (
    ArenaJob,
    compare,
    improvement,
    pair_up,
    post_outcome_features,
    run_arena,
    summarize,
    verdict,
)
from tests.helpers import make_state


def _result(model_id: str, folds: list[float], metric: str = "roc_auc") -> ModelResult:
    return ModelResult(
        model_id=model_id,
        model_name=model_id,
        status="success",
        metrics={metric: sum(folds) / len(folds)},
        metrics_std={metric: 0.0},
        primary_metric=metric,
        fold_scores=folds,
        training_time_s=0.0,
        predict_time_s=0.0,
    )


# --- Post-outcome columns -----------------------------------------------------------------


def test_post_outcome_features_match_whole_name_tokens() -> None:
    columns = ["W", "f5_W", "W_rate", "isolated_power", "Wins", "f10_RankSeason",
               "outcome__died", "outcomes", "OBP", "RS"]  # fmt: skip
    found = post_outcome_features(columns, ("W", "RankSeason", "outcome"))
    # "power" contains a w, "Wins" and "outcomes" are other words: no match.
    assert found == ["W", "f5_W", "W_rate", "f10_RankSeason", "outcome__died"]


# --- Verdicts and improvement -------------------------------------------------------------


def test_verdict_uses_the_arenas_paired_rule() -> None:
    fallback = _result("hgb", [0.80, 0.80, 0.80, 0.80, 0.80])
    clear = _result("lgbm", [0.82, 0.81, 0.83, 0.81, 0.79])  # better mean, 4/5 folds
    lucky = _result("lgbm", [0.90, 0.81, 0.79, 0.79, 0.79])  # better mean, only 2/5 folds
    worse = _result("lgbm", [0.70, 0.75, 0.79, 0.79, 0.81])  # fallback wins 4/5

    assert verdict(clear, fallback) == "win"
    assert verdict(lucky, fallback) == "tie"
    assert verdict(worse, fallback) == "loss"


def test_verdict_and_improvement_respect_error_metrics() -> None:
    fallback = _result("ridge", [10.0] * 5, "rmse")
    llm = _result("hgb", [8.0, 8.0, 8.0, 8.0, 11.0], "rmse")  # lower is better

    assert verdict(llm, fallback) == "win"
    assert improvement(llm, fallback) == {"delta": pytest.approx(1.4),
                                          "relative": pytest.approx(0.14)}  # fmt: skip


def test_improvement_on_scores_is_in_points() -> None:
    llm, fallback = _result("a", [0.85] * 5), _result("b", [0.80] * 5)
    assert improvement(llm, fallback) == {"delta": pytest.approx(0.05),
                                          "relative": pytest.approx(0.05)}  # fmt: skip
    assert improvement(fallback, llm)["delta"] == pytest.approx(-0.05)


def test_compare_records_the_evidence() -> None:
    row = compare(_result("lgbm", [0.9] * 5), _result("hgb", [0.8] * 5))
    assert (row["llm_model"], row["fallback_model"], row["llm_fold_wins"], row["folds"]) == (
        "lgbm", "hgb", 5, 5,
    )  # fmt: skip
    assert row["verdict"] == "win"


# --- Pairing ------------------------------------------------------------------------------


def _arena(key: str, best: str, folds: list[float], y: str = "same") -> dict:
    results = [_result(best, folds).model_dump(), _result("hgb", folds).model_dump()]
    return {"key": key, "best_model_id": best, "results": results, "y_sha256": y}


def test_pair_up_uses_fair_runs_where_they_exist_and_raw_elsewhere() -> None:
    arenas = {
        "m.csv/fallback/0": _arena("m.csv/fallback/0", "ridge", [0.70] * 5),
        "m.csv/fallback/0/fair": _arena("m.csv/fallback/0/fair", "ridge", [0.60] * 5),
        "m.csv/llm/1": _arena("m.csv/llm/1", "lgbm", [0.65] * 5),  # nothing removed: fair = raw
    }
    rows = {r["setting"]: r for r in pair_up(arenas)}

    assert rows["raw"]["chosen"]["verdict"] == "loss"  # the fallback's leak wins raw
    assert rows["fair"]["chosen"]["verdict"] == "win"  # without it, the LLM side wins
    assert rows["fair"]["hgb"]["fallback_score"] == pytest.approx(0.60)


def test_pair_up_refuses_sides_trained_on_different_targets() -> None:
    arenas = {
        "m.csv/fallback/0": _arena("m.csv/fallback/0", "ridge", [0.7] * 5, y="a"),
        "m.csv/llm/1": _arena("m.csv/llm/1", "lgbm", [0.8] * 5, y="b"),
    }
    with pytest.raises(AssertionError, match="different targets"):
        pair_up(arenas)


def test_summary_counts_verdicts_and_averages_by_metric_family() -> None:
    def row(dataset: str, setting: str, verdict_: str, metric: str, rel: float) -> dict:
        chosen = {"verdict": verdict_, "metric": metric, "relative": rel}
        return {"dataset": dataset, "setting": setting, "chosen": chosen, "hgb": None}

    s = summarize([
        row("a", "raw", "win", "roc_auc", 0.02),
        row("a", "raw", "tie", "roc_auc", 0.00),
        row("b", "raw", "loss", "rmse", -0.10),
        row("b", "fair", "win", "rmse", 0.30),
    ])  # fmt: skip

    assert s["raw/chosen"]["verdicts"] == {"win": 1, "tie": 1, "loss": 1}
    assert s["raw/chosen"]["mean_score_delta"] == pytest.approx(0.01)
    assert s["raw/chosen"]["mean_error_reduction"] == pytest.approx(-0.10)
    assert s["raw/chosen"]["per_dataset"] == {"a": {"win": 1, "tie": 1}, "b": {"loss": 1}}
    assert s["fair/chosen"]["comparisons"] == 1
    assert s["raw/hgb"]["comparisons"] == 0  # no same-model rows given


# --- The real nodes, end to end, on iris --------------------------------------------------


def test_real_fallback_and_arena_pair_up_on_iris(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Three models instead of six: this proves the pieces fit, not which model wins.
    every = candidates
    monkeypatch.setattr(
        "autods.nodes.arena.candidates",
        lambda task: [c for c in every(task) if c.model_id in {"dummy", "logreg", "hgb"}],
    )
    decision = TaskDecision(task_type="multiclass_classification", target_column="species",
                            reasoning="r", confidence=1.0)  # fmt: skip
    (tmp_path / "fb").mkdir()
    fallback = fallback_fe_node(
        make_state(
            dataset_path=str(PROJECT_ROOT / "datasets" / "iris.csv"),
            task_decision=decision,
            run_dir=str(tmp_path / "fb"),
        )
    )
    # Stand-in for LLM features: the fallback's, plus one engineered ratio.
    features = pd.read_parquet(fallback["processed_data_path"])
    llm_path = tmp_path / "llm.parquet"
    features.assign(ratio=features["petal_length"] / features["petal_width"]).to_parquet(llm_path)

    arenas = {}
    for key, path in (("iris.csv/fallback/0", fallback["processed_data_path"]),
                      ("iris.csv/llm/1", str(llm_path))):  # fmt: skip
        run_dir = tmp_path / key.replace("/", "__")
        run_dir.mkdir()
        arenas[key] = run_arena(
            ArenaJob(
                key=key,
                features_path=path,
                target="species",
                task_type=decision.task_type,
                run_dir=str(run_dir),
            )
        )

    rows = pair_up(arenas)
    assert [r["setting"] for r in rows] == ["raw", "fair"]
    assert rows[0]["chosen"]["verdict"] in {"win", "tie", "loss"}
    assert rows[0]["hgb"]["folds"] == 5
    assert arenas["iris.csv/llm/1"]["n_features"] == arenas["iris.csv/fallback/0"]["n_features"] + 1
