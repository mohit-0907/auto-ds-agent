"""Ablation (Phase 9.4): does the LLM's feature code beat the fixed fallback recipe?

    uv run pytest tests/eval_ablation.py -s     # no LLM calls; ~2 h on 4 processes

Not collected by `uv run pytest` or CI. Needs the FE eval v2 result (ABLATION_SOURCE)
and the feature files its runs kept under runs/, plus datasets/openml/.

LLM side: the features each clean FE eval v2 run generated (3 per dataset; no new LLM
calls). Fallback side: the graph's own fallback_fe_node on the same dataset. Both go
through the real arena_node -- same candidates, same seeded folds -- so every model's
fold scores are paired. Folds are only comparable when both sides train on the same
target rows, so each arena run records a hash of y and comparisons check it.

Per LLM run, the arena's chosen model on each side is compared with the arena's own
rule (selection.clearly_beats: better mean AND >= 4/5 shared folds): win, loss, or tie.
HGB vs HGB is reported too, as a same-model view.

Two settings:
  raw  -- the features as each side produced them.
  fair -- with documented post-outcome columns (POST_OUTCOME) removed from BOTH sides'
          features: known only after the outcome, they leak it. Live, the LLM dropped
          colic's but kept Moneyball's, while the fallback keeps every numeric column.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
import pytest
from pydantic import BaseModel

from autods.arena.scoring import LOWER_IS_BETTER, prepare_xy
from autods.arena.selection import clearly_beats, fold_wins
from autods.config import RUNS_DIR
from autods.nodes.arena import arena_node
from autods.nodes.fallback_fe import fallback_fe_node
from autods.state import ModelResult, TaskDecision
from tests.eval_fe_v2 import OPENML_DIR
from tests.helpers import make_state

ABLATION_SOURCE = RUNS_DIR / "eval_fe_v2_20261220_181455_rescored.json"
# Processes. CV folds and most models are single-threaded (config.CV_N_JOBS), but
# HistGradientBoosting uses every core through OpenMP, so 4 arenas oversubscribe the CPU:
# the 2026-12-21 run took ~2 h wall clock (8.2 h of arena time, ~66 min per Mercedes arena).
# Both sides of a comparison run under the same conditions.
PARALLEL_ARENAS = 4
SAME_MODEL = "hgb"

# Columns whose value is only known after the outcome, per the datasets' documentation.
POST_OUTCOME = {
    # Wins, playoff berth and final ranks are results of the season whose runs are predicted.
    "moneyball.csv": ("W", "Playoffs", "RankSeason", "RankPlayoffs"),
    # Whether the horse had surgery, and whether it lived: decided or known after diagnosis.
    "colic.csv": ("surgery", "outcome"),
}


# --- Pure functions (tested offline in tests/test_eval_ablation_scoring.py) ---------------


def post_outcome_features(columns: list[str], post_outcome: tuple[str, ...]) -> list[str]:
    """Feature columns carrying a post-outcome column, matched as a whole name token.

    Generated and fallback features keep the source column's name as a token: "W",
    "f5_W", "outcome__died", "f10_RankSeason". Matching whole "_"-separated tokens
    (case-sensitive) avoids false hits such as "W" inside "power".
    """
    wanted = set(post_outcome)
    return [c for c in columns if wanted & set(re.split(r"_+", c))]


def verdict(llm: ModelResult, fallback: ModelResult) -> str:
    """'win', 'loss' or 'tie' for the LLM side, by the arena's own selection rule."""
    if clearly_beats(llm, fallback):
        return "win"
    if clearly_beats(fallback, llm):
        return "loss"
    return "tie"


def improvement(llm: ModelResult, fallback: ModelResult) -> dict[str, float]:
    """How much better the LLM side is; positive = better, whatever the metric's direction.

    delta: in the metric's units (ROC-AUC or F1 points; RMSE in target units).
    relative: for error metrics, the share of the fallback's error removed; for scores,
    the same as delta (they are already on a 0-1 scale).
    """
    metric = llm.primary_metric
    a, b = llm.metrics[metric], fallback.metrics[metric]
    if metric in LOWER_IS_BETTER:
        return {"delta": b - a, "relative": (b - a) / b if b else 0.0}
    return {"delta": a - b, "relative": a - b}


def compare(llm: ModelResult, fallback: ModelResult) -> dict[str, Any]:
    """One paired comparison, with the evidence behind its verdict."""
    return {
        "llm_model": llm.model_id,
        "fallback_model": fallback.model_id,
        "metric": llm.primary_metric,
        "llm_score": llm.metrics[llm.primary_metric],
        "fallback_score": fallback.metrics[fallback.primary_metric],
        "llm_fold_wins": fold_wins(llm, fallback),
        "folds": len(llm.fold_scores),
        "verdict": verdict(llm, fallback),
        **improvement(llm, fallback),
    }


def _family(metric: str) -> str:
    return "error" if metric in LOWER_IS_BETTER else "score"


def summarize(comparisons: list[dict[str, Any]]) -> dict[str, Any]:
    """Win/tie/loss and mean improvement per setting and view, overall and per dataset."""
    out: dict[str, Any] = {}
    for setting in ("raw", "fair"):
        for view in ("chosen", SAME_MODEL):
            rows = [c[view] for c in comparisons if c["setting"] == setting and c[view]]
            by_family: dict[str, list[float]] = {"score": [], "error": []}
            for row in rows:
                by_family[_family(row["metric"])].append(row["relative"])
            per_dataset: dict[str, Counter] = {}
            for c in comparisons:
                if c["setting"] == setting and c[view]:
                    per_dataset.setdefault(c["dataset"], Counter())[c[view]["verdict"]] += 1
            out[f"{setting}/{view}"] = {
                "comparisons": len(rows),
                "verdicts": dict(Counter(r["verdict"] for r in rows)),
                # Classification: mean difference in ROC-AUC / F1 points.
                "mean_score_delta": mean(by_family["score"]) if by_family["score"] else None,
                # Regression: mean share of the fallback's RMSE that the LLM features remove.
                "mean_error_reduction": mean(by_family["error"]) if by_family["error"] else None,
                "per_dataset": {d: dict(v) for d, v in sorted(per_dataset.items())},
            }
    return out


# --- Arena runs -------------------------------------------------------------------------


class ArenaJob(BaseModel):
    key: str  # e.g. "moneyball.csv/llm/2/fair"
    features_path: str
    target: str
    task_type: str
    run_dir: str


def run_arena(job: ArenaJob) -> dict[str, Any]:
    """The real arena node on one feature file. Runs in a worker process."""
    decision = TaskDecision(
        task_type=job.task_type, target_column=job.target, reasoning="ablation", confidence=1.0
    )
    start = time.monotonic()
    update = arena_node(
        make_state(processed_data_path=job.features_path, task_decision=decision,
                   run_dir=job.run_dir)
    )  # fmt: skip
    frame = pd.read_parquet(job.features_path)
    _, y, _, _ = prepare_xy(frame, job.target, job.task_type)
    return {
        "key": job.key,
        "best_model_id": update.get("best_model_id"),
        "results": [r.model_dump() for r in update.get("leaderboard", [])],
        "y_sha256": hashlib.sha256(y.tobytes()).hexdigest(),  # paired folds need equal y
        "n_features": frame.shape[1] - 1,
        "seconds": round(time.monotonic() - start, 1),
        "warnings": update.get("warnings", []),
    }


def _without(path: str, columns: list[str], out: Path) -> str:
    pd.read_parquet(path).drop(columns=columns).to_parquet(out)
    return str(out)


def build_jobs(source: dict[str, Any], work: Path) -> tuple[list[ArenaJob], dict[str, Any]]:
    """Fallback features (in this process: fast) and every arena job, raw and fair.

    A fair job is only added when it differs from raw, i.e. when post-outcome
    features are actually present on that side; otherwise fair reuses raw.
    """
    clean = [r for r in source["runs"] if r["leak"] is None and r["source"] == "generated"]
    datasets = sorted({r["dataset"] for r in clean})
    jobs: list[ArenaJob] = []
    removed: dict[str, Any] = {}

    def add(key: str, features: str, target: str, task_type: str) -> None:
        run_dir = work / key.replace("/", "__")
        run_dir.mkdir(parents=True)
        jobs.append(ArenaJob(key=key, features_path=features, target=target,
                             task_type=task_type, run_dir=str(run_dir)))  # fmt: skip
        post = POST_OUTCOME.get(key.split("/")[0], ())
        dropped = post_outcome_features(list(pd.read_parquet(features).columns), post)
        removed[key] = dropped
        if dropped:
            fair = _without(features, dropped, run_dir / "fair_features.parquet")
            fair_dir = work / (key.replace("/", "__") + "__fair")
            fair_dir.mkdir()
            jobs.append(ArenaJob(key=key + "/fair", features_path=fair, target=target,
                                 task_type=task_type, run_dir=str(fair_dir)))  # fmt: skip

    for dataset in datasets:
        runs = [r for r in clean if r["dataset"] == dataset]
        target, task_type = runs[0]["target"], runs[0]["task_type"]
        assert {r["task_type"] for r in runs} == {task_type}, dataset
        fb_dir = work / f"{dataset}__fallback_fe"
        fb_dir.mkdir(parents=True)
        decision = TaskDecision(task_type=task_type, target_column=target,
                                reasoning="ablation", confidence=1.0)  # fmt: skip
        update = fallback_fe_node(
            make_state(dataset_path=str(OPENML_DIR / dataset), task_decision=decision,
                       run_dir=str(fb_dir))
        )  # fmt: skip
        add(f"{dataset}/fallback/0", update["processed_data_path"], target, task_type)
        for run in runs:
            add(f"{dataset}/llm/{run['repeat']}", run["processed_data_path"], target, task_type)
    return jobs, removed


def _result(arena: dict[str, Any], model_id: str | None) -> ModelResult | None:
    for r in arena["results"]:
        if r["model_id"] == model_id and r["status"] == "success":
            return ModelResult(**r)
    return None


def _arena_for(arenas: dict[str, dict[str, Any]], key: str, setting: str) -> dict[str, Any]:
    """The arena run for one side and setting; fair falls back to raw when nothing was removed."""
    return arenas.get(f"{key}/fair", arenas[key]) if setting == "fair" else arenas[key]


def pair_up(arenas: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every LLM run against its dataset's fallback, in both settings and both views."""
    comparisons = []
    for key in arenas:
        dataset, side, repeat, *fair = key.split("/")
        if side != "llm" or fair:
            continue
        for setting in ("raw", "fair"):
            a = _arena_for(arenas, key, setting)
            b = _arena_for(arenas, f"{dataset}/fallback/0", setting)
            if a["y_sha256"] != b["y_sha256"]:
                raise AssertionError(f"{key}: the two sides trained on different targets")
            row: dict[str, Any] = {"dataset": dataset, "repeat": int(repeat), "setting": setting}
            for view, ids in (("chosen", (a["best_model_id"], b["best_model_id"])),
                              (SAME_MODEL, (SAME_MODEL, SAME_MODEL))):  # fmt: skip
                ra, rb = _result(a, ids[0]), _result(b, ids[1])
                row[view] = compare(ra, rb) if ra and rb else None
            comparisons.append(row)
    return comparisons


def _print(summary: dict[str, Any], comparisons: list[dict[str, Any]]) -> None:
    print(f"\n{'dataset':<20} rep set   LLM model  score    fallback   score    folds  verdict")
    for c in sorted(comparisons, key=lambda c: (c["dataset"], c["setting"], c["repeat"])):
        x = c["chosen"]
        if x:
            print(
                f"{c['dataset']:<20} {c['repeat']:>3} {c['setting']:<5} {x['llm_model']:<10} "
                f"{x['llm_score']:<8.4g} {x['fallback_model']:<10} {x['fallback_score']:<8.4g} "
                f"{x['llm_fold_wins']}/{x['folds']}    {x['verdict']}"
            )
    for name, s in summary.items():
        print(
            f"{name:<12} {s['verdicts']}  mean score delta {s['mean_score_delta']}  "
            f"mean error reduction {s['mean_error_reduction']}"
        )


def test_ablation() -> None:
    if not ABLATION_SOURCE.exists():
        pytest.skip(f"needs {ABLATION_SOURCE} (run tests/eval_fe_v2.py)")
    source = json.loads(ABLATION_SOURCE.read_text())
    work = RUNS_DIR / f"eval_ablation_{datetime.now():%Y%m%d_%H%M%S}"
    jobs, removed = build_jobs(source, work)

    # Slowest first, so the big datasets don't start last and leave the pool idle.
    jobs.sort(key=lambda j: -Path(j.features_path).stat().st_size)
    with ProcessPoolExecutor(PARALLEL_ARENAS) as pool:
        arenas = {a["key"]: a for a in pool.map(run_arena, jobs)}

    comparisons = pair_up(arenas)
    summary = summarize(comparisons)
    record = {
        "source": ABLATION_SOURCE.name,
        "post_outcome": POST_OUTCOME,
        "removed_for_fair": removed,
        "summary": summary,
        "comparisons": comparisons,
        "arenas": arenas,
    }
    out = RUNS_DIR / f"{work.name}.json"
    out.write_text(json.dumps(record, indent=2, default=str))
    _print(summary, comparisons)
    print(f"\nSaved: {out}")
    assert comparisons
