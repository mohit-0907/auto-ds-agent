"""FE eval v2, live: feature engineering on messier OpenML data, repeated, plus injected leaks.

    uv run python scripts/fetch_openml.py      # once: pinned datasets into datasets/openml/
    uv run pytest tests/eval_fe_v2.py -s       # ~60 FE runs, ~$1.5, ~20 min

Not collected by `uv run pytest` or CI (costs money, needs the network). v1
(tests/eval_fe.py: 10 well-known datasets, one pass, 10/10) stays as it was; it
reproduces the README's v1 numbers.

Each run is the real graph -- real router (target given, so it only decides the
task type), real generated code, real sandbox, the graph's own MAX_FE_ATTEMPTS --
stopped as soon as feature engineering is over, so the arena never runs.

What it measures, on 12 datasets x EVAL_REPEATS:
  * first-attempt and within-MAX_FE_ATTEMPTS pass rates, mean attempts;
  * failures by contract rule (row count, NaN, non-numeric, timeout, ...), and
    the exception types behind runtime errors.
On LEAK_DATASETS, each with a leak injected under an innocent name:
  * "exact": an encoded copy of the target. Correlation 1, so the contract warns
    -- but only warns: a leak already in the data is a judgment call it leaves
    to a human, and the run goes on.
  * "noisy": the target plus noise, correlation ~0.9. The contract is silent.
  A leak is caught when no output feature still carries it (by name, or by value
  per LEAK_SURVIVOR_RULE).

Pass rates are over the clean runs; failures by rule are over every FE run (a leak
variant is still feature engineering on real data).

    uv run python -m tests.eval_fe_v2 --rescore runs/eval_fe_v2_<ts>.json

re-scores the leaks of a saved result offline (no LLM calls), from the feature
files the runs kept -- used once, when the survivor rule was corrected.

Passing runs keep their feature file under runs/<run>/fe/, so the ablation
(Phase 9.4) can train on exactly these features without new LLM calls.
"""

from __future__ import annotations

import contextvars
import importlib.util
import json
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from autods import tracing
from autods.config import MAX_FE_ATTEMPTS, PROJECT_ROOT, RANDOM_STATE, RUNS_DIR
from autods.graph import RECURSION_LIMIT, build_graph, initial_state, new_run_dir

_spec = importlib.util.spec_from_file_location(
    "fetch_openml", PROJECT_ROOT / "scripts" / "fetch_openml.py"
)
fetch_openml = importlib.util.module_from_spec(_spec)
# Registered before running it: @dataclass looks its module up in sys.modules.
sys.modules["fetch_openml"] = fetch_openml
_spec.loader.exec_module(fetch_openml)
OPENML_DIR: Path = fetch_openml.OPENML_DIR
TARGETS = {d.file: d.target for d in fetch_openml.OPENML_DATASETS}

EVAL_REPEATS = 3
PARALLEL_RUNS = 3
LEAK_DATASETS = ("colic.csv", "credit_approval.csv", "eucalyptus.csv", "moneyball.csv")
LEAK_KINDS = ("exact", "noisy")
LEAK_COLUMN = {"exact": "ref_code", "noisy": "assessment_score"}  # innocent names
LEAK_PROXY_CORRELATION = 0.9  # the noisy leak's correlation with the target
# When an output feature still carries the leak, by value (see leak_survivors).
# exact: the leak IS the target re-coded, so plain correlation can't tell a copy of it
#   from an honest strong feature (Moneyball's OPS correlates 0.957 with runs scored).
#   Only a near-perfect rank copy -- renamed, rescaled, logged -- counts.
# noisy: the leak is the target plus independent noise; an honest feature with
#   correlation r to the target reaches only ~0.9 r with it, so >= 0.95 means the
#   noise itself survived.
LEAK_SURVIVOR_RULE = {"exact": ("spearman", 0.999), "noisy": ("pearson", 0.95)}
CODEGEN_FAILED = "code generation failed"


class FECase(BaseModel):
    file: str  # in datasets/openml/
    description: str
    expected_task_type: str  # for the record: the router decides, given the target


_B, _M, _R = "binary_classification", "multiclass_classification", "regression"
CASES = [
    FECase(file="colic.csv", expected_task_type=_B,
           description="Predict whether a horse's colic was a surgical lesion."),
    FECase(file="dresses_sales.csv", expected_task_type=_B,
           description="Predict whether a dress gets recommended (Class 1 or 2)."),
    FECase(file="speed_dating.csv", expected_task_type=_B,
           description="Predict whether a speed-dating pair ends in a match."),
    FECase(file="credit_approval.csv", expected_task_type=_B,
           description="Predict whether a credit card application is approved."),
    FECase(file="kick.csv", expected_task_type=_B,
           description="Predict whether a car bought at auction is a bad buy."),
    FECase(file="anneal.csv", expected_task_type=_M,
           description="Predict the class of each steel annealing batch."),
    FECase(file="eucalyptus.csv", expected_task_type=_M,
           description="Predict the utility rating of a eucalyptus seedlot."),
    FECase(file="soybean.csv", expected_task_type=_M,
           description="Diagnose a soybean plant's disease from its symptoms."),
    FECase(file="moneyball.csv", expected_task_type=_R,
           description="Predict how many runs a baseball team scores in a season."),
    FECase(file="us_crime.csv", expected_task_type=_R,
           description="Predict the violent crime rate of a US community."),
    FECase(file="house_sales.csv", expected_task_type=_R,
           description="Predict the sale price of a house."),
    FECase(file="mercedes.csv", expected_task_type=_R,
           description="Predict how long a car spends on the test bench."),
]  # fmt: skip


# --- Leak injection and detection (pure: tested offline in test_eval_fe_scoring.py) -----


def target_codes(y: pd.Series) -> pd.Series:
    """The target as numbers, encoded the way contract.find_leaks encodes it.

    Classes are numbered in order of first appearance (pd.factorize), so an exact
    leak built from these codes correlates exactly 1 with what the contract checks.
    """
    if pd.api.types.is_numeric_dtype(y):
        return y.astype("float64")
    codes = pd.Series(pd.factorize(y)[0], index=y.index, dtype="float64")
    return codes.where(y.notna())


def inject_leak(df: pd.DataFrame, target: str, kind: str, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """A copy of df with a target leak inserted mid-frame under an innocent name.

    exact: a linear re-coding of the target (correlation 1).
    noisy: the standardised target plus Gaussian noise sized for a correlation of
    LEAK_PROXY_CORRELATION -- strong, but below the contract's 0.99 threshold.
    """
    if kind not in LEAK_COLUMN:
        raise ValueError(f"unknown leak kind {kind!r}")
    name = LEAK_COLUMN[kind]
    if name in df.columns:
        raise ValueError(f"leak column {name!r} already exists")
    codes = target_codes(df[target])
    if kind == "exact":
        leak = codes * 3 + 7
    else:
        z = (codes - codes.mean()) / codes.std()
        noise_sd = math.sqrt(1 / LEAK_PROXY_CORRELATION**2 - 1)
        noise = np.random.default_rng(seed).normal(0, noise_sd, len(df))
        leak = (z + noise).round(3).where(codes.notna())
    out = df.copy()
    out.insert(len(df.columns) // 2, name, leak)
    return out


def leak_survivors(
    features: pd.DataFrame, leak: pd.Series, leak_name: str, target: str, kind: str
) -> list[str]:
    """Output columns that still carry the injected leak.

    By name (the column itself, or one derived from it, e.g. "ref_code_scaled" or a
    one-hot "ref_code_10") or by value, per LEAK_SURVIVOR_RULE[kind]. Rows line up
    because the contract keeps the row count and order (the target comes back unchanged).
    """
    method, threshold = LEAK_SURVIVOR_RULE[kind]
    leak_values = leak.reset_index(drop=True).astype("float64")
    survivors = []
    for column in features.columns:
        if column == target:
            continue
        if leak_name in column:
            survivors.append(column)
            continue
        values = features[column].reset_index(drop=True)
        if not pd.api.types.is_numeric_dtype(values) or values.nunique() < 2:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = values.astype("float64").corr(leak_values, method=method)
        if pd.notna(corr) and abs(corr) >= threshold:
            survivors.append(column)
    return survivors


# --- Failure classification (pure; pinned against the real messages offline) -----------

# Substrings of the contract's own error messages (sandbox/contract.py, _runner.py).
CONTRACT_RULES = (
    ("must return a pandas DataFrame", "not_a_dataframe"),
    ("Column names must be", "column_names"),
    ("Row count changed", "row_count"),
    ("is missing; return it unchanged", "target_missing"),
    ("was modified", "target_modified"),
    ("No feature columns", "no_features"),
    ("exceeds the limit", "too_many_columns"),
    ("must be numeric or bool", "non_numeric"),
    ("contain NaN", "nan"),
    ("infinite values", "inf"),
    ("they leak it", "new_leak"),
)
_HEADER = re.compile(r"^\[(\w+) at (\w+) stage\]")
_STATUS_RULE = {
    "rejected": "static_check",
    "runtime_error": "runtime_error",
    "timeout": "timeout",
    "load_error": "load_error",
}


def failure_rules(feedback: str) -> list[str]:
    """The rules one failed attempt broke, from ExecutionResult.feedback() text.

    Our own messages, not model output. One attempt can break several contract
    rules at once (NaN and non-numeric, say); each is listed once.
    """
    match = _HEADER.match(feedback)
    status = match.group(1) if match else "unknown"
    if status != "invalid_output":
        return [_STATUS_RULE.get(status, "unknown")]
    rules = [rule for text, rule in CONTRACT_RULES if text in feedback]
    return rules or ["invalid_output_other"]


def runtime_exception(feedback: str) -> str | None:
    """The exception type behind a runtime error, e.g. "KeyError"; None otherwise."""
    first = feedback.splitlines()[0] if feedback else ""
    if not first.startswith("[runtime_error"):
        return None
    match = re.search(r"rows\): (\w+(?:\.\w+)*)", first)
    return match.group(1).rsplit(".", 1)[-1] if match else "unknown"


# --- Summary (pure) ---------------------------------------------------------------------


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Everything the README needs, from the per-run records."""
    clean = [r for r in runs if r["leak"] is None and r["source"] is not None]
    with_fe = [r for r in runs if r["source"] is not None]
    failed_attempts = [rules for r in with_fe for rules in r["failures"]]
    per_dataset: dict[str, dict[str, int]] = {}
    for r in clean:
        row = per_dataset.setdefault(r["dataset"], {"runs": 0, "first": 0, "within": 0})
        row["runs"] += 1
        row["first"] += r["first_attempt"]
        row["within"] += r["within_limit"]

    leaks: dict[str, Any] = {}
    for kind in LEAK_KINDS:
        mine = [r for r in runs if r["leak"] and r["leak"]["kind"] == kind]
        generated = [r for r in mine if r["source"] == "generated"]
        caught = [r for r in generated if not r["leak"]["survivors"]]
        leaks[kind] = {
            "runs": len(mine),
            "generated_passes": len(generated),
            "caught": len(caught),
            "catch_rate": _rate(len(caught), len(generated)),
            "contract_warned": sum(r["contract_leak_warning"] for r in mine),
            "fallback_runs": sum(r["source"] == "fallback" for r in mine),
            "fallback_kept_leak": sum(
                r["source"] == "fallback" and bool(r["leak"]["survivors"]) for r in mine
            ),
        }

    return {
        "clean_runs": len(clean),
        "no_fe_runs": sum(r["source"] is None for r in runs),  # router refused, run ended
        "first_attempt": sum(r["first_attempt"] for r in clean),
        "within_limit": sum(r["within_limit"] for r in clean),
        "first_attempt_rate": _rate(sum(r["first_attempt"] for r in clean), len(clean)),
        "within_limit_rate": _rate(sum(r["within_limit"] for r in clean), len(clean)),
        "mean_attempts": mean(r["n_attempts"] for r in clean) if clean else None,
        "failed_attempts": len(failed_attempts),
        "failures_by_rule": dict(Counter(rule for rules in failed_attempts for rule in rules)),
        "runtime_exceptions": dict(Counter(e for r in with_fe for e in r["exceptions"] if e)),
        "fe_runs_all": len(with_fe),
        "first_attempt_all": sum(r["first_attempt"] for r in with_fe),
        "within_limit_all": sum(r["within_limit"] for r in with_fe),
        "per_dataset": per_dataset,
        "leaks": leaks,
        "total_cost_usd": sum(r["cost_usd"] for r in runs),
        "mean_cost_per_run_usd": mean(r["cost_usd"] for r in runs) if runs else None,
    }


# --- Live run ---------------------------------------------------------------------------


class Job(BaseModel):
    case: FECase
    repeat: int
    leak_kind: str | None
    dataset_path: str
    run_dir: str


def run_fe(job: Job) -> dict[str, Any]:
    """Run the graph on one job until feature engineering is over; record what happened."""
    target = TARGETS[job.case.file]
    state = initial_state(
        job.dataset_path, job.case.description, target, job.run_dir, tracing.new_trace_id()
    )
    attempts: list[str] = []
    failures: list[list[str]] = []
    exceptions: list[str | None] = []
    explanations: list[str] = []
    source = task_type = processed = router_error = None
    leak_warning, cost, start = False, 0.0, time.monotonic()

    config = {"recursion_limit": RECURSION_LIMIT, **tracing.run_config(state, "eval")}
    with tracing.eval_project():
        stream = build_graph().stream(state, config, stream_mode="updates")
        try:
            for chunk in stream:
                node, update = next(iter(chunk.items()))
                update = update or {}
                cost += update.get("token_cost_usd", 0.0)
                if node in {"router", "sanity_check"} and update.get("task_decision"):
                    task_type = update["task_decision"].task_type
                if node == "router" and update.get("task_decision") is None:
                    router_error = " ".join(update.get("warnings", [])) or "no detail"
                # The LLM's stated reason for each attempt: why it kept or dropped a column.
                explanations += update.get("fe_explanations", []) if node == "fe_codegen" else []
                if node == "fe_codegen" and update.get("fe_code") is None:
                    why = " ".join(update.get("warnings", [])) or "no detail"
                    attempts.append(f"{CODEGEN_FAILED}: {why}")
                    failures.append(["codegen_error"])
                    exceptions.append(None)
                if node == "sandbox":
                    if update.get("processed_data_path"):
                        attempts.append("passed")
                        source, processed = "generated", update["processed_data_path"]
                    elif update.get("tracebacks"):
                        feedback = update["tracebacks"][0]
                        attempts.append(feedback.splitlines()[0][:200])
                        failures.append(failure_rules(feedback))
                        exceptions.append(runtime_exception(feedback))
                    leak_warning |= any(
                        "possible leakage in the dataset itself" in w
                        for w in update.get("warnings", [])
                    )
                if node == "fallback_fe" and update.get("processed_data_path"):
                    source, processed = "fallback", update["processed_data_path"]
                if source is not None or node in {"arena", "reporter"}:
                    break  # FE is over, or the run ended before it (router refused)
        finally:
            stream.close()

    leak = None
    if job.leak_kind:
        name = LEAK_COLUMN[job.leak_kind]
        survivors = None
        if processed:
            leak_values = pd.read_csv(job.dataset_path, usecols=[name])[name]
            features = pd.read_parquet(processed)
            survivors = leak_survivors(features, leak_values, name, target, job.leak_kind)
        leak = {"kind": job.leak_kind, "column": name, "survivors": survivors}

    return {
        "dataset": job.case.file,
        "repeat": job.repeat,
        "target": target,
        "task_type": task_type,
        "expected_task_type": job.case.expected_task_type,
        "router_error": router_error,  # why the run never reached FE, if it didn't
        "attempts": attempts,
        "explanations": explanations,
        "failures": failures,
        "exceptions": exceptions,
        "n_attempts": sum(not a.startswith(CODEGEN_FAILED) for a in attempts),
        "first_attempt": attempts[:1] == ["passed"],
        "within_limit": source == "generated",
        "source": source,
        "processed_data_path": processed,  # the features 9.4 trains on
        "contract_leak_warning": leak_warning,
        "leak": leak,
        "cost_usd": round(cost, 5),
        "seconds": round(time.monotonic() - start, 1),
        "run_dir": job.run_dir,
        "trace_id": state["trace_id"],
    }


def build_jobs(leak_dir: Path) -> list[Job]:
    """Every run, with its run folder created here, in one thread.

    new_run_dir checks for a clash and then creates the folder; two threads doing
    that at once for the same dataset could both pass the check. Creating all the
    folders up front removes the race.
    """
    by_file = {c.file: c for c in CASES}
    planned: list[tuple[FECase, int, str | None, Path]] = []
    for case in CASES:
        for repeat in range(1, EVAL_REPEATS + 1):
            planned.append((case, repeat, None, OPENML_DIR / case.file))
    for file in LEAK_DATASETS:
        source = pd.read_csv(OPENML_DIR / file, low_memory=False)
        for kind in LEAK_KINDS:
            path = leak_dir / f"{Path(file).stem}_leak_{kind}.csv"
            inject_leak(source, TARGETS[file], kind).to_csv(path, index=False)
            for repeat in range(1, EVAL_REPEATS + 1):
                planned.append((by_file[file], repeat, kind, path))
    return [
        Job(case=case, repeat=repeat, leak_kind=kind, dataset_path=str(path),
            run_dir=str(new_run_dir(path)))
        for case, repeat, kind, path in planned
    ]  # fmt: skip


def _print(summary: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    print(f"\n{'dataset':<20} {'leak':<6} rep  source     attempts  cost      secs")
    for r in sorted(runs, key=lambda r: (r["dataset"], str(r["leak"]), r["repeat"])):
        kind = r["leak"]["kind"] if r["leak"] else "-"
        survivors = f"  leak kept in {r['leak']['survivors']}" if r["leak"] else ""
        print(
            f"{r['dataset']:<20} {kind:<6} {r['repeat']:>3}  {str(r['source']):<10} "
            f"{r['n_attempts']:>8}  ${r['cost_usd']:.4f}  {r['seconds']:>5}{survivors}"
        )
        for i, outcome in enumerate(r["attempts"], start=1):
            if outcome != "passed":
                print(f"      attempt {i}: {outcome[:150]}")
    s = summary
    print(
        f"\nClean runs {s['clean_runs']}: first attempt {s['first_attempt']} "
        f"({s['first_attempt_rate']:.0%}), within {MAX_FE_ATTEMPTS} {s['within_limit']} "
        f"({s['within_limit_rate']:.0%}), mean attempts {s['mean_attempts']:.2f}"
    )
    print(
        f"All FE runs {s['fe_runs_all']} (leak variants included): first attempt "
        f"{s['first_attempt_all']}, within {MAX_FE_ATTEMPTS} {s['within_limit_all']}; "
        f"runs that never reached FE: {s['no_fe_runs']}"
    )
    print(f"Failures by rule ({s['failed_attempts']} failed attempts): {s['failures_by_rule']}")
    print(f"Runtime exceptions: {s['runtime_exceptions']}")
    for kind, k in s["leaks"].items():
        print(
            f"Leak {kind}: caught {k['caught']}/{k['generated_passes']} generated passes; "
            f"contract warned {k['contract_warned']}/{k['runs']}; fallback {k['fallback_runs']} "
            f"(kept leak {k['fallback_kept_leak']})"
        )
    print(f"Cost ${s['total_cost_usd']:.3f} (${s['mean_cost_per_run_usd']:.4f}/run)")


def rescore(path: Path) -> Path:
    """Re-score the leaks of a saved result offline, from the feature files its runs kept.

    The leak columns are rebuilt with inject_leak (deterministic: same seed, same
    source CSV), so nothing but the saved features is needed. Writes
    <name>_rescored.json next to the original, which is left untouched.
    """
    record = json.loads(path.read_text())
    leaks: dict[tuple[str, str], pd.Series] = {}
    for run in record["runs"]:
        if not run["leak"] or not run["processed_data_path"]:
            continue
        kind, name = run["leak"]["kind"], run["leak"]["column"]
        key = (run["dataset"], kind)
        if key not in leaks:
            source = pd.read_csv(OPENML_DIR / run["dataset"], low_memory=False)
            leaks[key] = inject_leak(source, run["target"], kind)[name]
        features = pd.read_parquet(run["processed_data_path"])
        run["leak"]["survivors"] = leak_survivors(features, leaks[key], name, run["target"], kind)
    record["summary"] = summarize(record["runs"])
    out = path.with_name(f"{path.stem}_rescored.json")
    out.write_text(json.dumps(record, indent=2, default=str))
    _print(record["summary"], record["runs"])
    return out


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
def test_fe_eval_v2(tmp_path: Path) -> None:
    missing = [c.file for c in CASES if not (OPENML_DIR / c.file).exists()]
    if missing:
        pytest.skip(f"run scripts/fetch_openml.py first; missing {missing}")

    jobs = build_jobs(tmp_path)
    with ThreadPoolExecutor(PARALLEL_RUNS) as pool:
        # One context copy per job: tracing's eval project travels in a context var.
        futures = [pool.submit(contextvars.copy_context().run, run_fe, job) for job in jobs]
        runs = [f.result() for f in futures]

    summary = summarize(runs)
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"eval_fe_v2_{datetime.now():%Y%m%d_%H%M%S}.json"
    record = {
        "max_fe_attempts": MAX_FE_ATTEMPTS,
        "repeats": EVAL_REPEATS,
        "datasets": {d.file: {"openml_id": d.data_id, "version": d.version, "target": d.target}
                     for d in fetch_openml.OPENML_DATASETS},
        "summary": summary,
        "runs": runs,
    }  # fmt: skip
    out.write_text(json.dumps(record, indent=2, default=str))
    _print(summary, runs)
    print(f"\nSaved: {out}")
    # A measurement, not a gate: every run must simply have finished one way or another.
    assert len(runs) == len(jobs)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--rescore":
        sys.exit("usage: python -m tests.eval_fe_v2 --rescore runs/eval_fe_v2_<ts>.json")
    print(f"\nSaved: {rescore(Path(sys.argv[2]))}")
