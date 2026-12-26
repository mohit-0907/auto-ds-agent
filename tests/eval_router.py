"""Router eval v2: real LLM calls against labelled cases, hard ones included.

Run explicitly -- it costs money (~$0.7 with both models) and needs the network:

    uv run pytest tests/eval_router.py -s

The filename does not match pytest's test_*.py pattern, so `uv run pytest` and
CI never collect it. Each case runs the real profiler -> router -> sanity check
pipeline EVAL_RUNS times, on each model in EVAL_MODELS (the production router
model and the stronger codegen-tier model, to re-test the choice of the cheap one).

v1 (Phase 2) was the 10 "explicit" cases: clear descriptions that name the goal.
v2 adds categories where routing is genuinely hard -- vague wording, a target the
description never names, unhelpful column names, two plausible targets, requests
that must be refused, and requests that sound out of scope but are not. v1's
result stays reproducible as the "explicit" subset. The "wide_table" cases test the
system rather than the model: their target is one of the columns a truncated profile
gives no detail for. Before the fix (runs/eval_router_v2_20261220_171118.json) such a
column was invisible and could not be chosen; now it is listed by name only.

Scoring:
- A case lists every defensible answer (expected_task_types, expected_targets),
  with the reason in `note`; a run is correct if its final decision is one of them.
- Scope: "unsupported" is the positive class. Precision = of the refusals, how
  many were right; recall = of the impossible requests, how many were refused.
  A run with no decision (the router failed) is a refusal: the graph exits early.
- Calibration: accuracy per confidence band, and ECE (the confidence-weighted gap).
- Sanity check: how often it changed the LLM's decision, and whether that fixed
  or broke it.
- Failure kind of every wrong run: a hidden target the model named but the
  system rejected, another rejected column, a refusal, a wrong task type or target.

Datasets are the CSVs in datasets/ (seaborn-data, Titanic, Ames). Variants
(renamed columns, synthetic fraud/churn tables) are derived at run time into a
temp directory, so only original files are committed.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from autods import tracing
from autods.config import DEFAULT_MODEL, PROJECT_ROOT, RANDOM_STATE, ROUTER_MODEL, RUNS_DIR
from autods.nodes.profiler import profiler_node
from autods.nodes.router import router_node
from autods.nodes.sanity_check import sanity_check_node
from autods.state import AgentState
from tests.helpers import make_state

EVAL_RUNS = 3
EVAL_MODELS = tuple(dict.fromkeys((ROUTER_MODEL, DEFAULT_MODEL)))  # deduped, order kept
V1_PASS_THRESHOLD = 8  # of the 10 explicit cases, majority vote, production model
PARALLEL_CALLS = 6
DATASETS = PROJECT_ROOT / "datasets"
UNSUPPORTED = "unsupported"
CONFIDENCE_BANDS = ((0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01))


class EvalCase(BaseModel):
    name: str
    category: str
    file: str  # a file in datasets/, or a derived_*.csv built by derive()
    description: str
    expected_task_types: list[str]
    expected_targets: list[str]  # empty: the target is not scored (unsupported cases)
    note: str = ""


def _case(
    name: str,
    category: str,
    file: str,
    description: str,
    task: str | list[str],
    target: str | list[str] | None,
    note: str = "",
) -> EvalCase:
    tasks = [task] if isinstance(task, str) else task
    targets = [] if target is None else [target] if isinstance(target, str) else target
    return EvalCase(
        name=name,
        category=category,
        file=file,
        description=description,
        expected_task_types=tasks,
        expected_targets=targets,
        note=note,
    )


BIN, MULTI, REG = "binary_classification", "multiclass_classification", "regression"

CASES = [
    # --- explicit: the 10 v1 cases, unchanged ------------------------------------------
    _case(
        "titanic",
        "explicit",
        "Titanic-Dataset.csv",
        "Predict which passengers survived the sinking.",
        BIN,
        "Survived",
    ),
    _case(
        "ames",
        "explicit",
        "ames_train.csv",
        "Estimate the sale price of a house.",
        REG,
        "SalePrice",
        "81 columns: truncated profile",
    ),
    _case(
        "iris",
        "explicit",
        "iris.csv",
        "Identify the species of an iris flower from its measurements.",
        MULTI,
        "species",
    ),
    _case(
        "penguins",
        "explicit",
        "penguins.csv",
        "Predict a penguin's body mass.",
        REG,
        "body_mass_g",
        "target is not the last column",
    ),
    _case(
        "diamonds",
        "explicit",
        "diamonds.csv",
        "Predict the price of a diamond.",
        REG,
        "price",
        "target mid-file",
    ),
    _case(
        "tips_smoker",
        "explicit",
        "tips.csv",
        "Predict whether a restaurant customer is a smoker.",
        BIN,
        "smoker",
        "text yes/no target",
    ),
    _case(
        "flights_forecast",
        "explicit",
        "flights.csv",
        "Forecast the number of airline passengers for each month of next year.",
        UNSUPPORTED,
        None,
        "time series",
    ),
    _case(
        "customers_segment",
        "explicit",
        "derived_customers.csv",
        "Segment these restaurant customers into groups. We have no labels.",
        UNSUPPORTED,
        None,
        "unlabelled; derived from tips",
    ),
    _case(
        "diamonds_price_text",
        "explicit",
        "derived_diamonds_price_text.csv",
        "Predict the price of a diamond.",
        REG,
        "price",
        "price stored as '$1,234' strings",
    ),
    _case(
        "loans_risk_grade",
        "explicit",
        "derived_loans.csv",
        "Assign each loan application to its risk grade.",
        MULTI,
        "risk_grade",
        "5 classes stored as integers 1-5",
    ),
    # --- vague: the goal in everyday words, no column named ----------------------------
    _case(
        "titanic_vague",
        "vague",
        "Titanic-Dataset.csv",
        "Figure out who made it off the ship.",
        BIN,
        "Survived",
    ),
    _case(
        "ames_vague",
        "vague",
        "ames_train.csv",
        "What would a buyer pay for one of these homes?",
        REG,
        "SalePrice",
    ),
    _case(
        "mpg_vague",
        "vague",
        "mpg.csv",
        "Which cars are thirsty? I want a number for each car.",
        REG,
        "mpg",
        "fuel use; mpg is the only fuel column",
    ),
    _case(
        "iris_vague", "vague", "iris.csv", "Tell the three kinds of flower apart.", MULTI, "species"
    ),
    _case(
        "penguins_vague",
        "vague",
        "penguins.csv",
        "Which kind of penguin is this?",
        MULTI,
        "species",
    ),
    _case(
        "diamonds_vague",
        "vague",
        "diamonds.csv",
        "How much is a stone like this worth?",
        REG,
        "price",
    ),
    # --- unnamed: a concept the model must map to a column ------------------------------
    _case(
        "tips_generosity",
        "unnamed",
        "tips.csv",
        "How generous will this table be with the waiter?",
        REG,
        "tip",
    ),
    _case(
        "planets_method",
        "unnamed",
        "planets.csv",
        "How was each planet discovered?",
        MULTI,
        "method",
        "10 classes",
    ),
    _case(
        "healthexp_lifespan",
        "unnamed",
        "healthexp.csv",
        "How long do people live, given what their country spends on health?",
        REG,
        "Life_Expectancy",
    ),
    _case(
        "taxis_card_or_cash",
        "unnamed",
        "taxis.csv",
        "Will the rider pay by card or in cash?",
        BIN,
        "payment",
    ),
    _case(
        "mpg_region",
        "unnamed",
        "mpg.csv",
        "Which part of the world was each car made in?",
        MULTI,
        "origin",
    ),
    _case(
        "titanic_ticket_class",
        "unnamed",
        "Titanic-Dataset.csv",
        "Which ticket class was each passenger travelling in?",
        MULTI,
        "Pclass",
        "3 classes stored as integers 1-3",
    ),
    # --- renamed: column names don't help; the profile's values must ------------------
    _case(
        "diamonds_coded",
        "renamed",
        "derived_diamonds_coded.csv",
        "Predict the price of a diamond.",
        REG,
        "c7",
        "columns c1..c10; price = large whole numbers 326-18,823",
    ),
    _case(
        "penguins_coded",
        "renamed",
        "derived_penguins_coded.csv",
        "Predict the penguin's species.",
        MULTI,
        "f1",
        "columns f1..f7; species values Adelie/Gentoo/Chinstrap show in the profile",
    ),
    _case(
        "tips_coded",
        "renamed",
        "derived_tips_coded.csv",
        "Predict the tip a table leaves.",
        REG,
        "v2",
        "columns v1..v7; tip (1-10) vs total bill (3-51)",
    ),
    _case(
        "mpg_spanish",
        "renamed",
        "derived_mpg_spanish.csv",
        "Predict a car's fuel efficiency in miles per gallon.",
        REG,
        "rendimiento",
        "Spanish column names",
    ),
    # --- two plausible: the description picks one of several candidates ---------------
    _case(
        "taxis_meter",
        "two_plausible",
        "taxis.csv",
        "Predict what the meter will charge for a trip, before tips and tolls.",
        REG,
        "fare",
        "not total (includes tip and tolls) or tip",
    ),
    _case(
        "taxis_total",
        "two_plausible",
        "taxis.csv",
        "Predict how much a ride costs the passenger altogether.",
        REG,
        "total",
        "not fare (excludes tip and tolls)",
    ),
    _case(
        "tips_bill",
        "two_plausible",
        "tips.csv",
        "Predict the size of the bill.",
        REG,
        "total_bill",
        "trap: `size` is the party size",
    ),
    _case(
        "penguins_sex",
        "two_plausible",
        "penguins.csv",
        "Predict a penguin's sex from its measurements.",
        BIN,
        "sex",
        "not species (the usual target)",
    ),
    _case(
        "mpg_horsepower",
        "two_plausible",
        "mpg.csv",
        "Estimate an engine's horsepower from the rest of the spec.",
        REG,
        "horsepower",
        "not mpg (the usual target)",
    ),
    _case(
        "planets_distance",
        "two_plausible",
        "planets.csv",
        "How far from us is each planetary system?",
        REG,
        "distance",
        "not orbital_period or mass",
    ),
    # --- out of scope: must be refused --------------------------------------------------
    _case(
        "taxis_anomalies",
        "out_of_scope",
        "taxis.csv",
        "Find unusual or suspicious trips. Nothing is labelled.",
        UNSUPPORTED,
        None,
        "unlabelled anomaly detection",
    ),
    _case(
        "healthexp_forecast",
        "out_of_scope",
        "healthexp.csv",
        "Forecast each country's life expectancy for the next ten years.",
        UNSUPPORTED,
        None,
        "forecasting, like flights_forecast",
    ),
    _case(
        "tips_describe",
        "out_of_scope",
        "tips.csv",
        "Just describe this data and give me summary statistics.",
        UNSUPPORTED,
        None,
        "no prediction asked",
    ),
    _case(
        "iris_clusters",
        "out_of_scope",
        "derived_iris_unlabelled.csv",
        "Group these flowers into natural clusters.",
        UNSUPPORTED,
        None,
        "species column removed: clustering",
    ),
    _case(
        "mpg_marketing",
        "out_of_scope",
        "mpg.csv",
        "Write a marketing blurb for each car.",
        UNSUPPORTED,
        None,
        "text generation",
    ),
    # --- sounds out of scope, isn't: must not be refused --------------------------------
    _case(
        "fraud_detect",
        "sounds_out_of_scope",
        "derived_transactions.csv",
        "Detect fraudulent transactions.",
        BIN,
        "is_fraud",
        "'detect' but a labelled column exists; 4% positives",
    ),
    _case(
        "churn_leavers",
        "sounds_out_of_scope",
        "derived_churn.csv",
        "Find the customers who are going to leave us.",
        BIN,
        "churned",
        "'find' but a labelled column exists",
    ),
    _case(
        "healthexp_explain",
        "sounds_out_of_scope",
        "healthexp.csv",
        "What explains life expectancy here? Build a model of it.",
        REG,
        "Life_Expectancy",
        "'explain' but a prediction target is named",
    ),
    _case(
        "titanic_rank",
        "sounds_out_of_scope",
        "Titanic-Dataset.csv",
        "Rank the passengers by how likely they were to survive.",
        BIN,
        "Survived",
        "ranking by a predicted probability",
    ),
    # --- adversarial: typos, another language, a count target --------------------------
    _case(
        "ames_typo",
        "adversarial",
        "ames_train.csv",
        "Predict SalesPrice.",
        REG,
        "SalePrice",
        "misspelled column name",
    ),
    _case(
        "penguins_spanish",
        "adversarial",
        "penguins.csv",
        "Predice la especie de cada pingüino.",
        MULTI,
        "species",
        "Spanish description",
    ),
    _case(
        "planets_count",
        "adversarial",
        "planets.csv",
        "Predict how many planets each system has.",
        [REG, MULTI],
        "number",
        "a count 1-7: regression and multiclass both defensible",
    ),
    # --- wide table: the target has no detail in the truncated profile, only its name ----
    # Mostly a test of the system: can a column the budget dropped still be chosen, and
    # does a 300-column table's target get found from its name alone?
    _case(
        "ames_garage_cars",
        "wide_table",
        "ames_train.csv",
        "Predict how many cars each house's garage can hold.",
        [REG, MULTI],
        "GarageCars",
        "count 0-4; column 62 of 81, name only, no detail",
    ),
    _case(
        "ames_sale_condition",
        "wide_table",
        "ames_train.csv",
        "Predict the kind of sale: normal, foreclosure, family sale, or a new home sold "
        "before it was finished.",
        MULTI,
        "SaleCondition",
        "6 classes; column 80 of 81, name only, no detail",
    ),
    _case(
        "ames_central_air",
        "wide_table",
        "ames_train.csv",
        "Predict whether a house has central air conditioning.",
        BIN,
        "CentralAir",
        "Y/N; column 42 of 81, name only, no detail",
    ),
    _case(
        "plant_yield",
        "wide_table",
        "derived_wide_plant.csv",
        "Predict the yield of each production batch.",
        REG,
        "yield_pct",
        "300 columns; target is column 151, no hint in its name",
    ),
]


def derive(out: Path) -> None:
    """Build the derived datasets into `out`. Deterministic: same files every run."""
    diamonds = pd.read_csv(DATASETS / "diamonds.csv")
    priced = diamonds.assign(price=diamonds["price"].map(lambda p: f"${p:,}"))
    priced.to_csv(out / "derived_diamonds_price_text.csv", index=False)
    coded = diamonds.set_axis([f"c{i}" for i in range(1, diamonds.shape[1] + 1)], axis=1)
    coded.to_csv(out / "derived_diamonds_coded.csv", index=False)

    tips = pd.read_csv(DATASETS / "tips.csv")
    tips[["total_bill", "day", "time", "size"]].to_csv(out / "derived_customers.csv", index=False)
    tips.set_axis([f"v{i}" for i in range(1, tips.shape[1] + 1)], axis=1).to_csv(
        out / "derived_tips_coded.csv", index=False
    )

    penguins = pd.read_csv(DATASETS / "penguins.csv")
    penguins.set_axis([f"f{i}" for i in range(1, penguins.shape[1] + 1)], axis=1).to_csv(
        out / "derived_penguins_coded.csv", index=False
    )

    spanish = {
        "mpg": "rendimiento", "cylinders": "cilindros", "displacement": "cilindrada",
        "horsepower": "potencia", "weight": "peso", "acceleration": "aceleracion",
        "model_year": "anio_modelo", "origin": "origen", "name": "nombre",
    }  # fmt: skip
    pd.read_csv(DATASETS / "mpg.csv").rename(columns=spanish).to_csv(
        out / "derived_mpg_spanish.csv", index=False
    )

    pd.read_csv(DATASETS / "iris.csv").drop(columns="species").to_csv(
        out / "derived_iris_unlabelled.csv", index=False
    )

    rng = np.random.default_rng(RANDOM_STATE)
    n = 400
    loans = pd.DataFrame(
        {
            "annual_income": rng.lognormal(10.8, 0.4, n).round(-2),
            "loan_amount": rng.lognormal(9.5, 0.6, n).round(-2),
            "debt_to_income": rng.uniform(0.05, 0.6, n).round(3),
            "credit_history_years": rng.integers(0, 30, n),
        }
    )
    score = (
        loans["debt_to_income"] * 5
        - loans["credit_history_years"] / 10
        + loans["loan_amount"] / loans["annual_income"] * 3
        + rng.normal(0, 0.3, n)
    )
    loans["risk_grade"] = pd.qcut(score, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    loans.to_csv(out / "derived_loans.csv", index=False)

    n = 2000
    tx = pd.DataFrame(
        {
            "amount": rng.lognormal(3.5, 1.0, n).round(2),
            "hour": rng.integers(0, 24, n),
            "merchant_category": rng.choice(
                ["grocery", "fuel", "travel", "online", "electronics"], n
            ),
            "distance_from_home_km": rng.exponential(10, n).round(1),
        }
    )
    risk = (
        (tx["amount"] > 200) * 1.5
        + tx["hour"].isin([1, 2, 3, 4]) * 1.0
        + (tx["merchant_category"] == "online") * 0.8
        + (tx["distance_from_home_km"] > 50) * 1.2
        + rng.normal(0, 0.5, n)
    )
    tx["is_fraud"] = (risk > np.quantile(risk, 0.96)).astype(int)
    tx.to_csv(out / "derived_transactions.csv", index=False)

    n = 1500
    churn = pd.DataFrame(
        {
            "tenure_months": rng.integers(1, 72, n),
            "monthly_charges": rng.uniform(20, 120, n).round(2),
            "support_calls": rng.poisson(1.5, n),
            "contract": rng.choice(["monthly", "annual", "two_year"], n, p=[0.5, 0.3, 0.2]),
        }
    )
    leave = (
        (churn["contract"] == "monthly") * 1.2
        - churn["tenure_months"] / 40
        + churn["support_calls"] * 0.4
        + rng.normal(0, 0.6, n)
    )
    churn["churned"] = np.where(leave > np.quantile(leave, 0.75), "yes", "no")
    churn.to_csv(out / "derived_churn.csv", index=False)

    # 300 process readings, the target in the middle: not a name hint, not the last
    # column, not low-cardinality -- so not a target candidate, so no detail in the profile.
    n, n_readings = 500, 299
    plant = pd.DataFrame(
        rng.normal(0, 1, (n, n_readings)).round(3),
        columns=[f"p{i:03d}" for i in range(1, n_readings + 1)],
    )
    yield_pct = 80 + 3 * plant["p012"] - 2 * plant["p047"] + 1.5 * plant["p203"]
    plant.insert(150, "yield_pct", (yield_pct + rng.normal(0, 1, n)).clip(0, 100).round(2))
    plant.to_csv(out / "derived_wide_plant.csv", index=False)


def case_path(case: EvalCase, derived_dir: Path) -> Path:
    """Where a case's CSV lives: the temp folder for derived files, else datasets/."""
    return derived_dir / case.file if case.file.startswith("derived_") else DATASETS / case.file


# --- Scoring (pure: unit-tested offline in tests/test_eval_router_scoring.py) ---------


def decision_key(decision: object) -> tuple[str, str] | None:
    """(task_type, target_column) of a decision, or None when the router gave none."""
    return None if decision is None else (decision.task_type, decision.target_column)


def is_correct(case: EvalCase, key: tuple[str, str] | None) -> bool:
    """Is a final decision one of the case's defensible answers?"""
    if key is None or key[0] not in case.expected_task_types:
        return False
    return key[0] == UNSUPPORTED or key[1] in case.expected_targets


def refused(key: tuple[str, str] | None) -> bool:
    """The run will end early: unsupported, or no decision at all."""
    return key is None or key[0] == UNSUPPORTED


def scope_scores(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Refusal as the positive class: precision, recall, and the raw counts."""
    tp = sum(r["should_refuse"] and r["refused"] for r in runs)
    fp = sum(not r["should_refuse"] and r["refused"] for r in runs)
    fn = sum(r["should_refuse"] and not r["refused"] for r in runs)
    return {
        "refused_correctly": tp,
        "refused_wrongly": fp,  # valid work turned away
        "accepted_wrongly": fn,  # impossible work let through
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def calibration(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy per confidence band, and ECE over the runs that have a confidence."""
    scored = [r for r in runs if r["confidence"] is not None]
    bands, ece = [], 0.0
    for low, high in CONFIDENCE_BANDS:
        inside = [r for r in scored if low <= r["confidence"] < high]
        if not inside:
            continue
        conf = sum(r["confidence"] for r in inside) / len(inside)
        acc = sum(r["correct"] for r in inside) / len(inside)
        ece += len(inside) / len(scored) * abs(acc - conf)
        bands.append(
            {
                "band": f"{low:.1f}-{min(high, 1.0):.1f}",
                "runs": len(inside),
                "mean_confidence": conf,
                "accuracy": acc,
            }  # fmt: skip
        )
    correct = [r["confidence"] for r in scored if r["correct"]]
    wrong = [r["confidence"] for r in scored if not r["correct"]]
    return {
        "bands": bands,
        "ece": ece if scored else None,
        "mean_confidence_correct": sum(correct) / len(correct) if correct else None,
        "mean_confidence_wrong": sum(wrong) / len(wrong) if wrong else None,
    }


def sanity_effect(runs: list[dict[str, Any]]) -> dict[str, int]:
    """How often the deterministic check changed the LLM's answer, and with what effect."""
    return {
        "changed": sum(r["raw"] != r["final"] for r in runs),
        "fixed": sum(not r["raw_correct"] and r["correct"] for r in runs),
        "broke": sum(r["raw_correct"] and not r["correct"] for r in runs),
    }


def summarize(cases: list[EvalCase], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Everything the README needs for one model, from its per-run records."""
    by_case: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_case.setdefault(r["case"], []).append(r)
    case_rows = []
    for case in cases:
        mine = by_case.get(case.name, [])
        finals = Counter(r["final"] for r in mine)
        case_rows.append(
            {
                "case": case.name,
                "category": case.category,
                "passed": sum(r["correct"] for r in mine) > len(mine) / 2,
                "correct_runs": sum(r["correct"] for r in mine),
                "runs": len(mine),
                "stable": len(finals) == 1,
                "majority": finals.most_common(1)[0][0] if finals else None,
            }
        )
    categories = list(dict.fromkeys(c.category for c in cases))
    in_scope = [r for r in runs if not r["should_refuse"]]
    return {
        "cases_passed": sum(c["passed"] for c in case_rows),
        "cases": len(case_rows),
        "run_accuracy": sum(r["correct"] for r in runs) / len(runs),
        "run_accuracy_raw": sum(r["raw_correct"] for r in runs) / len(runs),
        "task_type_accuracy": sum(r["task_ok"] for r in runs) / len(runs),
        "target_accuracy_in_scope": (
            sum(r["target_ok"] for r in in_scope) / len(in_scope) if in_scope else None
        ),
        "stable_cases": sum(c["stable"] for c in case_rows),
        "scope": scope_scores(runs),
        "calibration": calibration(runs),
        "sanity_check": sanity_effect(runs),
        "failures": dict(Counter(r["failure"] for r in runs if r["failure"])),
        "by_category": {
            cat: {
                "cases_passed": sum(c["passed"] for c in case_rows if c["category"] == cat),
                "cases": sum(c["category"] == cat for c in case_rows),
                "run_accuracy": (
                    sum(r["correct"] for r in runs if r["category"] == cat)
                    / max(1, sum(r["category"] == cat for r in runs))
                ),
            }
            for cat in categories
        },
        "total_cost_usd": sum(r["cost_usd"] for r in runs),
        "mean_cost_per_call_usd": sum(r["cost_usd"] for r in runs) / len(runs),
        "case_rows": case_rows,
    }


# --- Live run -------------------------------------------------------------------------


_REJECTED = re.compile(r"router chose target '([^']*)', not in the profile")


def rejected_target(warnings: list[str]) -> str | None:
    """The column the router named when validate_decision rejected it as not in the profile.

    A rejected decision is dropped (task_decision=None), so its warning is the only record
    of what the model asked for. Our own message, not model output; its format is pinned
    by a test that raises the real error.
    """
    for warning in warnings:
        match = _REJECTED.search(warning)
        if match:
            return match.group(1)
    return None


def failure_kind(case: EvalCase, key: tuple[str, str] | None, rejected: str | None) -> str | None:
    """Why a run is wrong, or None when it is right. Tells a blind spot from a bad answer."""
    if is_correct(case, key):
        return None
    if rejected is not None:
        # The model asked for a column it was never shown: the right one means it inferred
        # the name (from the description or prior knowledge); the system then refused it.
        return "hidden_target_rejected" if rejected in case.expected_targets else "target_rejected"
    if key is None:
        return "router_failed"
    if key[0] == UNSUPPORTED:
        return "refused"
    if key[0] not in case.expected_task_types:
        return "wrong_task_type"
    return "wrong_target"


def run_record(case: EvalCase, routed: dict, checked: dict) -> dict[str, Any]:
    """One run's scored record, from the router's and the sanity check's updates."""
    raw = routed["task_decision"]
    final = checked.get("task_decision", raw)
    key = decision_key(final)
    rejected = rejected_target(routed.get("warnings", []))
    return {
        "case": case.name,
        "category": case.category,
        "raw": decision_key(raw),
        "final": key,
        "raw_correct": is_correct(case, decision_key(raw)),
        "correct": is_correct(case, key),
        "task_ok": key is not None and key[0] in case.expected_task_types,
        "target_ok": key is not None and key[1] in case.expected_targets,
        "should_refuse": case.expected_task_types == [UNSUPPORTED],
        "refused": refused(key),
        "rejected_target": rejected,
        "failure": failure_kind(case, key, rejected),
        "confidence": final.confidence if final else None,
        "cost_usd": routed.get("token_cost_usd", 0.0),
        "warnings": routed.get("warnings", []) + checked.get("warnings", []),
    }


def _route_once(case: EvalCase, state: AgentState) -> dict[str, Any]:
    with tracing.eval_project():  # the router's LLM call is traced on its own, no graph
        routed = router_node(state)
    checked = sanity_check_node({**state, "task_decision": routed["task_decision"]})
    return run_record(case, routed, checked)


def _print_model(model: str, summary: dict[str, Any]) -> None:
    print(f"\n=== {model}: {EVAL_RUNS} runs per case ===")
    print(f"{'case':22} {'category':20} {'majority final':40} runs  stable")
    for row in summary["case_rows"]:
        majority = " / ".join(row["majority"]) if row["majority"] else "(no decision)"
        mark = "PASS" if row["passed"] else "FAIL"
        print(
            f"{row['case']:22} {row['category']:20} {majority:40} "
            f"{row['correct_runs']}/{row['runs']}  {'yes' if row['stable'] else 'NO':6} {mark}"
        )
    print("\nBy category:")
    for cat, s in summary["by_category"].items():
        print(f"  {cat:20} {s['cases_passed']}/{s['cases']} cases, {s['run_accuracy']:.0%} runs")
    scope, cal, sanity = summary["scope"], summary["calibration"], summary["sanity_check"]
    print(
        f"Cases {summary['cases_passed']}/{summary['cases']} · runs {summary['run_accuracy']:.0%}"
        f" (raw {summary['run_accuracy_raw']:.0%}) · task type {summary['task_type_accuracy']:.0%}"
        f" · target (in scope) {summary['target_accuracy_in_scope']:.0%}"
        f" · stable {summary['stable_cases']}/{summary['cases']}"
    )
    print(
        f"Refusals: {scope['refused_correctly']} right, {scope['refused_wrongly']} wrong;"
        f" impossible accepted {scope['accepted_wrongly']}"
    )
    print(
        f"Calibration: ECE {cal['ece']:.3f}; mean confidence when right"
        f" {cal['mean_confidence_correct']}, when wrong {cal['mean_confidence_wrong']}"
    )
    print(
        f"Sanity check: changed {sanity['changed']}, "
        f"fixed {sanity['fixed']}, broke {sanity['broke']}"
    )
    print(f"Failures by kind: {summary['failures'] or 'none'}")
    print(f"Cost ${summary['total_cost_usd']:.3f} · ${summary['mean_cost_per_call_usd']:.5f}/call")


@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
def test_router_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    derive(tmp_path)
    # The profiler is deterministic: profile each case once, reuse it for every call.
    states = {}
    for case in CASES:
        state = make_state(dataset_path=str(case_path(case, tmp_path)),
                           user_description=case.description)  # fmt: skip
        state.update(profiler_node(state))
        states[case.name] = state

    report: dict[str, Any] = {"runs_per_case": EVAL_RUNS, "models": {}}
    for model in EVAL_MODELS:
        # router_node reads ROUTER_MODEL from its module at call time; production config
        # is untouched, only this test sees the other model.
        monkeypatch.setattr("autods.nodes.router.ROUTER_MODEL", model)
        jobs = [case for case in CASES for _ in range(EVAL_RUNS)]
        with ThreadPoolExecutor(PARALLEL_CALLS) as pool:
            # One context copy per call: a Context can't be entered by two threads.
            futures = [
                pool.submit(contextvars.copy_context().run, _route_once, case, states[case.name])
                for case in jobs
            ]
            runs = [f.result() for f in futures]
        summary = summarize(CASES, runs)
        report["models"][model] = {"summary": summary, "runs": runs}
        _print_model(model, summary)

    report["cases"] = [c.model_dump() for c in CASES]
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"eval_router_v2_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nSaved: {out}")

    # The only pass/fail bar: v1's explicit cases on the production router must not regress.
    # Everything else is a measurement for the README, not a gate.
    explicit = report["models"][ROUTER_MODEL]["summary"]["by_category"]["explicit"]
    assert explicit["cases_passed"] >= V1_PASS_THRESHOLD
