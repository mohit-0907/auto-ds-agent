"""AgentState and every Pydantic model passed between graph nodes.

State is the only channel between nodes: no globals, no side-channels.

Every model here is produced either by deterministic Python (``DataProfile``,
``ModelResult``) or by a single structured LLM call (``TaskDecision``).
``TaskDecision`` is the only model whose ``Field(description=...)`` text reaches
a model as JSON schema; elsewhere the descriptions are documentation.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class ColumnProfile(BaseModel):
    """Deterministic summary of one column, sized to fit inside a prompt.

    Produced by the profiler node. The numeric statistics are ``None`` for
    non-numeric columns. ``sample_values`` is typed ``list[str]`` deliberately:
    it forces the profiler to stringify pandas/numpy scalars at construction
    time, which is what keeps the whole profile JSON-serializable.
    """

    model_config = ConfigDict(frozen=True)

    name: str = Field(description="Name of the column.")
    dtype: str = Field(description="Pandas dtype of the column, as a string.")
    is_categorical: bool = Field(
        description="Whether the profiler treats this column as categorical."
    )
    null_fraction: float = Field(
        ge=0, le=1, description="Fraction of values in the column that are null."
    )
    n_unique: int = Field(ge=0, description="Number of distinct non-null values.")
    cardinality_ratio: float = Field(
        ge=0, le=1, description="n_unique divided by the dataset row count."
    )
    sample_values: list[str] = Field(
        description="Up to three example values from the column, stringified."
    )
    min: float | None = Field(default=None, description="Minimum value; None if non-numeric.")
    max: float | None = Field(default=None, description="Maximum value; None if non-numeric.")
    mean: float | None = Field(default=None, description="Mean value; None if non-numeric.")
    std: float | None = Field(default=None, description="Standard deviation; None if non-numeric.")
    skew: float | None = Field(default=None, description="Skewness; None if non-numeric.")


class DataProfile(BaseModel):
    """Dataset-level facts plus per-column profiles. Output of the profiler node.

    Serialized into the router prompt, so it must stay under the Phase 1 token
    budget. When it does not fit, the profiler drops per-column detail and sets
    ``columns_truncated`` so the router knows it is seeing a partial view. The
    dropped columns stay listed by name in ``columns_without_detail``: a column
    the router cannot see is a column it cannot choose as the target.
    """

    model_config = ConfigDict(frozen=True)

    n_rows: int = Field(ge=0, description="Number of rows in the dataset.")
    n_cols: int = Field(ge=0, description="Number of columns in the dataset.")
    size_mb: float = Field(ge=0, description="In-memory size of the dataset in megabytes.")
    n_duplicate_rows: int = Field(ge=0, description="Number of fully duplicated rows.")
    columns: list[ColumnProfile] = Field(description="Per-column profiles.")
    target_candidates: list[str] = Field(
        default_factory=list,
        description="Column names that plausibly hold the target, for the router to choose from.",
    )
    columns_truncated: bool = Field(
        default=False,
        description="True if per-column detail was dropped to fit the prompt token budget.",
    )
    columns_without_detail: list[str] = Field(
        default_factory=list,
        description="Names of the columns whose detail was dropped, in dataset order. "
        "Set when columns_truncated; together with columns, every column in the dataset.",
    )
    constant_columns: list[str] = Field(
        default_factory=list,
        description="Columns with at most one distinct non-null value.",
    )
    dtype_summary: dict[str, int] = Field(
        default_factory=dict,
        description="Column count per dtype, covering all columns. Set when columns_truncated.",
    )


class TaskDecision(BaseModel):
    """The router's judgment about which ML problem this dataset represents.

    The only LLM-authored model in the project, produced via
    ``.with_structured_output(TaskDecision)``. Mutable, so the deterministic
    sanity check that follows the LLM call can correct ``task_type`` in place.
    """

    task_type: Literal[
        "binary_classification", "multiclass_classification", "regression", "unsupported"
    ] = Field(
        description=(
            "The supervised learning task this dataset supports. Use "
            "'binary_classification' when the target has exactly two distinct values, "
            "'multiclass_classification' for three or more discrete classes, "
            "'regression' for a continuous numeric target, and 'unsupported' when no "
            "usable target exists or the problem is out of scope (time series "
            "forecasting, free text, image paths, or unlabeled data)."
        )
    )
    target_column: str = Field(
        description="Name of the column to predict. Must appear in the profile."
    )
    reasoning: str = Field(
        description="Two or three sentences justifying the task type and target choice."
    )
    confidence: float = Field(
        ge=0, le=1, description="Confidence in this decision, where 1.0 is certain."
    )
    unsupported_reason: str | None = Field(
        default=None,
        description="Why the dataset is unsupported. Required when task_type is "
        "'unsupported', otherwise null.",
    )


class FECode(BaseModel):
    """The codegen LLM's feature engineering attempt.

    LLM-authored via .with_structured_output(FECode), so these descriptions
    reach the model as JSON schema. Field order is deliberate: structured output
    is generated in schema order, so the model commits to its reasoning (and,
    on a retry, its diagnosis of the failure) before writing any code.
    """

    explanation: str = Field(
        description=(
            "Before any code: what the features are and why. On a retry, first name "
            "the error that occurred and its cause, then the fix. Three to six sentences."
        )
    )
    code: str = Field(
        description=(
            "Complete Python source defining engineer_features(df, target_column). Plain "
            "code only, no markdown fences, no example usage or tests."
        )
    )


class ReportNarrative(BaseModel):
    """The reporter LLM's prose, one field per report section.

    LLM-authored via .with_structured_output(ReportNarrative). Python builds
    every table and assembles the Markdown around these fields; every number
    in them is checked against the facts sheet before the report is written.
    """

    summary: str = Field(
        description="Two or three sentences: what was predicted, which model is recommended, "
        "and how much better it is than the baseline."
    )
    task: str = Field(
        description="Which task type and target were chosen and why, in two to four sentences."
    )
    features: str = Field(
        description="What feature engineering was applied. If any attempt failed, say what "
        "went wrong and how it was fixed, or that the fallback was used."
    )
    recommendation: str = Field(
        description="The recommended model and why, with trade-offs: accuracy versus "
        "prediction cost versus interpretability, using only numbers from the facts."
    )
    caveats: str = Field(
        description="Limitations of this result and concrete next steps, based on the "
        "warnings and facts. Three to five short bullet points as Markdown."
    )


class ModelResult(BaseModel):
    """One candidate model's cross-validated performance in the arena.

    Never LLM-authored -- every number here comes from sklearn. A model that
    fails to fit is recorded with ``status='failed'`` and an ``error`` rather
    than being dropped, so the report can surface what was attempted.
    """

    model_id: str = Field(description="Stable slug identifying the candidate, e.g. 'hgb'.")
    model_name: str = Field(description="Human-readable estimator name.")
    status: Literal["success", "failed"] = Field(description="Whether the model fit and scored.")
    metrics: dict[str, float] = Field(
        default_factory=dict, description="Mean cross-validated score per metric name."
    )
    metrics_std: dict[str, float] = Field(
        default_factory=dict, description="Standard deviation across folds, same keys as metrics."
    )
    primary_metric: str = Field(
        description="Key in metrics that the leaderboard ranks on. Determined by the "
        "task type before any model is fitted, so it is set even when status is 'failed'."
    )
    fold_scores: list[float] = Field(
        default_factory=list,
        description="The primary metric on each CV fold, in fold order. Every model faces "
        "the same folds, so these pair up across models for the fold-by-fold comparison "
        "that picks the best model.",
    )
    training_time_s: float = Field(
        ge=0, default=0.0, description="Fit time summed over all CV folds, in seconds."
    )
    predict_time_s: float = Field(
        ge=0,
        default=0.0,
        description="Mean time to predict and score one CV test fold, in seconds (scikit-"
        "learn's score_time; dominated by prediction). Measured, so the report's "
        "inference-cost trade-offs rest on numbers, not LLM guesses.",
    )
    error: str | None = Field(default=None, description="Failure message when status is 'failed'.")


class PairComparison(BaseModel):
    """The selection rule's test applied to the chosen model and one other model.

    The test always asks the same question: did the model with the better mean
    win enough of the shared folds to rule out luck? ``folds_won`` counts folds
    for that better-mean side, whichever of the two it is.
    """

    model_id: str = Field(description="The other model.")
    model_name: str
    better_mean: bool = Field(description="True if the other model's mean beat the chosen one's.")
    folds_won: int = Field(ge=0, description="Folds won by the better-mean model of the pair.")
    clearly: bool = Field(
        description="Whether the better-mean model clearly beat the other (enough folds AND "
        "a better mean), the same test select_best applies."
    )
    tested: bool = Field(
        description="Whether select_best itself ran this comparison. It only tests the "
        "top-mean model against simpler ones; the other rows are shown for context."
    )


class BaselineLift(BaseModel):
    """How much better the chosen model is than the dummy baseline, on the primary metric."""

    baseline_name: str
    baseline_score: float
    kind: Literal["difference", "percent"] = Field(
        description="'difference' (chosen minus baseline) for higher-is-better metrics; "
        "'percent' (error reduction) for error metrics such as RMSE."
    )
    value: float


class Selection(BaseModel):
    """Why the arena chose its model: the data behind the 'Why this model' panel.

    Recorded by the arena at decision time and saved in run.json, so a run's
    explanation never changes if the rule's settings change later.
    """

    chosen_model_id: str
    top_model_id: str = Field(description="The model with the best mean primary metric.")
    n_folds: int
    min_fold_wins: int = Field(description="Folds a model must win to clearly beat another.")
    comparisons: list[PairComparison] = Field(
        description="The chosen model against every other successful non-baseline model, "
        "in leaderboard order."
    )
    baseline: BaselineLift | None = None


class AgentState(TypedDict):
    """The single channel between graph nodes.

    Every key is always present; optional values are None rather than absent.
    Paths cross node boundaries, never DataFrames -- frames are not serializable
    and would make each checkpoint cost hundreds of megabytes.

    The five ``Annotated[..., operator.add]`` keys are written by more than one
    node (or more than once by the same node) and accumulate. Everything else is
    last-write-wins, which is what keeps a replayed or resumed run idempotent.

    ``token_cost_usd`` accumulates so that each LLM node returns only the cost of
    its own calls; no node can reset the running total by forgetting to add to it.
    """

    # Inputs
    dataset_path: str
    user_description: str
    target_column: str | None
    # This run's artifact folder, e.g. runs/20261010_143000_titanic/. Set once
    # when the run starts; every node that writes files writes inside it, so
    # later nodes find earlier outputs through state, not by guessing paths.
    run_dir: str
    # The LangSmith trace this run is sent to (a UUID chosen before the run starts),
    # or None when tracing is off. finalize records it in run.json, so a run folder
    # can link to its trace; no node reads it to make a decision.
    trace_id: str | None

    # Stage outputs
    data_profile: DataProfile | None
    task_decision: TaskDecision | None
    fe_code: str | None
    # One entry per FE attempt, index-aligned: fe_code_history[i] produced
    # tracebacks[i] (its ExecutionResult.feedback()) and fe_explanations[i].
    fe_code_history: Annotated[list[str], operator.add]
    fe_explanations: Annotated[list[str], operator.add]
    tracebacks: Annotated[list[str], operator.add]
    processed_data_path: str | None
    leaderboard: list[ModelResult]
    best_model_id: str | None
    selection: Selection | None  # why best_model_id won; None when no model was chosen
    report: str | None

    # Bookkeeping
    warnings: Annotated[list[str], operator.add]
    token_cost_usd: Annotated[float, operator.add]
