"""LangSmith tracing: status, trace IDs, run config, eval project, links. No network."""

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langsmith import tracing_context
from langsmith import utils as ls_utils

from autods import tracing
from autods.config import PROJECT_ROOT, TRACING_LOOKUP_RETRY_S
from autods.graph import RECURSION_LIMIT, build_graph, initial_state
from autods.nodes.artifacts import run_record
from autods.progress import GraphRun
from autods.state import ReportNarrative, TaskDecision
from tests.helpers import install_scripted_llm, make_state, ok_result

TITANIC = PROJECT_ROOT / "datasets" / "Titanic-Dataset.csv"


@pytest.fixture(autouse=True)
def fresh_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """langsmith caches environment lookups: clear them around tests that change the env."""
    for name in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    ls_utils.get_env_var.cache_clear()
    tracing._project_ids.clear()
    yield
    ls_utils.get_env_var.cache_clear()
    tracing._project_ids.clear()


def _with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2-test-not-real")
    ls_utils.get_env_var.cache_clear()


# --- On / off -----------------------------------------------------------------------------


def test_off_in_tests_means_no_trace_id() -> None:
    # tests/conftest.py switches tracing off for every unit test, whatever .env says.
    assert tracing.enabled() is False
    assert tracing.new_trace_id() is None
    assert tracing.status_line().startswith("LangSmith tracing off")
    assert tracing.problem() is None


def test_tracing_true_in_the_environment_cannot_turn_it_on_in_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What a developer's .env with LANGSMITH_TRACING=true looks like to the test run.
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    _with_key(monkeypatch)
    assert tracing.enabled() is False


def test_on_gives_a_time_ordered_uuid_and_names_the_project(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_key(monkeypatch)
    with tracing_context(enabled=True):
        trace_id = tracing.new_trace_id()
        line = tracing.status_line()
    assert uuid.UUID(trace_id).version == 7
    assert line == f"LangSmith tracing on → project '{tracing.project_name()}'."


def test_on_without_a_key_is_reported_not_silent() -> None:
    with tracing_context(enabled=True):
        assert "LANGSMITH_API_KEY is not set" in tracing.problem()
        assert tracing.status_line() == tracing.problem()


def test_eval_runs_go_to_their_own_project() -> None:
    normal = tracing.project_name()
    with tracing.eval_project() as name:
        assert tracing.project_name() == name == f"{normal}-eval"
    assert tracing.project_name() == normal


# --- Run config ---------------------------------------------------------------------------


def test_run_config_names_and_tags_the_run() -> None:
    trace_id = str(uuid.uuid4())
    state = initial_state(TITANIC, "d", None, "runs/20261206_120000_titanic", trace_id)

    config = tracing.run_config(state, "api")

    assert config["run_id"] == uuid.UUID(trace_id)
    assert config["run_name"] == "autods"
    assert config["tags"] == ["autods", "api"]
    assert config["metadata"] == {
        "autods_run": "20261206_120000_titanic",
        "dataset": "Titanic-Dataset.csv",
        "entry": "api",
    }


def test_run_config_without_a_trace_id_lets_langchain_pick_one() -> None:
    config = tracing.run_config(make_state(run_dir="runs/x", dataset_path="d.csv"), None)
    assert "run_id" not in config
    assert config["tags"] == ["autods"]


class _ChainStarts(BaseCallbackHandler):
    """Records every chain span LangChain starts: what a LangSmith tracer would receive."""

    def __init__(self) -> None:
        self.starts: list[dict[str, Any]] = []

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs):  # noqa: ANN001, ANN201
        self.starts.append({"run_id": run_id, "parent": parent_run_id, **kwargs})


def test_the_graph_root_span_gets_the_trace_id_from_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The claim run.json depends on: LangGraph hands config["run_id"] to the root span.
    unsupported = TaskDecision(
        task_type="unsupported",
        target_column="Survived",
        reasoning="clustering",
        confidence=0.9,
        unsupported_reason="Clustering is out of scope.",
    )
    narrative = ReportNarrative(
        summary="s", task="t", features="f", recommendation="r", caveats="c"
    )
    install_scripted_llm(
        monkeypatch,
        {TaskDecision: [ok_result(unsupported)], ReportNarrative: [ok_result(narrative)]},
    )
    trace_id = str(uuid.uuid4())
    (tmp_path / "run").mkdir()
    state = initial_state(TITANIC, "cluster these", None, tmp_path / "run", trace_id)
    spans = _ChainStarts()
    config = {
        "recursion_limit": RECURSION_LIMIT,
        **tracing.run_config(state, "cli"),
        "callbacks": [spans],
    }

    build_graph().invoke(state, config)

    [root] = [s for s in spans.starts if s["parent"] is None]
    assert root["run_id"] == uuid.UUID(trace_id)
    assert {"autods", "cli"} <= set(root["tags"])
    assert root["metadata"]["autods_run"] == "run"


def test_graph_run_passes_the_tracing_config(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class _Graph:
        def stream(self, state, config, stream_mode):  # noqa: ANN001, ANN201
            seen.update(config)
            return iter(())

    monkeypatch.setattr("autods.progress.build_graph", lambda: _Graph())
    trace_id = str(uuid.uuid4())

    list(GraphRun(initial_state(TITANIC, "d", None, "runs/r", trace_id), entry="api").events())

    assert seen["recursion_limit"] == RECURSION_LIMIT
    assert seen["run_id"] == uuid.UUID(trace_id)
    assert seen["tags"] == ["autods", "api"]


# --- run.json -----------------------------------------------------------------------------


def test_run_json_names_the_trace_only_when_there_is_one(tmp_path: Path) -> None:
    assert run_record(make_state(run_dir=str(tmp_path)))["trace"] is None

    trace_id = str(uuid.uuid4())
    record = run_record(make_state(run_dir=str(tmp_path), trace_id=trace_id))
    assert record["trace"] == {"id": trace_id, "project": tracing.project_name()}


# --- Links --------------------------------------------------------------------------------


class _Project:
    id = uuid.UUID("11111111-1111-1111-1111-111111111111")
    tenant_id = uuid.UUID("22222222-2222-2222-2222-222222222222")


def _fake_client(monkeypatch: pytest.MonkeyPatch, *, fail: bool = False) -> list[str]:
    """Replace the LangSmith client; returns the project names it was asked about."""
    lookups: list[str] = []

    class _Client:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def read_project(self, *, project_name: str) -> _Project:
            lookups.append(project_name)
            if fail:
                raise ConnectionError("LangSmith unreachable")
            return _Project()

    monkeypatch.setattr("autods.tracing.Client", _Client)
    return lookups


def test_trace_url_points_at_the_trace_and_looks_the_project_up_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_key(monkeypatch)
    lookups = _fake_client(monkeypatch)

    url = tracing.trace_url("abc-123", "auto-ds-agent")
    again = tracing.trace_url("def-456", "auto-ds-agent")

    assert url == (
        "https://smith.langchain.com/o/22222222-2222-2222-2222-222222222222"
        "/projects/p/11111111-1111-1111-1111-111111111111/r/abc-123?poll=true"
    )
    assert again.endswith("/r/def-456?poll=true")
    assert lookups == ["auto-ds-agent"]  # cached: one lookup per project


def test_no_link_without_a_trace_or_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    lookups = _fake_client(monkeypatch)
    assert tracing.trace_url("abc", "auto-ds-agent") is None  # no key: don't even ask
    _with_key(monkeypatch)
    assert tracing.trace_url(None, "auto-ds-agent") is None
    assert tracing.trace_url("abc", None) is None
    assert lookups == []


def test_unreachable_langsmith_means_no_link_and_a_later_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_key(monkeypatch)
    lookups = _fake_client(monkeypatch, fail=True)
    now = [1000.0]
    monkeypatch.setattr("autods.tracing.time.monotonic", lambda: now[0])

    assert tracing.trace_url("abc", "p") is None
    assert tracing.trace_url("abc", "p") is None  # inside the retry window: no new call
    now[0] += TRACING_LOOKUP_RETRY_S + 1
    assert tracing.trace_url("abc", "p") is None
    assert lookups == ["p", "p"]
