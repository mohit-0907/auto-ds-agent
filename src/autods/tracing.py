"""LangSmith tracing: is it on, which trace belongs to which run, and the link to it.

The tracing itself is LangChain's. With LANGSMITH_TRACING=true and LANGSMITH_API_KEY set,
every LLM call and every graph node (including the sandbox and the arena, with their
durations) is sent to LangSmith from a background thread; nothing in the nodes changes.
This module only adds what LangChain can't know:

- a trace ID chosen before the run starts, so run.json can name its trace;
- a run name, tags and metadata (run folder, dataset, entry point) to search by;
- a separate project for eval runs;
- the link from a run folder to its trace, for the web app.

Everything here degrades: tracing off, no key, or LangSmith unreachable means no trace ID
or no link, never a failed run.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import structlog
from langsmith import Client, tracing_context, uuid7
from langsmith import utils as ls_utils
from langsmith.run_helpers import get_tracing_context

from autods.config import (
    TRACING_EVAL_PROJECT_SUFFIX,
    TRACING_LOOKUP_RETRY_S,
    TRACING_LOOKUP_TIMEOUT_S,
)
from autods.state import AgentState

log = structlog.get_logger(__name__)

Entry = Literal["cli", "api", "eval"]


def enabled() -> bool:
    """True when LangChain will send traces: LANGSMITH_TRACING (or its aliases) is "true"."""
    return ls_utils.tracing_is_enabled() is True


def project_name() -> str:
    """The project traces go to now: an eval_project() block's, else LANGSMITH_PROJECT."""
    return get_tracing_context()["project_name"] or ls_utils.get_tracer_project()


def problem() -> str | None:
    """Why tracing is on but nothing will arrive, or None. LangSmith only logs this per batch."""
    if enabled() and ls_utils.get_api_key(None) is None:
        return "LANGSMITH_TRACING is on but LANGSMITH_API_KEY is not set, so no traces are sent."
    return None


def status_line() -> str:
    """One line for `autods serve` / `autods run -v` saying where traces go."""
    if not enabled():
        return "LangSmith tracing off (set LANGSMITH_TRACING=true to turn it on)."
    return problem() or f"LangSmith tracing on → project '{project_name()}'."


def new_trace_id() -> str | None:
    """A fresh trace ID when tracing is on, else None.

    None when off: a run.json shouldn't name a trace that was never sent.
    UUIDv7: time-ordered, the ID format LangSmith uses for runs.
    """
    return str(uuid7()) if enabled() else None


def run_config(state: AgentState, entry: Entry | None) -> dict[str, Any]:
    """The tracing part of a graph run's config: root run ID, name, tags, metadata.

    LangGraph passes these to LangChain's tracer, so the run's root span gets this
    ID (= the trace ID in run.json) and is searchable by run folder and dataset.
    Harmless when tracing is off: callbacks just ignore them.
    """
    tags = ["autods"] + ([entry] if entry else [])
    config: dict[str, Any] = {
        "run_name": "autods",
        "tags": tags,
        "metadata": {
            # Not "run_id": in LangSmith that already means the span's own ID.
            "autods_run": Path(state["run_dir"]).name,
            "dataset": Path(state["dataset_path"]).name,
            "entry": entry,
        },
    }
    if state.get("trace_id"):
        config["run_id"] = uuid.UUID(state["trace_id"])
    return config


@contextmanager
def eval_project() -> Iterator[str]:
    """Trace everything inside into "<project>-eval" instead of the normal project."""
    name = ls_utils.get_tracer_project() + TRACING_EVAL_PROJECT_SUFFIX
    with tracing_context(project_name=name):
        yield name


# project name -> (time of lookup, (tenant ID, project ID) or None if the lookup failed)
_project_ids: dict[str, tuple[float, tuple[str, str] | None]] = {}


def _lookup_project(project: str) -> tuple[str, str] | None:
    """(tenant ID, project ID) for a project name, cached; None while LangSmith can't say."""
    cached = _project_ids.get(project)
    if cached and (cached[1] is not None or time.monotonic() - cached[0] < TRACING_LOOKUP_RETRY_S):
        return cached[1]
    try:
        client = Client(timeout_ms=TRACING_LOOKUP_TIMEOUT_S * 1000)
        found = client.read_project(project_name=project)
        ids: tuple[str, str] | None = (str(found.tenant_id), str(found.id))
    except Exception as exc:  # network, auth, or the project has no trace yet
        log.warning("tracing.project_lookup_failed", project=project, error=str(exc))
        ids = None
    _project_ids[project] = (time.monotonic(), ids)
    return ids


def trace_url(trace_id: str | None, project: str | None) -> str | None:
    """Link to a trace in the LangSmith UI, or None when it can't be built.

    Same URL shape as the LangSmith SDK builds; `poll=true` makes the page wait for a
    trace that is still being uploaded. Needs an API key to look the project up, but
    not tracing to be on now: a run traced last week still gets its link.
    """
    if not trace_id or not project or ls_utils.get_api_key(None) is None:
        return None
    ids = _lookup_project(project)
    if ids is None:
        return None
    tenant_id, project_id = ids
    host = ls_utils.get_host_url(None, ls_utils.get_api_url(None))
    return f"{host}/o/{tenant_id}/projects/p/{project_id}/r/{trace_id}?poll=true"
