"""Shared test setup."""

from collections.abc import Iterator

import pytest
from langsmith.run_trees import configure as configure_langsmith


@pytest.fixture(autouse=True)
def _no_tracing(request: pytest.FixtureRequest) -> Iterator[None]:
    """Never send unit-test runs to LangSmith, even with LANGSMITH_TRACING=true in .env.

    A process-wide switch, not an environment change: langsmith caches what it reads
    from the environment, and the API tests run graphs on their own threads, which a
    context variable would not reach. The live evals (tests/eval_*.py) are left alone,
    so they trace when .env says so; that is what they are for.
    """
    if request.node.path.name.startswith("eval_"):
        yield
        return
    configure_langsmith(enabled=False)
    yield
    configure_langsmith(enabled=None)  # back to "whatever the environment says"


@pytest.fixture(autouse=True)
def _api_keys_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass the "is the API key set?" check in every test, whatever the environment.

    Tests script every LLM answer (tests/helpers.py), so they need no key, and CI has
    none. The check itself is replaced, not the environment: a fake OPENAI_API_KEY would
    let a test that forgot to script the LLM make a real network call (rejected with
    401, then quietly degraded), where today it fails loudly. Tests of the check
    re-patch it, or call the function they imported before this fixture ran.
    """
    monkeypatch.setattr("autods.llm.missing_api_keys", lambda models=(): [])
