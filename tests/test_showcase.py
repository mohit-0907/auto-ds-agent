"""The baked showcase runs: scrubbing local paths, and the committed folders themselves.

showcase/runs/ is published (in the repo and in the public demo image), so it is
checked like code: readable by the app, no local paths, no pickles, no trace links.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from autods.api.runs import DOWNLOADABLE, RunManager
from autods.config import PROJECT_ROOT, SHOWCASE_DIR


def _load_bake():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        "bake_showcase", PROJECT_ROOT / "scripts" / "bake_showcase.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["bake_showcase"] = module  # @dataclass needs the module registered
    spec.loader.exec_module(module)
    return module


bake = _load_bake()

# --- Scrubbing ----------------------------------------------------------------------------

ROOT = Path("C:/Users/someone/project")
RUN = ROOT / "runs" / "20261226_120000_titanic"


def test_scrub_replaces_every_spelling_of_a_folder() -> None:
    raw = str(RUN / "input" / "t.csv")
    text = f"plain {raw} | json {json.dumps(raw)} | posix {(RUN / 'x').as_posix()}"

    clean = bake.scrub(text, {ROOT: ".", RUN: "runs/r"})

    assert "someone" not in clean
    assert bake.local_paths("x.md", clean) == []


def test_scrub_replaces_the_longest_folder_first() -> None:
    # Otherwise the project entry eats the start of the run folder: "./runs/2026..."
    assert bake.scrub(str(RUN), {ROOT: ".", RUN: "RUN"}) == "RUN"


@pytest.mark.parametrize(
    ("name", "text", "found"),
    [
        ("r.md", r"saved to C:\Users\x\run", True),
        ("r.md", "see D:/data/file.csv", True),
        ("r.md", "on /home/runner/work", True),
        ("r.md", "ratio: 3, total:/ 4 and a:b", False),
        ("e.jsonl", json.dumps({"d": "Expected:\nthe target"}) + "\n", False),  # escaped \n
        ("e.jsonl", json.dumps({"d": "File C:\\Python\\lib"}) + "\n", True),
        ("r.json", json.dumps({"C:\\key": 1}), True),  # keys are checked too
    ],
)
def test_local_paths_finds_paths_but_not_json_escapes(name: str, text: str, found: bool) -> None:
    assert bool(bake.local_paths(name, text)) is found


def test_clean_record_drops_the_trace_and_missing_artifacts() -> None:
    record = {
        "inputs": {"dataset_path": "runs/r/input/titanic.csv", "user_description": "d"},
        "trace": {"id": "abc", "project": "private"},
        "artifacts": ["runs/r/best_pipeline.joblib", "runs/r/report.md"],
    }
    clean = bake.clean_record(record, kept={"report.md", "run.json"})

    assert clean["trace"] is None
    assert clean["artifacts"] == ["runs/r/report.md"]
    assert clean["inputs"] == {"dataset_path": "titanic.csv", "user_description": "d"}
    assert record["trace"] is not None  # the input is not modified


# --- The committed showcase ---------------------------------------------------------------

RUNS = sorted(p for p in SHOWCASE_DIR.iterdir() if p.is_dir()) if SHOWCASE_DIR.exists() else []


def test_the_showcase_has_runs_of_every_kind() -> None:
    manager = RunManager(SHOWCASE_DIR)
    outcomes = {manager.summary(r.name, with_trace_url=False).outcome for r in RUNS}
    assert len(RUNS) == len(bake.SHOWCASE)
    assert {"model", "no_model"} <= outcomes  # a recommendation and a graceful refusal


@pytest.mark.parametrize("run", RUNS, ids=lambda p: p.name)
def test_a_showcase_run_is_complete_and_clean(run: Path) -> None:
    files = {p.name for p in run.iterdir()}
    assert {"request.json", "events.jsonl", "run.json", "report.md"} <= files
    assert files <= set(bake.KEPT_FILES)  # no input, no fe/, no pickle
    assert files <= set(DOWNLOADABLE) | {"request.json", "events.jsonl"}

    for name in files:
        text = (run / name).read_text(encoding="utf-8")
        assert bake.local_paths(name, text) == [], name
    assert json.loads((run / "run.json").read_text(encoding="utf-8"))["trace"] is None

    summary = RunManager(SHOWCASE_DIR).summary(run.name, with_trace_url=False)
    assert summary.status == "finished"
    assert summary.events  # the Steps tab has something to show


def test_the_titanic_run_shows_a_repair() -> None:
    [titanic] = [r for r in RUNS if "titanic" in r.name]
    summary = RunManager(SHOWCASE_DIR).summary(titanic.name, with_trace_url=False)
    sandbox = [e for e in summary.events if e.node == "sandbox"]
    assert [e.ok for e in sandbox] == [False, True]  # broken attempt 1, repaired attempt 2


def test_git_tracks_the_showcase_but_not_local_runs() -> None:
    # A bare "runs/" in .gitignore matched showcase/runs/ too: the examples could not be
    # committed, so the demo would have shipped empty. "/runs/" means the root folder only.
    def ignored(path: str) -> bool:
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=PROJECT_ROOT).returncode == 0

    assert ignored("runs/20261226_120000_titanic/run.json")
    assert not ignored("showcase/runs/20261226_120000_titanic/run.json")
