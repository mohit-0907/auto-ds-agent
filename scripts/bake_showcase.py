"""Make the finished example runs that the public demo (and every Docker image) shows.

    uv run python scripts/bake_showcase.py          # real LLM calls, ~$0.12 for all four

Each run goes through the web app's own RunManager, so the folders are exactly what
the app writes: request.json, events.jsonl (the Steps tab), run.json, report.md, ...
They are then copied to showcase/runs/ with local paths removed. The Dockerfile copies
that folder into the image's runs/.

Left out of every copy: the uploaded input (the datasets are in datasets/ anyway), the
sandbox's fe/ working files, and best_pipeline.joblib. A public page should not hand
out pickle files: loading one runs whatever code it contains.

The Titanic run has attempt 1 broken on purpose (scripts/demo_serve.py's wrapper, named
in the code it shows), so the demo includes a real repair by the LLM.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import typer

import autods.graph
from autods.api.runs import RunManager
from autods.config import DATASETS_DIR, PROJECT_ROOT, SHOWCASE_DIR
from autods.graph import new_run_dir

# What a showcase run keeps. Everything else in the run folder stays behind.
KEPT_FILES = ("request.json", "events.jsonl", "run.json", "report.md", "leaderboard.csv",
              "fe_code.py")  # fmt: skip

# A drive-letter or home-folder path anywhere in a kept file means a scrub was missed.
LOCAL_PATH = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]|/Users/|/home/")


@dataclass(frozen=True)
class ShowcaseRun:
    """One example run: a sample dataset and what the user asks for."""

    file: str
    description: str
    target: str | None = None
    sabotage: bool = False  # break attempt 1, to show the repair loop


SHOWCASE = (
    ShowcaseRun("Titanic-Dataset.csv", "Predict which passengers survived", "Survived",
                sabotage=True),
    ShowcaseRun("penguins.csv", "Classify the penguin species"),  # target inferred
    ShowcaseRun("mpg.csv", "Predict a car's fuel efficiency in miles per gallon"),
    # Out of scope (time series): the router says so and the run ends with a report.
    ShowcaseRun("flights.csv",
                "Forecast the number of airline passengers for each month of next year."),
)  # fmt: skip


def scrub(text: str, roots: dict[Path, str]) -> str:
    r"""Replace every spelling of each local folder with a neutral name.

    A Windows path appears as C:\a\b in text, C:\\a\\b inside JSON and C:/a/b
    after Path.as_posix(); all three are replaced. Longest folders first, so a run
    folder inside the project is not half-replaced by the project's own entry.
    """
    for root, name in sorted(roots.items(), key=lambda kv: -len(str(kv[0]))):
        spellings = {str(root), root.as_posix(), str(root).replace("\\", "\\\\")}
        for spelling in sorted(spellings, key=len, reverse=True):
            text = text.replace(spelling, name)
    return text


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def local_paths(name: str, text: str) -> list[str]:
    r"""The local-looking paths left in a file's text: an empty list is a clean file.

    JSON is checked after decoding: raw, a newline is the two characters \n, so
    "Expected:\n" would look like the drive path "d:\".
    """
    if name.endswith(".json"):
        texts = _strings(json.loads(text))
    elif name.endswith(".jsonl"):
        lines = [json.loads(line) for line in text.splitlines() if line.strip()]
        texts = [s for line in lines for s in _strings(line)]
    else:
        texts = [text]
    return [t[m.start() : m.start() + 40] for t in texts for m in LOCAL_PATH.finditer(t)]


def clean_record(record: dict, kept: set[str]) -> dict:
    """Make run.json fit for the public.

    No trace (it points at a private LangSmith project), only the artifacts that were
    actually copied, and the dataset by name only.
    """
    record = {**record, "trace": None}
    record["artifacts"] = [a for a in record.get("artifacts", []) if Path(a).name in kept]
    inputs = dict(record.get("inputs", {}))
    if inputs.get("dataset_path"):
        inputs["dataset_path"] = Path(inputs["dataset_path"]).name
    record["inputs"] = inputs
    return record


def copy_clean(run_dir: Path, out_dir: Path, roots: dict[Path, str]) -> None:
    """Copy the kept files of one run, scrubbed; refuse if a local path survives."""
    out_dir.mkdir(parents=True)
    kept = {name for name in KEPT_FILES if (run_dir / name).exists()}
    for name in sorted(kept):
        text = scrub((run_dir / name).read_text(encoding="utf-8"), roots)
        if name == "run.json":
            text = json.dumps(clean_record(json.loads(text), kept), indent=2)
        problems = local_paths(name, text)
        home = Path.home().name
        if len(home) > 3 and home.lower() in text.lower():
            problems.append(f"home folder name {home!r}")
        if problems:
            raise SystemExit(f"{run_dir.name}/{name} still has local paths: {problems[:3]}")
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")


def _sabotaged_codegen():  # noqa: ANN202 -- returns demo_serve's node function
    spec = importlib.util.spec_from_file_location(
        "demo_serve", PROJECT_ROOT / "scripts" / "demo_serve.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_serve"] = module
    spec.loader.exec_module(module)
    return module.sabotaged_codegen


def main() -> None:
    """Run the four showcase runs and replace showcase/runs/ with clean copies."""
    work = Path(tempfile.mkdtemp(prefix="autods-showcase-"))
    roots = {work: "runs", PROJECT_ROOT: ".", Path(sys.base_prefix): "<python>"}
    manager = RunManager(work)
    real_codegen = autods.graph.fe_codegen_node
    finished: list[Path] = []
    try:
        for item in SHOWCASE:
            run_dir = new_run_dir(item.file, work)
            dataset = run_dir / "input" / item.file
            dataset.parent.mkdir()
            shutil.copyfile(DATASETS_DIR / item.file, dataset)
            # build_graph() reads this name when the run starts, as in demo_serve.py.
            autods.graph.fe_codegen_node = _sabotaged_codegen() if item.sabotage else real_codegen
            run_id = manager.start(run_dir, dataset, item.description, item.target)
            manager.wait(run_id)
            autods.graph.fe_codegen_node = real_codegen
            summary = manager.summary(run_id, with_trace_url=False)
            typer.echo(f"{run_id}: {summary.status}, best {summary.best_model_id}, "
                       f"${summary.token_cost_usd or 0:.4f}")  # fmt: skip
            if summary.status != "finished":
                raise SystemExit(f"{run_id} did not finish; showcase/runs/ left unchanged.")
            finished.append(run_dir)

        shutil.rmtree(SHOWCASE_DIR, ignore_errors=True)
        for run_dir in finished:
            copy_clean(run_dir, SHOWCASE_DIR / run_dir.name, roots)
        typer.echo(f"Wrote {len(finished)} runs to {SHOWCASE_DIR.relative_to(PROJECT_ROOT)}")
    finally:
        autods.graph.fe_codegen_node = real_codegen
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    typer.run(main)
