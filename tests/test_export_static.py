"""The static demo's data: every file is the API's own reply, for every showcase run."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autods.api.app import create_app
from autods.config import DATASETS_DIR, PROJECT_ROOT, SHOWCASE_DIR


def _load():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        "export_static", PROJECT_ROOT / "scripts" / "export_static.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_static"] = module
    spec.loader.exec_module(module)
    return module


exporter = _load()


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    site = tmp_path_factory.mktemp("site")
    (site / "index.html").write_text("<div id='root'></div>")
    (site / "data" / "stale.json").parent.mkdir()
    (site / "data" / "stale.json").write_text("{}")  # from an earlier export
    exporter.export(site)
    return site


def test_every_file_is_the_apis_reply(site: Path) -> None:
    client = TestClient(create_app(SHOWCASE_DIR, DATASETS_DIR, web_dir=None, read_only=True))
    runs = client.get("/api/runs").json()
    expected = {
        "info.json": "/api/info",
        "samples.json": "/api/samples",
        "runs.json": "/api/runs",
        **{f"runs/{r['run_id']}.json": f"/api/runs/{r['run_id']}" for r in runs},
    }
    for run in runs:
        for download in client.get(f"/api/runs/{run['run_id']}").json()["downloads"]:
            name = download["name"]
            expected[f"files/{run['run_id']}/{name}"] = f"/api/runs/{run['run_id']}/files/{name}"

    written = {p.relative_to(site / "data").as_posix() for p in (site / "data").rglob("*")
               if p.is_file()}  # fmt: skip
    assert written == set(expected)  # all of them, and the stale file is gone
    for relative, url in expected.items():
        assert (site / "data" / relative).read_bytes() == client.get(url).content, relative


def test_the_site_says_it_is_read_only_and_lists_the_showcase(site: Path) -> None:
    info = json.loads((site / "data" / "info.json").read_text(encoding="utf-8"))
    runs = json.loads((site / "data" / "runs.json").read_text(encoding="utf-8"))
    assert info["read_only"] is True
    assert {r["run_id"] for r in runs} == {p.name for p in SHOWCASE_DIR.iterdir() if p.is_dir()}


def test_refuses_a_folder_without_the_built_frontend(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no index.html"):
        exporter.export(tmp_path)


def test_the_pages_workflow_builds_the_static_site_and_exports_into_it() -> None:
    import yaml

    workflow = yaml.safe_load(
        (PROJECT_ROOT / ".github" / "workflows" / "pages.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    build = next(s for s in steps if s.get("run") == "npm run build:static")
    upload = next(s for s in steps if "upload-pages-artifact" in s.get("uses", ""))

    assert build["env"]["VITE_STATIC"] == "1"
    export = "uv run python scripts/export_static.py web/dist-static"
    assert any(s.get("run") == export for s in steps)
    assert upload["with"]["path"] == "web/dist-static"
    assert "secrets." not in yaml.safe_dump(workflow)  # nothing secret goes into a public site
