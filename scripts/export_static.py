"""Save the API's replies for the showcase runs as files, for the static demo site.

    cd web && VITE_STATIC=1 npx vite build --outDir dist-static
    uv run python scripts/export_static.py web/dist-static

The static build of the frontend (web/src/staticSite.ts) reads data/... instead of
calling /api/...: GitHub Pages serves files and runs no code. Every file written here
is the real API's reply, asked in-process (FastAPI's TestClient: no network, no port),
from a read-only app over showcase/runs/. So the site shows exactly what the server
would, and a change to the API's replies reaches the site on the next deploy.

    data/info.json               GET /api/info       (read_only: true)
    data/samples.json            GET /api/samples
    data/runs.json               GET /api/runs
    data/runs/<id>.json          GET /api/runs/<id>
    data/files/<id>/<name>       GET /api/runs/<id>/files/<name>
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated

import typer
from fastapi.testclient import TestClient

from autods.api.app import create_app
from autods.config import DATASETS_DIR, SHOWCASE_DIR


def _get(client: TestClient, url: str) -> bytes:
    response = client.get(url)
    if response.status_code != 200:
        raise SystemExit(f"GET {url} -> {response.status_code}: {response.text[:200]}")
    return response.content


def export(site: Path, runs_dir: Path = SHOWCASE_DIR) -> list[Path]:
    """Write data/ inside `site` (replacing any earlier export); return the files written."""
    if not (site / "index.html").is_file():
        raise SystemExit(f"{site} has no index.html: build the static frontend first.")
    data = site / "data"
    shutil.rmtree(data, ignore_errors=True)
    client = TestClient(create_app(runs_dir, DATASETS_DIR, web_dir=None, read_only=True))
    written: list[Path] = []

    def save(relative: str, url: str) -> None:
        path = data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_get(client, url))
        written.append(path)

    save("info.json", "/api/info")
    save("samples.json", "/api/samples")
    save("runs.json", "/api/runs")
    runs = client.get("/api/runs").json()
    if not runs:
        raise SystemExit(f"No runs in {runs_dir}: nothing to show.")
    for run in runs:
        run_id = run["run_id"]
        save(f"runs/{run_id}.json", f"/api/runs/{run_id}")
        for download in client.get(f"/api/runs/{run_id}").json()["downloads"]:
            name = download["name"]
            save(f"files/{run_id}/{name}", f"/api/runs/{run_id}/files/{name}")
    return written


def main(
    site: Annotated[Path, typer.Argument(help="The static build (web/dist-static).")],
) -> None:
    """Export the showcase runs into SITE/data."""
    written = export(site)
    typer.echo(f"Wrote {len(written)} files to {site / 'data'}")


if __name__ == "__main__":
    typer.run(main)
