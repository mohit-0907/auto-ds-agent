"""Fill a clone of the Hugging Face Space with what its Docker build needs.

    git clone https://huggingface.co/spaces/<user>/<space> ../autods-space
    uv run python scripts/build_space.py ../autods-space
    cd ../autods-space && git add -A && git commit -m "Update demo" && git push

The Space builds the repo's own Dockerfile, with two changes made here:

- README.md is replaced by a short page whose YAML header tells Spaces how to run
  it (Docker, port 8000). GitHub's README stays as it is.
- AUTODS_READ_ONLY=1 is added to the Dockerfile, so the public demo refuses new runs
  even if nobody sets a variable in the Space's settings. It holds no API key either.

Only files tracked by git are copied (never .env, runs/ or node_modules), and only
the ones the Dockerfile uses. Spaces rejects plain-git binary files, so the bundle is
checked to be text only.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Annotated

import typer

from autods.config import PROJECT_ROOT

# Everything the Dockerfile COPYs (README.md is written fresh, see SPACE_README).
BUNDLE = ("Dockerfile", ".dockerignore", "pyproject.toml", "uv.lock", ".python-version",
          "src/", "datasets/", "web/", "showcase/")  # fmt: skip
READ_ONLY_LINE = "ENV AUTODS_READ_ONLY=1"
MAX_FILE_BYTES = 10 * 1024**2  # larger files need Git LFS / Xet on the Hub

SPACE_README = """---
title: auto-ds-agent
emoji: 📊
colorFrom: green
colorTo: gray
sdk: docker
app_port: 8000
pinned: false
short_description: LangGraph agent that builds tabular ML pipelines
---

# auto-ds-agent: read-only demo

A LangGraph agent that takes a table and a sentence ("predict which passengers
survived"), infers the ML task, writes and repairs its own feature code in a sandbox,
benchmarks six model families and explains its pick.

This demo shows finished runs (open one in the sidebar: Results, Report, Steps and
Code tabs). It cannot start new ones: it holds no API key. To run the agent on your
own data, see the repository: {repo_url}
"""


def tracked_files(root: Path = PROJECT_ROOT) -> list[str]:
    """The bundle's files: tracked by git and under one of BUNDLE's paths."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *BUNDLE], cwd=root, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return sorted(name for name in out.split("\0") if name)


def repo_url(root: Path = PROJECT_ROOT) -> str:
    """The GitHub repository's web address, from the `origin` remote."""
    url = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=root, capture_output=True, text=True,
        check=True,
    ).stdout.strip()  # fmt: skip
    return url.removesuffix(".git")


def read_only_dockerfile(text: str) -> str:
    """The Dockerfile with read-only mode switched on, just before the final CMD."""
    head, sep, cmd = text.rpartition("\nCMD ")
    if not sep:
        raise ValueError("Dockerfile has no CMD line")
    note = "# Added by scripts/build_space.py: the public demo."
    return f"{head}\n\n{note}\n{READ_ONLY_LINE}\nCMD {cmd}"


def problems(target: Path) -> list[str]:
    """Files the Hub would reject: binaries (a NUL byte) and anything over 10 MB."""
    found = []
    for path in sorted(p for p in target.rglob("*") if p.is_file() and ".git" not in p.parts):
        data = path.read_bytes()
        if b"\0" in data:
            found.append(f"{path.relative_to(target)}: binary")
        if len(data) > MAX_FILE_BYTES:
            found.append(f"{path.relative_to(target)}: {len(data) / 1e6:.1f} MB")
    return found


def build(target: Path, root: Path = PROJECT_ROOT) -> list[str]:
    """Replace everything in `target` except .git with the bundle; return its files."""
    target, root = target.resolve(), root.resolve()
    if not (target / ".git").is_dir():
        raise SystemExit(f"{target} is not a git clone (no .git): clone the Space first.")
    if target == root or target.is_relative_to(root):
        raise SystemExit("The target must be outside this repository.")

    for entry in target.iterdir():
        if entry.name != ".git":
            shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    files = tracked_files(root)
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target / name)

    dockerfile = target / "Dockerfile"
    dockerfile.write_text(read_only_dockerfile(dockerfile.read_text(encoding="utf-8")),
                          encoding="utf-8", newline="\n")  # fmt: skip
    (target / "README.md").write_text(SPACE_README.format(repo_url=repo_url(root)),
                                      encoding="utf-8", newline="\n")  # fmt: skip
    found = problems(target)
    if found:
        raise SystemExit("The Hub would reject: " + "; ".join(found))
    return [*files, "README.md"]


def main(
    target: Annotated[Path, typer.Argument(help="A clone of the Space's repository.")],
) -> None:
    """Fill TARGET with the Space's files; commit and push them yourself."""
    files = build(target)
    typer.echo(f"Wrote {len(files)} files to {target}. Review, then commit and push there.")


if __name__ == "__main__":
    typer.run(main)
