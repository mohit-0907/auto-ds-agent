"""The Hugging Face Space bundle: what goes in, what stays out, and read-only mode."""

import importlib.util
import sys
from pathlib import Path

import pytest

from autods.config import PROJECT_ROOT


def _load():  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        "build_space", PROJECT_ROOT / "scripts" / "build_space.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_space"] = module
    spec.loader.exec_module(module)
    return module


space = _load()


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("space")
    (target / ".git").mkdir()
    (target / ".git" / "HEAD").write_text("kept")
    (target / "old_file.txt").write_text("from an earlier push")
    space.build(target)
    return target


def test_the_space_readme_tells_spaces_how_to_run_it(bundle: Path) -> None:
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    header = readme.split("---")[1]
    assert readme.startswith("---\n")
    assert "sdk: docker" in header
    assert "app_port: 8000" in header  # the port the Dockerfile's CMD serves on
    assert "github.com/" in readme and "{repo_url}" not in readme
    # The image's CMD port and the Space's port must agree.
    assert '"--port", "8000"' in (bundle / "Dockerfile").read_text(encoding="utf-8")


def test_the_space_image_is_read_only(bundle: Path) -> None:
    dockerfile = (bundle / "Dockerfile").read_text(encoding="utf-8").splitlines()
    assert space.READ_ONLY_LINE in dockerfile
    # In the final stage, before CMD: an ENV after CMD would still apply, but this is
    # where a reader looks for it.
    assert dockerfile.index(space.READ_ONLY_LINE) < max(
        i for i, line in enumerate(dockerfile) if line.startswith("CMD ")
    )


def test_only_what_the_build_needs_and_no_secrets(bundle: Path) -> None:
    names = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    assert {"Dockerfile", "uv.lock", "pyproject.toml", "src/autods/config.py",
            "datasets/Titanic-Dataset.csv", "web/package-lock.json"} <= names  # fmt: skip
    assert any(n.startswith("showcase/runs/") for n in names)
    for excluded in (".env", "tests/", "docs/", "runs/", "web/node_modules/", "web/dist/"):
        assert not any(n == excluded or n.startswith(excluded) for n in names), excluded
    assert not (bundle / "old_file.txt").exists()  # the target is replaced, not merged
    assert (bundle / ".git" / "HEAD").read_text() == "kept"  # but its git history stays


def test_the_bundle_is_text_only_and_small(bundle: Path) -> None:
    assert space.problems(bundle) == []


def test_problems_finds_binaries_and_large_files(tmp_path: Path) -> None:
    (tmp_path / "demo.gif").write_bytes(b"GIF89a\0\0")
    assert space.problems(tmp_path) == ["demo.gif: binary"]


def test_refuses_a_target_that_is_not_a_clone_or_is_inside_the_repo(tmp_path: Path) -> None:
    # A throwaway "repository", never the real one: if a guard broke, build() would
    # empty whatever it was given.
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "keep.txt").write_text("precious")
    inner = repo / "space"
    (inner / ".git").mkdir(parents=True)

    with pytest.raises(SystemExit, match="not a git clone"):
        space.build(tmp_path / "empty_dir_without_git", root=repo)
    for target in (repo, inner):
        with pytest.raises(SystemExit, match="outside this repository"):
            space.build(target, root=repo)
    assert (repo / "keep.txt").read_text() == "precious"
