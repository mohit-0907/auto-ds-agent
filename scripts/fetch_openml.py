"""Download the FE eval v2 datasets from OpenML into datasets/openml/ (gitignored).

    uv run python scripts/fetch_openml.py

Each dataset is pinned by its OpenML data ID, which never changes: a new
version of a dataset gets a new ID. The version is checked anyway, so a
mistyped ID fails loudly instead of silently evaluating on other data.

Uses scikit-learn's fetch_openml (already a dependency); its download cache
goes to datasets/openml/.cache, not the home directory. Only the dataset IDs
leave the machine. Already-downloaded files are skipped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sklearn.datasets import fetch_openml

OPENML_DIR = Path(__file__).resolve().parent.parent / "datasets" / "openml"


@dataclass(frozen=True)
class OpenMLDataset:
    """One pinned dataset: where it comes from and where it is saved."""

    file: str  # saved as OPENML_DIR / file
    data_id: int
    version: int
    target: str


# Chosen for mess, not fame: missing values, many columns, high-cardinality text,
# dates, many classes. Licences are Public or CC0 on OpenML.
OPENML_DATASETS = (
    OpenMLDataset("colic.csv", 27, 2, "surgical_lesion"),  # 368 rows, 23% missing
    OpenMLDataset("dresses_sales.csv", 23381, 2, "Class"),  # messy categories, 13% missing
    OpenMLDataset("speed_dating.csv", 40536, 1, "match"),  # 121 columns
    OpenMLDataset("credit_approval.csv", 29, 1, "class"),  # anonymised columns A1..A15
    OpenMLDataset("kick.csv", 41162, 1, "IsBadBuy"),  # 73k rows, dates, high cardinality
    OpenMLDataset("anneal.csv", 2, 1, "class"),  # 63% missing
    OpenMLDataset("eucalyptus.csv", 188, 1, "Utility"),  # 5 ordered classes
    OpenMLDataset("soybean.csv", 42, 1, "class"),  # 19 classes, all categorical
    OpenMLDataset("moneyball.csv", 41021, 2, "RS"),  # 19% missing
    OpenMLDataset("us_crime.csv", 42730, 2, "ViolentCrimesPerPop"),  # 127 columns
    OpenMLDataset("house_sales.csv", 42092, 2, "price"),  # 21k rows, a date column
    OpenMLDataset("mercedes.csv", 42570, 2, "y"),  # 377 columns, mostly 0/1
)


def fetch(dataset: OpenMLDataset, out_dir: Path = OPENML_DIR) -> Path:
    """Download one dataset to out_dir / dataset.file, unless it is already there.

    Returns:
        The CSV path.

    Raises:
        ValueError: If OpenML serves another version or the target is missing.
    """
    path = out_dir / dataset.file
    if path.exists():
        return path
    bunch = fetch_openml(
        data_id=dataset.data_id, as_frame=True, parser="pandas", data_home=out_dir / ".cache"
    )
    version = int(bunch.details["version"])
    if version != dataset.version:
        raise ValueError(
            f"{dataset.file}: OpenML served version {version}, pinned {dataset.version}"
        )
    if dataset.target not in bunch.frame.columns:
        raise ValueError(f"{dataset.file}: target {dataset.target!r} not in the data")
    out_dir.mkdir(parents=True, exist_ok=True)
    bunch.frame.to_csv(path, index=False)
    return path


def main() -> None:
    """Fetch every pinned dataset; print what is on disk."""
    for dataset in OPENML_DATASETS:
        path = fetch(dataset)
        print(f"{dataset.file:<22} OpenML {dataset.data_id:>5} v{dataset.version}  {path}")


if __name__ == "__main__":
    main()
