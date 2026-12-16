"""Save every run, so that each number in a document can be traced back."""

import csv
import json
import subprocess
from datetime import date

from shotlab.data.download import DATA_VERSION
from shotlab.data.splits import ROOT

EXPERIMENTS = ROOT / "reports" / "experiments.csv"
RUNS = ROOT / "reports" / "runs"


def current_commit() -> str:
    """The commit that produced a run. Uncommitted code would make the run untraceable."""
    changed = subprocess.run(
        ["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True, text=True
    )
    if changed.stdout.strip():
        raise RuntimeError("Commit src/ before recording a run.")
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return head.stdout.strip()


def record(run_id: str, details: dict, **row: str) -> None:
    """Write the full result to reports/runs/ and one summary line to experiments.csv."""
    row = {
        "id": run_id,
        "date": date.today().isoformat(),
        "git_commit": current_commit(),
        "data_version": DATA_VERSION[:7],
        **row,
    }
    with EXPERIMENTS.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = [old for old in reader if old["id"] != run_id]
    if set(row) != set(columns):
        raise ValueError(f"Expected exactly these columns: {columns}")
    with EXPERIMENTS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted([*rows, row], key=lambda r: r["id"]))
    RUNS.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**row, "details": details}, indent=2)
    (RUNS / f"{run_id}.json").write_text(text + "\n", encoding="utf-8", newline="\n")
