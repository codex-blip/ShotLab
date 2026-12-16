# ShotLab

How likely is this shot to become a goal, and how close can a small open project get to
StatsBomb's professional model?

**Status:** Step 0 of 15, setup. There is no model and no live app yet. See [PROGRESS.md](PROGRESS.md).

## Run the checks

```
uv sync
uv run pytest
uv run ruff check .
```

## How this was made

The code, tests and explanations in this repository were written by Claude Code, an AI coding
assistant, working to the plan in [SHOTLAB_PLAN.md](SHOTLAB_PLAN.md). The project owner directs the
work, reviews each step and questions the decisions. Anything the owner writes personally will be
listed here.

## Data

Data source: StatsBomb, [Open Data](https://github.com/statsbomb/open-data), used under its public
data user agreement for research and non-commercial purposes. The raw data is not included here.
