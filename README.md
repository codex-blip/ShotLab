# ShotLab

How likely is this shot to become a goal, and how close can a small open project get to
StatsBomb's professional model?

**Live page:** <https://codex-blip.github.io/ShotLab/>

**Status:** Step 4 of 15. Version v2 knows the distance, the angle and how the ball is struck. On 436 matches it never saw, it
closes 44% (37% to 52%) of the gap between a distance-only model and StatsBomb's. It passed our promotion test and is live. See [PROGRESS.md](PROGRESS.md).

## Run the checks

```
uv sync
uv run pytest
uv run ruff check .
```

## Rebuild everything

```
uv run python -m shotlab.data.download   # about 0.7 GB, training and validation matches only
uv run python -m shotlab.data.parse
uv run python -m shotlab.models.v0
uv run python -m shotlab.explore
uv run python -m shotlab.models.linear_shot
uv run python -m shotlab.models.v2       # about 10 minutes
uv run python -m shotlab.judge           # about 10 minutes; promotes a version if it passes
uv run python -m shotlab.teams
uv run python -m shotlab.site            # then: uv run python -m http.server --directory _site
```

## How this was made

The code, tests and explanations in this repository were written by Claude Code, an AI coding
assistant, working to the plan in [SHOTLAB_PLAN.md](SHOTLAB_PLAN.md). The project owner directs the
work, reviews each step and questions the decisions. Anything the owner writes personally will be
listed here.

## Data

Data source: StatsBomb, [Open Data](https://github.com/hudl/open-data), used under its public
data user agreement for research and non-commercial purposes. The raw data is not included here.

![StatsBomb](app/img/statsbomb.png)
