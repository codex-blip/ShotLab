"""The only door to the shots. Models use load_shots, which cannot return a forbidden field."""

import polars as pl

from shotlab.data.parse import SHOTS_PATH
from shotlab.data.splits import require_unlocked

# Safe columns: identifiers for grouping and joining, then everything known before the strike.
IDENTIFIERS = ["shot_id", "match_id", "match_date", "player_id", "player", "team"]
INPUTS = [
    "x",
    "y",
    "body_part",
    "shot_type",
    "play_pattern",
    "position",
    "period",
    "minute",
    "second",
    "key_pass_id",
    "first_time",
    "follows_dribble",
    "aerial_won",
    "freeze_frame",
]


def _read(split: str) -> pl.DataFrame:
    require_unlocked(split)
    if split not in ("train", "validation", "final_test"):
        raise ValueError(f"Unknown split: {split!r}")
    shots = pl.read_parquet(SHOTS_PATH)
    return (
        shots.filter((pl.col("split") == split) & (pl.col("shot_type") != "Penalty"))
        .with_columns((pl.col("outcome") == "Goal").cast(pl.Int8).alias("goal"))
        .sort("match_date", "match_id", "event_index")
    )


def load_shots(split: str) -> pl.DataFrame:
    """Non-penalty shots with safe inputs and the label `goal`."""
    return _read(split).select([*IDENTIFIERS, *INPUTS, "goal"])


def load_benchmark(split: str) -> pl.DataFrame:
    """StatsBomb's own xG, in the same order as load_shots. For comparison only."""
    return _read(split).select("shot_id", "statsbomb_xg")


def load_forbidden(split: str) -> pl.DataFrame:
    """Everything, including fields from after the strike. For audits and leakage demos only."""
    return _read(split)
