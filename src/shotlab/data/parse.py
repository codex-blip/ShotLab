"""Turn raw event files into one table with one row per shot.

Run: uv run python -m shotlab.data.parse

The schema check is strict on purpose: if StatsBomb adds, removes or renames a field, parsing stops
instead of guessing. Every new field must first be judged in fields.py.
"""

import gzip
import json
from pathlib import Path

import polars as pl

from shotlab.data.download import DATA_DIR, EVENTS_DIR, MATCHES_PATH
from shotlab.data.fields import EVENT_FIELDS, SHOT_FIELDS
from shotlab.data.splits import require_unlocked
from shotlab.pitch import PITCH_LENGTH, PITCH_WIDTH

SHOTS_PATH = DATA_DIR / "shots.parquet"
SHOT_TYPE_ID = 16
GOALKEEPER_POSITION_ID = 1
# A corner is struck from the arc, where the ball may sit slightly over the line.
EDGE_TOLERANCE = 0.5

EVENT_OPTIONAL = {"under_pressure", "off_camera", "out", "related_events"}
SHOT_OPTIONAL = {
    "freeze_frame",
    "key_pass_id",
    "first_time",
    "follows_dribble",
    "aerial_won",
    "one_on_one",
    "open_goal",
    "deflected",
    "redirect",
    "saved_off_target",
    "saved_to_post",
}
EVENT_KNOWN = {f.name for f in EVENT_FIELDS} | {"shot"}
SHOT_KNOWN = {f.name for f in SHOT_FIELDS}

ALLOWED_VALUES = {
    "body_part": {"Right Foot", "Left Foot", "Head", "Other"},
    "shot_type": {"Open Play", "Free Kick", "Corner", "Penalty", "Kick Off"},
    "outcome": {
        "Goal",
        "Saved",
        "Blocked",
        "Off T",
        "Post",
        "Wayward",
        "Saved Off Target",
        "Saved to Post",
    },
}

PLAYER = pl.Struct({"x": pl.Float64, "y": pl.Float64, "teammate": pl.Boolean, "keeper": pl.Boolean})
SCHEMA = {
    "shot_id": pl.String,
    "match_id": pl.Int64,
    "event_index": pl.Int64,
    "period": pl.Int64,
    "minute": pl.Int64,
    "second": pl.Int64,
    "team": pl.String,
    "player_id": pl.Int64,
    "player": pl.String,
    "position": pl.String,
    "play_pattern": pl.String,
    "x": pl.Float64,
    "y": pl.Float64,
    "body_part": pl.String,
    "shot_type": pl.String,
    "key_pass_id": pl.String,
    "first_time": pl.Boolean,
    "follows_dribble": pl.Boolean,
    "aerial_won": pl.Boolean,
    "freeze_frame": pl.List(PLAYER),
    "technique": pl.String,
    "one_on_one": pl.Boolean,
    "open_goal": pl.Boolean,
    "under_pressure": pl.Boolean,
    "off_camera": pl.Boolean,
    "statsbomb_xg": pl.Float64,
    "outcome": pl.String,
    "end_x": pl.Float64,
    "end_y": pl.Float64,
    "end_z": pl.Float64,
    "deflected": pl.Boolean,
    "redirect": pl.Boolean,
    "duration": pl.Float64,
}


class SchemaError(ValueError):
    """The raw data does not look the way we checked it."""


def check_fields(found: set, known: set, optional: set, where: str) -> None:
    if unknown := found - known:
        raise SchemaError(f"{where}: unknown fields {sorted(unknown)}. Judge them in fields.py.")
    if missing := known - optional - found:
        raise SchemaError(f"{where}: missing fields {sorted(missing)}.")


def parse_shot(event: dict, match_id: int) -> dict:
    shot = event["shot"]
    where = f"match {match_id}, event {event['id']}"
    check_fields(set(event), EVENT_KNOWN, EVENT_OPTIONAL, where)
    check_fields(set(shot), SHOT_KNOWN, SHOT_OPTIONAL, where)
    frame = shot.get("freeze_frame")
    end = [*shot["end_location"], None][:3]
    return {
        "shot_id": event["id"],
        "match_id": match_id,
        "event_index": event["index"],
        "period": event["period"],
        "minute": event["minute"],
        "second": event["second"],
        "team": event["team"]["name"],
        "player_id": event["player"]["id"],
        "player": event["player"]["name"],
        "position": event["position"]["name"],
        "play_pattern": event["play_pattern"]["name"],
        "x": float(event["location"][0]),
        "y": float(event["location"][1]),
        "body_part": shot["body_part"]["name"],
        "shot_type": shot["type"]["name"],
        "key_pass_id": shot.get("key_pass_id"),
        "first_time": shot.get("first_time", False),
        "follows_dribble": shot.get("follows_dribble", False),
        "aerial_won": shot.get("aerial_won", False),
        "freeze_frame": None
        if frame is None
        else [
            {
                "x": float(p["location"][0]),
                "y": float(p["location"][1]),
                "teammate": p["teammate"],
                "keeper": p["position"]["id"] == GOALKEEPER_POSITION_ID,
            }
            for p in frame
        ],
        "technique": shot["technique"]["name"],
        "one_on_one": shot.get("one_on_one", False),
        "open_goal": shot.get("open_goal", False),
        "under_pressure": event.get("under_pressure", False),
        "off_camera": event.get("off_camera", False),
        "statsbomb_xg": shot["statsbomb_xg"],
        "outcome": shot["outcome"]["name"],
        "end_x": float(end[0]),
        "end_y": float(end[1]),
        "end_z": None if end[2] is None else float(end[2]),
        "deflected": shot.get("deflected", False),
        "redirect": shot.get("redirect", False),
        "duration": event["duration"],
    }


def check_table(shots: pl.DataFrame) -> None:
    """Checks that need the finished table."""
    if shots["shot_id"].n_unique() != len(shots):
        raise SchemaError("The same shot appears twice.")
    for column, allowed in ALLOWED_VALUES.items():
        if odd := set(shots[column].unique()) - allowed:
            raise SchemaError(f"{column}: unexpected values {sorted(odd)}.")
    edge = EDGE_TOLERANCE
    on_pitch = pl.col("x").is_between(-edge, PITCH_LENGTH + edge) & pl.col("y").is_between(
        -edge, PITCH_WIDTH + edge
    )
    if off := len(shots.filter(~on_pitch)):
        raise SchemaError(f"{off} shots were taken from outside the pitch.")
    if not shots["statsbomb_xg"].is_between(0, 1).all():
        raise SchemaError("statsbomb_xg is not always a probability.")


def parse_match(path: Path) -> list[dict]:
    match_id = int(path.name.split(".")[0])
    events = json.loads(gzip.decompress(path.read_bytes()))
    return [parse_shot(e, match_id) for e in events if e["type"]["id"] == SHOT_TYPE_ID]


def build_shots(matches: pl.DataFrame, directory: Path = EVENTS_DIR) -> pl.DataFrame:
    rows = []
    for match_id, split in matches.select("match_id", "split").iter_rows():
        require_unlocked(split)
        rows += parse_match(directory / f"{match_id}.json.gz")
    shots = pl.DataFrame(rows, schema=SCHEMA)
    check_table(shots)
    return shots.join(matches.select("match_id", "match_date", "split"), on="match_id", how="left")


def main() -> None:
    matches = pl.read_parquet(MATCHES_PATH).filter(pl.col("split").is_in(["train", "validation"]))
    shots = build_shots(matches)
    shots.write_parquet(SHOTS_PATH)
    print(shots.group_by("split").agg(pl.len().alias("shots"), pl.col("match_id").n_unique()))


if __name__ == "__main__":
    main()
