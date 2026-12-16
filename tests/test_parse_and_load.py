"""All shots here are invented. No StatsBomb records live in the repository."""

import copy
from datetime import date

import polars as pl
import pytest

from shotlab.data import load, parse
from shotlab.data.fields import AFTER, BEFORE, EVENT_FIELDS, SHOT_FIELDS, UNSURE, as_markdown
from shotlab.data.splits import ROOT, FinalTestLockedError

EVENT = {
    "id": "shot-1",
    "index": 10,
    "period": 1,
    "timestamp": "00:05:00.000",
    "minute": 5,
    "second": 0,
    "type": {"id": 16, "name": "Shot"},
    "possession": 3,
    "possession_team": {"id": 1, "name": "Reds"},
    "play_pattern": {"id": 1, "name": "Regular Play"},
    "team": {"id": 1, "name": "Reds"},
    "player": {"id": 9, "name": "Nine"},
    "position": {"id": 23, "name": "Center Forward"},
    "location": [108, 40],
    "duration": 0.5,
    "shot": {
        "statsbomb_xg": 0.2,
        "end_location": [120, 41, 1.0],
        "body_part": {"id": 40, "name": "Right Foot"},
        "type": {"id": 87, "name": "Open Play"},
        "outcome": {"id": 97, "name": "Goal"},
        "technique": {"id": 93, "name": "Normal"},
        "freeze_frame": [
            {
                "location": [118, 40],
                "player": {"id": 1, "name": "One"},
                "position": {"id": 1, "name": "Goalkeeper"},
                "teammate": False,
            }
        ],
    },
}


def shot(**changes):
    event = copy.deepcopy(EVENT)
    event["id"] = changes.pop("id", "shot-1")
    event["shot"].update(changes)
    return event


def table(rows):
    return pl.DataFrame(rows, schema=parse.SCHEMA)


def test_a_normal_shot_is_parsed():
    row = parse.parse_shot(EVENT, match_id=7)
    assert (row["match_id"], row["x"], row["y"], row["outcome"]) == (7, 108.0, 40.0, "Goal")
    assert row["freeze_frame"] == [{"x": 118.0, "y": 40.0, "teammate": False, "keeper": True}]
    assert row["first_time"] is False


def test_an_unknown_field_stops_parsing():
    with pytest.raises(parse.SchemaError, match="ball_speed"):
        parse.parse_shot(shot(ball_speed=90), match_id=7)


def test_a_missing_field_stops_parsing():
    event = shot()
    del event["shot"]["body_part"]
    with pytest.raises(parse.SchemaError, match="body_part"):
        parse.parse_shot(event, match_id=7)


def test_the_table_check_finds_duplicates_and_odd_values():
    row = parse.parse_shot(EVENT, match_id=7)
    parse.check_table(table([row]))
    with pytest.raises(parse.SchemaError, match="twice"):
        parse.check_table(table([row, row]))
    with pytest.raises(parse.SchemaError, match="outside the pitch"):
        parse.check_table(table([{**row, "x": 130.0}]))
    with pytest.raises(parse.SchemaError, match="unexpected values"):
        parse.check_table(table([{**row, "body_part": "Elbow"}]))


@pytest.fixture
def shots_file(tmp_path, monkeypatch):
    penalty = shot(id="pen", type={"id": 88, "name": "Penalty"})
    miss = shot(id="miss", outcome={"id": 98, "name": "Off T"})
    rows = [parse.parse_shot(e, match_id=7) for e in (EVENT, penalty, miss)]
    path = tmp_path / "shots.parquet"
    table(rows).with_columns(
        pl.lit(date(2015, 8, 1)).alias("match_date"), pl.lit("train").alias("split")
    ).write_parquet(path)
    monkeypatch.setattr(load, "SHOTS_PATH", path)


def test_penalties_are_left_out_and_goals_become_the_label(shots_file):
    shots = load.load_shots("train")
    assert dict(shots.select("shot_id", "goal").iter_rows()) == {"shot-1": 1, "miss": 0}


def test_the_normal_loader_never_returns_a_forbidden_field(shots_file):
    columns = set(load.load_shots("train").columns)
    forbidden = {f.name for f in EVENT_FIELDS + SHOT_FIELDS if not f.allowed}
    assert not columns & (forbidden | {"end_x", "end_y", "end_z"})


@pytest.mark.parametrize("loader", [load.load_shots, load.load_benchmark, load.load_forbidden])
def test_every_loader_respects_the_lock(shots_file, loader):
    with pytest.raises(FinalTestLockedError):
        loader("final_test")


def test_the_audit_never_allows_what_came_after_the_strike():
    for field in EVENT_FIELDS + SHOT_FIELDS:
        assert field.timing in {BEFORE, AFTER, UNSURE}
        assert field.reason
        if field.timing != BEFORE:
            assert not field.allowed


@pytest.mark.parametrize(
    "name",
    ["outcome", "end_location", "deflected", "redirect", "saved_off_target", "saved_to_post"]
    + ["duration", "statsbomb_xg"],
)
def test_the_plans_forbidden_list_is_forbidden(name):
    assert not next(f for f in EVENT_FIELDS + SHOT_FIELDS if f.name == name).allowed


def test_the_audit_document_is_up_to_date():
    saved = (ROOT / "docs" / "leakage-audit.md").read_text(encoding="utf-8")
    assert saved == as_markdown()
