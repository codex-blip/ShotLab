from datetime import date

import pytest

from shotlab.data import download, splits
from shotlab.data.splits import FINAL_TEST, FinalTestLockedError, assign_split


@pytest.mark.parametrize(
    ("key", "played", "gender", "expected"),
    [
        ((12, 27), date(2016, 5, 15), "male", "train"),  # Serie A 2015/16
        ((11, 27), date(2016, 5, 15), "male", "train"),  # La Liga 2015/16
        ((43, 3), date(2018, 6, 14), "male", "validation"),  # World Cup 2018
        ((11, 2), date(2016, 8, 20), "male", "validation"),  # La Liga after the cut-off
        ((9, 281), date(2024, 5, 18), "male", "validation"),  # Leverkusen's title season
        ((1238, 108), date(2022, 3, 20), "male", "final_test"),  # Indian Super League
        ((7, 108), date(2022, 5, 21), "male", None),  # Ligue 1 2021/22: in no split
        ((72, 30), date(2015, 7, 5), "female", None),  # women's football waits for Step 12
    ],
)
def test_each_kind_of_match_goes_to_the_planned_split(key, played, gender, expected):
    assert assign_split(*key, played, gender) == expected


def test_the_cut_off_day_belongs_to_train():
    assert assign_split(11, 27, date(2016, 6, 30), "male") == "train"
    assert assign_split(11, 2, date(2016, 7, 1), "male") == "validation"


def test_final_test_competitions_win_over_every_other_rule():
    for key in FINAL_TEST:
        assert assign_split(*key, date(2000, 1, 1), "male") == "final_test"


def test_final_test_events_cannot_be_downloaded(tmp_path):
    with pytest.raises(FinalTestLockedError):
        download.download_events([1], "final_test", tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_lock_opens_only_with_a_written_exam_plan(tmp_path, monkeypatch):
    plan = tmp_path / "final-exam.json"
    monkeypatch.setattr(splits, "FINAL_EXAM_PLAN", plan)
    with pytest.raises(FinalTestLockedError):
        splits.require_unlocked("final_test")
    plan.write_text("{}")
    splits.require_unlocked("final_test")


def test_match_rows_never_carry_the_score():
    match = {
        "match_id": 1,
        "match_date": "2022-03-20",
        "home_team": {"home_team_name": "A"},
        "away_team": {"away_team_name": "B"},
        "home_score": 3,
        "away_score": 1,
    }
    competition = {
        "competition_id": 1238,
        "season_id": 108,
        "competition_name": "Indian Super league",
        "season_name": "2021/2022",
        "competition_gender": "male",
        "competition_youth": False,
    }
    row = download.match_row(match, competition)
    assert row["split"] == "final_test"
    assert not [name for name in row if "score" in name]
