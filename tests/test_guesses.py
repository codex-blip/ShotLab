"""The ten guess chances must stay scorable by every future model version."""

import csv
import re
from pathlib import Path

import pytest

from shotlab.pitch import PITCH_LENGTH, PITCH_WIDTH, metres_to_goal_centre

CSV_PATH = Path(__file__).resolve().parents[1] / "learn" / "my-guesses.csv"
with CSV_PATH.open(encoding="utf-8", newline="") as handle:
    CHANCES = list(csv.DictReader(handle))


def positions(text):
    return [tuple(float(v) for v in pair.split()) for pair in text.split(";")]


def test_there_are_ten_chances():
    assert [row["id"] for row in CHANCES] == [str(i) for i in range(1, 11)]


@pytest.mark.parametrize("row", CHANCES, ids=lambda r: r["id"])
def test_everyone_is_on_the_pitch(row):
    shooter = [(float(row["shooter_x"]), float(row["shooter_y"]))]
    for x, y in shooter + positions(row["defenders"]) + positions(row["goalkeeper"]):
        assert 0 <= x <= PITCH_LENGTH
        assert 0 <= y <= PITCH_WIDTH


@pytest.mark.parametrize("row", CHANCES, ids=lambda r: r["id"])
def test_described_distance_matches_the_coordinates(row):
    stated = int(re.search(r"(\d+) metres from goal", row["chance"]).group(1))
    actual = metres_to_goal_centre(float(row["shooter_x"]), float(row["shooter_y"]))
    assert actual == pytest.approx(stated, abs=0.5)


@pytest.mark.parametrize("row", CHANCES, ids=lambda r: r["id"])
def test_a_guess_is_blank_or_a_probability(row):
    guess = row["my_guess"].strip()
    assert guess == "" or 0 <= float(guess) <= 1
