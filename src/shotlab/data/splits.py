"""Which matches we learn from, compare on, and keep locked.

The unit is always the whole match, so two shots from one match can never land in different splits.
Competitions are identified by StatsBomb's (competition_id, season_id), because names can change.
"""

from datetime import date
from pathlib import Path

TRAIN_UNTIL = date(2016, 6, 30)
LA_LIGA = 11

VALIDATION = {
    (43, 3): "World Cup 2018",
    (43, 106): "World Cup 2022",
    (55, 43): "Euro 2020",
    (55, 282): "Euro 2024",
    (9, 281): "Bundesliga 2023/24",
}
FINAL_TEST = {
    (1238, 108): "Indian Super League 2021/22",
    (1267, 107): "Africa Cup of Nations 2023",
    (223, 282): "Copa America 2024",
    (7, 235): "Ligue 1 2022/23",
}

ROOT = Path(__file__).resolve().parents[3]
# Step 13.1 writes this file: the final model and what counts as success, agreed before unlocking.
FINAL_EXAM_PLAN = ROOT / "reports" / "final-exam.json"


class FinalTestLockedError(RuntimeError):
    """Raised when anything tries to reach the final test before Step 13."""


def assign_split(competition_id: int, season_id: int, match_date: date, gender: str) -> str | None:
    """Return "train", "validation", "final_test", or None for a match the plan does not use."""
    key = (competition_id, season_id)
    if gender != "male":
        return None
    if key in FINAL_TEST:
        return "final_test"
    if match_date <= TRAIN_UNTIL:
        return "train"
    if key in VALIDATION or competition_id == LA_LIGA:
        return "validation"
    return None


def require_unlocked(split: str) -> None:
    """Stop any access to the final test until the exam plan has been written down."""
    if split == "final_test" and not FINAL_EXAM_PLAN.exists():
        raise FinalTestLockedError(
            "The final test is locked until Step 13. "
            f"It opens only when {FINAL_EXAM_PLAN.name} has been written and committed."
        )
