"""Pitch dimensions, in StatsBomb's coordinate system.

Source: "Open Data Events v4.0.0", Appendix 2, in the StatsBomb open-data repository.
The attacking team always shoots towards x = 120. Seen from the shooter, low y is the left wing.

Every real pitch is rescaled to 120 x 80, so one unit is only *about* one yard. Metres computed
here are good enough for describing a chance, not for measuring one.
"""

from math import hypot

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
LEFT_POST_Y = 36.0
RIGHT_POST_Y = 44.0
GOAL_CENTRE = (PITCH_LENGTH, 40.0)
METRES_PER_UNIT = 0.9144


def metres_to_goal_centre(x: float, y: float) -> float:
    """Approximate straight-line distance from (x, y) to the middle of the goal, in metres."""
    return hypot(GOAL_CENTRE[0] - x, GOAL_CENTRE[1] - y) * METRES_PER_UNIT
