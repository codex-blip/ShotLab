"""Distance, angle and named zones, worked out from where the shot was taken."""

from dataclasses import dataclass

import numpy as np

from shotlab.pitch import GOAL_CENTRE, LEFT_POST_Y, METRES_PER_UNIT, PITCH_LENGTH, RIGHT_POST_Y


def back_and_side(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Units back from the goal line, and units away from the middle (left and right alike).

    A few corner kicks are recorded slightly over the line. They count as on the line.
    """
    back = np.clip(PITCH_LENGTH - np.asarray(x, dtype=float), 0, PITCH_LENGTH)
    side = np.abs(np.asarray(y, dtype=float) - GOAL_CENTRE[1])
    return back, side


def metres(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Approximate distance to the middle of the goal."""
    return np.hypot(*back_and_side(x, y)) * METRES_PER_UNIT


def goal_angle(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How wide the goal looks from the ball, in degrees: the angle between the two posts."""
    back, side = back_and_side(x, y)
    half = (RIGHT_POST_Y - LEFT_POST_Y) / 2
    return np.degrees(np.arctan2(side + half, back) - np.arctan2(side - half, back))


@dataclass(frozen=True)
class Zone:
    """A rectangle and its mirror image: units back from the goal line and away from the middle."""

    name: str
    back: tuple[float, float]
    side: tuple[float, float]


ZONES = [
    Zone("Six-yard box", (0, 6), (0, 10)),
    Zone("Six-yard box to penalty spot", (6, 12), (0, 10)),
    Zone("Penalty spot to edge of the box", (12, 18), (0, 10)),
    Zone("Sides of the box", (0, 18), (10, 22)),
    Zone("Just outside the box", (18, 28), (0, 22)),
    Zone("Out wide", (0, 28), (22, 40)),
    Zone("Long range", (28, 120), (0, 40)),
]


def zone_index(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The position in ZONES of every shot. The zones cover the whole pitch without overlap."""
    back, side = back_and_side(x, y)
    found = np.full(back.shape, -1)
    for i, zone in enumerate(ZONES):
        inside = (back >= zone.back[0]) & (side >= zone.side[0])
        inside &= (back < zone.back[1]) | (zone.back[1] == PITCH_LENGTH)
        inside &= (side < zone.side[1]) | (zone.side[1] == GOAL_CENTRE[1])
        found[inside] = i
    return found
