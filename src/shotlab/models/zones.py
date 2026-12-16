"""v0: the average goal rate for every position on the pitch.

Cut the pitch into squares and count. A small square with few shots is unreliable, so its rate is
pulled towards the rate of the bigger square around it, which is pulled towards an even bigger one,
and at the top towards the average of all shots:

    rate = (goals + strength * parent rate) / (shots + strength)

With many shots the square speaks for itself. With none, it simply repeats its parent.
Left and right are treated as mirror images, so every shot teaches both sides.
"""

from dataclasses import dataclass, field

import numpy as np

from shotlab.pitch import GOAL_CENTRE, PITCH_LENGTH, PITCH_WIDTH

LARGEST = 40.0


def square_sizes(smallest: float) -> list[float]:
    """40, 20, 10, ... down to the smallest, so that every square fits inside one parent."""
    sizes = [LARGEST]
    while sizes[-1] > smallest:
        sizes.append(sizes[-1] / 2)
    if sizes[-1] != smallest:
        raise ValueError("The smallest square must be 40 halved some number of times.")
    return sizes


def square_index(x: np.ndarray, y: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
    """Row = squares away from the goal line. Column = squares away from the middle."""
    rows, columns = int(PITCH_LENGTH / size), int(PITCH_WIDTH / 2 / size)
    back = (PITCH_LENGTH - np.asarray(x, dtype=float)) / size
    side = np.abs(np.asarray(y, dtype=float) - GOAL_CENTRE[1]) / size
    return (
        np.clip(back.astype(int), 0, rows - 1),
        np.clip(side.astype(int), 0, columns - 1),
    )


@dataclass
class ZoneModel:
    smallest: float  # hyperparameter: side of the smallest square, in pitch units
    strength: float  # hyperparameter: how many shots the parent's opinion is worth
    rates: np.ndarray = field(init=False, repr=False)  # parameters: one rate per smallest square
    shots: np.ndarray = field(init=False, repr=False)

    def fit(self, x: np.ndarray, y: np.ndarray, goal: np.ndarray) -> "ZoneModel":
        goal = np.asarray(goal, dtype=float)
        parent = np.array([[goal.mean()]])
        for size in square_sizes(self.smallest):
            shape = (int(PITCH_LENGTH / size), int(PITCH_WIDTH / 2 / size))
            shots, goals = np.zeros(shape), np.zeros(shape)
            where = square_index(x, y, size)
            np.add.at(shots, where, 1)
            np.add.at(goals, where, goal)
            if parent.size == 1:
                parent = np.full(shape, parent.item())
            else:
                parent = parent.repeat(2, axis=0).repeat(2, axis=1)
            parent = (goals + self.strength * parent) / (shots + self.strength)
        self.rates, self.shots = parent, shots
        return self

    def predict(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.rates[square_index(x, y, self.smallest)]
