import numpy as np
import pytest

from shotlab.features.geometry import ZONES, goal_angle, metres, zone_index
from shotlab.pitch import metres_to_goal_centre


def test_metres_agrees_with_the_single_shot_version():
    assert metres([108, 90], [40, 10]) == pytest.approx(
        [metres_to_goal_centre(108, 40), metres_to_goal_centre(90, 10)]
    )


def test_angle_matches_a_hand_calculation():
    # 4 units straight in front of the goal, each post is 4 units to the side: 45 + 45 degrees.
    assert goal_angle([116], [40])[0] == pytest.approx(90)
    # From the goal line outside the posts there is no goal to see. Between them it is everywhere.
    assert goal_angle([120, 120], [60, 40]) == pytest.approx([0, 180])


def test_angle_shrinks_with_distance_and_towards_the_wing():
    assert goal_angle([110], [40]) > goal_angle([100], [40])
    assert goal_angle([110], [40]) > goal_angle([110], [55])
    assert goal_angle([110], [25]) == pytest.approx(goal_angle([110], [55]))


def test_every_position_is_in_exactly_one_zone():
    x, y = (a.ravel() for a in np.meshgrid(np.arange(0, 120.5, 0.5), np.arange(0, 80.5, 0.5)))
    assert (zone_index(x, y) >= 0).all()
    area = sum((z.back[1] - z.back[0]) * (z.side[1] - z.side[0]) * 2 for z in ZONES)
    assert area == 120 * 80


def test_known_spots_land_in_the_right_zone():
    names = [ZONES[i].name for i in zone_index([117, 108, 110, 98, 120.2], [40, 40, 60, 40, 0])]
    assert names == [
        "Six-yard box",
        "Penalty spot to edge of the box",
        "Sides of the box",
        "Just outside the box",
        "Out wide",
    ]
