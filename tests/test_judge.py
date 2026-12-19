import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from shotlab.evaluation.gate import gate, paired_difference
from shotlab.evaluation.metrics import (
    accuracy,
    average_precision,
    precision_recall,
    ranks,
    reliability,
    roc_auc,
)


def test_auc_by_hand():
    # Goals got 0.9 and 0.4, misses 0.5, 0.2 and 0.1. Of the 6 pairs the goal wins 5.
    assert roc_auc([0.9, 0.4, 0.5, 0.2, 0.1], [1, 1, 0, 0, 0]) == pytest.approx(5 / 6)


def test_tied_chances_count_half():
    assert ranks([3, 1, 3, 2]).tolist() == [3.5, 1, 3.5, 2]
    assert roc_auc([0.5, 0.5], [1, 0]) == 0.5


def test_auc_and_average_precision_match_scikit_learn():
    rng = np.random.default_rng(0)
    p = np.round(rng.random(3000), 2)  # many ties
    y = (rng.random(3000) < p * 0.3).astype(int)
    assert roc_auc(p, y) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert average_precision(p, y) == pytest.approx(average_precision_score(y, p), abs=1e-12)


def test_never_a_goal_is_accurate_and_useless():
    y = np.r_[np.ones(10), np.zeros(90)]
    assert accuracy(np.zeros(100), y) == 0.9
    assert roc_auc(np.zeros(100), y) == 0.5


def test_precision_and_recall_by_hand():
    precision, recall = precision_recall([0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0])
    assert precision.tolist() == [1, 0.5, 2 / 3, 0.5]
    assert recall.tolist() == [0.5, 0.5, 1, 1]


def test_reliability_groups_have_equal_size():
    groups = reliability(np.linspace(0, 1, 100), np.r_[np.zeros(50), np.ones(50)], bins=4)
    assert [g["shots"] for g in groups] == [25] * 4
    assert groups[0]["scored"] == 0 and groups[-1]["scored"] == 1


@pytest.fixture
def season():
    """200 invented matches of 25 shots, with true chances known."""
    rng = np.random.default_rng(1)
    truth = rng.beta(1, 8, 5000)
    return truth, (rng.random(5000) < truth).astype(int), np.repeat(np.arange(200), 25)


def test_the_truth_passes_the_gate_against_a_blurred_copy(season):
    truth, goal, matches = season
    blurred = 0.5 * truth + 0.5 * truth.mean()
    assert gate(truth, blurred, goal, matches)["passed"]


def test_a_version_cannot_pass_against_itself(season):
    truth, goal, matches = season
    result = gate(truth, truth, goal, matches)
    assert not result["passed"] and result["difference"]["value"] == 0


def test_a_tiny_lucky_gain_does_not_pass(season):
    truth, goal, matches = season
    noisy = np.clip(truth + np.random.default_rng(2).normal(0, 0.002, len(truth)), 0.001, 0.999)
    assert not gate(noisy, truth, goal, matches)["passed"]


def test_pairing_makes_the_interval_narrower(season):
    truth, goal, matches = season
    blurred = 0.8 * truth + 0.2 * truth.mean()
    paired = paired_difference(truth, blurred, goal, matches)
    from shotlab.evaluation.bootstrap import mean_interval
    from shotlab.evaluation.metrics import losses

    alone = mean_interval(losses(truth, goal), matches)
    assert paired["high"] - paired["low"] < (alone["high"] - alone["low"]) / 3


def test_a_version_clearly_worse_in_one_group_fails(season):
    truth, goal, matches = season
    blurred = 0.5 * truth + 0.5 * truth.mean()
    group = matches < 10  # 10 of the 200 matches
    candidate = np.where(group, 0.25, truth)  # silly in the group, perfect elsewhere
    assert gate(candidate, blurred, goal, matches)["passed"]
    result = gate(candidate, blurred, goal, matches, {"small group": group, "rest": ~group})
    assert not result["passed"] and result["clearly_worse_in"] == ["small group"]
    assert gate(truth, blurred, goal, matches, {"small group": group})["passed"]
