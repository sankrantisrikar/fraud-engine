import numpy as np
import pytest

from fraud.measure import calibration_error, money, perfect_reviews, recall_at
from fraud.models import Platt
from fraud.world import make_world


def test_money_by_hand():
    world = make_world(4, days=10).rows(slice(4))
    world.amount[:] = [100, 50, 30, 20]
    world.pattern[:] = [1, 2, 0, 0]
    cost = money(world, np.array([True, False, True, False]), slice(None))
    assert cost == {"missed": 65.0, "reviews": 15.0, "total": 80.0}


def test_perfect_reviewer_is_never_beaten(world):
    rows = slice(None)
    best = perfect_reviews(world, 3)
    assert np.bincount(world.day, best).max() == 3
    assert not (best & ~world.fraud).any()
    rng = np.random.default_rng(1)
    for _ in range(20):
        other = np.zeros(len(best), bool)
        for day in range(90):
            frauds = np.flatnonzero((world.day == day) & world.fraud)
            other[rng.permutation(frauds)[:3]] = True
        assert money(world, best, rows)["missed"] <= money(world, other, rows)["missed"]


def test_recall_at_one_percent():
    fraud = np.array([True] * 4 + [False] * 200)
    chance = np.r_[[0.9, 0.8, 0.5, 0.001], [0.85, 0.6], np.full(198, 0.01)]
    assert recall_at(fraud, chance) == 0.75  # two false alarms are 1% of 200


def test_calibration_error_and_platt(rng):
    truth = rng.uniform(-6, 0, 200_000)
    fraud = rng.random(len(truth)) < 1 / (1 + np.exp(-truth))
    honest_chance = 1 / (1 + np.exp(-truth))
    assert calibration_error(fraud, honest_chance) < 0.06
    assert calibration_error(fraud, honest_chance / 2) == pytest.approx(0.5, abs=0.06)
    distorted = 2 * truth + 3
    repaired = Platt.fit(distorted, fraud)
    assert (repaired.slope, repaired.shift) == (pytest.approx(0.5, abs=0.03), pytest.approx(-1.5, abs=0.1))


def test_platt_refuses_to_learn_from_too_few_frauds_or_a_reversed_score(rng):
    score = rng.normal(size=1_000)
    few = np.zeros(1_000, bool)
    few[:4] = True
    assert Platt.fit(score, few).slope == 1
    assert Platt.fit(score, score < 0).slope == 1
