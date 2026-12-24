import numpy as np
import pytest

from fraud.replay import Setup, report_day
from fraud.review import Prices, break_even, open_desk, priority, threshold
from fraud.world import World


def test_break_even_is_where_a_review_pays_for_itself():
    prices = Prices(review=5, annoyed_customer=5, missed_fraud=15)
    for amount in (3, 80, 900):
        chance = break_even(prices) / (amount + 20)
        cost_of_looking = 5 + (1 - chance) * 5
        cost_of_not_looking = chance * (amount + 15)
        assert cost_of_looking == pytest.approx(cost_of_not_looking)
        assert priority(chance, amount, prices) == pytest.approx(break_even(prices))


def test_threshold_picks_the_wanted_number_from_the_past(rng):
    past = rng.exponential(50, 7_000)
    line = threshold(past, past_days=7, per_day=20, lowest=0)
    assert (past >= line).sum() == 140
    assert threshold(past, 7, 20, lowest=10_000) == 10_000
    assert threshold(past, 7, 0, lowest=0) == np.inf
    assert threshold(past[:50], 7, 20, lowest=3) == 3


def test_first_come_first_served_until_the_desk_is_full():
    desk = open_desk(line=10, capacity=2, explore=0, usual_volume=100)
    chosen, lucky = desk.decide(np.array([5, 11, 10, 99, 50]), np.zeros(5))
    assert chosen.tolist() == [False, True, True, False, False] and not lucky.any()
    assert not desk.decide(np.array([1e6]), np.zeros(1))[0].any()


def test_random_places_are_separate_and_ignore_the_score():
    desk = open_desk(line=10, capacity=10, explore=0.3, usual_volume=30)
    assert (desk.places, desk.places_by_score, desk.random_chance) == (10, 7, 0.1)
    draws = np.array([0.05, 0.05, 0.5, 0.05, 0.05, 0.05])
    chosen, lucky = desk.decide(np.array([50, 0, 0, 0, 0, 0]), draws)
    assert chosen.tolist() == [True] + [False] * 5
    assert lucky.tolist() == [False, True, False, True, True, True]


def test_the_real_chance_of_a_random_review_is_the_stated_one(rng):
    """Training divides by this chance. A first version limited random reviews and drew 20% too few."""
    drawn = []
    for _ in range(2_000):
        drawn.append(open_desk(np.inf, 20, 0.2, 1_000).decide(np.zeros(1_000), rng.random(1_000))[1].sum())
    assert np.mean(drawn) == pytest.approx(4, abs=0.15)


def test_random_and_scored_reviews_share_the_capacity(rng):
    for _ in range(200):
        chosen, lucky = open_desk(10, 5, 0.4, 100).decide(rng.exponential(5, 300), rng.random(300))
        assert chosen.sum() <= 3 and chosen.sum() + lucky.sum() <= 5


def make_rows(**columns) -> World:
    n = len(columns["amount"])
    others = ("time", "card", "shop", "category", "device", "abroad", "explore_draw")
    empty = {name: np.zeros(n, int) for name in others}
    return World(**(empty | {name: np.array(value) for name, value in columns.items()}))


def test_when_a_report_arrives():
    world = make_rows(amount=[200.0, 200.0, 200.0, 2.0], pattern=[1, 0, 1, 1], delay_draw=[1.0, 1.0, 1.0, 1.0],
                      report_draw=[0.5, 0.5, 0.95, 0.5])
    arrives = report_day(world, Setup(delay=21, reported=0.9))
    assert arrives[0] == 22  # paid on day 0, reported on day 21, usable the next morning
    assert (arrives[1:] > 10_000).all()  # honest; never reported; small, so less often reported
    assert (report_day(world, Setup(reported=0)) > 10_000).all()
