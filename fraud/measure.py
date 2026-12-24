"""Judge a replay against the true labels, which only the generator knows."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

from .replay import WARM_UP, History
from .review import PRICES, Prices
from .world import World

FALSE_POSITIVE_RATE = 0.01


def money(world: World, reviewed, rows, prices: Prices = PRICES) -> dict:
    """Total cost of the decisions on these rows, in dollars."""
    fraud, amount = world.fraud[rows], world.amount[rows]
    looked = reviewed[rows]
    missed = float((amount + prices.missed_fraud)[fraud & ~looked].sum())
    reviews = float(prices.review * looked.sum() + prices.annoyed_customer * (looked & ~fraud).sum())
    return {"missed": missed, "reviews": reviews, "total": missed + reviews}


def perfect_reviews(world: World, capacity: int) -> np.ndarray:
    """The same number of places, given each day to the largest frauds."""
    reviewed = np.zeros(len(world.time), bool)
    day = world.day
    for today in range(day[-1] + 1):
        frauds = np.flatnonzero((day == today) & world.fraud)
        reviewed[frauds[np.argsort(-world.amount[frauds], kind="stable")[:capacity]]] = True
    return reviewed


def recall_at(fraud, chance, rate: float = FALSE_POSITIVE_RATE) -> float:
    false_alarms, recall, _ = roc_curve(fraud, chance)
    return float(np.interp(rate, false_alarms, recall))


def calibration_error(fraud, chance, bins: int = 20) -> float:
    """Average gap between belief and truth, over groups that hold equal shares of the expected fraud."""
    order = np.argsort(chance, kind="stable")
    filled = np.cumsum(chance[order])
    group = np.minimum((filled / filled[-1] * bins).astype(int), bins - 1)
    gaps = np.bincount(group, chance[order] - fraud[order], minlength=bins)
    return float(np.abs(gaps).sum() / fraud.sum())


def summary(world: World, past: History, first: int = WARM_UP, last: int | None = None) -> dict:
    day = world.day
    rows = (day >= first) & (day < (last or day[-1] + 1))
    fraud, chance, reviewed = world.fraud[rows], past.chance[rows], past.reviewed[rows]
    amount = world.amount[rows]
    thousands = rows.sum() / 1_000
    cost = money(world, past.reviewed, rows)
    caught = fraud & reviewed
    return {
        "pr_auc": float(average_precision_score(fraud, chance)),
        "recall_at_1pct": recall_at(fraud, chance),
        "expected_over_actual": float(chance.sum() / fraud.sum()),
        "calibration_error": calibration_error(fraud, chance),
        "cost": cost["total"] / thousands,
        "cost_missed": cost["missed"] / thousands,
        "cost_reviews": cost["reviews"] / thousands,
        "frauds_caught": float(caught.sum() / fraud.sum()),
        "value_caught": float(amount[caught].sum() / amount[fraud].sum()),
        "reviews_per_day": float(reviewed.sum() / len(np.unique(day[rows]))),
        "random_reviews": int(past.lucky[rows].sum()),
        "frauds_found_at_random": int((past.lucky[rows] & fraud).sum()),
        "frauds": int(fraud.sum()),
        "payments": int(rows.sum()),
        "caught_as_seen_next_morning": as_seen(world, past, rows, 1),
        "caught_as_seen_30_days_later": as_seen(world, past, rows, 30),
    }


def as_seen(world: World, past: History, rows, days_later: int) -> float:
    """Share of the *known* frauds that were caught, seen some days after each payment."""
    known = rows & world.fraud & (past.known_from <= world.day + days_later)
    return float(past.reviewed[known].mean()) if known.any() else float("nan")
