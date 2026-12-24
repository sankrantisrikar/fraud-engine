"""What a review is worth, where to draw the line, and who gets reviewed."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Prices:
    """Assumed, not measured. In dollars."""
    review: float = 5.0
    annoyed_customer: float = 5.0  # when an honest payment is reviewed
    missed_fraud: float = 15.0  # fees and work, on top of the amount


PRICES = Prices()


def priority(chance, amount, prices: Prices = PRICES) -> np.ndarray:
    """What a review is expected to save. It is worth doing above `break_even`.

    A review of an honest payment also annoys a customer. That cost is moved to this side of the comparison:
    chance * loss > review + (1 - chance) * annoyed   is the same as   chance * (loss + annoyed) > review + annoyed
    """
    return chance * (amount + prices.missed_fraud + prices.annoyed_customer)


def break_even(prices: Prices = PRICES) -> float:
    return prices.review + prices.annoyed_customer


def threshold(past_priorities, past_days: int, per_day: float, lowest: float) -> float:
    """The line that would have picked `per_day` payments a day in the past, but never below `lowest`."""
    places = int(round(per_day * past_days))
    if places == 0:
        return np.inf
    if places >= len(past_priorities):
        return lowest
    return max(float(np.partition(past_priorities, -places)[-places]), lowest)


@dataclass
class Desk:
    """One day of reviews. Payments arrive one after another and cannot be called back."""
    line: float
    places: int  # all reviews left today
    places_by_score: int  # of these, for priorities above the line
    random_chance: float

    def decide(self, priorities, random_draws) -> tuple[np.ndarray, np.ndarray]:
        """Returns (reviewed because of the score, reviewed at random).

        Random reviews have no limit of their own. A limit would make the real chance lower than `random_chance`,
        and training uses that number as a weight.
        """
        above = priorities >= self.line
        chosen = above & (np.cumsum(above) <= self.places_by_score)
        lucky = ~chosen & (random_draws < self.random_chance)
        open_places = np.cumsum(chosen | lucky) <= self.places
        chosen, lucky = chosen & open_places, lucky & open_places
        self.places -= int(chosen.sum() + lucky.sum())
        self.places_by_score -= int(chosen.sum())
        return chosen, lucky


def open_desk(line: float, capacity: int, explore: float, usual_volume: float) -> Desk:
    expected_random = round(capacity * explore)
    chance = expected_random / usual_volume if usual_volume else 0.0
    return Desk(line, capacity, capacity - expected_random, chance)
