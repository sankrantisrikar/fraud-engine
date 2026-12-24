"""Invent card payments: honest customers with odd habits, and four kinds of fraud that change over time.

Only this file knows the patterns. The detector sees payments, and labels when they arrive.
"""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

DAYS = 150
DRIFT_DAY = 90  # gift card fraud starts, account takeovers become smaller
DAY = 86_400  # seconds
CARDS = 2_000
SHOPS_PER_CATEGORY = 20
IN_PERSON = -1  # device number of a payment made with the plastic card
CATEGORIES = ["groceries", "fuel", "restaurants", "travel", "electronics", "digital", "gift cards", "cash"]
TYPICAL_AMOUNT = np.array([45, 40, 30, 180, 140, 12, 50, 80])
SHARE_ONLINE = np.array([0.15, 0.0, 0.2, 0.8, 0.6, 1.0, 0.7, 0.0])
POPULARITY = np.array([5.0, 2.5, 4.0, 0.5, 0.8, 1.6, 0.4, 0.9])
GROCERIES, RESTAURANTS, ELECTRONICS, DIGITAL, GIFT_CARDS, CASH = 0, 2, 4, 5, 6, 7
PATTERNS = ["honest", "card testing", "cloned card", "account takeover", "gift cards"]


@dataclass
class World:
    """One row per payment, in time order."""
    time: np.ndarray  # seconds since day 0
    card: np.ndarray
    shop: np.ndarray
    category: np.ndarray
    amount: np.ndarray
    device: np.ndarray
    abroad: np.ndarray
    # Hidden from the detector:
    pattern: np.ndarray  # index into PATTERNS, 0 = honest
    delay_draw: np.ndarray  # multiplied by the mean delay
    report_draw: np.ndarray  # decides whether a missed fraud is ever reported
    explore_draw: np.ndarray  # decides random exploration

    @property
    def day(self) -> np.ndarray:
        return (self.time // DAY).astype(int)

    @property
    def fraud(self) -> np.ndarray:
        return self.pattern > 0

    def rows(self, keep) -> World:
        return World(**{f.name: getattr(self, f.name)[keep].copy() for f in fields(self)})


def make_world(seed: int, drift: bool = True, days: int = DAYS, per_day: int = 1_000) -> World:
    rng = np.random.default_rng([seed, 1])
    people = Customers(rng, days)
    parts = [people.everyday(per_day), people.shopping_trips(per_day), *frauds(people, rng, drift, days, per_day)]
    columns = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    columns["amount"] = np.maximum(columns["amount"], 0.5).round(2)
    order = np.argsort(columns["time"], kind="stable")
    order = order[columns["time"][order] < days * DAY]
    n = len(order)
    return World(**{name: column[order] for name, column in columns.items()},
                 delay_draw=rng.gamma(2.0, 0.5, n), report_draw=rng.random(n), explore_draw=rng.random(n))


class Customers:
    """The habits of each card holder, and the honest payments that follow from them."""

    def __init__(self, rng: np.random.Generator, days: int):
        self.rng, self.days = rng, days
        activity = rng.lognormal(0, 0.8, CARDS)
        self.activity = activity / activity.sum()
        self.wealth = rng.lognormal(0, 0.45, CARDS)
        self.tastes = np.array([rng.dirichlet(POPULARITY) for _ in range(CARDS)]).cumsum(axis=1)
        self.new_phone_day = rng.integers(0, 2 * days, CARDS)
        self.trip_day = rng.integers(0, int(1.6 * days), CARDS)
        self.trip_length = rng.integers(3, 12, CARDS)
        self.has_tablet = rng.random(CARDS) < 0.3

    def device_at(self, card, day):
        return card * 4 + (day >= self.new_phone_day[card])

    def is_abroad(self, card, day):
        return (day >= self.trip_day[card]) & (day < self.trip_day[card] + self.trip_length[card])

    def payments(self, card, time) -> dict:
        rng, n = self.rng, len(card)
        day = time // DAY
        category = (rng.random(n)[:, None] > self.tastes[card]).sum(axis=1).clip(max=len(CATEGORIES) - 1)
        amount = TYPICAL_AMOUNT[category] * self.wealth[card] * rng.lognormal(0, 0.55, n)
        amount *= np.where(rng.random(n) < 0.01, rng.uniform(4, 10, n), 1)  # now and then, something expensive
        device = self.device_at(card, day)
        device = np.where(self.has_tablet[card] & (rng.random(n) < 0.2), card * 4 + 2, device)
        device = np.where(rng.random(n) < SHARE_ONLINE[category], device, IN_PERSON)
        return table(time, card, pick_shop(rng, category), category, amount, device, self.is_abroad(card, day), 0)

    def everyday(self, per_day: int) -> dict:
        rng = self.rng
        weekly = np.array([0.95, 0.9, 0.95, 1.0, 1.15, 1.2, 0.85])[np.arange(self.days) % 7]
        day = np.repeat(np.arange(self.days), rng.poisson(per_day * 0.94 * weekly))
        return self.payments(rng.choice(CARDS, len(day), p=self.activity), day * DAY + time_of_day(rng, len(day)))

    def shopping_trips(self, per_day: int) -> dict:
        """Several honest payments within a few hours, which can look like a stolen card."""
        rng = self.rng
        trips = rng.poisson(0.012 * per_day * self.days)
        size = rng.integers(3, 8, trips)
        start = rng.integers(0, self.days, trips) * DAY + time_of_day(rng, trips)
        time = np.repeat(start, size) + rng.integers(0, 3 * 3600, size.sum())
        return self.payments(np.repeat(rng.choice(CARDS, trips, p=self.activity), size), time)


def table(time, card, shop, category, amount, device, abroad, pattern) -> dict:
    n = len(time)
    columns = {"time": time, "card": card, "shop": shop, "category": category, "device": device, "pattern": pattern}
    whole = {name: np.broadcast_to(np.asarray(value, dtype=np.int64), n) for name, value in columns.items()}
    return whole | {"amount": np.broadcast_to(np.asarray(amount, dtype=float), n),
                    "abroad": np.broadcast_to(np.asarray(abroad, dtype=bool), n)}


def time_of_day(rng, n) -> np.ndarray:
    return (np.clip(rng.normal(14, 4.2, n), 0, 23.99) * 3600).astype(np.int64)


def pick_shop(rng, category) -> np.ndarray:
    """A few shops in each category get most of the visits."""
    return category * SHOPS_PER_CATEGORY + (SHOPS_PER_CATEGORY * rng.random(len(category)) ** 2).astype(int)


def frauds(people: Customers, rng, drift: bool, days: int, per_day: int) -> list[dict]:
    """How many attacks start each day depends on the calendar, unless drift is off."""
    attacks = {testing: 0.35, cloned: 0.5, takeover: 0.7, gift_cards: 0.0}
    parts = []
    for day in range(days):
        rates = dict(attacks)
        if drift:
            rates[testing] *= np.interp(day, [80, 95], [1, 0.15])
            rates[gift_cards] = np.interp(day, [DRIFT_DAY - 1, DRIFT_DAY + 10], [0, 1.6])
        for attack, rate in rates.items():
            for _ in range(rng.poisson(rate * per_day / 1_000)):
                parts.append(attack(people, rng, day, drift and day >= DRIFT_DAY))
    return parts


def after(rng, day, first_hour, last_hour, n, spread) -> np.ndarray:
    """A start time that day, then n payments within `spread` seconds."""
    start = day * DAY + int(rng.uniform(first_hour, last_hour) * 3600)
    return start + np.sort(rng.integers(0, spread, n))


def testing(people, rng, day, late) -> dict:
    """One device tries several stolen cards with tiny amounts, then uses one that works."""
    n = rng.integers(5, 12)
    time = after(rng, day, 0, 23, n, 1800)
    card = rng.choice(rng.integers(CARDS, size=rng.integers(2, 5)), n)
    amount = rng.uniform(0.5, 6, n)
    amount[-1] = rng.uniform(150, 600)
    category = np.where(np.arange(n) == n - 1, ELECTRONICS, DIGITAL)
    return table(time, card, pick_shop(rng, category), category, amount, new_device(rng), False, 1)


def cloned(people, rng, day, late) -> dict:
    """A copy of the plastic card, used in person abroad."""
    n = rng.integers(2, 6)
    category = rng.choice([CASH, GROCERIES, RESTAURANTS, ELECTRONICS], n, p=[0.35, 0.25, 0.15, 0.25])
    amount = TYPICAL_AMOUNT[category] * rng.lognormal(0.5, 0.5, n)
    return table(after(rng, day, 8, 22, n, 5 * 3600), rng.integers(CARDS), pick_shop(rng, category), category, amount,
                 IN_PERSON, True, 2)


def takeover(people, rng, day, late) -> dict:
    """Someone logs in from their own device and orders goods that sell easily."""
    n = rng.integers(1, 4)
    amount = rng.lognormal(np.log(120 if late else 450), 0.5, n)
    category = rng.choice([ELECTRONICS, DIGITAL], n, p=[0.8, 0.2])
    return table(after(rng, day, 0, 23, n, 2 * 3600), rng.integers(CARDS), pick_shop(rng, category), category, amount,
                 new_device(rng), False, 3)


def gift_cards(people, rng, day, late) -> dict:
    """The customer is tricked, so device and country are normal. Only the purchase is unusual."""
    n = rng.integers(2, 5)
    card = rng.integers(CARDS)
    amount = rng.choice([100, 150, 200, 250], n)
    return table(after(rng, day, 9, 20, n, 3 * 3600), card, pick_shop(rng, np.full(n, GIFT_CARDS)), GIFT_CARDS, amount,
                 people.device_at(card, day), False, 4)


def new_device(rng) -> int:
    return int(rng.integers(10**6, 10**9))
