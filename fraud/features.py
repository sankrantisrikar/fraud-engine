"""Describe each payment using only the payments before it."""
from __future__ import annotations

from collections import defaultdict, deque
from math import log, log1p

import numpy as np

from .world import CATEGORIES, DAY, IN_PERSON, World

HOUR = 3600
NAMES = ["log_amount", "amount_vs_card", "amount_vs_shop", "card_last_hour", "card_last_day", "card_spent_day",
         "hours_since_last", "card_age", "new_device", "device_cards_week", "abroad", "newly_abroad", "in_person",
         "night", "category_seen", *(f"is_{name.replace(' ', '_')}" for name in CATEGORIES)]
INDEX = {name: i for i, name in enumerate(NAMES)}
TYPICAL_START = (log(40), 3)  # for a card or shop never seen before: a guess worth three payments


class CardMemory:
    def __init__(self):
        self.recent = deque()  # (time, amount) of the last 24 hours
        self.count = 0
        self.log_amounts = 0.0
        self.last_time = None
        self.devices = set()
        self.categories = defaultdict(int)
        self.last_abroad = -10 * DAY


class ShopMemory:
    def __init__(self):
        self.count = 0
        self.log_amounts = 0.0


class Memory:
    """Everything remembered so far. Call `describe` first, then `remember`: a payment never sees itself."""

    def __init__(self):
        self.cards = defaultdict(CardMemory)
        self.shops = defaultdict(ShopMemory)
        self.device_cards = defaultdict(dict)  # device -> card -> last time seen together

    def describe(self, time, card, shop, category, amount, device, abroad) -> list[float]:
        mine, place = self.cards[card], self.shops[shop]
        while mine.recent and mine.recent[0][0] <= time - DAY:
            mine.recent.popleft()
        log_amount = log(amount)
        new_device = device != IN_PERSON and device not in mine.devices and mine.count > 0
        users = self.device_cards[device] if device != IN_PERSON else {}
        hours_since_last = 24 * 30 if mine.last_time is None else (time - mine.last_time) / HOUR
        return [
            log_amount,
            log_amount - typical(mine),
            log_amount - typical(place),
            sum(t > time - HOUR for t, _ in mine.recent),
            len(mine.recent),
            log1p(sum(a for _, a in mine.recent)),
            log1p(min(hours_since_last, 24 * 30)),
            log1p(mine.count),
            new_device,
            sum(other != card and t > time - 7 * DAY for other, t in users.items()),
            abroad,
            abroad and mine.last_abroad < time - 2 * DAY,
            device == IN_PERSON,
            time % DAY < 6 * HOUR,
            log1p(mine.categories[category]),
            *(category == c for c in range(len(CATEGORIES))),
        ]

    def remember(self, time, card, shop, category, amount, device, abroad) -> None:
        mine, place = self.cards[card], self.shops[shop]
        mine.recent.append((time, amount))
        mine.last_time = time
        mine.categories[category] += 1
        for memory in (mine, place):
            memory.count += 1
            memory.log_amounts += log(amount)
        if device != IN_PERSON:
            mine.devices.add(device)
            self.device_cards[device][card] = time
        if abroad:
            mine.last_abroad = time


def typical(memory: CardMemory | ShopMemory) -> float:
    start, weight = TYPICAL_START
    return (memory.log_amounts + start * weight) / (memory.count + weight)


def payments(world: World):
    columns = (world.time, world.card, world.shop, world.category, world.amount, world.device, world.abroad)
    return zip(*(column.tolist() for column in columns), strict=True)


def stream(world: World) -> np.ndarray:
    """One pass over the payments in time order."""
    memory = Memory()
    table = np.empty((len(world.time), len(NAMES)))
    for row, payment in enumerate(payments(world)):
        table[row] = memory.describe(*payment)
        memory.remember(*payment)
    return table
