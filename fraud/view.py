"""Prepare one replay for the page: every day's queue at every slider position, and what was known when."""
from __future__ import annotations

import json
import threading
from functools import cache
from pathlib import Path

import numpy as np

from .features import INDEX, stream
from .measure import money, perfect_reviews
from .replay import NEVER, WARM_UP, Replay, Setup, what_if
from .world import CATEGORIES, DAYS, PATTERNS, make_world

SEED = 1
CAPACITIES = [0, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40]
MODEL_CAPACITY = 20  # the replay that taught the model
LATER = 30  # days
RESULTS = Path(__file__).resolve().parent.parent / "results"
SCENARIOS = {
    "late": ("Labels arrive late", Setup()),
    "prompt": ("Every label the next morning", Setup(all_labels=True)),
    "fill": ("Late labels, but always fill the queue", Setup(fill_queue=True)),
    "reviews": ("Labels only from reviews", Setup(reported=0)),
    "random": ("Only from reviews, 30% of them random", Setup(reported=0, explore=0.3)),
    "frozen": ("Late labels, never retrained", Setup(retrain_every=None)),
    "rules": ("Fixed rules, no learning", Setup(model="rules")),
}
computing = threading.Lock()  # one replay at a time; a second request for the same one then finds it ready


def options() -> dict:
    return {
        "scenarios": [{"id": key, "title": title} for key, (title, _) in SCENARIOS.items()],
        "capacities": CAPACITIES, "model_capacity": MODEL_CAPACITY, "first_day": WARM_UP, "last_day": DAYS - 1,
        "later": LATER, "seed": SEED, "categories": CATEGORIES, "patterns": PATTERNS,
    }


@cache
def payments():
    world = make_world(SEED)
    return world, stream(world)


def scenario(name: str) -> dict:
    with computing:
        return build(name)


@cache
def build(name: str) -> dict:
    world, features = payments()
    replay = Replay(world, features, SCENARIOS[name][1])
    replay.run()
    choices = [what_if(replay, capacity) for capacity in CAPACITIES]
    reviewed = np.array([choice[0] for choice in choices])  # capacity x payment
    lines = np.array([choice[1] for choice in choices])
    return {
        "days": [day_queue(replay, reviewed, lines, features, day) for day in range(WARM_UP, DAYS)],
        "weeks": [counts(replay, reviewed, replay.days(first, first + 7)) | {"first_day": first}
                  for first in range(WARM_UP, DAYS, 7)],
        "whole": counts(replay, reviewed, replay.days(WARM_UP, DAYS)),
        "cost": cost_per_day(replay, reviewed),
    }


def known_after(replay: Replay, reviewed, rows: slice, days: int) -> np.ndarray:
    """For each capacity and payment: is it a fraud that is known this many days after the payment?"""
    reported = replay.report_day[rows] <= replay.day_of[rows] + days
    if replay.setup.all_labels:
        reported = np.ones_like(reported)
    return replay.world.fraud[rows] & (reviewed[:, rows] | reported)


def counts(replay: Replay, reviewed, rows: slice) -> dict:
    """One number per capacity, except the last two."""
    fraud, looked = replay.world.fraud[rows], reviewed[:, rows]
    return {
        "reviews": looked.sum(axis=1).tolist(),
        "caught": (looked & fraud).sum(axis=1).tolist(),
        "known_morning": known_after(replay, reviewed, rows, 1).sum(axis=1).tolist(),
        "known_later": known_after(replay, reviewed, rows, LATER).sum(axis=1).tolist(),
        "frauds": int(fraud.sum()),
        "expected": round(float(replay.past.chance[rows].sum()), 1),
    }


def cost_per_day(replay: Replay, reviewed) -> dict:
    world, rows = replay.world, replay.days(WARM_UP, DAYS)
    days = DAYS - WARM_UP
    each = [money(world, choice, rows) for choice in reviewed]
    perfect = [money(world, perfect_reviews(world, capacity), rows) for capacity in CAPACITIES]
    return {
        "missed": [round(cost["missed"] / days) for cost in each],
        "reviews": [round(cost["reviews"] / days) for cost in each],
        "total": [round(cost["total"] / days) for cost in each],
        "perfect": [round(cost["total"] / days) for cost in perfect],
    }


def day_queue(replay: Replay, reviewed, lines, features, day: int) -> dict:
    """The payments worth drawing, and a random 5% of the rest. Without those, every quiet dot would be a fraud."""
    rows = replay.days(day, day + 1)
    world, past = replay.world, replay.past
    lowest_line = lines[:, rows.start].min()
    worth_drawing = (past.priority[rows] >= min(lowest_line, 1.0)) | reviewed[:, rows].any(axis=0) | world.fraud[rows]
    shown = np.flatnonzero(worth_drawing | (world.explore_draw[rows] > 0.95))
    shown = shown + rows.start
    report = np.where(replay.report_day[shown] >= NEVER, -1, replay.report_day[shown] - day)
    if replay.setup.all_labels:
        report = np.ones(len(shown), int)
    positions = 1 << np.arange(len(CAPACITIES))
    return counts(replay, reviewed, rows) | {
        "payments": int(rows.stop - rows.start),
        "lines": [None if np.isinf(line) else round(float(line), 1) for line in lines[:, rows.start]],
        "minute": ((world.time[shown] % 86_400) // 60).tolist(),
        "amount": world.amount[shown].tolist(),
        "category": world.category[shown].tolist(),
        "chance": [round(float(value), 4) for value in past.chance[shown]],
        "saving": [round(float(value), 2) for value in past.priority[shown]],
        "pattern": world.pattern[shown].tolist(),
        "report": report.tolist(),  # days until a customer reports it, -1 = never
        "reviewed": (reviewed[:, shown] * positions[:, None]).sum(axis=0).tolist(),  # one bit per capacity
        "new_device": features[shown, INDEX["new_device"]].astype(int).tolist(),
        "abroad": world.abroad[shown].astype(int).tolist(),
        "device_cards": features[shown, INDEX["device_cards_week"]].astype(int).tolist(),
        "card_last_day": features[shown, INDEX["card_last_day"]].astype(int).tolist(),
    }


def evidence() -> dict:
    """Results of the 20-seed experiments, for the same scenarios."""
    places = {
        "late": ("delay", "21 days"), "prompt": ("delay", "every label, next morning"),
        "fill": ("delay", "21 days, always fill the queue"),
        "reviews": ("selective", "reviews only, unknown = honest, 0% random"),
        "random": ("selective", "reviews only, unknown = honest, 30% random"),
        "frozen": ("drift", "drift, never"), "rules": ("models", "rules"),
    }
    rows = {}
    for name, (file, condition) in places.items():
        metrics = json.loads((RESULTS / f"{file}.json").read_text())["conditions"][condition]["metrics"]
        rows[name] = {key: metrics[key] for key in ("cost", "value_caught", "expected_over_actual", "pr_auc")}
    nothing = json.loads((RESULTS / "models.json").read_text())["references"]["review nothing"]
    return {"rows": rows, "nothing": nothing}
