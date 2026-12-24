"""Run the experiments listed in docs/decisions.md, section 8. Every number is simulated.

  python -m bench.experiments            all of them
  python -m bench.experiments delay      only one
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
from joblib import Parallel, delayed

from bench.common import SEEDS, WORKERS, mean_with_interval, paired, save
from fraud.features import stream
from fraud.measure import money, perfect_reviews, summary
from fraud.replay import WARM_UP, Replay, Setup, what_if
from fraud.review import Prices
from fraud.world import World, make_world

REVIEWS_ONLY = {"reported": 0.0}  # no customer ever reports anything
ROWS_ONLY = REVIEWS_ONLY | {"unknown_is_honest": False}
AFTER_DRIFT = 104  # the first weekly training that could have seen a full week of the new fraud
CAPACITIES = [20, 5, 10, 30, 45, 60]  # 20 first: it is the reference

# Each condition: name -> (drift in the world?, setup). The first one is what the others are compared with.
EXPERIMENTS = {
    "models": {name: (True, Setup(model=name)) for name in ("boosting", "logistic", "rules")},
    "delay": {
        "21 days": (True, Setup()),
        "0 days": (True, Setup(delay=0)),
        "7 days": (True, Setup(delay=7)),
        "45 days": (True, Setup(delay=45)),
        "90 days": (True, Setup(delay=90)),
        "21 days, ignore the last 21": (True, Setup(ignore_recent=21)),
        "21 days, always fill the queue": (True, Setup(fill_queue=True)),
        "every label, next morning": (True, Setup(all_labels=True)),
    },
    "selective": {
        "reviews and reports": (True, Setup()),
        **{f"{name}, {share:.0%} random": (True, Setup(**kind, explore=share))
           for name, kind in (("reviews only, unknown = honest", REVIEWS_ONLY),
                              ("reviews only, reviewed rows", ROWS_ONLY))
           for share in (0.0, 0.1, 0.3)},
        "reviews and reports, 10% random": (True, Setup(explore=0.1)),
    },
    "drift": {f"{'drift' if drift else 'no drift'}, {name}": (drift, Setup(retrain_every=every))
              for drift in (True, False)
              for name, every in (("weekly", 7), ("every 4 weeks", 28), ("never", None))},
    "capacity": {f"{capacity}": (True, Setup(capacity=capacity)) for capacity in CAPACITIES},
}
OTHER_PRICES = {
    "assumed prices": Prices(),
    "reviews cost 4 times as much": Prices(review=20, annoyed_customer=20),
    "missed fraud costs its amount only": Prices(missed_fraud=0),
}


def measured_days(world: World) -> np.ndarray:
    return world.day >= WARM_UP


def per_thousand(world: World, reviewed, prices: Prices = OTHER_PRICES["assumed prices"]) -> float:
    rows = measured_days(world)
    return money(world, reviewed, rows, prices)["total"] / rows.sum() * 1_000


def run_seed(experiment: str, seed: int) -> dict:
    """Every condition on the same payments."""
    os.environ["OMP_NUM_THREADS"] = "1"
    worlds, answers = {}, {}
    for name, (drift, setup) in EXPERIMENTS[experiment].items():
        if drift not in worlds:
            world = make_world(seed, drift)
            worlds[drift] = world, stream(world)
        world, features = worlds[drift]
        replay = Replay(world, features, setup)
        past = replay.run()
        answers[name] = summary(world, past)
        if experiment == "drift":
            answers[name]["late_cost"] = summary(world, past, AFTER_DRIFT)["cost"]
            answers[name]["late_pr_auc"] = summary(world, past, AFTER_DRIFT)["pr_auc"]
        if experiment == "models":
            answers[name] |= {f"cost, {label}": per_thousand(world, past.reviewed, prices)
                              for label, prices in OTHER_PRICES.items()}
        if experiment == "capacity" and setup.capacity == 20:
            same_model = {capacity: per_thousand(world, what_if(replay, capacity)[0]) for capacity in CAPACITIES}
        if experiment == "capacity":
            answers[name]["cost_if_model_unchanged"] = same_model[setup.capacity]
    world = worlds[True][0]
    nobody = np.zeros(len(world.time), bool)
    answers["references"] = {"review nothing": per_thousand(world, nobody),
                             "perfect reviewer": per_thousand(world, perfect_reviews(world, 20))}
    return answers


def combine(experiment: str, seeds: list[dict]) -> dict:
    first = next(iter(EXPERIMENTS[experiment]))
    conditions = {}
    for name in EXPERIMENTS[experiment]:
        metrics = seeds[0][name]
        columns = {metric: [seed[name][metric] for seed in seeds] for metric in metrics}
        conditions[name] = {
            "metrics": {metric: mean_with_interval(values) for metric, values in columns.items()},
            f"minus {first}": {metric: paired(columns[metric], [seed[first][metric] for seed in seeds])
                               for metric in ("pr_auc", "recall_at_1pct", "cost", "expected_over_actual")},
            "cost_by_seed": columns["cost"],
        }
    references = {name: mean_with_interval([seed["references"][name] for seed in seeds])
                  for name in seeds[0]["references"]}
    return {"compared_with": first, "conditions": conditions, "references": references}


def compare(seeds: list[dict], name: str, other: str, metric: str = "cost") -> dict:
    return paired([seed[name][metric] for seed in seeds], [seed[other][metric] for seed in seeds])


def extra_comparisons(experiment: str, seeds: list[dict]) -> dict:
    """The paired differences that need another reference than the first condition."""
    if experiment == "selective":
        kinds = ("reviews only, unknown = honest", "reviews only, reviewed rows")
        return {f"{kind}: {share} random minus none": compare(seeds, f"{kind}, {share} random", f"{kind}, 0% random")
                for kind in kinds for share in ("10%", "30%")}
    if experiment == "drift":
        return {f"{world}: never minus weekly": compare(seeds, f"{world}, never", f"{world}, weekly")
                for world in ("drift", "no drift")}
    return {}


def main() -> None:
    for experiment in sys.argv[1:] or EXPERIMENTS:
        started, load = time.time(), os.getloadavg()
        seeds = Parallel(n_jobs=WORKERS)(delayed(run_seed)(experiment, seed) for seed in SEEDS)
        save(experiment, started, load, combine(experiment, seeds)
             | {"extra_comparisons": extra_comparisons(experiment, seeds)})


if __name__ == "__main__":
    main()
