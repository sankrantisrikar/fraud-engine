"""Features may use only earlier payments, and one pass must equal the definition written out in full."""
from math import log, log1p

import numpy as np
import pytest

from fraud.features import INDEX, NAMES, TYPICAL_START, stream
from fraud.world import DAY, IN_PERSON, make_world


def by_definition(world, row) -> dict:
    """Slow and obvious: filter all earlier rows again for every payment."""
    time, card, device = world.time[row], world.card[row], world.device[row]
    before = np.arange(len(world.time)) < row
    mine = before & (world.card == card)
    same_shop = before & (world.shop == world.shop[row])
    age = time - world.time
    start, weight = TYPICAL_START

    def typical(rows):
        return (np.log(world.amount[rows]).sum() + start * weight) / (rows.sum() + weight)

    last_day = mine & (age < DAY)
    amount = log(world.amount[row])
    online = device != IN_PERSON
    hours = min(age[mine].min() / 3600, 720) if mine.any() else 720
    others = before & (world.device == device) & (world.card != card) & (age < 7 * DAY)
    return {
        "log_amount": amount,
        "amount_vs_card": amount - typical(mine),
        "amount_vs_shop": amount - typical(same_shop),
        "card_last_hour": (mine & (age < 3600)).sum(),
        "card_last_day": last_day.sum(),
        "card_spent_day": log1p(world.amount[last_day].sum()),
        "hours_since_last": log1p(hours),
        "card_age": log1p(mine.sum()),
        "new_device": online and mine.any() and not (mine & (world.device == device)).any(),
        "device_cards_week": len(set(world.card[others])) if online else 0,
        "abroad": world.abroad[row],
        "newly_abroad": world.abroad[row] and not (mine & world.abroad & (age <= 2 * DAY)).any(),
        "in_person": not online,
        "night": time % DAY < 6 * 3600,
        "category_seen": log1p((mine & (world.category == world.category[row])).sum()),
    }


def test_one_pass_equals_the_definition():
    world = make_world(seed=3, days=20, per_day=600)
    table = stream(world)
    frauds = np.flatnonzero(world.fraud)
    rows = np.concatenate([np.random.default_rng(0).choice(len(world.time), 600, replace=False), frauds])
    for row in rows:
        for name, value in by_definition(world, row).items():
            assert table[row, INDEX[name]] == pytest.approx(float(value), abs=1e-6), f"{name}, row {row}"
    checked = table[rows]
    for name in ("new_device", "device_cards_week", "newly_abroad", "card_last_hour"):
        assert (checked[:, INDEX[name]] > 0).any(), f"{name} was never tested on a non-zero value"


def test_the_future_does_not_change_a_feature(world, features):
    """Replace every payment after day 60 with something else."""
    cut = np.searchsorted(world.time, 60 * DAY)
    changed = world.rows(slice(None))
    changed.amount[cut:] = 999.0
    changed.card[cut:] = 5
    changed.device[cut:] = 77
    changed.abroad[cut:] = True
    again = stream(changed)
    assert np.array_equal(again[:cut], features[:cut])
    assert not np.array_equal(again[cut:], features[cut:])


def test_features_do_not_contain_hidden_columns(world, features):
    """Changing the answers must not move any feature, and no single feature may give the answer away."""
    changed = world.rows(slice(None))
    changed.pattern[:] = 0
    changed.report_draw[:] = 0
    changed.delay_draw[:] = 0
    assert np.array_equal(stream(changed), features)
    from sklearn.metrics import roc_auc_score
    for column, name in enumerate(NAMES):
        ranking = roc_auc_score(world.fraud, features[:, column])
        assert max(ranking, 1 - ranking) < 0.95, name
