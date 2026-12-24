import numpy as np

from fraud.world import DAY, DRIFT_DAY, PATTERNS, make_world


def per_day(world, pattern, first, last):
    rows = (world.pattern == PATTERNS.index(pattern)) & (world.day >= first) & (world.day < last)
    return rows.sum() / (last - first)


def test_same_seed_same_world_and_other_seed_other_world():
    a, b, c = (make_world(seed, days=20) for seed in (4, 4, 5))
    assert np.array_equal(a.amount, b.amount) and np.array_equal(a.delay_draw, b.delay_draw)
    assert len(a.time) != len(c.time) or not np.array_equal(a.amount, c.amount)


def test_time_order_and_plausible_values():
    world = make_world(4)
    assert (np.diff(world.time) >= 0).all() and world.time[-1] < 150 * DAY
    assert (world.amount >= 0.5).all()
    assert 900 < len(world.time) / 150 < 1100
    assert 0.004 < world.fraud.mean() < 0.01


def test_fraud_changes_only_when_drift_is_on():
    drifting = [make_world(seed) for seed in range(4)]
    steady = [make_world(seed, drift=False) for seed in range(4)]
    assert all(per_day(w, "gift cards", 0, DRIFT_DAY) == 0 for w in drifting)
    assert np.mean([per_day(w, "gift cards", 105, 150) for w in drifting]) > 3
    assert all(per_day(w, "gift cards", 0, 150) == 0 for w in steady)
    fading = np.mean([per_day(w, "card testing", 95, 150) / per_day(w, "card testing", 0, 80) for w in drifting])
    assert fading < 0.4
    amounts = [np.median(w.amount[(w.pattern == 3) & (w.day >= DRIFT_DAY)]) for w in (drifting[0], steady[0])]
    assert amounts[0] < 0.6 * amounts[1]


def test_honest_customers_also_look_suspicious():
    """If nobody honest travelled or changed phone, finding fraud would be trivial."""
    world = make_world(4)
    honest = ~world.fraud
    assert world.abroad[honest].sum() > 5 * world.abroad[world.fraud].sum()
